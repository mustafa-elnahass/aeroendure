"""Additional equation, conservation and input-contract tests for the repair."""
from datetime import datetime
import numpy as np
import pytest

from aeroendure.environment import BaseEnvironment, WindyEnvironment, TurbulentEnvironment
from aeroendure.solar import SunEnvironment, _diurnal_hydrostatic_state, poa_irradiance, solar_position
from aeroendure.energy import (_env_arrays, BatteryOCV1RC, HydrogenFuelCellPolarized,
                               HybridCombustionSystem, SolarHybridSystem)
from aeroendure.vehicles import EnvironmentState, PropulsionMap


def test_custom_atmosphere_override_obeys_ideal_gas_if_density_omitted():
    env = BaseEnvironment(temperature=300.0, pressure=90000.0)
    state = env.update_state(0.0, np.array([0.0, 0.0, 100.0]))
    assert state["air_density"] == pytest.approx(90000.0 / (287.05287 * 300.0))
    assert state["pressure"] == 90000.0
    assert state["temperature"] == 300.0


def test_isa_1976_layers_are_continuous_and_equation_of_state_consistent():
    lower = BaseEnvironment.isa_1976(10999.0)
    boundary = BaseEnvironment.isa_1976(11000.0)
    upper = BaseEnvironment.isa_1976(11001.0)
    assert abs(lower[1] - boundary[1]) < 0.02
    assert abs(upper[1] - boundary[1]) < 0.02
    for rho, temp, pressure in (lower, boundary, upper, BaseEnvironment.isa_1976(20000.0)):
        assert rho == pytest.approx(pressure / (287.05287 * temp), rel=1e-12)
    with pytest.raises(ValueError):
        BaseEnvironment.isa_1976(25000.0, strict=True)


def test_diurnal_atmosphere_is_hydrostatic_and_ideal_gas_consistent():
    states = [_diurnal_hydrostatic_state(h, 30.0) for h in (0.0, 100.0, 1000.0, 5000.0, 12000.0)]
    pressures = [x[2] for x in states]
    assert np.all(np.diff(pressures) < 0.0)
    for rho, temp, pressure in states:
        assert rho == pytest.approx(pressure / (287.05287 * temp), rel=1e-12)
    with pytest.raises(ValueError):
        _diurnal_hydrostatic_state(100.0, -300.0)


def test_solar_position_rejects_invalid_coordinates():
    with pytest.raises(ValueError):
        solar_position(95.0, 0.0, datetime(2026, 6, 1, 12, 0))


def test_poa_accepts_measured_components_and_checks_inputs():
    value = poa_irradiance(800.0, 45.0, 180.0, tilt_deg=30.0,
                           dni=700.0, dhi=305.0)
    assert np.isfinite(value) and value > 0.0
    with pytest.raises(ValueError):
        poa_irradiance(800.0, 45.0, 180.0, dni=700.0)
    with pytest.raises(ValueError):
        poa_irradiance(-1.0, 45.0, 180.0)


def test_poa_erbs_decomposition_is_finite_at_night_and_day():
    vals = poa_irradiance(np.array([0.0, 500.0]), np.array([-5.0, 50.0]),
                          np.array([180.0, 180.0]), tilt_deg=20.0,
                          day_of_year=np.array([20, 200]))
    assert vals[0] == pytest.approx(0.0)
    assert vals[1] > 0.0


def test_temperature_units_are_explicit_and_never_guessed():
    _, temp_k = _env_arrays([EnvironmentState(temperature=298.15)], 1)
    assert temp_k[0] == pytest.approx(25.0)
    class CelsiusState:
        irradiance = 0.0
        temperature = 10.0
        temperature_unit = "C"
    _, temp_c = _env_arrays([CelsiusState()], 1)
    assert temp_c[0] == pytest.approx(10.0)
    with pytest.raises(ValueError):
        _env_arrays([EnvironmentState(temperature=0.0)], 1)


def test_solar_hybrid_requires_explicit_irradiance_in_supplied_snapshots():
    solar = SolarHybridSystem()
    with pytest.raises(ValueError, match="missing irradiance"):
        solar.soc_trajectory_from_power([10.0], [60.0], [EnvironmentState()])
    solar.soc_trajectory_from_power([10.0], [60.0], [EnvironmentState(irradiance=0.0)])
    assert solar.last_diagnostics["pv_energy_Wh"][0] == 0.0


def test_solar_hybrid_exposes_closed_energy_balances():
    solar = SolarHybridSystem()
    solar.bat.initial_soc = 0.5
    solar.soc_trajectory_from_power([40.0, 20.0], [60.0, 60.0],
        [EnvironmentState(irradiance=500.0), EnvironmentState(irradiance=1200.0)])
    d = solar.last_diagnostics
    for key in ("pv_balance_residual_Wh", "discharge_balance_residual_Wh",
                "charge_balance_residual_Wh", "bus_balance_residual_Wh"):
        assert np.max(np.abs(d[key])) < 1e-9


def test_hybrid_combustion_primary_energy_balance_closes():
    system = HybridCombustionSystem(V_nom=12.0, Q_nom_Ah=2.0,
                                    I_bat_max_A=0.5, P_gen_max_W=50.0,
                                    eta_gen=0.3, m_fuel_kg=0.01)
    system.soc_trajectory_from_power([30.0, 100.0, 100.0], [60.0]*3)
    residual = system.last_diagnostics["source_energy_balance_residual_Wh"]
    assert np.max(np.abs(residual)) < 1e-9


def test_fuel_cell_polarized_has_loss_ledger_and_consistent_stack_peak():
    fc = HydrogenFuelCellPolarized(m_H2_kg=0.01, i_max_A_cm2=5.0)
    i_max, p_max = fc.stack_limits()
    assert i_max <= fc.i_max * fc.A_cell
    assert np.isfinite(p_max) and p_max > 0.0
    fc.soc_trajectory_from_power([10.0, 1000.0], [60.0, 3600.0])
    d = fc.last_diagnostics
    assert np.all(d["conversion_loss_Wh"] >= 0.0)
    assert np.max(np.abs(d["energy_balance_residual_Wh"])) < 1e-10


def test_ocv1rc_energy_decomposition_closes():
    battery = BatteryOCV1RC()
    battery.soc_trajectory_from_power([150.0, 250.0, 50.0, 0.0], [30.0]*4)
    d = battery.last_diagnostics
    assert np.max(np.abs(d["model_energy_balance_residual_Wh"])) < 1e-8
    assert np.all(d["ohmic_dissipation_Wh"] >= 0.0)
    assert np.all(d["polarization_resistor_dissipation_Wh"] >= 0.0)


def test_von_karman_reset_changes_seed_and_replays_seed():
    env = TurbulentEnvironment(turbulence_model="VonKarman", base_speed=6.0, seed=4)
    env.reset_stochastic_state(seed=10)
    a = (env.psi_u.copy(), env.psi_v.copy(), env.psi_w.copy())
    env.reset_stochastic_state(seed=11)
    b = (env.psi_u.copy(), env.psi_v.copy(), env.psi_w.copy())
    assert any(not np.array_equal(x, y) for x, y in zip(a, b))
    env.reset_stochastic_state(seed=10)
    c = (env.psi_u.copy(), env.psi_v.copy(), env.psi_w.copy())
    assert all(np.array_equal(x, y) for x, y in zip(a, c))


def test_wind_profile_rejects_nonphysical_configuration():
    with pytest.raises(ValueError):
        WindyEnvironment(surface_roughness=6.0)
    with pytest.raises(ValueError):
        WindyEnvironment(base_speed=-1.0)
    with pytest.raises(ValueError):
        WindyEnvironment(surface_layer_max_height=0.01)


def test_propulsion_map_rejects_invalid_efficiency_data():
    with pytest.raises(ValueError):
        PropulsionMap([0.1, 0.2], [0.2, 1.1])
    with pytest.raises(ValueError):
        PropulsionMap([0.1, 0.1], [0.2, 0.3])


def test_invalid_custom_atmosphere_state_raises_clear_value_error():
    with pytest.raises(ValueError, match="temperature"):
        BaseEnvironment(temperature=0.0, pressure=101325.0).update_state(
            0.0, np.array([0.0, 0.0, 100.0]))
    with pytest.raises(ValueError, match="pressure"):
        BaseEnvironment(temperature=288.15, pressure=0.0).update_state(
            0.0, np.array([0.0, 0.0, 100.0]))


def test_zero_inventory_hydrogen_models_start_empty_and_never_deliver():
    from aeroendure.energy import HydrogenFuelCell
    for model in (HydrogenFuelCell(m_H2_kg=0.0),
                  HydrogenFuelCellPolarized(m_H2_kg=0.0)):
        soc, e_seg, _ = model.soc_trajectory_from_power([25.0, 50.0], [60.0, 60.0])
        assert np.all(soc == 0.0)
        assert np.all(e_seg == 0.0)
        assert np.all(model.last_diagnostics["delivered_power_W"] == 0.0)
        assert np.all(model.last_diagnostics["unmet_power_W"] == np.array([25.0, 50.0]))


def test_solar_hybrid_total_source_to_bus_energy_ledger_closes():
    solar = SolarHybridSystem(eta_pv=0.20, A_pv_m2=0.8, P_pv_max_W=120.0)
    solar.bat.initial_soc = 0.45
    solar.soc_trajectory_from_power([10.0, 45.0, 25.0, 200.0],
        [120.0, 300.0, 600.0, 600.0],
        [EnvironmentState(irradiance=x) for x in (0.0, 500.0, 1000.0, 1300.0)])
    d = solar.last_diagnostics
    assert np.max(np.abs(d["solar_source_balance_residual_Wh"])) < 1e-9
    assert np.max(np.abs(d["energy_balance_residual_Wh"])) < 1e-8


def test_poa_low_sun_decomposition_preserves_horizontal_irradiance():
    ghi = np.array([0.0, 40.0, 100.0])
    elevation = np.array([-1.0, 2.0, 3.0])
    # Low-sun decomposition intentionally places unresolved GHI in diffuse
    # radiation rather than creating a singular DNI or dropping energy.
    poa = poa_irradiance(ghi, elevation, np.array([180.0]*3), tilt_deg=0.0)
    assert np.all(np.isfinite(poa))
    assert poa[0] == pytest.approx(0.0)
    assert poa[1] == pytest.approx(40.0, abs=1e-8)
    assert poa[2] == pytest.approx(100.0, abs=1e-8)


def test_supplied_nighttime_dni_does_not_create_direct_poa_beam():
    poa = poa_irradiance(0.0, -5.0, 180.0, tilt_deg=90.0,
                         surface_azimuth_deg=180.0, dni=500.0, dhi=0.0)
    assert poa == pytest.approx(0.0)
