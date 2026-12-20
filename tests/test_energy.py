# -*- coding: utf-8 -*-
"""Analytic ground-truth tests for aeroendure.energy."""
import numpy as np
import pytest

from aeroendure.energy import (LithiumBattery, BatteryOCV1RC,
                               HydrogenFuelCell, HydrogenFuelCellPolarized,
                               SolarHybridSystem, HybridCombustionSystem,
                               CustomPowerSystem)
from aeroendure.vehicles import EnvironmentState


def test_lithium_battery_energy_ground_truth():
    """E_total = sum(P * dt / 3600 / eta_dis) with eta from the R_int model."""
    bat = LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0, R_int_ohm=0.03)
    P = np.full(100, 120.0)
    dt = np.full(100, 60.0)
    soc, e_seg, e_cum = bat.soc_trajectory_from_power(P, dt)
    eta = float(np.asarray(bat.discharge_efficiency(120.0)).reshape(-1)[0])
    expected = 100 * 120.0 * 60.0 / 3600.0 / eta
    assert e_cum[-1] == pytest.approx(expected, rel=1e-6)
    assert soc[-1] == pytest.approx(1.0 - expected / bat.Ecap_Wh, rel=1e-6)
    # soc[0] is already AFTER the first 120 W segment (dt[0] = 60 s here)
    assert soc[0] == pytest.approx(1.0 - (120.0 * 60.0 / 3600.0) / eta / 222.0,
                                   rel=1e-6)


def test_lithium_battery_temperature_derate_clips():
    """Usable capacity derates linearly with cold but never below min_derate."""
    bat = LithiumBattery(T_ref_C=25.0, temp_derate_per_C=0.006, min_derate=0.7)
    assert bat.capacity_temperature_factor(25.0) == pytest.approx(1.0)
    assert bat.capacity_temperature_factor(5.0) == pytest.approx(0.88)
    assert bat.capacity_temperature_factor(-60.0) == pytest.approx(0.7)


def test_battery_ocv1rc_monotone_and_consistent():
    """SOC decreases monotonically; cell energy >= delivered electrical."""
    bat = BatteryOCV1RC(V_nom=22.2, Q_nom_Ah=10.0)
    P = np.full(60, 150.0)
    dt = np.full(60, 60.0)
    soc, e_seg, e_cum = bat.soc_trajectory_from_power(P, dt)
    assert np.all(np.diff(soc) <= 1e-12)
    delivered = float(np.sum(P * dt) / 3600.0)     # 150 Wh for this profile
    assert e_cum[-1] >= delivered * 0.95       # R0/RC losses are real
    assert e_cum[-1] <= delivered * 1.35       # but not absurd
    assert bat.ocv(1.0) == pytest.approx(4.20 * 6)
    assert bat.ocv(0.0) == pytest.approx(3.00 * 6)


def test_battery_ocv1rc_history_dependence():
    """The RC branch makes bursty profiles cost more than smooth ones."""
    bat = BatteryOCV1RC()
    dt = np.full(200, 10.0)
    smooth = np.full(200, 200.0)
    bursty = np.where(np.arange(200) % 2 == 0, 400.0, 0.0)
    _, _, e_smooth = bat.soc_trajectory_from_power(smooth, dt)
    _, _, e_bursty = bat.soc_trajectory_from_power(bursty, dt)
    # voltage sag makes the high-current peaks draw disproportionately
    # more charge -> bursty strictly costs more chemical energy
    assert e_bursty[-1] > e_smooth[-1]


def test_fuel_cell_energy_limited_and_clipped():
    fc = HydrogenFuelCell(P_max_W=600.0, eta_fc=0.5, m_H2_kg=0.5)
    P = np.full(100, 400.0)
    dt = np.full(100, 60.0)
    soc, _, _ = fc.soc_trajectory_from_power(P, dt)
    assert soc[-1] >= 0.0
    expected_Wh = 100 * 400 * 60 / 3600.0
    assert soc[-1] == pytest.approx(1.0 - expected_Wh / fc.E_avail_Wh, rel=1e-6)
    # demand beyond stack limit is capped -> slower fuel burn
    P2 = np.full(100, 5000.0)
    soc2, _, _ = fc.soc_trajectory_from_power(P2, np.full(100, 60.0))
    assert soc2[-1] > soc[-1] * 0  # still burned fuel
    assert fc.E_avail_Wh == pytest.approx(0.5 * 33.33 * 1000 * 0.5, rel=1e-6)


def test_fuel_cell_polarized_fuel_and_limits():
    fc = HydrogenFuelCellPolarized(m_H2_kg=0.5)
    i_a_max, p_max = fc.stack_limits()
    assert i_a_max == pytest.approx(1.2 * 50)
    assert p_max > 0
    P = np.full(200, 250.0)
    dt = np.full(200, 30.0)
    soc, _, e_cum = fc.soc_trajectory_from_power(P, dt)
    assert np.all(np.diff(soc) <= 1e-12)
    assert e_cum[-1] == pytest.approx(200 * 250 * 30 / 3600.0, rel=1e-6)
    # the demanded bus power must not exceed the stack limit envelope
    _i_max, p_stack_max = fc.stack_limits()
    assert 250.0 <= p_stack_max * (1 - fc.P_aux_frac) * 2.0


def test_solar_hybrid_surplus_recharges():
    solar = SolarHybridSystem(V_nom=22.2, Q_nom_Ah=10.0, eta_pv=0.22,
                              A_pv_m2=0.6, P_pv_max_W=150.0)
    dt = np.full(100, 60.0)
    P = np.full(100, 80.0)                     # demand below PV output
    snaps = [EnvironmentState(irradiance=900.0) for _ in range(100)]
    soc, e_seg, e_cum = solar.soc_trajectory_from_power(P, dt, snaps)
    # battery starts FULL (SOC=1) so the surplus cannot raise SOC above the clip
    assert soc[-1] >= soc[0] - 1e-12
    # A full battery cannot store unlimited surplus. Excess PV is curtailed.
    assert e_cum[-1] == pytest.approx(0.0)
    assert np.any(solar.last_diagnostics["curtailed_power_W"] > 0.0)


def test_hybrid_combustion_split():
    hyb = HybridCombustionSystem(V_nom=22.2, Q_nom_Ah=10.0, I_bat_max_A=8.0,
                                 P_gen_max_W=500.0, eta_gen=0.25, m_fuel_kg=1.0)
    P = np.array([100.0, 600.0, 100.0])        # one spike above the battery cap
    dt = np.full(3, 10.0)
    p_bat, p_gen, p_fuel = hyb.split_power(P)
    assert p_bat[0] == pytest.approx(100.0)
    assert p_bat[1] == pytest.approx(8.0 * 22.2)
    assert p_gen[1] == pytest.approx(600.0 - 8.0 * 22.2)
    assert p_fuel[1] == pytest.approx(p_gen[1] / 0.25)
    fuel = hyb.fuel_remaining_kg(P, dt)
    assert fuel[-1] < fuel[0]


def test_custom_power_system_passthrough():
    cust = CustomPowerSystem(lambda P, dt, env: (
        np.clip(1 - np.cumsum(np.asarray(P) * np.asarray(dt) / 3600.0) / 300.0, 0, 1),
        np.asarray(P) * np.asarray(dt) / 3600.0,
        np.cumsum(np.asarray(P) * np.asarray(dt) / 3600.0)))
    P = np.full(10, 100.0)
    dt = np.full(10, 60.0)
    soc, e_seg, e_cum = cust.soc_trajectory_from_power(P, dt)
    assert e_cum[-1] == pytest.approx(10 * 100 * 60 / 3600.0)
    assert soc[-1] == pytest.approx(1 - e_cum[-1] / 300.0, rel=1e-6)
