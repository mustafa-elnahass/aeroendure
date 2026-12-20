"""Follow-up integrity regressions added during the v2.4.0 independent review."""

import numpy as np
import pytest

from aeroendure.envdata import (
    EnvDataRecord, UnitError, convert_units, parse_time, verify_forecast,
)
from aeroendure.energy import LithiumBattery


def _record(times, lons, u, v):
    n = len(times)
    return EnvDataRecord(
        time=np.asarray(times, dtype=float),
        lat=np.zeros(n), lon=np.asarray(lons, dtype=float),
        alt=np.full(n, 100.0),
        u=np.asarray(u, dtype=float), v=np.asarray(v, dtype=float),
        w=np.full(n, np.nan), temperature=np.full(n, np.nan),
        pressure=np.full(n, np.nan),
    )


def test_agl_is_not_silently_treated_as_msl():
    with pytest.raises(UnitError, match="terrain elevation"):
        convert_units([100.0], "m above ground level", "length")
    msl, _ = convert_units([100.0], "m above mean sea level", "length")
    assert msl[0] == pytest.approx(100.0)


def test_non_gregorian_cf_calendar_is_rejected_not_misdated():
    with pytest.raises(UnitError, match="calendar '360_day'"):
        parse_time([0, 24], "hours since 2001-01-01 00:00:00", calendar="360_day")


def test_invalid_latitude_is_rejected():
    with pytest.raises(ValueError, match="latitude"):
        _record([0], [10], [1], [1]).__class__(
            time=np.array([0.0]), lat=np.array([95.0]), lon=np.array([10.0]),
            alt=np.array([100.0]), u=np.array([1.0]), v=np.array([1.0]),
            w=np.array([np.nan]), temperature=np.array([np.nan]),
            pressure=np.array([np.nan]),
        )


def test_forecast_reference_matching_is_one_to_one_and_maximum_cardinality():
    # First forecast row is close to both references; the second can only
    # match reference 0. A nearest-only query would claim reference 0 twice.
    forecast = _record([0.10, 0.00], [10, 10], [10, 20], [0, 0])
    reference = _record([0.00, 0.20], [10, 10], [9, 19], [0, 0])
    report = verify_forecast(
        forecast, reference, tol=(0.15, 0.0, 0.0, 0.0),
    )
    assert report.n_pairs == 2
    assert report.n_unmatched_forecast == 0
    assert report.n_unmatched_reference == 0
    assert report.variable_metrics["u"]["n"] == 2


def test_forecast_matching_handles_equivalent_longitude_conventions():
    forecast = _record([0], [359.9], [10], [0])
    reference = _record([0], [-0.1], [9], [0])
    report = verify_forecast(
        forecast, reference, tol=(0.0, 0.0, 0.2, 0.0),
    )
    assert report.n_pairs == 1
    assert report.n_unmatched_forecast == 0
    assert report.n_unmatched_reference == 0


def test_lithium_battery_does_not_draw_more_than_available_cell_energy():
    # The available cell-side energy is between bus demand and the higher
    # cell-side draw required once conversion loss is included.
    battery = LithiumBattery(
        V_nom=22.2, Q_nom_Ah=1.0, R_int_ohm=0.5,
        initial_soc=21.2 / 22.2,
    )
    initial_wh = battery.initial_soc * battery.Ecap_Wh
    soc, energy, _ = battery.soc_trajectory_from_power([21.0], [3600.0])
    diag = battery.last_diagnostics
    assert energy[0] <= initial_wh + 1e-10
    assert diag["delivered_power_W"][0] < 21.0
    assert diag["unmet_power_W"][0] > 0.0
    assert diag["unmet_energy_Wh"] > 0.0
    assert soc[0] == pytest.approx(0.0)
    assert energy[0] == pytest.approx(initial_wh)


def test_gal_is_not_accepted_as_a_length_unit():
    # Gal is a unit of acceleration (cm/s^2), not a unit of length.
    with pytest.raises(UnitError, match="unrecognised length unit"):
        convert_units([1.0], "gal", "length")


def test_idw_flag_nearest_returns_in_domain_sample():
    rec = _record([0.0, 10.0, 20.0], [10.0, 10.0, 10.0],
                  [1.0, 10.0, 100.0], [0.0, 0.0, 0.0])
    q = (100.0, 0.0, 10.0, 100.0)
    out = rec.interp(q, method="idw", extrapolation="flag-nearest")
    nearest = rec.interp(q, method="nearest")
    assert out["extrapolated"] is True
    assert "nearest in-domain" in out["note"]
    assert out["values"]["u"] == pytest.approx(nearest["values"]["u"])


def test_idw_rejects_invalid_hyperparameters():
    rec = _record([0.0, 10.0], [10.0, 10.0], [1.0, 2.0], [0.0, 0.0])
    with pytest.raises(ValueError, match="power"):
        rec.interp((0.0, 0.0, 10.0, 100.0), method="idw", power=0.0)
    with pytest.raises(ValueError, match="positive integer"):
        rec.interp((0.0, 0.0, 10.0, 100.0), method="idw", k=0)


def test_multilinear_incomplete_wind_corner_uses_nearest_valid_wind():
    # A complete coordinate tensor can still contain a missing wind corner.
    # RGI then returns NaN, and its grid-nearest corner may be the same NaN.
    # The simulator adapter must use a valid u/v sample rather than failing
    # with the user-facing "wind is undefined (multilinear)" error.
    from aeroendure.envdata import EnvDataEnvironment

    rows = []
    for t in (0.0, 10.0):
        for lat in (0.0, 1.0):
            for lon in (10.0, 11.0):
                for alt in (100.0, 200.0):
                    missing = (t, lat, lon, alt) == (10.0, 1.0, 11.0, 200.0)
                    rows.append((t, lat, lon, alt,
                                 np.nan if missing else 4.0,
                                 np.nan if missing else 2.0))
    a = np.asarray(rows, dtype=float)
    rec = EnvDataRecord(
        time=a[:, 0], lat=a[:, 1], lon=a[:, 2], alt=a[:, 3],
        u=a[:, 4], v=a[:, 5], w=np.zeros(len(a)),
        temperature=np.full(len(a), np.nan), pressure=np.full(len(a), np.nan),
    )
    env = EnvDataEnvironment(rec, method="multilinear", origin=(0.0, 10.0))
    state = env.update_state(5.0, np.array([55_000.0, 55_000.0, 150.0]))
    assert np.all(np.isfinite(state["wind_vec"][:2]))
    assert np.allclose(state["wind_vec"][:2], [4.0, 2.0])
    assert "nearest" in rec.interpolation_log[-1]




def test_multilinear_outside_domain_uses_nearest_joint_valid_wind():
    # The boundary node selected by SciPy's grid-nearest interpolator has
    # missing u/v. flag-nearest must instead locate one in-domain row with
    # both components finite, and the simulator adapter must accept it.
    from aeroendure.envdata import EnvDataEnvironment

    rows = []
    for t in (0.0, 10.0):
        for lat in (0.0, 1.0):
            for lon in (10.0, 11.0):
                for alt in (100.0, 200.0):
                    missing = (t, lat, lon, alt) == (10.0, 1.0, 11.0, 200.0)
                    rows.append((t, lat, lon, alt,
                                 np.nan if missing else 4.0,
                                 np.nan if missing else 2.0))
    a = np.asarray(rows, dtype=float)
    rec = EnvDataRecord(
        time=a[:, 0], lat=a[:, 1], lon=a[:, 2], alt=a[:, 3],
        u=a[:, 4], v=a[:, 5], w=np.zeros(len(a)),
        temperature=np.full(len(a), 288.15), pressure=np.full(len(a), 101325.0),
    )
    query = (15.0, 1.1, 11.1, 210.0)
    out = rec.interp(query, method="multilinear", extrapolation="flag-nearest")
    assert out["extrapolated"] is True
    assert np.isfinite(out["values"]["u"])
    assert np.isfinite(out["values"]["v"])
    assert (out["values"]["u"], out["values"]["v"]) == pytest.approx((4.0, 2.0))
    assert "nearest valid-wind sample" in out["note"]

    env = EnvDataEnvironment(rec, method="multilinear", origin=(0.0, 10.0),
                             extrapolation="flag-nearest")
    # Approximately the local offsets corresponding to lat=1.1, lon=11.1.
    state = env.update_state(15.0, np.array([122_000.0, 122_000.0, 210.0]))
    assert np.all(np.isfinite(state["wind_vec"][:2]))
    assert np.allclose(state["wind_vec"][:2], [4.0, 2.0])
    assert env.n_extrapolated == 1
    assert "nearest valid-wind sample" in env.last_query["note"]


def test_interpolation_rejects_nonfinite_scales():
    rec = _record([0.0, 10.0], [10.0, 10.0], [1.0, 2.0], [0.0, 0.0])
    with pytest.raises(ValueError, match="finite positive"):
        rec.interp((0.0, 0.0, 10.0, 100.0), method="nearest",
                   scales=(3600.0, 1.0, np.inf, 100.0))


def test_vertical_interpolation_sorts_descending_coordinates():
    rec = EnvDataRecord(
        time=np.array([0.0, 0.0]), lat=np.array([0.0, 0.0]),
        lon=np.array([10.0, 10.0]), alt=np.array([500.0, 100.0]),
        u=np.array([7.0, 3.0]), v=np.zeros(2), w=np.zeros(2),
        temperature=np.full(2, np.nan), pressure=np.full(2, np.nan),
    )
    out = rec.interp((0.0, 0.0, 10.0, 300.0), method="vertical")
    assert out["values"]["u"] == pytest.approx(5.0)


def test_vertical_interpolation_explicit_linear_extrapolation():
    rec = EnvDataRecord(
        time=np.array([0.0, 0.0]), lat=np.array([0.0, 0.0]),
        lon=np.array([10.0, 10.0]), alt=np.array([100.0, 500.0]),
        u=np.array([3.0, 7.0]), v=np.zeros(2), w=np.zeros(2),
        temperature=np.full(2, np.nan), pressure=np.full(2, np.nan),
    )
    out = rec.interp((0.0, 0.0, 10.0, 700.0), method="vertical",
                     extrapolation="allow")
    assert out["extrapolated"] is True
    assert out["values"]["u"] == pytest.approx(9.0)
    assert "LINEARLY EXTRAPOLATED" in out["note"]


def test_longitude_normalization_uses_nearest_equivalent_to_local_domain():
    rec = _record([0.0, 0.0], [350.0, 359.0], [1.0, 10.0], [0.0, 0.0])
    # -1 degrees is equivalent to 359 degrees and must resolve to that row.
    out = rec.interp((0.0, 0.0, -1.0, 100.0), method="nearest")
    assert out["values"]["u"] == pytest.approx(10.0)


def test_dataset_requires_a_complete_coordinate_row_with_wind():
    with pytest.raises(ValueError, match="no finite coordinate axis|no row with finite values"):
        EnvDataRecord(
            time=np.array([np.nan]), lat=np.array([np.nan]),
            lon=np.array([np.nan]), alt=np.array([np.nan]),
            u=np.array([1.0]), v=np.array([1.0]), w=np.array([np.nan]),
            temperature=np.array([np.nan]), pressure=np.array([np.nan]),
        )


def test_dataset_requires_u_and_v_on_a_complete_coordinate_row():
    with pytest.raises(ValueError, match="both u and v"):
        EnvDataRecord(
            time=np.array([0.0, 1.0]), lat=np.array([0.0, np.nan]),
            lon=np.array([10.0, 10.0]), alt=np.array([100.0, 100.0]),
            u=np.array([np.nan, 1.0]), v=np.array([np.nan, 1.0]),
            w=np.array([np.nan, np.nan]), temperature=np.array([np.nan, np.nan]),
            pressure=np.array([np.nan, np.nan]),
        )


def test_sun_environment_density_matches_blended_temperature_and_pressure():
    from aeroendure.solar import SunEnvironment
    env = SunEnvironment(base_speed=0.0, seed=3, t_day_C=30.0, t_night_C=18.0)
    state = env.update_state(0.0, np.array([0.0, 0.0, 10.0]))
    expected = state["pressure"] / (287.05287 * state["temperature"])
    assert state["air_density"] == pytest.approx(expected, rel=1e-12)


def test_solar_hybrid_reports_pv_charge_loss_and_curtailment_in_consistent_units():
    from types import SimpleNamespace
    from aeroendure.energy import SolarHybridSystem

    system = SolarHybridSystem(
        V_nom=10.0, Q_nom_Ah=1.0, eta_pv=0.2, A_pv_m2=1.0,
        P_pv_max_W=100.0, eta_charge=0.9,
    )
    system.bat.initial_soc = 0.5
    system.soc_trajectory_from_power(
        [0.0], [3600.0], [SimpleNamespace(irradiance=1000.0, temperature=298.15)],
    )
    d = system.last_diagnostics
    assert d["storage_charge_Wh"][0] == pytest.approx(5.0)
    assert d["charge_loss_Wh"][0] == pytest.approx(5.0 / 0.9 - 5.0)
    assert d["pv_curtailed_Wh"][0] == pytest.approx(100.0 - 5.0 / 0.9)
    assert d["curtailed_power_W"][0] == pytest.approx(d["pv_curtailed_Wh"][0])
    # PV input = charge retained + charge loss + curtailed PV.
    accounted = (d["storage_charge_Wh"][0] + d["charge_loss_Wh"][0]
                 + d["pv_curtailed_Wh"][0])
    assert d["pv_energy_Wh"][0] == pytest.approx(accounted)


def test_solar_hybrid_energy_balance_includes_battery_discharge_loss():
    from types import SimpleNamespace
    from aeroendure.energy import SolarHybridSystem

    system = SolarHybridSystem(
        V_nom=22.2, Q_nom_Ah=10.0, eta_pv=0.2, A_pv_m2=1.0,
        P_pv_max_W=100.0, eta_charge=0.9,
    )
    system.soc_trajectory_from_power(
        [100.0], [3600.0], [SimpleNamespace(irradiance=100.0, temperature=298.15)],
    )
    d = system.last_diagnostics
    supplied = d["pv_energy_Wh"][0] + d["storage_draw_Wh"][0]
    accounted = (d["delivered_power_W"][0] + d["storage_charge_Wh"][0]
                 + d["conversion_loss_Wh"][0] + d["pv_curtailed_Wh"][0]
                 + d["unmet_energy_Wh"])
    assert supplied == pytest.approx(accounted, rel=1e-10)
    assert d["discharge_loss_Wh"][0] > 0.0


def test_hybrid_combustion_reports_battery_and_generator_conversion_losses():
    from aeroendure.energy import HybridCombustionSystem

    system = HybridCombustionSystem(
        V_nom=22.2, Q_nom_Ah=1.0, I_bat_max_A=10.0,
        P_gen_max_W=200.0, eta_gen=0.25, m_fuel_kg=1.0,
    )
    _, segment_energy, _ = system.soc_trajectory_from_power([150.0], [3600.0])
    d = system.last_diagnostics
    assert d["battery_conversion_loss_Wh"][0] > 0.0
    assert d["generator_conversion_loss_Wh"][0] > 0.0
    assert d["storage_draw_Wh"][0] + d["generator_energy_Wh"][0] == pytest.approx(segment_energy[0])
    assert d["conversion_loss_Wh"][0] == pytest.approx(
        d["battery_conversion_loss_Wh"][0] + d["generator_conversion_loss_Wh"][0]
    )


def test_iso_time_parser_rejects_normalized_invalid_dates_and_offsets():
    with pytest.raises(UnitError, match="invalid calendar date"):
        parse_time(["2026-02-31T12:00:00Z"])
    with pytest.raises(UnitError, match="offset must not exceed"):
        parse_time(["2026-12-19T12:00:00+15:00"])


def test_standard_calendar_rejects_pre_gregorian_cutover_dates():
    with pytest.raises(UnitError, match="before 1582-10-15"):
        parse_time(["1500-01-01T00:00:00"], calendar="standard")
    # The explicitly proleptic Gregorian calendar remains available.
    parsed, _ = parse_time(["1500-01-01T00:00:00"], calendar="proleptic_gregorian")
    assert np.isfinite(parsed[0])


def test_density_and_humidity_columns_must_be_one_dimensional():
    with pytest.raises(ValueError, match="density must be 1-D"):
        EnvDataRecord(
            time=np.array([0.0, 1.0]), lat=np.array([0.0, 0.0]),
            lon=np.array([10.0, 10.0]), alt=np.array([100.0, 100.0]),
            u=np.array([1.0, 1.0]), v=np.array([0.0, 0.0]),
            w=np.array([np.nan, np.nan]), temperature=np.array([np.nan, np.nan]),
            pressure=np.array([np.nan, np.nan]), density=np.array([[1.0], [1.1]]),
        )


def test_loiter_geometry_remains_circular_and_turn_power_is_enabled_in_gui():
    from aeroendure.mission import LoiterMission

    mission = LoiterMission(center=(10.0, -20.0, 150.0), radius=80.0,
                            n_loops=2.0, v_nominal=18.0)
    plan = mission.build(160)
    radial = np.hypot(plan.positions[:, 0] - 10.0,
                      plan.positions[:, 1] + 20.0)
    assert np.max(np.abs(radial - 80.0)) < 0.1
    assert np.allclose(plan.positions[0], plan.positions[-1], atol=1e-8)
    assert plan.total_distance == pytest.approx(2.0 * 2.0 * np.pi * 80.0,
                                                rel=1e-3)


def test_gui_turn_power_is_enabled_by_default_and_user_can_disable_it():
    # The GUI defaults to including coordinated-turn power. The explicit
    # checkbox still permits a user-run sensitivity case without that term.
    import tkinter as tk
    from unittest import mock
    pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable; run GUI tests under Xvfb")
    root.withdraw()
    try:
        with mock.patch("tkinter.messagebox.showinfo", lambda *a, **k: "ok"), \
             mock.patch("tkinter.messagebox.showerror", lambda *a, **k: "err"):
            from aeroendure.gui import AeroEndureGUI
            gui = AeroEndureGUI(root)
            assert bool(gui.opt_physics_vars["turn_power"].get()) is True
            gui.opt_physics_vars["turn_power"].set(False)
            assert bool(gui.opt_physics_vars["turn_power"].get()) is False
    finally:
        root.destroy()


def test_acceleration_constrained_optimizer_respects_pathwise_acceleration_bound():
    from aeroendure.optimizer import AccelerationConstrainedEnergyOptimizer

    distance = np.linspace(0.0, 900.0, 10)
    weights = np.linspace(0.7, 1.5, len(distance))

    def evaluator(v):
        v = np.asarray(v, dtype=float)
        ds = np.diff(distance, prepend=distance[0])
        dt = ds / v
        # A smooth spatially varying cubic power demand makes slower speeds
        # attractive, while the optimizer must respect the acceleration cap.
        power = weights * v**3
        return v.copy(), power, dt

    opt = AccelerationConstrainedEnergyOptimizer(
        max_accel_mps2=0.5, maxiter=250, ftol=1e-9)
    result = opt.optimize(evaluator, distance, 20.0, (12.0, 28.0))
    accel = np.diff(result.v**2) / (2.0 * np.diff(distance))
    assert result.completed
    assert result.converged
    assert result.info["acceleration_feasible"] is True
    assert np.max(np.abs(accel)) <= 0.5 + 1e-5
    assert np.all(result.v >= 12.0 - 1e-9)
    assert np.all(result.v <= 28.0 + 1e-9)
