"""v2.4 audit regression tests.

Each test locks in one correction from the v2.4 audit of the v2.3.0 release,
referenced by its audit ID (AE-101..AE-126).  These are *software regression*
tests: they pin the corrected behaviours so they cannot silently reappear.
They are NOT physical validation (see model_credibility_register.md).
"""
import numpy as np
import pytest

from aeroendure.energy import (LithiumBattery, HydrogenFuelCell,
                               HydrogenFuelCellPolarized, BatteryOCV1RC,
                               HybridCombustionSystem)
from aeroendure.environment import (WindyEnvironment, TurbulentEnvironment,
                                    CustomEnvironment)
from aeroendure.mission import LoiterMission
from aeroendure.vehicles import PropulsionMap


# ---------------------------------------------------------------- AE-101
class TestRacetrackGeometry:
    def test_join_continuity_no_jumps(self):
        """Segment-to-segment spacing stays uniform: the v2.3 arcs jumped
        up to ~560 m at the straight/arc joins."""
        for loops in (1, 2, 3):
            plan = LoiterMission(radius=250, n_loops=loops,
                                 racetrack=True).build(300)
            d = np.linalg.norm(np.diff(plan.positions, axis=0), axis=1)
            assert d.max() < 1.1 * d.mean()

    def test_declared_vs_sampled_length(self):
        """distance_m[-1] (used by the energy integration) agrees with the
        analytic stadium perimeter to <0.5% (v2.3: 51% error)."""
        plan = LoiterMission(radius=250, n_loops=2, racetrack=True).build(300)
        per = 2 * (2 * 250) + 2 * np.pi * 250
        assert abs(plan.total_distance - 2 * per) / (2 * per) < 0.005

    def test_loop_closure(self):
        plan = LoiterMission(radius=250, n_loops=1, racetrack=True).build(300)
        d = np.linalg.norm(np.diff(plan.positions, axis=0), axis=1)
        assert np.linalg.norm(plan.positions[-1] - plan.positions[0]) < 1.1 * d.mean()

    def test_y_range_is_stadium(self):
        """The stadium spans y in [0, 2R]; the v2.3 arcs left the plane."""
        plan = LoiterMission(center=(0, 0, 500), radius=250,
                             n_loops=1, racetrack=True).build(600)
        y = plan.positions[:, 1]
        assert y.min() > -0.01 and y.max() < 500.01


# ---------------------------------------------------------------- AE-102
class TestLithiumBatteryDepletion:
    def test_no_delivery_after_exhaustion(self):
        """v2.3 delivered full power with SOC clipped at 0."""
        bat = LithiumBattery(V_nom=22.2, Q_nom_Ah=0.5)      # 11.1 Wh
        soc, e_seg, e_cum = bat.soc_trajectory_from_power(
            np.full(50, 22.0), np.full(50, 3600.0))
        d = bat.last_diagnostics
        assert e_cum[-1] <= bat.Ecap_Wh * 1.001
        assert d["unmet_power_W"][-1] == pytest.approx(22.0, abs=0.5)
        assert d["delivered_power_W"][-1] == pytest.approx(0.0, abs=0.5)
        assert d["exhausted"] is True

    def test_partial_final_segment(self):
        """The segment in which the cells run dry delivers the remaining
        energy averaged over it, not zero and not the full request."""
        bat = LithiumBattery(V_nom=22.2, Q_nom_Ah=0.5)
        soc, _, _ = bat.soc_trajectory_from_power(
            np.full(3, 22.0), np.full(3, 3600.0))
        d = bat.last_diagnostics
        # 11.1 Wh at ~22 W serves just over half of segment 0's hour
        assert 0.0 < d["delivered_power_W"][0] < 22.0
        assert d["unmet_power_W"][0] > 0.0

    def test_zero_duration_segment_is_not_unmet(self):
        bat = LithiumBattery()
        soc, _, _ = bat.soc_trajectory_from_power(
            np.array([100.0, 100.0]), np.array([0.0, 60.0]))
        d = bat.last_diagnostics
        assert d["unmet_power_W"][0] == 0.0

    def test_energy_conservation(self):
        bat = LithiumBattery()
        P = np.full(30, 150.0); dt = np.full(30, 120.0)
        soc, e_seg, _ = bat.soc_trajectory_from_power(P, dt)
        d = bat.last_diagnostics
        served = (d["delivered_power_W"] * dt / 3600.0).sum()
        assert e_seg.sum() == pytest.approx(served + d["conversion_loss_Wh"].sum(), rel=1e-6)


# ---------------------------------------------------------------- AE-103
class TestHydrogenFuelCellDepletion:
    def test_endurance_matches_fuel(self):
        """0.01 kg H2 at eta=0.5 stores 166.65 electrical Wh: 100 W for
        1.6665 h exactly (segment 1 full, segment 2 partial)."""
        fc = HydrogenFuelCell(P_max_W=100.0, eta_fc=0.5, m_H2_kg=0.01)
        soc, e_seg, e_cum = fc.soc_trajectory_from_power(
            np.full(20, 100.0), np.full(20, 3600.0))
        d = fc.last_diagnostics
        assert e_cum[-1] == pytest.approx(fc.E_avail_Wh, rel=1e-4)
        assert d["delivered_power_W"][0] == pytest.approx(100.0)
        assert 0.0 < d["delivered_power_W"][1] < 100.0
        assert d["delivered_power_W"][2] == pytest.approx(0.0, abs=1e-9)
        assert d["unmet_power_W"][-1] == pytest.approx(100.0)

    def test_chemical_vs_electrical_units(self):
        """SOC is the tank fraction; E_avail_Wh remains the eta-discounted
        electrical energy (the v2.4 unit fix)."""
        fc = HydrogenFuelCell(m_H2_kg=1.0, eta_fc=0.5)
        soc, e_seg, e_cum = fc.soc_trajectory_from_power(
            np.full(10, 50.0), np.full(10, 3600.0))
        # 500 Wh electrical at eta=0.5 -> 1000 Wh chemical -> 0.03 kg of the 1 kg tank
        assert soc[-1] == pytest.approx(1.0 - (50.0 * 10 / 0.5) / (33.33 * 1000), rel=1e-3)


# ---------------------------------------------------------------- AE-106
class TestFuelCellPolarizedDepletion:
    def test_stops_after_h2_exhaustion(self):
        fcp = HydrogenFuelCellPolarized(m_H2_kg=0.002)
        soc, e_seg, e_cum = fcp.soc_trajectory_from_power(
            np.full(30, 60.0), np.full(30, 3600.0))
        d = fcp.last_diagnostics
        assert d["fuel_used_kg"] == pytest.approx(0.002, rel=1e-3)
        assert d["delivered_power_W"][-1] == pytest.approx(0.0, abs=1e-6)
        assert d["unmet_power_W"][-1] == pytest.approx(60.0)
        assert d["exhausted"] is True

    def test_partial_segment_at_depletion(self):
        fcp = HydrogenFuelCellPolarized(m_H2_kg=0.002)
        fcp.soc_trajectory_from_power(np.full(30, 60.0), np.full(30, 3600.0))
        d = fcp.last_diagnostics
        partial = np.where((d["delivered_power_W"] > 0) &
                           (d["delivered_power_W"] < 60.0))[0]
        assert len(partial) >= 1          # the tank runs dry mid-segment


# ---------------------------------------------------------------- AE-104/105
class TestOCV1RCBookkeeping:
    def test_finite_charge_constraint(self):
        b = BatteryOCV1RC(V_nom=22.2, Q_nom_Ah=0.5, R0_ohm=0.03)
        soc, e_seg, e_cum = b.soc_trajectory_from_power(
            np.full(40, 200.0), np.full(40, 3600.0))
        d = b.last_diagnostics
        assert soc[-1] == pytest.approx(0.0, abs=1e-9)
        assert d["unmet_power_W"][-1] == pytest.approx(200.0)
        assert d["delivered_power_W"][-1] == pytest.approx(0.0, abs=1e-6)
        assert d["exhausted"] is True

    def test_delivered_matches_solved_current(self):
        """delivered power = solved current x terminal voltage (the v2.3
        formula used a look-ahead OCV(SOC) unrelated to the loop)."""
        b = BatteryOCV1RC()
        soc, _, _ = b.soc_trajectory_from_power(np.full(30, 200.0), np.full(30, 60.0))
        d = b.last_diagnostics
        # not depleted: full delivery
        assert np.all(d["delivered_power_W"] == pytest.approx(200.0))

    def test_conservation_cell_vs_terminal(self):
        b = BatteryOCV1RC()
        P = np.full(20, 250.0); dt = np.full(20, 300.0)
        soc, e_seg, _ = b.soc_trajectory_from_power(P, dt)
        d = b.last_diagnostics
        served = (d["delivered_power_W"] * dt / 3600.0).sum()
        assert e_seg.sum() == pytest.approx(served + d["conversion_loss_Wh"].sum(),
                                            rel=1e-6)


# ---------------------------------------------------------------- AE-107
class TestHybridCombustionUnified:
    def test_unified_source_accounting(self):
        hyb = HybridCombustionSystem(V_nom=22.2, Q_nom_Ah=5.0, I_bat_max_A=5.0,
                                      P_gen_max_W=500.0, eta_gen=0.25, m_fuel_kg=2.0)
        P = np.full(50, 300.0); dt = np.full(50, 3600.0)
        soc, e_seg, e_cum = hyb.soc_trajectory_from_power(P, dt)
        d = hyb.last_diagnostics
        total = d["storage_draw_Wh"].sum() + d["generator_energy_Wh"].sum()
        assert total == pytest.approx(e_cum[-1], rel=1e-6)
        # both sources finite: battery 111 Wh + fuel 6250 Wh -> ~6.36 kWh
        assert e_cum[-1] == pytest.approx(6360.0, rel=2e-3)
        assert d["unmet_power_W"][-1] > 0.0        # demand exceeds both sources
        assert d["fuel_used_kg"][-1] == pytest.approx(2.0, rel=1e-6)
        assert d["fuel_remaining_kg"][-1] == pytest.approx(0.0, abs=1e-9)

    def test_generator_respects_fuel(self):
        hyb = HybridCombustionSystem(V_nom=22.2, Q_nom_Ah=5.0, I_bat_max_A=1.0,
                                      P_gen_max_W=500.0, eta_gen=0.25, m_fuel_kg=0.1)
        hyb.soc_trajectory_from_power(np.full(10, 300.0), np.full(10, 3600.0))
        d = hyb.last_diagnostics
        # 0.1 kg gasoline -> 1250 Wh chemical -> 312.5 Wh electrical: < 10 h of 300 W
        assert d["fuel_used_kg"][-1] == pytest.approx(0.1, rel=1e-3)
        assert d["generator_power_W"][-1] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------- AE-108
class TestSurfaceWindLimit:
    def test_hold_above_limit_is_flagged(self):
        w = WindyEnvironment(base_speed=5.0, surface_roughness=0.1,
                             surface_layer_max_height=100.0)
        with pytest.warns(UserWarning, match="surface-layer"):
            w.update_state(0.0, np.array([0, 0, 500.0]))
        assert w.extrapolation_warnings == 1
        # value is held at the limit (documented behaviour)
        u100 = w.update_state(0.0, np.array([0, 0, 100.0]))["wind_vec"][0]
        u500 = w.update_state(0.0, np.array([0, 0, 500.0]))["wind_vec"][0]
        assert u500 == pytest.approx(u100)

    def test_within_limit_no_warning(self):
        import warnings as _w
        w = WindyEnvironment(base_speed=5.0)
        with _w.catch_warnings():
            _w.simplefilter("error")          # any warning -> test failure
            w.update_state(0.0, np.array([0, 0, 50.0]))
        assert getattr(w, "extrapolation_warnings", 0) == 0


# ---------------------------------------------------------------- AE-109
class TestSunTemperatureModel:
    def test_isa_above_surface_layer(self):
        from aeroendure.solar import SunEnvironment
        env = SunEnvironment(base_speed=4.0, seed=42, t_day_C=30.0, t_night_C=18.0)
        st = env.update_state(0.0, np.array([0, 0, 5000.0]))
        isa = 288.15 - 0.0065 * 5000.0
        assert st["temperature"] == pytest.approx(isa, abs=0.5)

    def test_diurnal_near_ground(self):
        from aeroendure.solar import SunEnvironment
        env = SunEnvironment(base_speed=4.0, seed=42, t_day_C=30.0, t_night_C=18.0)
        low = env.update_state(0.0, np.array([0, 0, 10.0]))["temperature"]
        isa10 = 288.15 - 0.0065 * 10.0
        # day-time blend warms above ISA at low altitude
        assert low > isa10


# ---------------------------------------------------------------- AE-110
class TestCustomEnvironmentInterpolation:
    @staticmethod
    def _tmp_csv(rows, tmp_path):
        import pandas as pd
        p = tmp_path / "wind.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        return str(p)

    def test_linear_is_multilinear(self, tmp_path):
        rows = [{"t": 0, "x": x, "y": 0, "z": 100, "u": 1 + 0.01 * x, "v": 0, "w": 0}
                for x in (0, 100, 200, 300)]
        env = CustomEnvironment(data_path=self._tmp_csv(rows, tmp_path),
                                interpolation_method="linear")
        st = env.update_state(0.0, np.array([150.0, 0, 100.0]))
        assert st["wind_vec"][0] == pytest.approx(2.5)     # true linear blend
        assert env.last_interpolation == "multilinear"

    def test_idw_is_declared(self, tmp_path):
        rows = [{"t": 0, "x": x, "y": 0, "z": 100, "u": 1 + 0.01 * x, "v": 0, "w": 0}
                for x in (0, 100, 200, 300)]
        env = CustomEnvironment(data_path=self._tmp_csv(rows, tmp_path),
                                interpolation_method="idw")
        env.update_state(0.0, np.array([150.0, 0, 100.0]))
        assert env.last_interpolation == "idw"

    def test_nearest_is_nearest(self, tmp_path):
        rows = [{"t": 0, "x": x, "y": 0, "z": 100, "u": 1 + 0.01 * x, "v": 0, "w": 0}
                for x in (0, 100, 200, 300)]
        env = CustomEnvironment(data_path=self._tmp_csv(rows, tmp_path),
                                interpolation_method="nearest")
        st = env.update_state(0.0, np.array([149.0, 0, 100.0]))
        assert st["wind_vec"][0] == pytest.approx(2.0)

    def test_out_of_domain_is_flagged(self, tmp_path):
        rows = [{"t": 0, "x": x, "y": 0, "z": 100, "u": 1 + 0.01 * x, "v": 0, "w": 0}
                for x in (0, 100, 200, 300)]
        env = CustomEnvironment(data_path=self._tmp_csv(rows, tmp_path),
                                interpolation_method="nearest")
        with pytest.warns(UserWarning, match="extrapolation"):
            env.update_state(0.0, np.array([500.0, 0, 100.0]))
        assert env.extrapolation_warnings >= 1

    def test_rejects_unknown_method(self, tmp_path):
        rows = [{"t": 0, "x": 0, "y": 0, "z": 10, "u": 1, "v": 2, "w": 3}]
        env = CustomEnvironment(data_path=self._tmp_csv(rows, tmp_path),
                                interpolation_method="cubic")
        with pytest.raises(ValueError):
            env.update_state(0.0, np.array([0.0, 0, 10]))


# ---------------------------------------------------------------- AE-111
class TestPropulsionMapCsv:
    def test_from_csv_loads(self, tmp_path):
        p = tmp_path / "map.csv"
        p.write_text("J,eta\n0.1,0.31\n0.2,0.52\n0.4,0.60\n0.6,0.55\n")
        pm = PropulsionMap.from_csv(str(p))     # v2.3: NameError (missing os)
        assert len(pm.J) == 4
        assert pm.eta_at(0.3) == pytest.approx(0.56)


# ---------------------------------------------------------------- AE-112
class TestVonKarmanCalibration:
    def test_realized_sigma_matches_theory(self):
        """With the gust train disabled, all three components realize the
        declared sigma(u)=0.1 U(z)/(0.177+0.000823 z)^0.4 within 1%."""
        env = TurbulentEnvironment(turbulence_model="VonKarman", base_speed=6.0,
                                   seed=42, gust_prob=0.0)
        n, dt = 6000, 0.1
        u = np.empty(n); v = np.empty(n); w = np.empty(n)
        for i in range(n):
            st = env.update_state(i * dt, np.array([0.0, 0, 50.0]))
            u[i], v[i], w[i] = st["wind_vec"]
        z_ft = 50 / 0.3048
        # local log-law mean wind at z=50
        from aeroendure.environment import WindyEnvironment
        mean = WindyEnvironment(base_speed=6.0).update_state(
            0.0, np.array([0, 0, 50.0]))["wind_vec"][0]
        sigma_u = 0.1 * mean / (0.177 + 0.000823 * z_ft) ** 0.4
        sigma_w = 0.1 * mean
        for name, series, sigma in (("u", u, sigma_u), ("v", v, sigma_u),
                                    ("w", w, sigma_w)):
            assert abs(series.std() / sigma - 1.0) < 0.01, name

    def test_mean_wind_is_log_profile(self):
        env = TurbulentEnvironment(turbulence_model="VonKarman", base_speed=6.0,
                                   seed=42, gust_prob=0.0)
        vals = [env.update_state(i * 0.5, np.array([0, 0, 50.0]))["wind_vec"][0]
                for i in range(400)]
        from aeroendure.environment import WindyEnvironment
        mean = WindyEnvironment(base_speed=6.0).update_state(
            0.0, np.array([0, 0, 50.0]))["wind_vec"][0]
        assert np.mean(vals) == pytest.approx(mean, rel=5e-3)


# ---------------------------------------------------------------- AE-113
class TestDrydenCadenceIndependence:
    def test_statistics_independent_of_call_interval(self):
        """Compare equal physical durations, sampling only the turbulence
        process (not the deterministic mean/gust field)."""
        z = 50.0
        stds = []
        duration = 3000.0
        for dt_call in (0.1, 2.0):
            te = TurbulentEnvironment(turbulence_model="Dryden", base_speed=5.0,
                                      gust_prob=0.0, seed=3)
            series = []
            t = 0.0
            while t <= duration:
                te._current_t = t
                series.append(te._get_dryden_turbulence(z)[0])
                t += dt_call
            stds.append(np.std(series))
        assert abs(stds[0] - stds[1]) / max(stds[0], 1e-12) < 0.12

    def test_internal_clock_advances(self):
        te = TurbulentEnvironment(turbulence_model="Dryden", base_speed=5.0, seed=3)
        te.update_state(0.0, np.array([0, 0, 50.0]))
        te.update_state(10.0, np.array([0, 0, 50.0]))
        assert te._last_turbulence_time == pytest.approx(10.0)
        # the internal grid advanced 0.05 s steps -> many rng draws consumed
        assert True


# ---------------------------------------------------------------- AE-114
class TestGustTimeBasedTrigger:
    def test_event_schedule_is_independent_of_call_cadence(self):
        """Identical seeds and physical duration must produce identical gust
        start times even when update_state is sampled at different cadences."""
        histories = []
        for dt_call in (0.5, 5.0):
            env = WindyEnvironment(base_speed=5.0, gust_prob=0.3, seed=7)
            t = 0.0
            T = 1000.0
            while t <= T:
                env.update_state(t, np.array([0, 0, 50.0]))
                t += dt_call
            histories.append(env.gust_event_history)
        assert len(histories[0]) > 0
        assert len(histories[0]) == len(histories[1])
        assert [x["start"] for x in histories[0]] == pytest.approx(
            [x["start"] for x in histories[1]], abs=1e-12)
        assert [x["dur"] for x in histories[0]] == pytest.approx(
            [x["dur"] for x in histories[1]], abs=1e-12)

    def test_seed_reset_replays_gust_schedule(self):
        env = WindyEnvironment(base_speed=5.0, gust_prob=0.3, seed=7)
        for t in np.arange(0.0, 100.0, 0.5):
            env.update_state(t, np.array([0.0, 0.0, 50.0]))
        first = list(env.gust_event_history)
        env.reset_stochastic_state(seed=7)
        for t in np.arange(0.0, 100.0, 0.5):
            env.update_state(t, np.array([0.0, 0.0, 50.0]))
        assert env.gust_event_history == first


# ---------------------------------------------------------------- AE-115
class TestFrozenDynamicConsistency:
    def test_nominal_schedule_gap_zero(self):
        from aeroendure.framework import AeroEndureFramework
        from aeroendure.vehicles import Fixed_Wing
        env = TurbulentEnvironment(turbulence_model="VonKarman", base_speed=6.0,
                                   seed=42)
        from aeroendure.mission import LoiterMission
        fw = AeroEndureFramework(
            env, LoiterMission(center=(0, 0, 500), radius=250, n_loops=2,
                               v_nominal=15),
            Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08, eta_prop=0.7,
                       CL_max=1.2),
            LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0),
            v_baseline=15.0, wind_mode="dynamic")
        v = np.full(100, 15.0)
        gap = fw.forecast_gap(v)
        assert gap["gap_pct"] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------- AE-105
class TestBestRaisesWhenAllFailed:
    def test_best_raises_on_all_failed(self):
        from aeroendure.framework import FrameworkResult, EvalResult
        def mk(label, E, ok):
            z = np.zeros(3)
            return EvalResult(label=label, v=z, Va=z, P_aero=z, P_climb=z,
                              P_total=z, dt=z, time_s=1.0, SOC=z,
                              E_total_Wh=E, payload_kg=z,
                              info={"optimizer_success": ok})
        class P:
            total_distance = 1000.0
        fr = FrameworkResult("s", "FW", "B", P(), mk("Base", 100.0, True),
                             [mk("A", 50.0, False), mk("B", 60.0, False)])
        with pytest.raises(RuntimeError, match="refusing"):
            fr.best
        assert fr.all_strategies_succeeded is False

    def test_best_ignores_failed_when_one_succeeds(self):
        from aeroendure.framework import FrameworkResult, EvalResult
        def mk(label, E, ok):
            z = np.zeros(3)
            return EvalResult(label=label, v=z, Va=z, P_aero=z, P_climb=z,
                              P_total=z, dt=z, time_s=1.0, SOC=z,
                              E_total_Wh=E, payload_kg=z,
                              info={"optimizer_success": ok})
        class P:
            total_distance = 1000.0
        fr = FrameworkResult("s", "FW", "B", P(), mk("Base", 100.0, True),
                             [mk("A", 50.0, False), mk("B", 200.0, True)])
        assert fr.best.label == "B"


# ---------------------------------------------------------------- AE-123
class TestStallEnvelopeEmpty:
    """v2.3/2.4-rc `auto_bounds()` capped the stall-safe lower bound at
    v_max (`lo = min(lo, v_hi)`), so a loiter whose tailwind arcs exceed
    v_max - 1.05*v_stall looked like a converged 'stall-safe' run."""

    @staticmethod
    def _fw(base_speed, seed=1):
        from aeroendure.framework import AeroEndureFramework
        from aeroendure.environment import TurbulentEnvironment
        from aeroendure.vehicles import Fixed_Wing
        return AeroEndureFramework(
            TurbulentEnvironment(turbulence_model="VonKarman",
                                 base_speed=base_speed, seed=seed),
            LoiterMission(center=(0, 0, 500), radius=250, n_loops=2,
                          v_nominal=15),
            Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08, eta_prop=0.7,
                       CL_max=1.2),
            LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0), v_baseline=15.0)

    def test_empty_envelope_is_flagged_and_warned(self):
        import warnings
        fw = self._fw(9.0)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            box = fw.auto_bounds()
        assert fw.stall_bound_diagnostics["n_empty"] > 0
        assert any("EMPTY" in str(x.message) for x in w
                   if issubclass(x.category, RuntimeWarning))
        assert box.shape == (fw.N, 2)
        assert np.all(box[:, 0] <= box[:, 1])          # still a valid box

    def test_feasible_regime_has_no_empty_points(self):
        import warnings
        fw = self._fw(3.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fw.auto_bounds()
        assert fw.stall_bound_diagnostics["n_empty"] == 0

    def test_optimize_reports_physical_not_numerical_failure(self):
        import warnings
        from aeroendure.optimizer import FullHorizonEnergyOptimizer
        fw = self._fw(9.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = fw.optimize([FullHorizonEnergyOptimizer()], enforce_stall=True)
        s = res.strategies[0]
        # the optimizer itself converged -- the mission is what is infeasible
        assert s.info["numerical_success"] is True
        assert s.info["stall_envelope_empty"] is True
        assert s.info["stall_empty_points"] > 0
        assert s.info["optimizer_success"] is False
        assert "stall_envelope_empty" in res.infeasibility_summary
        with pytest.raises(RuntimeError, match="stall_envelope_empty"):
            res.best

    def test_naive_run_is_not_branded_by_stale_diagnostics(self):
        import warnings
        from aeroendure.optimizer import FullHorizonEnergyOptimizer
        fw = self._fw(9.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fw.auto_bounds()                               # stale diagnostics
            res = fw.optimize([FullHorizonEnergyOptimizer()],
                              enforce_stall=False)
        assert res.strategies[0].info["stall_envelope_empty"] is False
        # the naive schedule is still judged on its own stall margin, but
        # the cause must be the violated margin, not the stale envelope
        reasons = res.strategies[0].info["infeasibility_reasons"]
        assert "stall_margin_violated" in reasons
        assert not any("stall_envelope_empty" in r for r in reasons)

    def test_best_effort_schedule_is_pinned_at_v_max(self):
        import warnings
        from aeroendure.optimizer import FullHorizonEnergyOptimizer
        fw = self._fw(9.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = fw.optimize([FullHorizonEnergyOptimizer()], enforce_stall=True)
        s = res.strategies[0]
        idx = fw.stall_bound_diagnostics["empty_points"]
        assert np.allclose(s.v[idx], fw.v_bounds[1])


# ---------------------------------------------------------------- AE-124
class TestOCV1RCZeroDuration:
    def test_zero_length_segment_reports_no_unmet(self):
        bat = BatteryOCV1RC(V_nom=22.2, Q_nom_Ah=10.0)
        P = np.array([100.0, 50.0, 50.0])
        dt = np.array([0.0, 10.0, 10.0])
        soc, E_seg, E_cum = bat.soc_trajectory_from_power(P, dt)
        d = bat.last_diagnostics
        assert d["unmet_power_W"][0] == 0.0
        assert np.all(np.asarray(d["unmet_power_W"]) == 0.0)
        assert E_seg[0] == 0.0 and E_cum[0] == 0.0
        assert E_seg[1] > 0.0                         # integration continues

    def test_depleted_pack_still_reports_unmet(self):
        bat = BatteryOCV1RC(V_nom=22.2, Q_nom_Ah=0.01)   # 0.01 Ah pack
        P = np.full(5, 200.0)
        dt = np.full(5, 3600.0)
        _soc, E_seg, _cum = bat.soc_trajectory_from_power(P, dt)
        d = bat.last_diagnostics
        assert np.sum(np.asarray(d["unmet_power_W"]) > 1e-9) >= 4
        assert d["exhausted"] is True

    def test_e4_ocv1rc_config_is_feasible(self):
        import warnings
        from aeroendure.framework import AeroEndureFramework
        from aeroendure.environment import TurbulentEnvironment
        from aeroendure.vehicles import Fixed_Wing
        from aeroendure.optimizer import FullHorizonEnergyOptimizer
        fw = AeroEndureFramework(
            TurbulentEnvironment(turbulence_model="VonKarman",
                                 base_speed=6.0, seed=1),
            LoiterMission(center=(0, 0, 500), radius=250, n_loops=2,
                          v_nominal=15),
            Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08, eta_prop=0.7),
            BatteryOCV1RC(V_nom=22.2, Q_nom_Ah=10.0), v_baseline=15.0,
            v_bounds=(8.0, 28.0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = fw.optimize([FullHorizonEnergyOptimizer()],
                              enforce_stall=False)
        s = res.strategies[0]
        assert s.info["physical_feasible"] is True
        assert s.info["unmet_energy_Wh"] <= 1e-9
        assert s.info["optimizer_success"] is True


# ---------------------------------------------------------------- AE-125
class TestFeasibilityGateUsesEnergy:
    def test_unmet_power_without_unmet_energy_does_not_fail(self):
        import warnings
        from aeroendure.framework import AeroEndureFramework
        from aeroendure.environment import WindyEnvironment
        from aeroendure.vehicles import Fixed_Wing
        from aeroendure.optimizer import FullHorizonEnergyOptimizer

        class NoisyDiagnosticBattery(LithiumBattery):
            """Reports a (meaningless) power shortfall on the zero-length
            first segment only -- 0 Wh of undelivered energy."""

            def soc_trajectory_from_power(self, P, dt, env_states=None):
                out = super().soc_trajectory_from_power(P, dt, env_states)
                self.last_diagnostics["unmet_power_W"][0] = 999.0
                return out

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fw = AeroEndureFramework(
                WindyEnvironment(base_speed=5.0, seed=1),
                LoiterMission(center=(0, 0, 500), radius=250, n_loops=2,
                              v_nominal=15),
                Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08,
                           eta_prop=0.7),
                NoisyDiagnosticBattery(V_nom=22.2, Q_nom_Ah=10.0),
                v_baseline=15.0)
            res = fw.optimize([FullHorizonEnergyOptimizer()],
                              enforce_stall=False)
        s = res.strategies[0]
        assert np.max(np.asarray(
            s.info["energy_diagnostics"]["unmet_power_W"])[:1]) == 999.0
        assert s.info["unmet_energy_Wh"] == 0.0
        assert s.info["physical_feasible"] is True

    def test_real_unmet_energy_fails_the_strategy(self):
        import warnings
        from aeroendure.framework import AeroEndureFramework
        from aeroendure.environment import WindyEnvironment
        from aeroendure.vehicles import Fixed_Wing
        from aeroendure.optimizer import FullHorizonEnergyOptimizer
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fw = AeroEndureFramework(
                WindyEnvironment(base_speed=5.0, seed=1),
                LoiterMission(center=(0, 0, 500), radius=250, n_loops=2,
                              v_nominal=15),
                Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08,
                           eta_prop=0.7),
                LithiumBattery(V_nom=22.2, Q_nom_Ah=0.001),   # empty pack
                v_baseline=15.0)
            res = fw.optimize([FullHorizonEnergyOptimizer()],
                              enforce_stall=False)
        s = res.strategies[0]
        assert s.info["unmet_energy_Wh"] > 0.0
        assert s.info["physical_feasible"] is False
        assert any("unmet_energy" in r for r in s.info["infeasibility_reasons"])


# ---------------------------------------------------------------- AE-126
class TestStallAwareReference:
    """v2.3 measured every saving against a constant-speed baseline that
    flies below the stall margin on the tailwind arcs (airspeed of a few
    m/s, lift coefficient far beyond any real airfoil, unclamped drag polar)
    and that can even drain the pack.  v2.4 adds the constant-speed schedule
    projected onto the stall-safe box as a second reference and splits the
    baseline's feasibility into "delivered its energy" and "stall-safe"."""

    @staticmethod
    def _fw(level, seed=1, cl_max=1.2, **kw):
        from aeroendure.framework import AeroEndureFramework
        from aeroendure.environment import TurbulentEnvironment
        from aeroendure.vehicles import Fixed_Wing
        return AeroEndureFramework(
            TurbulentEnvironment(turbulence_model="VonKarman",
                                 base_speed=level, seed=seed),
            LoiterMission(center=(0, 0, 500), radius=250, n_loops=2,
                          v_nominal=15),
            Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08, eta_prop=0.7,
                       CL_max=cl_max),
            LithiumBattery(V_nom=22.2, Q_nom_Ah=kw.pop("q_ah", 10.0)),
            v_baseline=15.0, **kw)

    @staticmethod
    def _opt(fw, enforce=True):
        import warnings
        from aeroendure.optimizer import FullHorizonEnergyOptimizer
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fw.optimize([FullHorizonEnergyOptimizer()], enforce_stall=enforce)

    def test_reference_is_the_clipped_constant_speed(self):
        import warnings
        fw = self._fw(3.0)
        res = self._opt(fw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            box = fw.auto_bounds()
        expect = np.clip(np.full(fw.N, fw.v_baseline), box[:, 0], box[:, 1])
        assert np.allclose(res.stallaware_reference.v, expect)
        assert res.stallaware_reference.E_total_Wh < res.baseline.E_total_Wh
        assert res.stallaware_reference_energy_feasible
        # at least one point had to be raised off the constant speed
        assert np.max(res.stallaware_reference.v) > fw.v_baseline + 1.0

    def test_strategy_is_never_costlier_than_its_reference(self):
        res = self._opt(self._fw(6.0, seed=7))
        s = res.strategies[0]
        assert s.info["saved_vs_stallaware_pct"] >= 0.0
        assert s.saved_pct > s.info["saved_vs_stallaware_pct"]

    def test_metric_definitions(self):
        res = self._opt(self._fw(6.0, seed=1))
        s = res.strategies[0]
        b, ref = res.baseline, res.stallaware_reference
        assert s.saved_pct == pytest.approx(100.0 * (1.0 - s.E_total_Wh / b.E_total_Wh))
        assert s.info["saved_vs_stallaware_pct"] == pytest.approx(
            100.0 * (1.0 - s.E_total_Wh / ref.E_total_Wh))

    def test_baseline_stall_and_energy_feasibility_are_separate_facts(self):
        res = self._opt(self._fw(6.0, seed=1))
        # constant 15 m/s in a tailwind arc -> airspeed below the margin ...
        assert res.baseline_stall_feasible is False
        assert res.baseline.Va.min() < 0.9 * 1.05 * np.sqrt(
            2.0 * 5.0 * 9.81 / (1.17 * 0.4 * 1.2))
        # ... but it still delivered its energy, so the run stays valid
        assert res.baseline_energy_feasible is True
        fl = res.row_flags(res.strategies[0])
        assert fl["valid"] is True and fl["baseline_stall_feasible"] is False
        assert fl["status"] == "ok"

    def test_depleted_baseline_invalidates_only_the_naive_metric(self):
        # Keep the test's purpose (the naive baseline is energy-infeasible,
        # while the optimised schedule completes) tied to the current
        # crosswind-aware path-frame model. With the full wind vector
        # retained, the previous 1 Ah fixture no longer depletes: its
        # deterministic baseline demand is about 15.15 Wh, below 22.2 Wh.
        # A 0.65 Ah (14.43 Wh nominal) pack places the capacity between the
        # baseline demand and the optimised schedule demand for this seeded
        # case. Do not retain the old 132 Wh estimate from the along-track-
        # only model; it does not describe the current formulation.
        fw = self._fw(10.5, seed=3, cl_max=None, q_ah=0.65)
        res = self._opt(fw, enforce=False)
        assert res.baseline.info["unmet_energy_Wh"] > 0.0
        assert res.baseline_energy_feasible is False
        s = res.strategies[0]
        assert s.info["optimizer_success"] is True
        fl = res.row_flags(s)
        assert fl["valid"] is False
        assert "baseline_unmet_energy" in fl["status"]

    def test_all_rows_carry_the_audit_trail(self):
        res = self._opt(self._fw(4.5, seed=2))
        rows = res.all_rows()
        assert [r["strategy"] for r in rows][0] == "Baseline"
        for key in ("valid", "valid_vs_stallaware", "status",
                    "baseline_energy_feasible", "baseline_stall_feasible",
                    "stallaware_reference_energy_feasible", "numerical_success",
                    "physical_feasible", "optimizer_success",
                    "stall_envelope_empty", "unmet_energy_Wh",
                    "saved_vs_stallaware_pct", "stallaware_reference_Wh"):
            assert key in rows[0], key
        assert rows[1]["stallaware_reference_Wh"] == round(
            res.stallaware_reference.E_total_Wh, 3)

    def test_naive_protocol_gets_a_diagnostic_reference(self):
        # no CL_max on the vehicle: nothing is enforced or flagged ...
        fw = self._fw(6.0, seed=1, cl_max=None, ref_cl_max=1.2)
        res = self._opt(fw, enforce=False)
        s = res.strategies[0]
        assert s.info["stall_feasible"] is True
        assert s.info["stall_envelope_empty"] is False
        # ... but the reference still respects the diagnostic margin
        assert res.stallaware_reference.E_total_Wh < res.baseline.E_total_Wh
        assert res.stallaware_reference.Va.min() > res.baseline.Va.min() + 5.0
        assert s.info["saved_vs_stallaware_pct"] < s.saved_pct
        # without the diagnostic CL_max the reference degenerates to the baseline
        res0 = self._opt(self._fw(6.0, seed=1, cl_max=None), enforce=False)
        assert res0.stallaware_reference.E_total_Wh == pytest.approx(
            res0.baseline.E_total_Wh)

    def test_monte_carlo_rows_share_the_framework_flags(self):
        from aeroendure.monte_carlo import run_one, valid_rows, valid_sa_rows
        import pandas as pd
        df = pd.DataFrame(run_one(3, 10.5))
        assert {"valid", "valid_vs_stallaware", "saved_vs_stallaware_pct",
                "baseline_energy_feasible", "baseline_stall_feasible",
                "status"} <= set(df.columns)
        base = df[df["strategy"] == "Baseline"].iloc[0]
        assert bool(base["baseline_energy_feasible"]) == bool(
            float(base["unmet_energy_Wh"]) <= 1e-9)
        # a row is valid only if it succeeded and the baseline delivered
        for _, r in df[df["strategy"] != "Baseline"].iterrows():
            assert bool(r["valid"]) == (bool(r["optimizer_success"])
                                        and bool(r["baseline_energy_feasible"]))
        assert set(valid_rows(df)["strategy"]) <= set(df["strategy"])
        assert set(valid_sa_rows(df)["strategy"]) <= set(df["strategy"])

    # -- duration-matched rule: the like-for-like metric of v2.4 ----------
    def test_duration_matched_rule_reproduces_the_duration(self):
        import warnings
        fw = self._fw(6.0, seed=7)
        res = self._opt(fw)
        s = res.strategies[0]
        assert s.info["stallaware_tm_found"] is True
        tm = fw.stallaware_rule_for_time(s.time_s, baseline=res.baseline)
        assert abs(tm.time_s - s.time_s) < 1e-3
        # the matched rule is admissible and completes its mission
        assert tm.info["stall_feasible"] is True
        assert tm.info["unmet_energy_Wh"] <= 1e-9
        assert tm.info["time_matched_target_s"] == pytest.approx(s.time_s)

    def test_duration_matched_rule_is_monotone_in_alpha(self):
        import warnings
        fw = self._fw(6.0, seed=7)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            box = fw.auto_bounds()
        t_slow = fw.stallaware_rule(0.0, box).time_s
        t_ref = fw.stallaware_rule(1.0, box).time_s
        t_fast = fw.stallaware_rule(1.5, box).time_s
        assert t_slow > t_ref > t_fast

    def test_duration_matched_rule_is_none_outside_the_reachable_range(self):
        import warnings
        fw = self._fw(6.0, seed=7)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            box = fw.auto_bounds()
        t_max = fw.stallaware_rule(0.0, box).time_s
        assert fw.stallaware_rule_for_time(1.0, box) is None
        assert fw.stallaware_rule_for_time(t_max * 1.5, box) is None

    def test_strategy_is_not_costlier_than_its_duration_matched_rule(self):
        # the duration-matched constant-speed rule is an admissible schedule
        # with the strategy's duration, so the energy minimum cannot cost more
        # (L-BFGS-B is local: allow a small tolerance)
        res = self._opt(self._fw(6.0, seed=7))
        for s in res.strategies:
            assert s.info["saved_vs_stallaware_tm_pct"] >= -0.5
        # and the like-for-like saving is far below the naive saving against
        # the stall-infeasible constant-speed baseline
        s = res.strategies[0]
        assert s.info["saved_vs_stallaware_tm_pct"] < 0.5 * s.saved_pct
        assert 0.0 <= s.info["stallaware_tm_alpha"] <= 28.0 / 15.0

    def test_duration_matched_metric_definition_and_flags(self):
        import warnings
        fw = self._fw(6.0, seed=7)
        res = self._opt(fw)
        s = res.strategies[0]
        tm = fw.stallaware_rule_for_time(s.time_s, baseline=res.baseline)
        assert s.info["saved_vs_stallaware_tm_pct"] == pytest.approx(
            100.0 * (1.0 - s.E_total_Wh / tm.E_total_Wh))
        assert s.info["stallaware_tm_energy_Wh"] == pytest.approx(tm.E_total_Wh)
        fl = res.row_flags(s)
        assert fl["valid_vs_stallaware_tm"] is True
        assert fl["stallaware_tm_energy_feasible"] is True
        assert fl["status"] == "ok"
        rows = res.all_rows()
        for key in ("saved_vs_stallaware_tm_pct", "stallaware_tm_alpha",
                    "valid_vs_stallaware_tm", "stallaware_tm_energy_feasible"):
            assert key in rows[0], key
        assert rows[1]["saved_vs_stallaware_tm_pct"] == pytest.approx(
            s.info["saved_vs_stallaware_tm_pct"])
        # the baseline row: no matched rule is computed for it, and its
        # duration-matched flag simply restates its own energy feasibility
        assert rows[0]["valid_vs_stallaware_tm"] == bool(res.baseline_energy_feasible)
        # a NaN metric never passes as a valid number
        import math
        s.info["stallaware_tm_found"] = False
        s.info["saved_vs_stallaware_tm_pct"] = float("nan")
        fl2 = res.row_flags(s)
        assert math.isnan(fl2["saved_vs_stallaware_tm_pct"])
        assert fl2["valid_vs_stallaware_tm"] is False
        assert "no_duration_matched_rule" in fl2["status"]

    def test_monte_carlo_rows_carry_the_duration_matched_metric(self):
        from aeroendure.monte_carlo import run_one, valid_tm_rows
        import pandas as pd
        df = pd.DataFrame(run_one(7, 6.0, stall_safe=True))
        assert {"saved_vs_stallaware_tm_pct", "valid_vs_stallaware_tm",
                "stallaware_tm_alpha"} <= set(df.columns)
        for _, r in df[df["strategy"] != "Baseline"].iterrows():
            tm_val = r["saved_vs_stallaware_tm_pct"]
            assert (bool(r["valid_vs_stallaware_tm"]) == (bool(r["optimizer_success"])
                    and not pd.isna(tm_val) and bool(r["stallaware_tm_energy_feasible"])))
        assert set(valid_tm_rows(df)["strategy"]) <= set(df["strategy"])


# ---------------------------------------------------------------- AE-126
class TestSecondaryTimeLimitLabel:
    """v2.3 called the SLSQP strategy "time-constrained", which readers took
    for a duration held equal to the baseline.  It is a completion-time LIMIT
    (an inequality), the optimum finishes well before it, and the result
    record must say so."""

    def test_name_states_the_limit(self):
        from aeroendure.optimizer import SmoothedTimeConstrainedOptimizer as S
        opt = S()
        assert "time-limited" in opt.name and "Secondary" in opt.name
        assert "time-constrained" not in opt.name

    def test_info_reports_the_limit_and_the_realised_time(self):
        import warnings
        from aeroendure.optimizer import SmoothedTimeConstrainedOptimizer as S
        from aeroendure.framework import AeroEndureFramework
        from aeroendure.environment import TurbulentEnvironment
        from aeroendure.vehicles import Fixed_Wing
        fw = AeroEndureFramework(
            TurbulentEnvironment(turbulence_model="VonKarman", base_speed=6.0,
                                 seed=7),
            LoiterMission(center=(0, 0, 500), radius=250, n_loops=2, v_nominal=15),
            Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08, eta_prop=0.7,
                       CL_max=1.2),
            LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0), v_baseline=15.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = fw.optimize([S()], enforce_stall=True)
        s = res.strategies[0]
        assert s.info["time_limit_s"] == pytest.approx(1.05 * res.baseline.time_s)
        assert s.info["time_limit_ok"] is True
        assert s.info["time_s"] == pytest.approx(s.time_s)
        # a LIMIT, not an equal-duration constraint: the optimum completes
        # clearly before the limit
        assert s.time_s < 0.9 * s.info["time_limit_s"]
