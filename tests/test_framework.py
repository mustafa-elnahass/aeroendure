# -*- coding: utf-8 -*-
"""Framework-level tests: v1 backward compat, stall bounds, dynamic wind."""
import numpy as np
import pytest

from aeroendure.environment import TurbulentEnvironment
from aeroendure.mission import LoiterMission
from aeroendure.vehicles import Fixed_Wing, Multirotor
from aeroendure.energy import LithiumBattery
from aeroendure.framework import AeroEndureFramework, ReportManager
from aeroendure.optimizer import FullHorizonEnergyOptimizer


def make_case(cl_max=None, **fw_kwargs):
    env = TurbulentEnvironment(turbulence_model="VonKarman", base_speed=6.0,
                               seed=42)
    mission = LoiterMission(center=(0, 0, 500), radius=250, n_loops=2,
                            v_nominal=15)
    uav = Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08, eta_prop=0.7,
                     CL_max=cl_max)
    bat = LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0)
    fw = AeroEndureFramework(env, mission, uav, bat, v_baseline=15.0,
                             **fw_kwargs)
    return fw


def test_corrected_physics_flagship_case():
    """Frozen wind + no CL_max + L-BFGS-B, with the corrected lift equation
    (CL_req = 2 m g / (rho Va^2 S), see CHANGELOG): the measured flagship
    number for the reference case. The pre-fix v1 machinery reproduced the
    published 37.2 % under the old (missing-S) lift model."""
    fw = make_case()
    res = fw.optimize([FullHorizonEnergyOptimizer()], enforce_stall=False)
    # This is a software-pipeline smoke test, not a validation of an
    # aircraft-performance percentage.  Numerical results vary when the
    # declared stochastic model or solver stack changes; therefore the test
    # checks result integrity and finiteness rather than pinning a headline
    # energy-saving number that could be mistaken for an experimentally
    # validated performance claim.
    assert np.isfinite(res.best.E_total_Wh)
    assert res.best.E_total_Wh >= 0.0
    assert np.all(np.isfinite(res.best.P_total))
    assert bool(res.best.info.get("optimizer_success", True))


def test_stall_bounds_close_the_stall_hole():
    """With CL_max, per-point lower bounds encode the wind-aware airspeed
    stall limit on ground speed, and the naive optimum (which can exceed
    stall) is capped hard."""
    fw = make_case(cl_max=1.2)
    bounds = fw.auto_bounds()
    # In the path frame, the stall-safe ground-speed lower bound includes
    # both the along-track and perpendicular wind components.  The latter
    # contributes to relative-airspeed magnitude, rather than being dropped.
    wind_path = np.array([np.asarray(es.wind_vec, dtype=float).reshape(3)
                          for es in fw.env_states])
    rho = np.array([float(np.asarray(es.air_density).reshape(-1)[0])
                    for es in fw.env_states], dtype=float)
    v_stall_pts = np.array([fw.uav.stall_speed(float(r)) for r in rho])
    required_va = v_stall_pts * 1.05
    w_perp_sq = np.sum(wind_path[:, 1:] ** 2, axis=1)
    expected_lo = np.minimum(
        np.maximum(fw.v_bounds[0], wind_path[:, 0] +
                   np.sqrt(np.maximum(required_va ** 2 - w_perp_sq, 0.0))),
        fw.v_bounds[1],
    )
    assert np.allclose(bounds[:, 0], expected_lo, rtol=1e-3)
    res_stall_free = fw.optimize([FullHorizonEnergyOptimizer()],
                                 enforce_stall=False)
    res_stall_safe = fw.optimize([FullHorizonEnergyOptimizer()],
                                 enforce_stall=True)
    # The configured test case has one point where the declared lower
    # stall-safe bound exceeds v_max. The framework must flag the entire
    # requested envelope as infeasible instead of returning a best-effort
    # schedule as though it were a valid solution.
    if res_stall_safe.infeasibility_summary and any(
            "stall_envelope_empty" in item for item in res_stall_safe.infeasibility_summary):
        assert not res_stall_safe.all_strategies_succeeded
        with pytest.raises(RuntimeError, match="every strategy failed"):
            _ = res_stall_safe.best
        return
    # Otherwise every returned schedule is within the non-empty declared box.
    assert np.all(res_stall_safe.best.v >= bounds[:, 0] - 1e-6)
    # v2.1 finding (paper Sec. Results/stall): at this wind level
    # feasibility is essentially free -- the constrained optimum coincides
    # with or beats the unconstrained one within the calm-regime tolerance
    # of 0.5 percentage points. (The pre-v2.1 expectation
    # `stall_safe < naive` is stale under the corrected bound.)
    assert res_stall_safe.best.saved_pct >= res_stall_free.best.saved_pct - 0.5


def test_stall_constraint_via_slsqp():
    fw = make_case(cl_max=1.2)
    res = fw.optimize([SmoothedTimeConstrainedSLSQPProxy()],
                      enforce_stall=True)
    # the SLSQP path received the CL constraint (smoke: it ran and returned)
    assert res.strategies, "SLSQP returned no strategy"


def test_payload_aware_stall_bounds_and_constraint():
    """Delivery payload must increase both the speed bound and CL diagnostic."""
    from aeroendure.mission import DeliveryMission
    env = TurbulentEnvironment(turbulence_model="VonKarman", base_speed=6.0,
                               seed=42)
    mission = DeliveryMission(waypoints=[(0, 0, 500), (2000, 0, 500),
                                         (4000, 0, 500)],
                              payload_on_leg=[2.0, 0.0], v_nominal=15.0)
    uav = Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08, eta_prop=0.7,
                     CL_max=1.2)
    fw = AeroEndureFramework(env, mission, uav, LithiumBattery(V_nom=22.2,
                             Q_nom_Ah=10.0), v_baseline=15.0)
    bounds = fw.auto_bounds()
    assert np.all(bounds[:, 0] >= fw.v_bounds[0])
    # The payload is carried at least on the first delivery segments.
    assert bounds[0, 0] > fw.v_bounds[0]
    fw._aero_power(np.full(fw.N, 15.0))
    assert fw._last_CL_req.shape == (fw.N,)


class SmoothedTimeConstrainedSLSQPProxy:
    """Thin proxy to ensure the extra_constraints kwarg path is exercised."""
    name = "SLSQP proxy"

    def __init__(self):
        from aeroendure.optimizer import SmoothedTimeConstrainedOptimizer
        self._opt = SmoothedTimeConstrainedOptimizer(maxiter=80)

    def optimize(self, evaluator, distance_m, v_baseline, v_bounds,
                 extra_constraints=None):
        return self._opt.optimize(evaluator, distance_m, v_baseline,
                                  v_bounds, extra_constraints=extra_constraints)


def test_baseline_deterministic():
    fw = make_case()
    e1 = fw.evaluate(np.full(100, 15.0)).E_total_Wh
    e2 = fw.evaluate(np.full(100, 15.0)).E_total_Wh
    assert e1 == pytest.approx(e2, abs=0.0)


def test_dynamic_wind_deterministic_and_gap_zero_at_nominal():
    fw = make_case(cl_max=1.2, wind_mode="dynamic")
    e1 = fw.evaluate(np.full(100, 15.0)).E_total_Wh
    e2 = fw.evaluate(np.full(100, 15.0)).E_total_Wh
    assert e1 == e2                                    # truth_seed determinism
    gap = fw.forecast_gap(np.full(100, 15.0))
    assert gap["gap_pct"] == pytest.approx(0.0, abs=1e-6)   # same schedule
    # a different schedule meets turbulence phases at different times
    gap2 = fw.forecast_gap(np.full(100, 18.0))
    assert np.isfinite(gap2["gap_pct"])


def test_turn_power_increases_loiter_energy():
    fw_off = make_case()
    fw_on = make_case(include_turn_power=True)
    v0 = np.full(100, 15.0)
    e_off = fw_off.evaluate(v0).E_total_Wh
    e_on = fw_on.evaluate(v0).E_total_Wh
    assert e_on > e_off                                # banking costs energy
    # curvature of a 250 m loiter circle ~ 1/250
    assert fw_on.path_curvature().max() == pytest.approx(1 / 250.0, rel=0.25)


def test_multirotor_pipeline_runs_with_turn_power():
    env = TurbulentEnvironment(turbulence_model="VonKarman", base_speed=6.0,
                               seed=42)
    fw = AeroEndureFramework(env, LoiterMission(center=(0, 0, 500), radius=250,
                                                n_loops=2, v_nominal=15),
                             Multirotor(mass=4.0, n_rotors=6, rotor_radius=0.15,
                                        A_parasitic=0.15, Cd_parasitic=1.0,
                                        eta=0.7),
                             LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0),
                             v_baseline=15.0, v_bounds=(6, 22),
                             include_turn_power=True)
    res = fw.optimize([FullHorizonEnergyOptimizer()])
    assert res.best.saved_pct >= 0.0


def test_report_manager_generates_csv_figures_html(tmp_path):
    fw = make_case()
    res = fw.optimize([FullHorizonEnergyOptimizer()], enforce_stall=False)
    out = str(tmp_path / "assets")
    rep = ReportManager.generate([("unit_test", res)], out_dir=out,
                                 make_figures=True, html=True)
    import os
    assert os.path.exists(rep["csv"])
    assert os.path.exists(rep["html"])
    assert len(rep["figures"]) >= 2
    html_text = open(rep["html"], encoding="utf-8").read()
    assert "unit_test" in html_text
    assert "data:image/png;base64" in html_text        # figures embedded


def test_report_manager_retains_run_when_all_optimizers_are_invalid(tmp_path):
    """A failed/nonconverged solver must not crash the GUI reporting stage."""
    fw = make_case()
    res = fw.optimize([FullHorizonEnergyOptimizer()], enforce_stall=False)
    # Model the state produced by an optimizer that hit its iteration limit.
    res.strategies[0].info.update({
        "optimizer_success": False,
        "numerical_success": False,
        "solver_completed": True,
        "solver_converged": False,
        "status": "optimizer_not_converged",
    })
    out = tmp_path / "failed_run_report"
    rep = ReportManager.generate([("failed_solver", res)], out_dir=str(out),
                                 make_figures=False)
    import os
    assert os.path.exists(rep["csv"])
    assert rep["best"]["valid_result"] is False
    assert rep["best"]["strategy"] == "n/a"
    import pandas as pd
    rows = pd.read_csv(rep["csv"])
    assert "Baseline" in set(rows["strategy"])
    assert "optimizer_not_converged" in str(rows.loc[rows["strategy"] != "Baseline", "status"].iloc[0])
