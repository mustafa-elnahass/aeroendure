# -*- coding: utf-8 -*-
"""Optimizer-module tests: bounds handling, constraints, toy problem."""
import numpy as np
import pytest

from aeroendure.optimizer import (FullHorizonEnergyOptimizer,
                                  SmoothedTimeConstrainedOptimizer,
                                  MPCRecedingHorizonOptimizer,
                                  GeneticEnduranceOptimizer,
                                  MultiObjectiveEnergyTimeOptimizer,
                                  AltitudePathOptimizer,
                                  _bounds_list, _clip_to_bounds,
                                  _window_bounds)

N = 40
DIST = np.linspace(0, 4000, N)
V_BASE = 15.0
V_BOUNDS = (8.0, 24.0)


def toy_evaluator(v):
    """Convex-ish power with a headwind then tailwind, analytic dt."""
    v = np.maximum(np.asarray(v, dtype=float), 1e-8)
    wind = np.concatenate([np.full(N // 2, -3.0), np.full(N - N // 2, 3.0)])
    Va = np.maximum(v - wind, 0.5)
    P = 90.0 * Va ** 1.5 / 7.0 + 40.0
    dx = np.diff(DIST, prepend=DIST[0])
    dt = dx / v
    return Va, P, dt


def test_bounds_helpers():
    assert _bounds_list(V_BOUNDS, N) == [(8.0, 24.0)] * N
    arr = np.column_stack([np.full(N, 10.0), np.full(N, 20.0)])
    bl = _bounds_list(arr, N)
    assert len(bl) == N and bl[0] == (10.0, 20.0)
    assert _clip_to_bounds(np.array([5.0, 30.0]), V_BOUNDS) == \
        pytest.approx([8.0, 24.0])
    v_n = np.linspace(5.0, 30.0, N)               # per-point clip needs len N
    clipped = _clip_to_bounds(v_n, arr)
    assert clipped[0] == pytest.approx(10.0)
    assert clipped[-1] == pytest.approx(20.0)
    assert _window_bounds(arr, 5, 10, 5)[0] == (10.0, 20.0)
    assert _window_bounds(V_BOUNDS, 5, 10, 5) == [(8.0, 24.0)] * 5
    with pytest.raises(ValueError):
        _bounds_list(np.ones((3, 2)), N)          # wrong length


@pytest.mark.parametrize("opt", [
    FullHorizonEnergyOptimizer(),
    SmoothedTimeConstrainedOptimizer(),
    MPCRecedingHorizonOptimizer(horizon=8),
    GeneticEnduranceOptimizer(pop_size=10, generations=6, seed=1),
])
def test_optimizers_respect_bounds_and_improve(opt):
    res = opt.optimize(toy_evaluator, DIST, V_BASE, V_BOUNDS)
    v = res.v
    assert v.shape == (N,)
    assert np.all(v >= V_BOUNDS[0] - 1e-6)
    assert np.all(v <= V_BOUNDS[1] + 1e-6)
    # never worse than the baseline schedule
    _, P0, dt0 = toy_evaluator(np.full(N, V_BASE))
    _, P, dt = toy_evaluator(v)
    assert np.sum(P * dt) <= np.sum(P0 * dt0) * (1.0 + 1e-6)


def test_slsqp_time_constraint_and_extra_constraint():
    opt = SmoothedTimeConstrainedOptimizer(time_frac=1.05)
    extra = [{"type": "ineq",
              "fun": lambda v: float(np.min(v)) - 12.0}]   # v >= 12 everywhere
    res = opt.optimize(toy_evaluator, DIST, V_BASE, V_BOUNDS,
                       extra_constraints=extra)
    assert np.min(res.v) >= 12.0 - 1e-3
    _, _, dt = toy_evaluator(res.v)
    total_distance = float(DIST[-1])
    assert np.sum(dt) <= total_distance / V_BASE * 1.05 * 1.001


def test_slsqp_extra_constraint_is_enforced():
    """The extra_constraints plumbing (used for the stall CL constraint) is
    honored by SLSQP. A smooth mean-speed proxy is used because min/max-type
    constraints are non-smooth and can break SLSQP's line search; the real
    CL constraint is exercised in test_framework."""
    opt = SmoothedTimeConstrainedOptimizer(time_frac=2.0)
    extra = [{"type": "ineq", "fun": lambda v: float(np.mean(v)) - 16.0}]
    res = opt.optimize(toy_evaluator, DIST, V_BASE, V_BOUNDS,
                       extra_constraints=extra)
    assert np.mean(res.v) >= 16.0 - 0.2           # SLSQP tolerance slack


def test_multiobjective_pareto_scan_present():
    opt = MultiObjectiveEnergyTimeOptimizer(lambdas=(0.2, 1.0, 5.0))
    res = opt.optimize(toy_evaluator, DIST, V_BASE, V_BOUNDS)
    assert "pareto_scan" in res.info
    scan = res.info["pareto_scan"]
    assert len(scan) == 3
    energies = [row["energy_Wh"] for row in scan]
    times = [row["time_s"] for row in scan]
    # low lambda = energy priority -> less time pressure -> usually less energy
    assert times[0] >= times[-1] - 1e-6      # lambda=0.2 flies slower/longer


def test_altitude_optimizer_picks_minimum():
    apo = AltitudePathOptimizer((-100, 0, 100))
    res = apo.optimize(lambda dz: (200.0 + (dz / 100.0) ** 2, 400.0))
    assert res.info["best_dz_m"] == 0
    assert res.info["best_energy_Wh"] == pytest.approx(200.0)
