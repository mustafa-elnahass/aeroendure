# -*- coding: utf-8 -*-
"""
AeroEndure Module 5: Optimization and Control (v1)
==================================================
Implements the optimization targets promised in the AeroEndure
Architecture Blueprint (Module 5: Optimization and Control):

  - FullHorizonEnergyOptimizer          -> EnergyMinimization (L-BFGS-B)
  - SmoothedTimeConstrainedOptimizer    -> smooth, time-feasible schedules (SLSQP)
  - MPCRecedingHorizonOptimizer         -> WindAdaptiveControl (receding horizon MPC)
  - GeneticEnduranceOptimizer           -> EnduranceMaximization (genetic algorithm)
  - MultiObjectiveEnergyTimeOptimizer   -> MultiObjectiveOptimization (energy vs time)
  - AltitudePathOptimizer               -> PathOptimization (altitude layer selection)

Interface
---------
Every speed optimizer implements::

    optimize(evaluator, distance_m, v_baseline, v_bounds) -> OptimizationResult

  evaluator(v_profile) -> (Va, P, dt)   provided by the framework; it folds in
                                        the environment snapshots, payload schedule
                                        and climb-power corrections
  distance_m           : (N,) cumulative mission distances
  v_baseline           : nominal ground speed used as initial guess
  v_bounds             : (v_min, v_max) box bounds on ground speed

OptimizationResult.v is the scheduled ground-speed profile; the framework
re-evaluates it through the vehicle + battery models to produce SOC curves.

Note
----
This is the module the demo notebook (`aeroendure_framework_(demo_2).py`)
kept inline; here the three demo optimizers are ported 1:1 onto the
shared EnvironmentState contract, so the missing
`from scipy.optimize import minimize` import is handled properly.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize, differential_evolution, NonlinearConstraint

EPS = 1e-8


def _bounds_list(v_bounds, N):
    """
    Normalize bounds to scipy's [(lo, hi), ...] * N form (v2).
    Accepts a global (lo, hi) tuple or an (N, 2) array of per-point bounds
    (used by the framework for stall-aware lower bounds).
    """
    arr = np.asarray(v_bounds, dtype=float)
    if arr.ndim == 1 and arr.size == 2:
        return [(float(arr[0]), float(arr[1]))] * int(N)
    if arr.ndim == 2 and arr.shape == (int(N), 2):
        return [(float(lo), float(hi)) for lo, hi in arr]
    raise ValueError("v_bounds must be a (lo, hi) pair or an (N, 2) array")


def _clip_to_bounds(v, v_bounds):
    """Clip a schedule to global or per-point bounds (v2)."""
    arr = np.asarray(v_bounds, dtype=float)
    if arr.ndim == 1 and arr.size == 2:
        return np.clip(v, arr[0], arr[1])
    return np.clip(v, arr[:, 0], arr[:, 1])


def _window_bounds(v_bounds, start, end, H):
    """Bounds for an MPC window [start:end]: slices per-point (N,2) arrays,
    repeats a global (lo, hi) pair (v2)."""
    arr = np.asarray(v_bounds, dtype=float)
    if arr.ndim == 1 and arr.size == 2:
        return _bounds_list(v_bounds, H)
    return _bounds_list(arr[start:end], end - start)


# ============================================================
# Result container
# ============================================================
@dataclass
class OptimizationResult:
    """Outcome of one optimization strategy.

    ``success`` retains its historical meaning (the method's convergence or
    solver-success flag). ``completed`` and ``converged`` are separate for UI
    reporting: a fixed-budget heuristic can finish normally without meeting a
    convergence criterion.
    """
    strategy: str
    v: np.ndarray                  # (N,) scheduled decision vector
    success: bool = True
    info: dict = field(default_factory=dict)
    completed: Optional[bool] = None
    converged: Optional[bool] = None

    def __post_init__(self):
        arr = np.asarray(self.v, dtype=float)
        if self.completed is None:
            self.completed = bool(arr.size and np.all(np.isfinite(arr)))
        if self.converged is None:
            self.converged = bool(self.success)
        self.info.setdefault("solver_completed", bool(self.completed))
        self.info.setdefault("solver_converged", bool(self.converged))


# ============================================================
# 1. Full-horizon energy minimization (the demo's "Primary")
# ============================================================
class FullHorizonEnergyOptimizer:
    """
    Direct minimization of total integrated energy with box bounds on
    per-segment ground speed (L-BFGS-B). Port of the demo's
    `optimize_full_horizon`.
    """
    name = "Primary (L-BFGS-B full horizon)"

    def __init__(self, maxiter: int = 300):
        self.maxiter = int(maxiter)

    def optimize(self, evaluator, distance_m, v_baseline, v_bounds):
        N = len(distance_m)

        history = []
        def obj(v):
            _, P, dt = evaluator(v)
            value = float(np.sum(P * dt) / 3600.0)
            if np.isfinite(value) and len(history) < 4000:
                history.append(value)
            return value if np.isfinite(value) else 1e30

        x0 = np.full(N, v_baseline)
        res = minimize(obj, x0=x0, bounds=_bounds_list(v_bounds, N),
                       method='L-BFGS-B', options={'maxiter': self.maxiter})
        return OptimizationResult(self.name, _clip_to_bounds(res.x, v_bounds),
                                  bool(res.success),
                                  {"method": "L-BFGS-B", "message": str(res.message),
                                   "nit": int(getattr(res, "nit", 0)),
                                   "nfev": int(getattr(res, "nfev", len(history))),
                                   "objective_history": history,
                                   "history_kind": "objective_evaluations",
                                   "history_x_label": "Objective function evaluation",
                                   "history_y_label": "Integrated primary-storage energy (Wh)",
                                   "constraint_scope": "box bounds; physical feasibility checked after optimization"},
                                  completed=bool(np.all(np.isfinite(res.x))), converged=bool(res.success))


# ============================================================
# 2. Acceleration-constrained trajectory energy minimization
# ============================================================
class AccelerationConstrainedEnergyOptimizer:
    """Minimize integrated energy with bounded along-track acceleration.

    The decision variables are sampled ground speeds. Between adjacent path
    samples, the kinematic relation

        a_t = (v[i+1]**2 - v[i]**2) / (2 * ds[i])

    is used as a piecewise-constant tangential-acceleration approximation.
    The configured limit is an explicit modelling assumption; it is not an
    actuator or aircraft-specific validation unless identified from data.

    This is still a speed-schedule optimiser on a prescribed path. It does
    not change waypoint geometry, model jerk, or close the full 6-DoF
    dynamics loop.
    """
    name = "Acceleration-constrained trajectory (SLSQP)"

    def __init__(self, max_accel_mps2: float = 0.75, maxiter: int = 300,
                 ftol: float = 1e-8):
        self.max_accel = float(max_accel_mps2)
        self.maxiter = int(maxiter)
        self.ftol = float(ftol)
        if not np.isfinite(self.max_accel) or self.max_accel <= 0.0:
            raise ValueError("max_accel_mps2 must be finite and positive")
        if self.maxiter < 1:
            raise ValueError("maxiter must be >= 1")
        if not np.isfinite(self.ftol) or self.ftol <= 0.0:
            raise ValueError("ftol must be finite and positive")

    def optimize(self, evaluator, distance_m, v_baseline, v_bounds,
                 extra_constraints=None):
        distance = np.asarray(distance_m, dtype=float).reshape(-1)
        n = len(distance)
        if n < 2 or np.any(~np.isfinite(distance)):
            raise ValueError("distance_m must contain at least two finite samples")
        ds = np.diff(distance)
        if np.any(ds <= 0.0):
            raise ValueError("distance_m must be strictly increasing")

        bounds = _bounds_list(v_bounds, n)
        if any(lo > hi for lo, hi in bounds):
            raise ValueError("speed bounds contain an empty interval")
        x0 = _clip_to_bounds(np.full(n, float(v_baseline)), v_bounds)

        def tangential_acceleration(v):
            v = np.asarray(v, dtype=float)
            return np.diff(v * v) / (2.0 * ds)

        def obj(v):
            _va, p_equiv, dt = evaluator(v)
            value = float(np.sum(np.asarray(p_equiv) * np.asarray(dt)) / 3600.0)
            return value if np.isfinite(value) else 1e30

        def accel_upper(v):
            return self.max_accel - tangential_acceleration(v)

        def accel_lower(v):
            return self.max_accel + tangential_acceleration(v)

        constraints = [
            {"type": "ineq", "fun": accel_upper},
            {"type": "ineq", "fun": accel_lower},
        ]
        if extra_constraints:
            constraints.extend(extra_constraints)

        res = minimize(
            obj, x0=x0, bounds=bounds, constraints=constraints,
            method="SLSQP",
            options={"maxiter": self.maxiter, "ftol": self.ftol},
        )
        v_out = _clip_to_bounds(np.asarray(res.x, dtype=float), v_bounds)
        accel = tangential_acceleration(v_out)
        max_abs_accel = float(np.max(np.abs(accel))) if len(accel) else 0.0
        acceleration_feasible = bool(
            np.all(np.isfinite(accel))
            and max_abs_accel <= self.max_accel + 1e-5
        )
        converged = bool(res.success and acceleration_feasible)
        info = {
            "method": "SLSQP",
            "message": str(res.message),
            "nit": int(getattr(res, "nit", 0)),
            "nfev": int(getattr(res, "nfev", 0)),
            "acceleration_model": "piecewise-constant tangential acceleration from adjacent speed samples",
            "acceleration_limit_mps2": self.max_accel,
            "max_abs_longitudinal_accel_mps2": max_abs_accel,
            "acceleration_feasible": acceleration_feasible,
            "constraint_scope": "speed box + tangential-acceleration bounds + supplied physical constraints; fixed path geometry",
        }
        return OptimizationResult(
            self.name, v_out, converged, info,
            completed=bool(v_out.size and np.all(np.isfinite(v_out))),
            converged=converged,
        )


# ============================================================
# 3. Smoothed + time-limited (the demo's "Secondary")
# ============================================================
class SmoothedTimeConstrainedOptimizer:
    """
    SLSQP optimization with a smoothness penalty on speed variations and
    a constraint limiting total flight time to `time_frac` of the
    baseline time. Port of the demo's `optimize_smoothed_time`.

    v2.4 (audit AE-127): the constraint is a completion-time LIMIT
    (T <= time_frac * T_baseline), not an equal-duration constraint --
    the optimum routinely finishes well before the limit.  The name and
    the result record say "time-limited" and carry the limit, the
    realised time and whether the limit was honoured.
    """
    name = "Secondary (SLSQP smoothed + time-limited)"

    def __init__(self, lam: float = 1e-2, time_frac: float = 1.05, maxiter: int = 500):
        self.lam = float(lam)
        self.time_frac = float(time_frac)
        self.maxiter = int(maxiter)

    def optimize(self, evaluator, distance_m, v_baseline, v_bounds,
                 extra_constraints=None):
        N = len(distance_m)
        total_distance = float(distance_m[-1])
        T_max = total_distance / max(v_baseline, EPS) * self.time_frac

        history = []
        def obj(v):
            _, P, dt = evaluator(v)
            E_total = float(np.sum(P * dt) / 3600.0)
            ds = np.maximum(np.diff(distance_m), EPS)
            # Resolution-normalized variation penalty; it is a numerical
            # regularizer, not an actuator/acceleration model.
            smooth_pen = self.lam * float(np.sum(np.diff(v) ** 2 / ds) * (distance_m[-1] - distance_m[0]))
            value = E_total + smooth_pen
            if np.isfinite(value) and len(history) < 4000:
                history.append(value)
            return value if np.isfinite(value) else 1e30

        def cons_time(v):
            _, _, dt = evaluator(v)
            return T_max - float(np.sum(dt))

        constraints = [{'type': 'ineq', 'fun': cons_time}]
        if extra_constraints:
            constraints.extend(extra_constraints)

        x0 = np.full(N, v_baseline)
        res = minimize(obj, x0=x0, bounds=_bounds_list(v_bounds, N),
                       constraints=constraints,
                       method='SLSQP', options={'maxiter': self.maxiter})
        v_out = _clip_to_bounds(res.x, v_bounds)
        _, _, dt_out = evaluator(v_out)
        T_real = float(np.sum(dt_out))
        return OptimizationResult(self.name, v_out,
                                  bool(res.success),
                                  {"method": "SLSQP", "message": str(res.message),
                                   "nit": int(getattr(res, "nit", 0)),
                                   "nfev": int(getattr(res, "nfev", len(history))),
                                   "objective_history": history,
                                   "time_limit_s": T_max,
                                   "time_frac": self.time_frac,
                                   "time_s": T_real,
                                   "time_limit_ok": bool(T_real <= T_max + 1e-6),
                                   "nonlinear_constraints": bool(extra_constraints),
                                   "history_kind": "objective_evaluations",
                                   "history_x_label": "Objective function evaluation",
                                   "history_y_label": "Energy plus smoothness regularizer (method objective)"},
                                  completed=bool(np.all(np.isfinite(res.x))), converged=bool(res.success))


# ============================================================
# 3. MPC-style receding horizon (the demo's "MPC")
# ============================================================
class MPCRecedingHorizonOptimizer:
    """
    Sequential local optimizations over a short look-ahead horizon;
    first-control-action heuristic produces a wind-adaptive speed
    schedule approximating receding-horizon decision-making.
    Port of the demo's `optimize_mpc_receding`.
    """
    name = "MPC (receding horizon)"

    def __init__(self, horizon: int = 12, maxiter: int = 200):
        self.horizon = int(horizon)
        self.maxiter = int(maxiter)

    def optimize(self, evaluator, distance_m, v_baseline, v_bounds):
        N = len(distance_m)
        v_profile = np.full(N, v_baseline)

        all_ok = True
        window_objectives = []
        total_nfev = 0
        total_nit = 0
        completed_windows = 0
        for i in range(N):
            h_end = min(i + self.horizon, N)
            H = h_end - i
            x0 = v_profile[i:h_end].copy()

            def obj_h(v_h):
                v_full = v_profile.copy()
                v_full[i:h_end] = v_h
                _, P, dt = evaluator(v_full)
                return float(np.sum((P * dt / 3600.0)[i:h_end])) \
                    + 1e-3 * float(np.sum(np.diff(v_h) ** 2))

            res = minimize(obj_h, x0=x0, bounds=_window_bounds(v_bounds, i, h_end, H),
                           method='L-BFGS-B', options={'maxiter': self.maxiter})
            completed_windows += 1
            total_nfev += int(getattr(res, "nfev", 0))
            total_nit += int(getattr(res, "nit", 0))
            window_objectives.append(float(res.fun) if np.isfinite(res.fun) else float("nan"))
            if res.success:
                v_profile[i] = res.x[0]              # apply first control
                if H > 1:
                    v_profile[i + 1:h_end] = res.x[1:]   # warm start
            else:
                all_ok = False
        return OptimizationResult(self.name, _clip_to_bounds(v_profile, v_bounds),
                                  all_ok, {"method": "receding-horizon L-BFGS-B heuristic",
                                           "horizon": self.horizon,
                                           "windows_completed": completed_windows,
                                           "failed_windows": int(N - completed_windows) + int(not all_ok and completed_windows == N),
                                           "nit": total_nit, "nfev": total_nfev,
                                           "objective_history": window_objectives,
                                           "history_kind": "window_objective",
                                           "history_x_label": "Sequential window",
                                           "history_y_label": "Window-local energy plus variation penalty",
                                           "constraint_scope": "per-point box bounds; no explicit nonlinear constraint interface"},
                                  completed=(completed_windows == N), converged=all_ok)


# ============================================================
# 4. Genetic algorithm (EnduranceMaximization, derivative-free)
# ============================================================
class GeneticEnduranceOptimizer:
    """
    Genetic algorithm over speed profiles. For a fixed mission the
    endurance-maximization objective (fly longest on the given battery)
    reduces to minimizing integrated energy; the GA provides a
    derivative-free global search that can escape poor L-BFGS-B basins.
    """
    name = "GA (endurance maximization)"

    def __init__(self, pop_size: int = 40, generations: int = 60,
                 mutation_sigma_frac: float = 0.08, crossover_rate: float = 0.7,
                 smooth_lam: float = 1e-3, seed: int = 42, verbose: bool = False):
        self.pop_size = int(pop_size)
        self.generations = int(generations)
        self.mut_sigma = float(mutation_sigma_frac)
        self.cx_rate = float(crossover_rate)
        self.lam = float(smooth_lam)
        self.seed = int(seed)
        self.verbose = bool(verbose)

    def _fitness(self, v, evaluator):
        _, P, dt = evaluator(v)
        E = float(np.sum(P * dt) / 3600.0)
        return E + self.lam * float(np.sum(np.diff(v) ** 2))

    def optimize(self, evaluator, distance_m, v_baseline, v_bounds):
        rng = np.random.default_rng(self.seed)
        N = len(distance_m)
        bl = _bounds_list(v_bounds, N)
        lo = np.array([b[0] for b in bl])                # per-point bounds (v2)
        hi = np.array([b[1] for b in bl])
        span = hi - lo

        pop = rng.uniform(lo, hi, (self.pop_size, N))
        fit = np.array([self._fitness(ind, evaluator) for ind in pop])
        best_v, best_f = pop[np.argmin(fit)].copy(), float(fit.min())
        history = [best_f]

        for gen in range(self.generations):
            new_pop = [best_v.copy()]                       # elitism
            while len(new_pop) < self.pop_size:
                # tournament selection (k=3)
                idx = rng.integers(0, self.pop_size, 3)
                p1 = pop[idx[np.argmin(fit[idx])]]
                idx = rng.integers(0, self.pop_size, 3)
                p2 = pop[idx[np.argmin(fit[idx])]]
                # blend crossover
                if rng.random() < self.cx_rate:
                    alpha = rng.uniform(0.0, 1.0, N)
                    c1 = alpha * p1 + (1.0 - alpha) * p2
                else:
                    c1 = p1.copy()
                # gaussian mutation
                mask = rng.random(N) < 0.15
                c1 = np.clip(c1 + mask * rng.normal(0, self.mut_sigma * span, N), lo, hi)
                new_pop.append(c1)
            pop = np.array(new_pop)
            fit = np.array([self._fitness(ind, evaluator) for ind in pop])
            g_best = float(fit.min())
            if g_best < best_f:
                best_f, best_v = g_best, pop[np.argmin(fit)].copy()
            history.append(best_f)
            if self.verbose and (gen + 1) % 10 == 0:
                print(f"   [GA] gen {gen+1:3d}: best energy+penalty {best_f:.3f} Wh")

        # A finite candidate means the run completed. A separate heuristic
        # convergence flag requires a small relative range over the trailing
        # generations; it is not a proof of global optimality.
        tail = np.asarray(history[-min(11, len(history)):], dtype=float)
        scale = max(abs(float(tail[-1])) if len(tail) else 0.0, 1e-12)
        converged = bool(len(tail) >= 6 and np.all(np.isfinite(tail))
                         and (float(np.max(tail)) - float(np.min(tail))) / scale < 1e-5)
        nfev = int(self.pop_size * (self.generations + 1))
        return OptimizationResult(self.name, _clip_to_bounds(best_v, v_bounds), converged,
                                  {"method": "genetic algorithm",
                                   "generations": self.generations,
                                   "nit": self.generations,
                                   "nfev": nfev,
                                   "pop_size": self.pop_size,
                                   "fitness_history": history,
                                   "objective_history": history,
                                   "history_kind": "best_fitness_by_generation",
                                   "history_x_label": "Generation",
                                   "history_y_label": "Best-so-far fitness (energy plus regularizer)",
                                   "constraint_scope": "box bounds; final physical feasibility checked by framework",
                                   "completion_note": "fixed generation budget; convergence flag is a heuristic plateau indicator, not proof of global optimality"},
                                  completed=True, converged=converged)


# ============================================================
# 5. Multi-objective energy vs time (MultiObjectiveOptimization)
# ============================================================
class MultiObjectiveEnergyTimeOptimizer:
    """
    Weighted-sum sweep over energy and flight time:
        J(v) = E(v)/E0 + lambda * T(v)/T0
    scanned over a grid of lambdas. The returned result uses the
    balanced lambda; the full Pareto scan is reported in `info`.
    """
    name = "Multi-objective (energy vs time)"

    def __init__(self, lambdas: Sequence[float] = (0.2, 0.5, 1.0, 2.0, 5.0),
                 maxiter: int = 300):
        self.lambdas = tuple(float(l) for l in lambdas)
        if not self.lambdas or any((not np.isfinite(l) or l <= 0.0) for l in self.lambdas):
            raise ValueError("lambdas must be a non-empty sequence of finite positive values")
        if len(set(self.lambdas)) != len(self.lambdas):
            raise ValueError("lambdas must be unique")
        self.maxiter = max(1, int(maxiter))

    def optimize(self, evaluator, distance_m, v_baseline, v_bounds,
                 extra_constraints=None):
        N = len(distance_m)
        v0 = np.full(N, v_baseline)
        _, P0, dt0 = evaluator(v0)
        E0 = max(float(np.sum(P0 * dt0) / 3600.0), EPS)
        T0 = max(float(np.sum(dt0)), EPS)

        table = []
        histories = {}
        selected_vectors = []
        total_nfev = 0
        total_nit = 0
        all_completed = True
        all_converged = True
        for lam in self.lambdas:
            history = []
            def obj(v, lam=lam):
                _, P, dt = evaluator(v)
                value = float(np.sum(P * dt) / 3600.0) / E0 \
                    + lam * float(np.sum(dt)) / T0
                if np.isfinite(value) and len(history) < 3000:
                    history.append(value)
                return value if np.isfinite(value) else 1e30

            method = 'SLSQP' if extra_constraints else 'L-BFGS-B'
            kwargs = {"constraints": list(extra_constraints or [])} if extra_constraints else {}
            res = minimize(obj, x0=v0.copy(), bounds=_bounds_list(v_bounds, N),
                           method=method, options={'maxiter': self.maxiter}, **kwargs)
            histories[str(lam)] = history
            total_nfev += int(getattr(res, "nfev", len(history)))
            total_nit += int(getattr(res, "nit", 0))
            all_completed = all_completed and bool(np.all(np.isfinite(res.x)))
            all_converged = all_converged and bool(res.success)
            v_lam = _clip_to_bounds(res.x, v_bounds)
            selected_vectors.append(v_lam.copy())
            _, P, dt = evaluator(v_lam)
            E = float(np.sum(P * dt) / 3600.0)
            T = float(np.sum(dt))
            table.append({"lambda": lam, "energy_Wh": E, "time_s": T,
                          "success": bool(res.success)})
            table[-1]["nfev"] = int(getattr(res, "nfev", len(history)))
            table[-1]["nit"] = int(getattr(res, "nit", 0))
        # Prefer a converged scalarized solution. Within that set, use lambda=1
        # when available or the tested value closest to 1 in log space. If no
        # scalar solve converged, preserve a finite candidate but flag it as
        # non-converged; never silently substitute the baseline schedule.
        candidate_indices = [i for i, row in enumerate(table) if row["success"]]
        selection_pool = candidate_indices or list(range(len(table)))
        selected_index = min(
            selection_pool,
            key=lambda i: abs(np.log(float(table[i]["lambda"]))))
        selected_lambda = float(table[selected_index]["lambda"])
        best = _clip_to_bounds(selected_vectors[selected_index], v_bounds)
        selected_converged = bool(table[selected_index]["success"])
        success = selected_converged
        return OptimizationResult(self.name, best, success, {"method": "weighted-sum L-BFGS-B/SLSQP sweep",
                                                               "pareto_scan": table,
                                                               "selected_lambda": selected_lambda,
                                                               "selected_scalar_solve_converged": selected_converged,
                                                               "sweep_all_converged": all_converged,
                                                               "nit": total_nit, "nfev": total_nfev,
                                                               "objective_history": histories.get(str(selected_lambda), next(iter(histories.values()), [])),
                                                               "objective_histories_by_lambda": histories,
                                                               "history_kind": "objective_evaluations",
                                                               "history_x_label": "Objective function evaluation",
                                                               "history_y_label": "Normalized energy-time scalar objective",
                                                               "weighted_sum_not_pareto_front": True,
                                                               "nonlinear_constraints": bool(extra_constraints)},
                                  completed=all_completed, converged=selected_converged)


# ============================================================
# 6. Bounded derivative-free local optimizer (Powell)
# ============================================================
class PowellSpeedScheduleOptimizer:
    """Bounded Powell search without objective gradients.

    This is a local, box-bounded method. Nonlinear physical feasibility is
    independently checked by the framework after optimization.
    """
    name = "Powell (bounded derivative-free local search)"

    def __init__(self, maxiter: int = 180, xtol: float = 1e-3,
                 ftol: float = 1e-5, smooth_lam: float = 0.0):
        self.maxiter = max(1, int(maxiter))
        self.xtol = float(xtol)
        self.ftol = float(ftol)
        self.smooth_lam = max(0.0, float(smooth_lam))

    def optimize(self, evaluator, distance_m, v_baseline, v_bounds):
        N = len(distance_m)
        history = []
        ds = np.maximum(np.diff(np.asarray(distance_m, dtype=float)), EPS)
        path_length = max(float(distance_m[-1] - distance_m[0]), EPS)
        def obj(v):
            _, power, dt = evaluator(v)
            energy = float(np.sum(power * dt) / 3600.0)
            smooth = self.smooth_lam * float(np.sum(np.diff(v) ** 2 / ds) * path_length) if N > 1 else 0.0
            value = energy + smooth
            if np.isfinite(value) and len(history) < 4000:
                history.append(value)
            return value if np.isfinite(value) else 1e30
        x0 = np.full(N, float(v_baseline))
        res = minimize(obj, x0=x0, method="Powell", bounds=_bounds_list(v_bounds, N),
                       options={"maxiter": self.maxiter, "xtol": self.xtol,
                                "ftol": self.ftol})
        return OptimizationResult(self.name, _clip_to_bounds(res.x, v_bounds),
                                  bool(res.success),
                                  {"method": "Powell", "message": str(res.message),
                                   "nit": int(getattr(res, "nit", 0)),
                                   "nfev": int(getattr(res, "nfev", len(history))),
                                   "objective_history": history,
                                   "history_kind": "objective_evaluations",
                                   "constraint_scope": "box bounds only; nonlinear feasibility checked after optimization"},
                                  completed=bool(np.all(np.isfinite(res.x))),
                                  converged=bool(res.success))


# ============================================================
# 7. Differential evolution (bounded population-based global search)
# ============================================================
class DifferentialEvolutionSpeedScheduleOptimizer:
    """Differential-evolution search over a bounded schedule.

    Nonlinear framework constraints are converted to SciPy
    NonlinearConstraint objects. Cost grows rapidly with profile dimension;
    start with conservative population/iteration budgets and inspect the
    final feasibility diagnostics.
    """
    name = "Differential Evolution (population-based global search)"

    def __init__(self, maxiter: int = 20, popsize: int = 6, seed: int = 42,
                 tol: float = 1e-2, mutation=(0.5, 1.0), recombination: float = 0.7):
        self.maxiter = max(1, int(maxiter))
        self.popsize = max(4, int(popsize))
        self.seed = int(seed)
        self.tol = max(1e-8, float(tol))
        self.mutation = mutation
        self.recombination = float(recombination)

    @staticmethod
    def _to_scipy_constraints(extra_constraints):
        converted = []
        for item in (extra_constraints or []):
            fun = item.get("fun")
            ctype = item.get("type", "ineq")
            if not callable(fun):
                raise TypeError("extra constraint must provide a callable 'fun'")
            if ctype == "ineq":
                converted.append(NonlinearConstraint(fun, 0.0, np.inf))
            elif ctype == "eq":
                converted.append(NonlinearConstraint(fun, 0.0, 0.0))
            else:
                raise ValueError("unsupported constraint type %r" % ctype)
        return tuple(converted)

    def optimize(self, evaluator, distance_m, v_baseline, v_bounds,
                 extra_constraints=None):
        N = len(distance_m)
        history = []
        def obj(v):
            _, power, dt = evaluator(v)
            value = float(np.sum(power * dt) / 3600.0)
            return value if np.isfinite(value) else 1e30
        def callback(xk, convergence=None):
            value = obj(np.asarray(xk, dtype=float))
            if np.isfinite(value) and len(history) < 2000:
                history.append(value)
            return False
        constraints = self._to_scipy_constraints(extra_constraints)
        res = differential_evolution(
            obj, bounds=_bounds_list(v_bounds, N), strategy="best1bin",
            maxiter=self.maxiter, popsize=self.popsize, tol=self.tol,
            mutation=self.mutation, recombination=self.recombination,
            seed=self.seed, callback=callback, polish=False, workers=1,
            updating="immediate", constraints=constraints)
        return OptimizationResult(self.name, _clip_to_bounds(res.x, v_bounds),
                                  bool(res.success),
                                  {"method": "Differential Evolution",
                                   "message": str(res.message),
                                   "nit": int(getattr(res, "nit", 0)),
                                   "nfev": int(getattr(res, "nfev", len(history))),
                                   "objective_history": history,
                                   "history_kind": "best_objective_by_generation",
                                   "history_x_label": "Generation",
                                   "history_y_label": "Best objective value (Wh)",
                                   "population_size_factor": self.popsize,
                                   "nonlinear_constraints": bool(constraints),
                                   "constraint_scope": "SciPy NonlinearConstraint plus box bounds"},
                                  completed=bool(np.all(np.isfinite(res.x))),
                                  converged=bool(res.success))


# ============================================================
# 6. Altitude path optimizer (PathOptimization, discrete layers)
# ============================================================
class AltitudePathOptimizer:
    """
    Discrete path optimization: evaluates candidate cruise-altitude
    offsets through a framework-supplied callback and picks the
    energy-optimal altitude layer.

    `altitude_energy_fn(dz) -> (E_total_Wh, time_s)` must re-sample the
    environment and evaluate the baseline mission at offset `dz`.
    """
    name = "PathOptimization (altitude layers)"

    def __init__(self, altitude_offsets: Sequence[float] = (-150, -75, 0, 75, 150)):
        self.altitude_offsets = tuple(float(d) for d in altitude_offsets)

    def optimize(self, altitude_energy_fn: Callable[[float], Tuple[float, float]]) -> OptimizationResult:
        table = []
        best_dz, best_E = 0.0, np.inf
        for dz in self.altitude_offsets:
            E, T = altitude_energy_fn(dz)
            table.append({"dz_m": dz, "energy_Wh": E, "time_s": T})
            if E < best_E:
                best_E, best_dz = E, dz
        return OptimizationResult(self.name, np.array([best_dz]), True,
                                  {"altitude_scan": table,
                                   "best_dz_m": best_dz,
                                   "best_energy_Wh": best_E})


# ============================================================
# GUI / documentation catalogue for pipeline-connected algorithms
# ============================================================
OPTIMIZER_CATALOG = {
    "lbfgsb": {
        "family": "Gradient-based local quasi-Newton",
        "objective": "Integrated primary-storage energy over the fixed discretized mission.",
        "label": "L-BFGS-B — full-horizon local gradient method",
        "class": FullHorizonEnergyOptimizer,
        "what": "Minimizes integrated energy over the complete discretized schedule using limited-memory quasi-Newton updates.",
        "use": "A strong first comparison for smooth, bounded problems; usually the fastest local baseline.",
        "limits": "Local method. Uses box bounds; the framework performs an independent nonlinear physical-feasibility check.",
        "constraints": "Per-point box bounds; no general nonlinear constraint interface.",
        "cost": "Low to moderate; depends on mission samples and objective evaluations.",
        "plots": "Ground-speed, airspeed, power and SOC profiles; optimizer comparison and objective history.",
        "settings": "Maximum iterations."
    },
    "slsqp": {
        "family": "Constrained nonlinear local optimization (SQP)",
        "objective": "Normalized energy with smoothness regularization and a mission-time limit.",
        "label": "SLSQP — smoothed, time-limited constrained method",
        "class": SmoothedTimeConstrainedOptimizer,
        "what": "Solves a constrained nonlinear problem with an energy objective, a speed-variation regularizer, a completion-time inequality and supplied framework inequality constraints.",
        "use": "Use when the study explicitly includes time and nonlinear constraints and the objective is sufficiently smooth.",
        "limits": "Local solver; sensitive to scaling, initial conditions and non-smooth constraints. Solver success is not physical validation.",
        "constraints": "Box bounds, time limit and framework nonlinear constraint callback.",
        "cost": "Moderate; numerical derivatives can be expensive for long profiles.",
        "plots": "Optimization tab: energy/time, runtime and evaluation counts. Plots tab: objective history and energy-time trade-off. Animation tab: compare this schedule with other selected methods.",
        "settings": "Smoothness lambda, time-limit fraction and maximum iterations."
    },
    "mpc": {
        "family": "Sequential local-window scheduling heuristic",
        "objective": "Window-local energy with a small variation penalty; not closed-loop MPC.",
        "label": "Receding-horizon heuristic — sequential local scheduling",
        "class": MPCRecedingHorizonOptimizer,
        "what": "Repeatedly solves short overlapping local windows and carries each window solution forward as a warm start.",
        "use": "A scheduling-heuristic comparison for studies concerned with local horizon length and sequential decisions.",
        "limits": "Not a closed-loop flight controller or full dynamic MPC; no explicit nonlinear constraint interface.",
        "constraints": "Per-point box bounds; final feasibility is checked by the framework.",
        "cost": "Moderate to high; performs one local solve per profile point.",
        "plots": "Optimization tab: energy/time and computational cost. Plots tab: one value per solved window. Animation tab: inspect this method's completed schedule.",
        "settings": "Look-ahead horizon and maximum iterations per window."
    },
    "powell": {
        "family": "Derivative-free local direction-set search",
        "objective": "Integrated energy plus optional profile-smoothness regularization.",
        "label": "Powell — bounded derivative-free local search",
        "class": PowellSpeedScheduleOptimizer,
        "what": "Uses directional line searches without requiring an objective gradient.",
        "use": "Compare against gradient-based methods when the objective is nonsmooth or derivative estimates are unreliable.",
        "limits": "Local method; can require many objective evaluations in high dimensions. Uses box bounds only.",
        "constraints": "Per-point box bounds; nonlinear feasibility is checked after the run.",
        "cost": "Moderate to high for long mission profiles.",
        "plots": "Optimization tab: energy/time and computational cost. Plots tab: objective-evaluation history. Animation tab: compare the resulting schedule.",
        "settings": "Maximum iterations, tolerances and optional smoothness regularizer."
    },
    "differential_evolution": {
        "family": "Population-based evolutionary global-search heuristic",
        "objective": "Integrated primary-storage energy on bounded decision variables.",
        "label": "Differential Evolution — population-based global search",
        "class": DifferentialEvolutionSpeedScheduleOptimizer,
        "what": "Maintains a population of candidate schedules and uses mutation, recombination and selection to explore a bounded search space.",
        "use": "Exploratory global-search comparison on multimodal or difficult derivative-free objectives.",
        "limits": "Computationally expensive as profile dimension grows; a finite budget does not prove a global optimum.",
        "constraints": "Per-point box bounds and supplied nonlinear constraints via SciPy NonlinearConstraint.",
        "cost": "High; population size scales with the number of variables.",
        "plots": "Optimization tab: energy/time and computational cost. Plots tab: best objective by generation. Animation tab: compare the resulting schedule.",
        "settings": "Maximum generations, population-size factor, seed and tolerance."
    },
    "genetic": {
        "family": "Population-based evolutionary heuristic",
        "objective": "Integrated energy plus optional schedule-variation penalty.",
        "label": "Genetic Algorithm — population-based evolutionary search",
        "class": GeneticEnduranceOptimizer,
        "what": "Uses tournament selection, elitism, blend crossover and bounded Gaussian mutation to evolve candidate schedules.",
        "use": "An educational population-based comparison when objective gradients are unreliable.",
        "limits": "Fixed-budget stochastic heuristic; no proof of global optimality and no general nonlinear constraint interface.",
        "constraints": "Per-point box bounds; nonlinear feasibility is checked after the run.",
        "cost": "High; evaluations scale with population size, generations and profile length.",
        "plots": "Optimization tab: energy/time and computational cost. Plots tab: best-so-far fitness by generation. Animation tab: compare the resulting schedule.",
        "settings": "Population size, generation budget and seed."
    },
    "multiobjective": {
        "family": "Weighted-sum multi-criteria sweep",
        "objective": "Normalized energy plus λ times normalized mission duration.",
        "label": "Energy-time weighted-sum sweep — trade-off study",
        "class": MultiObjectiveEnergyTimeOptimizer,
        "what": "Runs multiple scalarized objectives of normalized energy and mission duration across a lambda grid.",
        "use": "Study how a weighting parameter changes the energy/time compromise.",
        "limits": "A weighted-sum sample is not a guaranteed Pareto front and can miss non-convex parts; each scalar solve is local.",
        "constraints": "Box bounds and supplied nonlinear constraints (SLSQP when constraints are present).",
        "cost": "Moderate to high; one optimization is run for every weight.",
        "plots": "Optimization tab: scalar-solve status, energy/time and cost. Plots tab: separate objective histories by lambda and the weighted-sum energy-time sweep. Animation tab: inspect the selected representative schedule.",
        "settings": "Weight grid and maximum iterations per weight."
    },
}


def build_optimizer(algorithm_id: str, settings: Optional[dict] = None):
    """Construct a pipeline-connected optimizer from a stable UI identifier."""
    settings = dict(settings or {})
    if algorithm_id not in OPTIMIZER_CATALOG:
        raise ValueError("Unknown pipeline optimizer: %s" % algorithm_id)
    cls = OPTIMIZER_CATALOG[algorithm_id]["class"]
    allowed = {
        "lbfgsb": {"maxiter"},
        "slsqp": {"lam", "time_frac", "maxiter"},
        "mpc": {"horizon", "maxiter"},
        "powell": {"maxiter", "xtol", "ftol", "smooth_lam"},
        "differential_evolution": {"maxiter", "popsize", "seed", "tol"},
        "genetic": {"pop_size", "generations", "seed", "mutation_sigma_frac", "crossover_rate", "smooth_lam"},
        "multiobjective": {"lambdas", "maxiter"},
    }[algorithm_id]
    return cls(**{k: v for k, v in settings.items() if k in allowed})


# ============================================================
# EXAMPLE USAGE (quick self-test)
# ============================================================
if __name__ == "__main__":
    print("--- Testing Optimizer Module (v1) ---")

    # toy problem: quadratic-in-speed power with a "tailwind" dip mid-path
    N = 60
    distance = np.linspace(0, 6000, N)
    wind = np.concatenate([np.full(N // 2, -3.0), np.full(N - N // 2, 3.0)])  # head then tail

    def evaluator(v):
        Va = np.maximum(v - wind, 0.5)
        P = 90.0 * Va ** 1.5 / 7.0 + 40.0   # smooth convex-ish power curve (W)
        dx = np.diff(distance, prepend=distance[0])
        dt = dx / np.maximum(v, EPS)
        return Va, P, dt

    v_bounds = (8.0, 28.0)
    v_base = 15.0

    Va0, P0, dt0 = evaluator(np.full(N, v_base))
    E_base = np.sum(P0 * dt0) / 3600.0
    print(f"Baseline energy: {E_base:.2f} Wh")

    for opt in (FullHorizonEnergyOptimizer(),
                SmoothedTimeConstrainedOptimizer(),
                MPCRecedingHorizonOptimizer(),
                GeneticEnduranceOptimizer(pop_size=24, generations=30)):
        r = opt.optimize(evaluator, distance, v_base, v_bounds)
        Va, P, dt = evaluator(r.v)
        E = np.sum(P * dt) / 3600.0
        T = np.sum(dt)
        print(f"{r.strategy:45s} E={E:8.2f} Wh  T={T:7.1f} s  "
            f"saved={100*(1-E/E_base):5.1f}%  success={r.success}")

    mo = MultiObjectiveEnergyTimeOptimizer()
    r = mo.optimize(evaluator, distance, v_base, v_bounds)
    print(f"{r.strategy:45s} Pareto scan:")
    for row in r.info["pareto_scan"]:
        print(f"   lambda={row['lambda']:4.1f}  E={row['energy_Wh']:8.2f} Wh  T={row['time_s']:7.1f} s")

    apo = AltitudePathOptimizer(altitude_offsets=(-150, 0, 150))
    r = apo.optimize(lambda dz: (200.0 - abs(dz) * 0.05, 400.0))
    print(f"{r.strategy:45s} best dz = {r.info['best_dz_m']:+.0f} m "
          f"({r.info['best_energy_Wh']:.1f} Wh)")
    print("OK")
