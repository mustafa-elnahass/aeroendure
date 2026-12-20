# -*- coding: utf-8 -*-
"""
AeroEndure numerical-algorithm laboratory (v2.4)
=================================================
Part VIII of the v2.4 mandate: a *mathematical* algorithm-comparison
facility on abstract benchmark functions.

This module deliberately contains NO aircraft-specific route, altitude or
speed optimization.  Every benchmark is a generic mathematical test
function (sphere, Rosenbrock, Himmelblau, constrained probe), so the
results characterize the ALGORITHMS, not any mission.

Supported study categories:
  smooth single-objective, constrained nonlinear, and multimodal search.

Other categories (multi-objective optimization, robust/stochastic optimization,
parameter estimation and sensitivity analysis) are explicitly identified as
not implemented in this benchmark module; they must not be presented as live
controls until their mathematical problem definitions and methods exist.

Algorithms evaluated (through SciPy where applicable):
  L-BFGS-B, SLSQP, Powell, differential evolution, a genetic algorithm,
  and a Gaussian-process Bayesian optimizer (research candidate).

Every result separates:
  * completion   -- the run terminated normally
  * convergence  -- the optimality/progress criterion the algorithm reports
  * feasibility  -- constraints satisfied at the returned point
which v2.3 conflated (audit AE-119/AE-120).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize, differential_evolution, NonlinearConstraint

# ----------------------------------------------------------------
# Benchmarks (classic, documented test functions)
# ----------------------------------------------------------------
def sphere(x):
    """Sphere: f(x) = sum x_i^2.  Minimum 0 at origin."""
    x = np.asarray(x, dtype=float)
    return float(np.sum(x ** 2))


def rosenbrock(x):
    """Rosenbrock (n=2): classic ill-conditioned valley."""
    x = np.asarray(x, dtype=float)
    return float((1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2)


def himmelblau(x):
    """Himmelblau (n=2): four equivalent global minima of value 0."""
    x = np.asarray(x, dtype=float)
    return float((x[0] ** 2 + x[1] - 11.0) ** 2 + (x[0] + x[1] ** 2 - 7.0) ** 2)


def rastrigin(x):
    """Rastrigin: multimodal, many local minima, global 0 at origin."""
    x = np.asarray(x, dtype=float)
    return float(10.0 * len(x) + np.sum(x ** 2 - 10.0 * np.cos(2 * np.pi * x)))


def constrained_probe(x):
    """Linear-objective with a nonlinear inequality (g(x) <= 0 feasible):
    minimize f = x0 + x1 s.t. x0^2 + x1^2 - 1 <= 0 (unit disk).
    Minimum -sqrt(2) at (-1/sqrt2, -1/sqrt2)."""
    x = np.asarray(x, dtype=float)
    return float(x[0] + x[1])


def disk_constraint(x):
    x = np.asarray(x, dtype=float)
    return -(float(x[0] ** 2 + x[1] ** 2 - 1.0))       # >= 0 feasible


BENCHMARKS = {
    "sphere":      {"fn": sphere, "x0": [2.0, 2.0], "bounds": [(-5, 5)] * 2,
                    "fmin": 0.0, "problem": "single_objective_continuous"},
    "rosenbrock":  {"fn": rosenbrock, "x0": [-1.2, 1.0], "bounds": [(-5, 5)] * 2,
                    "fmin": 0.0, "problem": "single_objective_continuous"},
    "himmelblau":  {"fn": himmelblau, "x0": [0.0, 0.0], "bounds": [(-6, 6)] * 2,
                    "fmin": 0.0, "problem": "single_objective_continuous"},
    "rastrigin":   {"fn": rastrigin, "x0": [4.0, 4.0], "bounds": [(-5.12, 5.12)] * 2,
                    "fmin": 0.0, "problem": "multimodal_search"},
    "disk":        {"fn": constrained_probe, "x0": [1.0, 1.0], "bounds": [(-2, 2)] * 2,
                    "fmin": -np.sqrt(2.0), "problem": "constrained_nonlinear",
                    "constraints": [{"type": "ineq", "fun": disk_constraint}],
                    "feasible_test": lambda x: (x[0] ** 2 + x[1] ** 2 - 1.0) <= 1e-6},
}

BENCHMARK_INFO = {
    "sphere": {
        "label": "Sphere — smooth bowl",
        "expression": "f(x₁, x₂) = x₁² + x₂²",
        "tests": "A smooth, convex objective with one global minimum at (0, 0), f = 0. Useful as a basic optimizer sanity check.",
        "interpretation": "A method should descend smoothly toward the origin. Large residual error suggests a configuration or convergence problem.",
    },
    "rosenbrock": {
        "label": "Rosenbrock — narrow curved valley",
        "expression": "f(x₁, x₂) = (1 − x₁)² + 100(x₂ − x₁²)²",
        "tests": "A smooth but ill-conditioned curved valley with global minimum at (1, 1), f = 0. It tests navigation through a narrow valley.",
        "interpretation": "A method can make progress along the valley slowly even when it is close to the optimum. Inspect both history and final gap.",
    },
    "himmelblau": {
        "label": "Himmelblau — multiple local minima",
        "expression": "f(x₁, x₂) = (x₁² + x₂ − 11)² + (x₁ + x₂² − 7)²",
        "tests": "A multimodal function with four equivalent global minima. It illustrates how local methods can end in different basins depending on initialization.",
        "interpretation": "Different local search paths can reach different valid global minima. The objective value, not just the coordinates, determines quality.",
    },
    "rastrigin": {
        "label": "Rastrigin — many local minima",
        "expression": "f(x) = 10n + Σ[xᵢ² − 10 cos(2πxᵢ)]",
        "tests": "A highly multimodal deterministic function with many local minima and a global minimum at the origin. It is useful for contrasting local and population-based search.",
        "interpretation": "A stochastic method may explore more basins but uses more objective evaluations. A finite run does not prove global optimality.",
    },
    "disk": {
        "label": "Unit disk — nonlinear constraint",
        "expression": "minimize f(x₁, x₂) = x₁ + x₂, subject to x₁² + x₂² ≤ 1",
        "tests": "A simple constrained problem whose global optimum lies on the circular boundary at (−1/√2, −1/√2), f = −√2.",
        "interpretation": "Compare only methods that explicitly receive the nonlinear constraint. The feasibility flag must be true before interpreting the result as an admissible solution.",
    },
}

CONSTRAINT_CAPABLE_ALGORITHMS = {"SLSQP", "DifferentialEvolution"}
UNCONSTRAINED_BENCHMARKS = {name for name, spec in BENCHMARKS.items()
                            if not spec.get("constraints")}


# ----------------------------------------------------------------
# Candidate algorithms
# ----------------------------------------------------------------
@dataclass
class AlgoResult:
    """One generic mathematical benchmark run.

    ``history`` contains best-so-far objective values at recorded algorithm
    steps; ``trajectory`` contains the corresponding two-dimensional point
    sequence for benchmark-surface visualization. These records are for
    numerical-method education and are never aircraft trajectory data.
    """
    algorithm: str
    benchmark: str
    x: np.ndarray
    f: float
    completed: bool
    converged: bool
    feasible: Optional[bool]
    n_evaluations: int
    runtime_s: float
    message: str = ""
    history: List[float] = field(default_factory=list)
    trajectory: List[List[float]] = field(default_factory=list)
    initial_point: List[float] = field(default_factory=list)
    bounds: List[Tuple[float, float]] = field(default_factory=list)

    def as_row(self) -> dict:
        fmin = float(BENCHMARKS[self.benchmark]["fmin"])
        return {"algorithm": self.algorithm, "benchmark": self.benchmark,
                "f": round(float(self.f), 8),
                "gap_to_optimum": round(abs(float(self.f) - fmin), 8),
                "completed": bool(self.completed), "converged": bool(self.converged),
                "feasible": self.feasible,
                "n_evaluations": int(self.n_evaluations),
                "n_steps": int(len(self.history)),
                "runtime_s": round(float(self.runtime_s), 6),
                "message": str(self.message)[:120]}


def _record_result(algorithm, benchmark, out, spec, x0, started):
    x = np.asarray(out.get("x", x0), dtype=float).reshape(-1)
    f = float(out.get("f", spec["fn"](x)))
    completed = (bool(out.get("completed", True))
                 and bool(np.all(np.isfinite(x))) and bool(np.isfinite(f)))
    feasible = None
    if "feasible_test" in spec:
        feasible = bool(spec["feasible_test"](x))
    trajectory = [list(map(float, np.asarray(q, dtype=float).reshape(-1)))
                  for q in out.get("trajectory", [])
                  if np.all(np.isfinite(np.asarray(q, dtype=float)))]
    if not trajectory:
        trajectory = [list(map(float, x0)), list(map(float, x))]
    history = [float(v) for v in out.get("history", []) if np.isfinite(v)]
    if not history:
        history = [float(spec["fn"](x0)), f]
    return AlgoResult(
        algorithm=algorithm, benchmark=benchmark, x=x, f=f,
        completed=completed, converged=bool(out.get("converged", False)),
        feasible=feasible, n_evaluations=int(out.get("n_eval", 0)),
        runtime_s=float(out.get("runtime", time.perf_counter() - started)),
        message=str(out.get("message", "")), history=history,
        trajectory=trajectory, initial_point=list(map(float, x0)),
        bounds=[(float(a), float(b)) for a, b in out.get("bounds", [])])


def _wrapped_solver_trace(fn, x0):
    """Build a counted objective and an iteration trace for SciPy solvers.

    Diagnostic evaluations (initial point and callback points) are included in
    ``n`` so the reported evaluation count does not understate the work.
    """
    n = [0]
    x0 = np.asarray(x0, dtype=float)
    trajectory = [x0.copy()]
    def objective(x):
        n[0] += 1
        return float(fn(x))
    history = [objective(x0)]
    def callback(xk):
        point = np.asarray(xk, dtype=float).copy()
        trajectory.append(point)
        history.append(objective(point))
    return objective, callback, n, trajectory, history


def run_lbfgsb(fn, x0, bounds, **kw):
    t0 = time.perf_counter()
    objective, callback, n, trajectory, history = _wrapped_solver_trace(fn, x0)
    options = {"maxiter": int(kw.get("maxiter", 300)),
               "ftol": float(kw.get("ftol", 1e-12)),
               "gtol": float(kw.get("gtol", 1e-8))}
    res = minimize(objective, x0=np.asarray(x0, dtype=float), method="L-BFGS-B",
                   bounds=bounds, callback=callback, options=options)
    trajectory.append(np.asarray(res.x, dtype=float).copy()); history.append(float(res.fun))
    return dict(x=res.x, f=float(res.fun), completed=bool(np.all(np.isfinite(res.x))),
                converged=bool(res.success), n_eval=n[0], runtime=time.perf_counter()-t0,
                message=str(res.message), history=np.minimum.accumulate(history).tolist(),
                trajectory=trajectory)


def run_slsqp(fn, x0, bounds, constraints=None, **kw):
    t0 = time.perf_counter()
    objective, callback, n, trajectory, history = _wrapped_solver_trace(fn, x0)
    options = {"maxiter": int(kw.get("maxiter", 300)),
               "ftol": float(kw.get("ftol", 1e-10)), "disp": False}
    res = minimize(objective, x0=np.asarray(x0, dtype=float), method="SLSQP",
                   bounds=bounds, constraints=constraints or [],
                   callback=callback, options=options)
    trajectory.append(np.asarray(res.x, dtype=float).copy()); history.append(float(res.fun))
    return dict(x=res.x, f=float(res.fun), completed=bool(np.all(np.isfinite(res.x))),
                converged=bool(res.success), n_eval=n[0], runtime=time.perf_counter()-t0,
                message=str(res.message), history=np.minimum.accumulate(history).tolist(),
                trajectory=trajectory)


def run_powell(fn, x0, bounds, **kw):
    t0 = time.perf_counter()
    objective, callback, n, trajectory, history = _wrapped_solver_trace(fn, x0)
    options = {"maxiter": int(kw.get("maxiter", 300)),
               "xtol": float(kw.get("xtol", 1e-4)),
               "ftol": float(kw.get("ftol", 1e-6)), "disp": False}
    res = minimize(objective, x0=np.asarray(x0, dtype=float), method="Powell",
                   bounds=bounds, callback=callback, options=options)
    trajectory.append(np.asarray(res.x, dtype=float).copy()); history.append(float(res.fun))
    return dict(x=res.x, f=float(res.fun), completed=bool(np.all(np.isfinite(res.x))),
                converged=bool(res.success), n_eval=n[0], runtime=time.perf_counter()-t0,
                message=str(res.message), history=np.minimum.accumulate(history).tolist(),
                trajectory=trajectory)


def run_de(fn, x0, bounds, constraints=None, **kw):
    t0 = time.perf_counter(); n = [0]
    trajectory = [np.asarray(x0, dtype=float).copy()]
    history = [float(fn(x0))]
    n[0] += 1
    def objective(x):
        n[0] += 1
        return float(fn(x))
    def callback(xk, convergence=None):
        point = np.asarray(xk, dtype=float).copy()
        trajectory.append(point)
        value = float(fn(point)); n[0] += 1
        history.append(min(history[-1], value))
        return False
    scipy_constraints = []
    for constraint in (constraints or ()):
        if isinstance(constraint, dict):
            ctype = constraint.get("type", "ineq")
            if ctype == "ineq":
                scipy_constraints.append(NonlinearConstraint(constraint["fun"], 0.0, np.inf))
            elif ctype == "eq":
                scipy_constraints.append(NonlinearConstraint(constraint["fun"], 0.0, 0.0))
            else:
                raise ValueError("unsupported benchmark constraint type %r" % ctype)
        else:
            scipy_constraints.append(constraint)
    res = differential_evolution(
        objective, bounds=bounds, seed=int(kw.get("seed", 7)),
        tol=float(kw.get("tol", 1e-3)), maxiter=int(kw.get("maxiter", 40)),
        popsize=int(kw.get("popsize", 8)), callback=callback,
        polish=False, workers=1, updating="immediate",
        constraints=scipy_constraints)
    trajectory.append(np.asarray(res.x, dtype=float).copy())
    history.append(min(history[-1], float(res.fun)))
    return dict(x=res.x, f=float(res.fun), completed=bool(np.all(np.isfinite(res.x))),
                converged=bool(res.success), n_eval=n[0], runtime=time.perf_counter()-t0,
                message=str(res.message), history=np.minimum.accumulate(history).tolist(),
                trajectory=trajectory)


def run_ga(fn, x0, bounds, pop=24, generations=60, seed=7,
           mutation_fraction=0.08, crossover_rate=0.7, **kw):
    """Small transparent real-coded GA for generic two-dimensional benchmarks."""
    rng = np.random.default_rng(int(seed))
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    span = hi - lo
    t0 = time.perf_counter(); n = 0
    population_size = max(4, int(pop))
    population = rng.uniform(lo, hi, (population_size, len(lo)))
    fitness = np.asarray([fn(ind) for ind in population], dtype=float); n += population_size
    best_i = int(np.argmin(fitness))
    best_x, best_f = population[best_i].copy(), float(fitness[best_i])
    history = [best_f]; trajectory = [np.asarray(x0, dtype=float), best_x.copy()]
    for _ in range(max(1, int(generations))):
        new_population = [best_x.copy()]
        while len(new_population) < population_size:
            idx_a = rng.integers(0, population_size, 3)
            idx_b = rng.integers(0, population_size, 3)
            parent_a = population[idx_a[int(np.argmin(fitness[idx_a]))]]
            parent_b = population[idx_b[int(np.argmin(fitness[idx_b]))]]
            if rng.random() < float(crossover_rate):
                alpha = rng.uniform(0.0, 1.0, len(lo))
                child = alpha * parent_a + (1.0 - alpha) * parent_b
            else:
                child = parent_a.copy()
            mask = rng.random(len(lo)) < 0.2
            child = np.clip(child + mask * rng.normal(
                0.0, float(mutation_fraction) * span, len(lo)), lo, hi)
            new_population.append(child)
        population = np.asarray(new_population)
        fitness = np.asarray([fn(ind) for ind in population], dtype=float); n += population_size
        current_i = int(np.argmin(fitness))
        if float(fitness[current_i]) < best_f:
            best_f = float(fitness[current_i]); best_x = population[current_i].copy()
        history.append(best_f); trajectory.append(best_x.copy())
    tail = np.asarray(history[-min(11, len(history)):], dtype=float)
    scale = max(abs(float(tail[-1])), 1e-12)
    converged = bool(len(tail) >= 6 and (float(np.max(tail)) - float(np.min(tail))) / scale < 1e-6)
    return dict(x=best_x, f=best_f, completed=True, converged=converged,
                n_eval=n, runtime=time.perf_counter()-t0,
                message="Generation budget completed; convergence is a heuristic plateau test, not a global-optimum proof.",
                history=np.minimum.accumulate(np.asarray(history, dtype=float)).tolist(),
                trajectory=trajectory)


def run_bayesian_gp(fn, x0, bounds, n_init=8, n_bayes=24, seed=7,
                    candidate_count=256, **kw):
    """Experimental GP expected-improvement search on a generic bounded function."""
    from scipy.stats import norm
    rng = np.random.default_rng(int(seed))
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    span = np.maximum(hi - lo, 1e-12)
    t0 = time.perf_counter(); n = 0
    count = max(3, int(n_init)); steps = max(1, int(n_bayes))
    X = rng.uniform(lo, hi, (count, len(lo)))
    Y = np.asarray([fn(x) for x in X], dtype=float); n += count
    trajectory = [np.asarray(x0, dtype=float), X[int(np.argmin(Y))].copy()]
    history = [float(np.min(Y))]
    def rbf(A, B, length_scale=0.25):
        An = (A - lo) / span; Bn = (B - lo) / span
        d2 = ((An[:, None, :] - Bn[None, :, :]) ** 2).sum(axis=-1)
        return np.exp(-0.5 * d2 / (length_scale ** 2))
    for _ in range(steps):
        K = rbf(X, X) + 1e-7 * np.eye(len(X))
        candidates = rng.uniform(lo, hi, (max(32, int(candidate_count)), len(lo)))
        Kc = rbf(X, candidates)
        try:
            alpha = np.linalg.solve(K, Y - Y.mean())
            solved = np.linalg.solve(K, Kc)
        except np.linalg.LinAlgError:
            best_i = int(np.argmin(Y))
            return dict(x=X[best_i], f=float(Y[best_i]), completed=False,
                        converged=False, n_eval=n, runtime=time.perf_counter()-t0,
                        message="GP kernel system was numerically singular; the run did not complete successfully.",
                        history=np.minimum.accumulate(np.asarray(history)).tolist(), trajectory=trajectory)
        mu = Kc.T @ alpha + Y.mean()
        variance = np.maximum(1.0 - np.sum(Kc * solved, axis=0), 1e-12)
        sigma = np.sqrt(variance)
        z = (float(np.min(Y)) - mu) / sigma
        ei = (float(np.min(Y)) - mu) * norm.cdf(z) + sigma * norm.pdf(z)
        x_new = candidates[int(np.argmax(ei))]
        y_new = float(fn(x_new)); n += 1
        X = np.vstack([X, x_new]); Y = np.append(Y, y_new)
        trajectory.append(x_new.copy()); history.append(float(np.min(Y)))
    best_i = int(np.argmin(Y))
    return dict(x=X[best_i], f=float(Y[best_i]), completed=True, converged=False,
                n_eval=n, runtime=time.perf_counter()-t0,
                message="Experimental GP-EI fixed budget; completion does not imply convergence.",
                history=np.minimum.accumulate(np.asarray(history, dtype=float)).tolist(),
                trajectory=trajectory)


ALGORITHMS = {
    "L-BFGS-B": run_lbfgsb,
    "SLSQP": run_slsqp,
    "Powell": run_powell,
    "DifferentialEvolution": run_de,
    "GeneticAlgorithm": run_ga,
    "GP-Bayesian (experimental)": run_bayesian_gp,
}


# ----------------------------------------------------------------
# Study types -> relevant algorithms (Part VIII 11.2)
# ----------------------------------------------------------------
STUDY_CATEGORIES: Dict[str, dict] = {
    "single_objective_continuous": {
        "label": "Smooth single-objective optimization",
        "relevant": ["L-BFGS-B", "Powell"],
        "benchmarks": ["sphere", "rosenbrock"],
        "why": "Compare local gradient-based and derivative-free methods on smooth bounded objective functions.",
        "limits": "Local methods may depend on the initial point and do not guarantee a global optimum.",
    },
    "constrained_nonlinear": {
        "label": "Constrained nonlinear optimization",
        "relevant": ["SLSQP"],
        "benchmarks": ["disk"],
        "why": "Study an objective subject to a nonlinear inequality constraint. SLSQP is the default local constrained method; Differential Evolution is available in advanced mode with SciPy's explicit constraint support.",
        "limits": "SLSQP is local; Differential Evolution is stochastic and evaluation-intensive. Constraint satisfaction must still be checked at the returned point.",
    },
    "multimodal_search": {
        "label": "Multimodal objective search",
        "relevant": ["L-BFGS-B", "Powell"],
        "benchmarks": ["himmelblau", "rastrigin"],
        "why": "Compare local search with population and surrogate-based exploratory methods on objectives with multiple local minima.",
        "limits": "The benchmark functions are deterministic; evolutionary and GP methods are stochastic and require seed reporting and repeated trials for statistical claims.",
    },
}

UNIMPLEMENTED_STUDIES = {
    "multi_objective": "A true vector-valued objective and Pareto-front algorithm (for example NSGA-II) are not implemented in the generic benchmark lab.",
    "stochastic_robust": "The current Rastrigin benchmark is deterministic; stochastic/robust objectives and uncertainty distributions are not implemented here.",
    "parameter_estimation": "No calibrated residual dataset or parameter-identification problem is bundled.",
    "sensitivity_analysis": "Use the separate sensitivity module; rank-correlation screening is not a Sobol sensitivity analysis.",
}



def run_benchmark(algorithm: str, benchmark: str,
                  settings: Optional[dict] = None) -> AlgoResult:
    """Run one algorithm on one abstract two-dimensional test function."""
    if algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {algorithm!r}; have {list(ALGORITHMS)}")
    if benchmark not in BENCHMARKS:
        raise ValueError(f"unknown benchmark {benchmark!r}; have {list(BENCHMARKS)}")
    settings = dict(settings or {})
    spec = BENCHMARKS[benchmark]
    if spec.get("constraints") and algorithm not in CONSTRAINT_CAPABLE_ALGORITHMS:
        raise ValueError(
            "%s does not enforce the nonlinear constraint in benchmark %s; "
            "choose SLSQP or Differential Evolution instead." % (algorithm, benchmark))
    x0 = np.asarray(settings.get("x0", spec["x0"]), dtype=float).reshape(-1)
    if x0.size != 2 or not np.all(np.isfinite(x0)):
        raise ValueError("benchmark initial point must contain two finite coordinates")
    raw_bounds = settings.get("bounds", spec["bounds"])
    bounds = [(float(pair[0]), float(pair[1])) for pair in raw_bounds]
    if len(bounds) != x0.size or any(not np.isfinite(a) or not np.isfinite(b) or a >= b for a, b in bounds):
        raise ValueError("benchmark bounds must contain two finite increasing coordinate intervals")
    if any(not (a <= float(v) <= b) for v, (a, b) in zip(x0, bounds)):
        raise ValueError("initial point must lie within the selected benchmark bounds")
    started = time.perf_counter()
    kwargs = dict(settings); kwargs.pop("x0", None); kwargs.pop("bounds", None)
    out = ALGORITHMS[algorithm](spec["fn"], x0, bounds,
                                constraints=spec.get("constraints"), **kwargs)
    out["bounds"] = bounds
    return _record_result(algorithm, benchmark, out, spec, x0, started)


def run_matrix(algorithms: Optional[Sequence[str]] = None,
               benchmarks: Optional[Sequence[str]] = None,
               settings: Optional[dict] = None) -> List[AlgoResult]:
    algos = list(algorithms) if algorithms else list(ALGORITHMS)
    benchs = list(benchmarks) if benchmarks else list(BENCHMARKS)
    results = []
    for algorithm in algos:
        for benchmark in benchs:
            if BENCHMARKS[benchmark].get("constraints") and algorithm not in CONSTRAINT_CAPABLE_ALGORITHMS:
                continue
            results.append(run_benchmark(algorithm, benchmark, settings=settings))
    return results


def summarize(results: Sequence[AlgoResult]) -> "List[dict]":
    return [r.as_row() for r in results]


# ----------------------------------------------------------------
# Selection interface (Part VIII 11.3) + report (11.5)
# ----------------------------------------------------------------
def select_algorithms(study: str, want_global: bool = False,
                      want_constraints: bool = False) -> List[str]:
    """Return registered methods that can be demonstrated for a supported study type."""
    if study not in STUDY_CATEGORIES:
        if study in UNIMPLEMENTED_STUDIES:
            raise ValueError("study %r is not implemented: %s" %
                             (study, UNIMPLEMENTED_STUDIES[study]))
        raise ValueError("unknown study %r; supported: %s" %
                         (study, list(STUDY_CATEGORIES)))
    names = set(STUDY_CATEGORIES[study]["relevant"])
    if want_global:
        if study == "constrained_nonlinear":
            # This wrapper passes the benchmark's nonlinear constraints to
            # SciPy Differential Evolution. GA/GP do not enforce this constraint.
            names.add("DifferentialEvolution")
        else:
            names |= {"DifferentialEvolution", "GeneticAlgorithm", "GP-Bayesian (experimental)"}
    if want_constraints and study == "constrained_nonlinear":
        names.add("SLSQP")
    return [name for name in ALGORITHMS if name in names]


def algorithm_report() -> List[dict]:
    """Educational descriptions of the algorithms actually runnable here."""
    guide = {
        "L-BFGS-B": {
            "family": "Gradient-based local quasi-Newton",
            "what": "Uses gradient information and a limited-memory approximation to curvature to move toward a local minimum while respecting box bounds.",
            "use": "A strong baseline for smooth, bounded functions when gradients are useful.",
            "limits": "Local method; sensitive to initialization and objective smoothness. No general nonlinear constraint support in this wrapper.",
            "diagnostics": "Objective history, search path, function evaluations, runtime and final optimality gap.",
        },
        "SLSQP": {
            "family": "Constrained nonlinear sequential quadratic programming",
            "what": "Builds local quadratic programming approximations to handle a smooth objective with equality or inequality constraints.",
            "use": "The constrained unit-disk example, where a candidate must satisfy a nonlinear inequality.",
            "limits": "Local solver; sensitive to scaling and starting point. Always inspect the feasibility flag.",
            "diagnostics": "Objective history, search path, feasibility and final constraint residual.",
        },
        "Powell": {
            "family": "Derivative-free local direction-set search",
            "what": "Performs line searches along a set of directions without requiring an explicit gradient.",
            "use": "A local comparison when gradient information is unavailable or finite-difference gradients are undesirable.",
            "limits": "Local method and can require many objective evaluations; box bounds only.",
            "diagnostics": "Objective history, search path, function evaluations, runtime and final optimality gap.",
        },
        "DifferentialEvolution": {
            "family": "Population-based evolutionary search",
            "what": "Maintains a population of candidate points and uses mutation, recombination and selection to explore a bounded search region.",
            "use": "Exploratory search on multimodal functions where a local method may settle in one basin. It can also handle the unit-disk nonlinear constraint in this benchmark wrapper.",
            "limits": "Stochastic and evaluation-intensive; a finite run does not prove a global optimum. This wrapper passes the generic benchmark's explicit constraints when the selected problem defines them.",
            "diagnostics": "Best-so-far objective, candidate path, evaluation count, runtime and final optimality gap.",
        },
        "GeneticAlgorithm": {
            "family": "Real-coded evolutionary heuristic",
            "what": "Uses tournament selection, elitism, blend crossover and bounded random mutation to evolve candidate points.",
            "use": "An educational population-based comparison on multimodal functions.",
            "limits": "Stochastic fixed-budget heuristic; completion is not convergence and there is no global optimality proof.",
            "diagnostics": "Best-so-far fitness by generation, population evaluation count, runtime and final optimality gap.",
        },
        "GP-Bayesian (experimental)": {
            "family": "Surrogate-based Bayesian optimization",
            "what": "Fits an experimental Gaussian-process surrogate to previously sampled points and chooses new samples using expected improvement.",
            "use": "A low-dimensional, expensive black-box-function demonstration.",
            "limits": "Experimental compact implementation; kernel and acquisition settings are simplified; not a production Bayesian optimization package.",
            "diagnostics": "Best observed objective by sample, query locations, sample count, runtime and final optimality gap.",
        },
    }
    rows = []
    for name in ALGORITHMS:
        row = {"algorithm": name, "callable": ALGORITHMS[name].__name__,
               "available_on": sorted(
                   key for key, spec in BENCHMARKS.items()
                   if not spec.get("constraints") or name in CONSTRAINT_CAPABLE_ALGORITHMS)}
        row.update(guide[name])
        if name == "GeneticAlgorithm":
            row["completion_note"] = "The generation budget completed. This is NOT proof of convergence or a global optimum; inspect the best-so-far history and repeat with multiple seeds."
        elif name == "GP-Bayesian (experimental)":
            row["completion_note"] = "EXPERIMENTAL implementation with a fixed sampling budget. Completion is not convergence; validate independently and do not treat as a production optimizer."
        else:
            row["completion_note"] = "Convergence uses the numerical solver's exit status; inspect feasibility separately."
        rows.append(row)
    return rows

