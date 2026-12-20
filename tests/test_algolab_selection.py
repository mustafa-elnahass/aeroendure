# -*- coding: utf-8 -*-
"""Tests for the algolab selection interface + report (Part VIII 11.3/11.5)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aeroendure.algolab import (
    ALGORITHMS, BENCHMARKS, STUDY_CATEGORIES,
    select_algorithms, algorithm_report, run_matrix, summarize,
)


class TestSelectionInterface:
    def test_every_study_returns_registered_algorithms(self):
        for study in STUDY_CATEGORIES:
            sel = select_algorithms(study)
            assert sel, study
            assert all(a in ALGORITHMS for a in sel)

    def test_constrained_study_prefers_slsqp(self):
        assert "SLSQP" in select_algorithms("constrained_nonlinear")

    def test_flags_extend_the_recommendation(self):
        base = select_algorithms("single_objective_continuous")
        wide = select_algorithms("single_objective_continuous", want_global=True)
        assert set(base) <= set(wide)
        assert "DifferentialEvolution" in wide
        # SLSQP is not recommended for a benchmark with no nonlinear constraint.
        assert "SLSQP" not in wide
        constrained = select_algorithms("constrained_nonlinear", want_global=True)
        assert set(constrained) == {"SLSQP", "DifferentialEvolution"}

    def test_order_follows_the_registry(self):
        sel = select_algorithms("single_objective_continuous")
        keys = list(ALGORITHMS)
        ranks = [keys.index(a) for a in sel]
        assert ranks == sorted(ranks)

    def test_unknown_study_raises(self):
        with pytest.raises(ValueError):
            select_algorithms("travelling_salesman")


class TestAlgorithmReport:
    def test_report_covers_every_algorithm(self):
        rows = algorithm_report()
        assert [r["algorithm"] for r in rows] == list(ALGORITHMS)

    def test_ga_honesty_note(self):
        ga = [r for r in algorithm_report()
              if "Genetic" in r["algorithm"]][0]
        assert "NOT proof of convergence" in ga["completion_note"]

    def test_gp_experimental_label(self):
        gp = [r for r in algorithm_report() if "GP" in r["algorithm"]][0]
        assert "EXPERIMENTAL" in gp["completion_note"]

    def test_every_row_names_the_benchmarks(self):
        for r in algorithm_report():
            assert set(r["available_on"]) <= set(BENCHMARKS)
            assert r["available_on"]


class TestMatrixStillSeparates:
    def test_matrix_rows_and_flags(self):
        # Keep this contract test deliberately small. The full Cartesian
        # matrix includes stochastic population/GP methods and is an explicit
        # research experiment, not a unit-test default.
        rows = summarize(run_matrix(
            algorithms=["L-BFGS-B", "SLSQP"],
            benchmarks=["sphere", "rosenbrock"],
            settings={"maxiter": 60, "ftol": 1e-7},
        ))
        assert rows
        for r in rows:
            assert {"algorithm", "benchmark", "completed", "converged",
                    "f", "n_evaluations"} <= set(r)


def test_unimplemented_studies_are_not_silently_advertised():
    from aeroendure.algolab import UNIMPLEMENTED_STUDIES
    for study in UNIMPLEMENTED_STUDIES:
        with pytest.raises(ValueError, match="not implemented"):
            select_algorithms(study)


def test_differential_evolution_receives_constrained_benchmark_constraint():
    from aeroendure.algolab import run_benchmark
    result = run_benchmark("DifferentialEvolution", "disk", {
        "maxiter": 60, "popsize": 8, "seed": 11, "tol": 1e-5,
    })
    assert result.completed
    assert result.feasible is True
    assert result.f <= -1.35


def test_unconstrained_methods_cannot_silently_ignore_nonlinear_constraint():
    from aeroendure.algolab import run_benchmark
    for name in ("L-BFGS-B", "Powell", "GeneticAlgorithm", "GP-Bayesian (experimental)"):
        with pytest.raises(ValueError, match="does not enforce the nonlinear constraint"):
            run_benchmark(name, "disk")


def test_benchmark_information_is_complete_for_gui_explanations():
    from aeroendure.algolab import BENCHMARK_INFO
    assert set(BENCHMARK_INFO) == set(BENCHMARKS)
    for key, info in BENCHMARK_INFO.items():
        assert info["label"] and info["expression"] and info["tests"] and info["interpretation"], key
