# -*- coding: utf-8 -*-
"""Tests for the Part IV/V visualization additions (v2.4 final)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aeroendure import visualization as V
from aeroendure.envdata import EnvDataRecord, verify_forecast

EX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                  "examples", "envdata")


def _png_ok(path):
    assert os.path.exists(path) and os.path.getsize(path) > 1000
    from PIL import Image
    im = Image.open(path).convert("L")
    h = im.histogram()
    return 1 - h[255] / sum(h)          # non-white ratio


class TestDirectionRose:
    def test_rose_renders_with_content(self, tmp_path):
        rng = np.random.default_rng(3)
        p = str(tmp_path / "rose.png")
        V.plot_direction_rose(rng.uniform(0, 360, 400),
                              rng.uniform(2, 12, 400), p)
        assert _png_ok(p) > 0.02        # not blank

    def test_rose_with_level_annotation(self, tmp_path):
        rng = np.random.default_rng(4)
        p = str(tmp_path / "rose100.png")
        V.plot_direction_rose(rng.uniform(0, 360, 200),
                              rng.uniform(2, 12, 200), p, level_alt=100.0)
        assert _png_ok(p) > 0.02


class TestLevelComparison:
    def test_shared_scale_two_levels(self, tmp_path):
        rng = np.random.default_rng(5)
        recs = [
            {"lats": rng.uniform(39.8, 40.0, 60),
             "lons": rng.uniform(116.3, 116.6, 60),
             "values": rng.uniform(3, 9, 60), "label": "100 m"},
            {"lats": rng.uniform(39.8, 40.0, 60),
             "lons": rng.uniform(116.3, 116.6, 60),
             "values": rng.uniform(6, 14, 60), "label": "500 m"},
        ]
        p = str(tmp_path / "levels.png")
        V.plot_level_comparison(recs, p)
        assert _png_ok(p) > 0.02

    def test_single_record_raises(self, tmp_path):
        with pytest.raises(ValueError):
            V.plot_level_comparison([{"lats": [39.9], "lons": [116.4],
                                      "values": [5.0]}],
                                    str(tmp_path / "x.png"))


class TestCrossSection:
    def test_scatter_section_renders(self, tmp_path):
        rng = np.random.default_rng(6)
        p = str(tmp_path / "xsec.png")
        V.plot_cross_section(rng.uniform(39.8, 40.0, 200),
                             rng.uniform(116.3, 116.6, 200),
                             rng.uniform(50, 900, 200),
                             rng.uniform(2, 15, 200), p)
        assert _png_ok(p) > 0.02


class TestForecastVerificationPlot:
    def test_panels_from_report(self, tmp_path):
        f = EnvDataRecord.from_csv(os.path.join(EX, "forecast_example.csv"))
        r = EnvDataRecord.from_csv(os.path.join(EX, "analysis_example.csv"))
        rep = verify_forecast(f, r)
        # the planted signals are recovered (the guide's self-test)
        assert rep.variable_metrics["wind_speed"]["bias"] == \
            pytest.approx(1.5, rel=1e-4)
        assert rep.direction_mae_deg == pytest.approx(12.0, abs=1e-4)
        p = str(tmp_path / "fverify.png")
        V.plot_forecast_verification(rep, p)
        assert _png_ok(p) > 0.02


class TestEcdf:
    def test_ecdf_with_ci_band(self, tmp_path):
        rng = np.random.default_rng(7)
        p = str(tmp_path / "ecdf.png")
        V.plot_ecdf(rng.normal(10, 3, 200), p,
                    reference={"naive mean": 12.0})
        assert _png_ok(p) > 0.02

    def test_too_few_samples_raises(self, tmp_path):
        with pytest.raises(ValueError):
            V.plot_ecdf([1.0, 2.0], str(tmp_path / "e.png"))


class TestEnergyBalance:
    def test_stacked_bars_render(self, tmp_path):
        rows = [
            {"strategy": "Baseline", "energy_Wh": 10.0,
             "unmet_energy_Wh": 0.0},
            {"strategy": "Primary (L-BFGS-B full horizon)", "energy_Wh": 6.8,
             "unmet_energy_Wh": 0.0},
            {"strategy": "MPC (receding horizon)", "energy_Wh": 6.9,
             "unmet_energy_Wh": 0.25},
        ]
        p = str(tmp_path / "balance.png")
        V.plot_energy_balance(rows, p)
        assert _png_ok(p) > 0.02


class TestExportAll:
    def test_gating_and_formats(self, tmp_path):
        session = {
            "samples": np.random.default_rng(1).normal(10, 2, 50),
            "dirs_deg": np.random.default_rng(2).uniform(0, 360, 100),
            "speeds": np.random.default_rng(3).uniform(1, 10, 100),
        }
        # only plots whose inputs exist are produced
        avail = set(V.available_plots(list(session)))
        self.assertIn = None    # noqa - readability marker
        assert "mc_distributions" in avail
        assert "direction_rose" in avail
        assert "wind_quiver" not in avail            # needs lats/lons/u/v
        out = str(tmp_path / "exports")
        written = V.export_all(out, session, formats=("png",))
        names = {os.path.basename(w) for w in written}
        assert {"mc_distributions.png", "direction_rose.png",
                "ecdf.png", "isa_profiles.png"} <= names

    def test_registry_covers_all_functions(self):
        fns = {id(spec["fn"]) for spec in V.PLOT_REGISTRY.values()}
        assert len(fns) == len(V.PLOT_REGISTRY)      # no duplicate fn
        for key, spec in V.PLOT_REGISTRY.items():
            assert set(spec) == {"category", "fn", "requires"}
            assert callable(spec["fn"])


def test_optimizer_diagnostic_plots_render(tmp_path):
    from aeroendure.visualization import (plot_optimizer_comparison,
                                          plot_optimizer_histories)
    rows = [
        {"strategy": "Baseline", "energy_Wh": 100.0, "time_s": 500.0,
         "valid": True, "physical_feasible": True},
        {"strategy": "L-BFGS-B", "energy_Wh": 92.0, "time_s": 520.0,
         "valid": True, "physical_feasible": True},
        {"strategy": "SLSQP", "energy_Wh": 90.0, "time_s": 530.0,
         "valid": False, "physical_feasible": False},
    ]
    out1 = tmp_path / "optimizer_comparison.png"
    out2 = tmp_path / "optimizer_history.png"
    plot_optimizer_comparison(rows, str(out1))
    plot_optimizer_histories({"L-BFGS-B": [120, 110, 102, 98],
                              "GA": [130, 120, 114, 110]}, str(out2))
    assert out1.exists() and out1.stat().st_size > 1000
    assert out2.exists() and out2.stat().st_size > 1000


def test_algorithm_benchmark_diagnostics_use_one_objective_and_known_gap(tmp_path):
    from aeroendure.algolab import run_benchmark
    from aeroendure.visualization import (plot_algorithm_benchmark_history,
                                          plot_algorithm_benchmark_cost)
    settings = {"maxiter": 80, "popsize": 7, "seed": 11, "tol": 1e-4}
    results = [run_benchmark(name, "himmelblau", settings)
               for name in ("L-BFGS-B", "Powell", "DifferentialEvolution")]
    history_path = tmp_path / "algorithm_history.png"
    cost_path = tmp_path / "algorithm_cost.png"
    plot_algorithm_benchmark_history(results, str(history_path))
    plot_algorithm_benchmark_cost(results, str(cost_path))
    assert _png_ok(str(history_path)) > 0.02
    assert _png_ok(str(cost_path)) > 0.02
    # Cost comparisons must not mix unlike objective functions.
    other = run_benchmark("L-BFGS-B", "sphere", {"maxiter": 30})
    with pytest.raises(ValueError, match="one benchmark"):
        plot_algorithm_benchmark_cost([results[0], other], str(tmp_path / "mixed.png"))
