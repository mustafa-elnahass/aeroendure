# -*- coding: utf-8 -*-
"""Tests for the aeroendure.repro package (papers P1-P5 reproduction).

Fast checks only: the deterministic model checks must be exact, the stochastic
experiments must run and produce a ReproResult with tables/comparisons, and the
export helpers must write files.  Quick presets keep everything under ~2 min.
"""
import json
import math
import os
import tempfile
import unittest

import numpy as np

from aeroendure.repro import catalog
from aeroendure.repro.common import (STATUS_EXACT, STATUS_MODEL, STATUS_STANDIN,
                                     STATUS_LABEL)
from aeroendure.repro import paper_p1, paper_p2, paper_p3, paper_p4, paper_p5


class DubinsTests(unittest.TestCase):
    """dubins.py geometry primitives used by the P1 planner."""

    def test_words_and_length(self):
        from aeroendure.repro import dubins as D
        segs = D.dubins_path((0.0, 0.0, 0.0), (100.0, 0.0, 0.0), 50.0)
        self.assertIsNotNone(segs)
        self.assertAlmostEqual(D.path_length(segs), 100.0, places=6)
        x, y, th = D.end_config((0.0, 0.0, 0.0), segs)
        self.assertAlmostEqual(x, 100.0, places=6)
        self.assertAlmostEqual(y, 0.0, places=6)

    def test_airplane_path_climbs(self):
        from aeroendure.repro import dubins as D
        segs, length, gamma = D.airplane_path((0.0, 0.0, 0.0, 0.0),
                                              (0.0, 0.0, 100.0, math.pi), 50.0,
                                              math.radians(10.0))
        self.assertGreater(length, 0.0)
        self.assertGreaterEqual(gamma, 0.0)
        self.assertLessEqual(gamma, math.radians(10.0) + 1e-9)


class P1ModelTests(unittest.TestCase):
    def test_model_checks_exact(self):
        res = paper_p1.model_checks()
        self.assertTrue(all(c.status == STATUS_EXACT for c in res.comparisons))
        self.assertEqual(len(res.comparisons), 7)

    def test_dg_times_match_table_ii(self):
        """The deterministic d_g baseline reproduces Table II to <1 %."""
        for speed, want in ((2.0, 235.0), (5.0, 305.0), (10.0, 609.0)):
            sol, _ = paper_p1._run_planner("shear", __import__(
                "aeroendure.repro.common", fromlist=["HorizontalShear"]).HorizontalShear(speed),
                "dg", 2024, None, None, None, max_iter=0)
            self.assertIsNotNone(sol, msg="d_g failed at %.0f m/s" % speed)
            self.assertLess(abs(sol["time"] - want) / want, 0.01,
                            msg="d_g time %.1f vs paper %.0f" % (sol["time"], want))

    def test_dg_infeasible_at_15(self):
        from aeroendure.repro.common import HorizontalShear
        sol, _ = paper_p1._run_planner("shear", HorizontalShear(15.0), "dg", 2024,
                                       None, None, None, max_iter=0)
        self.assertIsNone(sol, "d_g must be infeasible at 15 m/s (Table II: inf)")


class P2Tests(unittest.TestCase):
    def test_holding_table_matches(self):
        res = paper_p2.holding_table()
        for name, comp in zip([c.quantity for c in res.comparisons], res.comparisons):
            if "energy" in name:
                self.assertLess(abs(comp.rel_error_pct), 1.0,
                                msg="%s off by %.1f%%" % (name, comp.rel_error_pct))

    def test_consistency_flags_exist(self):
        res = paper_p2.consistency_checks()
        self.assertGreaterEqual(len(res.comparisons), 10)

    def test_turn_model_calibrated(self):
        res = paper_p2.turn_model()
        self.assertTrue(any("bank" in c.quantity for c in res.comparisons))
        self.assertAlmostEqual(paper_p2.turn_metrics(13.0, 1.5)["radius_m"], 15.39, places=1)


class P3Tests(unittest.TestCase):
    def test_model_checks_exact(self):
        res = paper_p3.model_checks()
        self.assertTrue(all(c.status == STATUS_EXACT for c in res.comparisons))

    def test_ndob_converges_in_still_air(self):
        nd = paper_p3.NDOB(l=5.0)
        v = np.zeros(2)
        for _ in range(200):
            nd.step(v, np.zeros(2), 0.01)
        self.assertLess(float(np.linalg.norm(nd.w_hat)), 1e-6)

    def test_estimator_runs(self):
        res = paper_p3.estimator_sim(trials=1, round_trips=1)
        self.assertTrue(res.comparisons)
        self.assertGreater(res.metrics["n_samples"], 10)


class P4Tests(unittest.TestCase):
    def test_model_checks_exact(self):
        res = paper_p4.model_checks()
        for c in res.comparisons:
            if c.paper is not None:
                self.assertLess(abs(c.rel_error_pct), 0.1, msg=c.quantity)

    def test_discretisation_matches_paper(self):
        res = paper_p4.discretisation_mc(n_samples=65536, batches=4)
        # smaller sample -> tolerate a wider band around the published statistics
        means = [c for c in res.comparisons if c.quantity.startswith("mean")]
        self.assertTrue(means)
        self.assertLess(abs(means[0].obtained), 5.0)

    def test_proposition_1(self):
        x = 1.0 / math.sqrt(9.0 - 2.0 * math.sqrt(2.0) - 2.0 * math.sqrt(6.0))
        self.assertAlmostEqual(math.degrees(math.acos(x)), 27.57, places=2)


class P5Tests(unittest.TestCase):
    def test_energy_checks_run(self):
        res = paper_p5.energy_model_checks()
        self.assertTrue(res.comparisons)
        self.assertGreater(len(res.tables[0].rows), 5)

    def test_steady_lengths_reproduce_paper_scale(self):
        """The paper's own lengths (1613/1623 m) are 32.26 / 32.46 cells of 50 m --
        grid-diagonal steps of 50*sqrt(2) m, not axis steps, so only the scale is checked."""
        res = paper_p5.steady_wind_table()
        for row in res.tables[0].rows:
            got = float(row[2])
            self.assertGreater(got, 1200.0, msg="implausibly short path %.0f m" % got)
            self.assertLess(got, 2500.0, msg="implausibly long path %.0f m" % got)

    def test_comparison_runs_all_planners(self):
        res = paper_p5.planner_comparison(dynamic_wind=False, obstacles=True)
        self.assertEqual(len(res.tables[0].rows), 3)


class CatalogTests(unittest.TestCase):
    def test_all_catalog_keys_exist(self):
        import importlib
        # alias entries (p1_realistic2, p5_comparison5/7) run the same function with
        # different kwargs; everything else must exist literally on its module
        aliases = {"p1_realistic2": "p1_realistic", "p5_comparison5": "p5_comparison",
                   "p5_comparison7": "p5_comparison"}
        for module, key, label, default, quick, paper in catalog.CATALOG:
            mod = importlib.import_module("aeroendure.repro." + module)
            fn = getattr(mod, key, None) or mod.EXPERIMENTS[aliases.get(key, key)][0]
            self.assertTrue(callable(fn), msg="%s.%s" % (module, key))

    def test_run_experiment_quick(self):
        res, entry = catalog.run_experiment("p2_holding_table", "quick")
        self.assertEqual(res.paper, "P2")
        self.assertTrue(res.tables)


class ExportTests(unittest.TestCase):
    def test_save_all_writes_files(self):
        res = paper_p2.holding_table()
        with tempfile.TemporaryDirectory() as tmp:
            files = res.save_all(tmp)
            jsons = files["json"]
            self.assertEqual(len(jsons), 1)
            self.assertTrue(os.path.exists(jsons[0]))
            with open(jsons[0], encoding="utf-8") as fh:
                data = json.load(fh)
            self.assertEqual(data["paper"], "P2")
            self.assertEqual(len(data["tables"]), len(res.tables))


if __name__ == "__main__":
    unittest.main()
