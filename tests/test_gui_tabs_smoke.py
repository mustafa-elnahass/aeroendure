# -*- coding: utf-8 -*-
"""Headless GUI smoke test: build the window, exercise every new tab.

Run under xvfb:  xvfb-run -a python tests/test_gui_tabs_smoke.py
"""
import os
import sys
import unittest

import pytest

# Tk is optional for the offline numerical package; run this suite under Tk
# plus Xvfb (or a real desktop display) on GUI-capable hosts.
pytest.importorskip("tkinter", reason="GUI tests require Python Tk; run under a Tk/Xvfb environment")

import matplotlib
matplotlib.use("Agg")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from aeroendure.visualization import available_plots

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

DATA = os.path.join(REPO, "examples", "envdata")


class GuiTabsSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tkinter as tk
        # headless run: turn blocking dialogs into log strings
        from unittest import mock
        cls._dialogs = mock.patch("tkinter.messagebox.showinfo", lambda *a, **k: "ok")
        cls._dialogs.start()
        cls._err = mock.patch("tkinter.messagebox.showerror", lambda *a, **k: "err")
        cls._err.start()
        cls.root = tk.Tk()
        from aeroendure.gui import AeroEndureGUI
        cls.gui = AeroEndureGUI(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.root.update_idletasks()
        cls.root.destroy()
        cls._dialogs.stop()
        cls._err.stop()

    def _update(self, n=3):
        for _ in range(n):
            self.root.update()

    def test_01_tabs_exist(self):
        names = [self.gui.nb.tab(i, "text") for i in range(self.gui.nb.index("end"))]
        for want in ("Profiles", "Optimization", "Animation", "Table", "Log",
                     "Data", "Plots", "Monte Carlo", "About", "Paper Reproduction"):
            self.assertIn(want, names, msg="missing tab %r in %r" % (want, names))
        self.assertNotIn("Algorithm Lab", names)
        self.assertNotIn("algolab", self.gui.extra_tabs)
        self.assertIn("repro", self.gui.extra_tabs)

    def test_02_data_tab_load_example(self):
        tab = self.gui.extra_tabs["data"]
        tab.load_example()
        self.assertIsNotNone(tab.record)
        self.assertGreater(tab.record.summary()["n_rows"], 0)
        self.assertIn("lats", tab.session)
        self.assertIn("speed", tab.session)

    def test_03_plots_available_and_render(self):
        tab = self.gui.extra_tabs["plots"]
        tab.session_changed()
        avail = available_plots(list(tab.data_tab.session.keys()))
        self.assertIn("wind_speed_contour", avail)
        self.assertGreater(len(avail), 5)
        # render one plot end-to-end through the real registry fn
        tab.plot_var.set("wind_speed_contour")
        tab.render()
        self.assertIsNotNone(tab.plot_display._ae_photo)
        # The tab may be hidden during rendering; selecting it must trigger a
        # resize and refit rather than leaving the preview at a 1-pixel canvas size.
        self.gui.nb.select(tab.tab)
        self._update(5)
        self.assertGreater(tab.plot_display.canvas.winfo_width(), 100)
        iw, ih = tab.plot_display._display_size
        self.assertLessEqual(iw, tab.plot_display.canvas.winfo_width() + 2)
        self.assertLessEqual(ih, tab.plot_display.canvas.winfo_height() + 2)

    def test_04_use_as_environment_sets_override(self):
        tab = self.gui.extra_tabs["data"]
        tab.use_as_environment()
        from aeroendure.gui_tabs import gui_state
        self.assertIsNotNone(gui_state.get("env_override"))
        expected = float(tab.record.time.min())
        self.assertAlmostEqual(gui_state["env_override"].time_offset_s, expected)
        tab.clear_environment_override()
        self.assertIsNone(gui_state.get("env_override"))

    def test_05_algolab_report_and_selection(self):
        import json
        from aeroendure import algolab
        rows = algolab.algorithm_report()
        self.assertEqual(len(rows), len(algolab.ALGORITHMS))
        names = algolab.select_algorithms("single_objective_continuous")
        self.assertIn("L-BFGS-B", names)

    def test_06_algolab_matrix_small(self):
        from aeroendure import algolab
        results = algolab.run_matrix(algorithms=["L-BFGS-B"],
                                     benchmarks=["sphere"])
        self.assertEqual(len(results), 1)
        row = results[0].as_row()
        self.assertIn("completed", row)

    def test_07_mc_small_run(self):
        tab = self.gui.extra_tabs["mc"]
        # patch to a small run for the smoke test
        tab.n_var.set("3")
        tab.run()
        # wait for the worker to finish (poll the Tk event loop); 3 seeds x 3
        # strategies can take ~60 s on a slow box, so poll up to 150 s
        import time
        deadline = time.time() + 150.0
        while time.time() < deadline:
            self.root.update()
            if str(tab.run_btn.cget("state")) == "normal":
                break
            time.sleep(0.05)
        self.assertEqual(str(tab.run_btn.cget("state")), "normal")
        self.assertIn("done", tab.status.cget("text"))
        # three strategies x three metrics -> at least 3 rows in the table
        self.assertGreaterEqual(len(tab.tree.get_children()), 3)
        self.assertIn("samples", tab.plots_tab.data_tab.session)

    def test_08_algorithm_selector_is_pipeline_connected(self):
        from aeroendure.gui import STUDY_FOCUS_METHODS
        g = self.gui
        g.study_focus_var.set("Energy-minimization methods")
        g._on_study_focus_change()
        # A focus change applies that focus's recommended method set.
        self.assertEqual(set(g._selected_optimizer_ids()), {"lbfgsb", "powell"})
        self.assertEqual(g.optimizer_visible_ids, {"lbfgsb", "powell"})

        # Build the actual pipeline configuration and confirm the UI choices
        # instantiate the corresponding optimizer classes (not just labels).
        _env, _mission, _vehicle, _battery, optimizers, *_rest = g.build_config()
        from aeroendure.optimizer import FullHorizonEnergyOptimizer, PowellSpeedScheduleOptimizer
        self.assertEqual({type(o) for o in optimizers},
                         {FullHorizonEnergyOptimizer, PowellSpeedScheduleOptimizer})

        # Advanced alternatives can be made visible without silently selecting them.
        g.show_advanced_var.set(True)
        g._on_advanced_toggle()
        self.assertEqual(g.optimizer_visible_ids, set(g.optimizer_vars))
        self.assertEqual(set(g._selected_optimizer_ids()), {"lbfgsb", "powell"})
        self.assertIn("Core comparison (recommended)", STUDY_FOCUS_METHODS)

        # Verify every study focus creates the exact pipeline optimizer classes
        # registered for that focus, not merely a visible checkbox list.
        from aeroendure.optimizer import OPTIMIZER_CATALOG
        for focus, method_ids in STUDY_FOCUS_METHODS.items():
            g.study_focus_var.set(focus)
            g._on_study_focus_change()
            self.assertEqual(set(g._selected_optimizer_ids()), set(method_ids))
            config = g.build_config()
            constructed = config[4]
            self.assertEqual({o.name for o in constructed},
                             {OPTIMIZER_CATALOG[k]["class"].name
                              if hasattr(OPTIMIZER_CATALOG[k]["class"], "name")
                              else OPTIMIZER_CATALOG[k]["class"]().name
                              for k in method_ids})

        # Numerical algorithm study is embedded in Module 5, not a popup/tab.
        self.assertTrue(hasattr(g, "algo_study_category_combo"))
        self.assertTrue(hasattr(g, "algo_run_btn"))
        self.assertEqual(g.algo_study_category_var.get(),
                         "Smooth single-objective optimization")
        self.assertIn("Sphere", g.algo_benchmark_explanation.cget("text"))
        # A constrained study exposes SLSQP by default and only reveals the
        # constraint-aware Differential Evolution method in advanced mode.
        g.algo_study_category_var.set("Constrained nonlinear optimization")
        g._on_algo_study_category_change()
        self.assertEqual(g.algo_benchmark_var.get(), "disk")
        self.assertIn("unit disk", g.algo_benchmark_explanation.cget("text").lower())
        self.assertEqual(g._selected_algo_benchmark_methods(), ["SLSQP"])
        g.algo_advanced_var.set(True)
        g._refresh_algo_study_algorithms(reset_selection=False)
        self.assertEqual(str(g.algo_method_widgets["DifferentialEvolution"].winfo_manager()), "grid")
        self.assertEqual(str(g.algo_method_widgets["GeneticAlgorithm"].winfo_manager()), "")
        # Restore the default study before subsequent tests.
        g.algo_study_category_var.set("Smooth single-objective optimization")
        g.algo_advanced_var.set(False)
        g._refresh_algo_study_algorithms(reset_selection=True)
        names = [g.nb.tab(i, "text") for i in range(g.nb.index("end"))]
        self.assertNotIn("Algorithm Lab", names)
        self.assertNotIn("Algo Lab", names)

    def test_09_mission_specific_algorithm_suggestions(self):
        from aeroendure.gui import MISSION_STUDY_GUIDANCE, STUDY_FOCUS_METHODS
        g = self.gui
        expected_missions = {
            "LoiterMission", "ClimbCruiseMission", "DeliveryMission",
            "MappingMission", "SearchRescueMission",
            "PathPlannerMission: RRTStar (P1)",
            "PathPlannerMission: Grid A* (P4)",
            "PathPlannerMission: WA-LPA* (P5)",
        }
        self.assertEqual(set(MISSION_STUDY_GUIDANCE), expected_missions)
        for mission, (focus, explanation) in MISSION_STUDY_GUIDANCE.items():
            g.mission_type.set(mission)
            g._on_mission_change()
            self.assertIn(focus, g.algorithm_recommendation.cget("text"))
            self.assertIn(explanation, g.algorithm_recommendation.cget("text"))
            g.apply_mission_study_suggestion()
            self.assertEqual(g.study_focus_var.get(), focus)
            self.assertEqual(set(g._selected_optimizer_ids()), set(STUDY_FOCUS_METHODS[focus]))
            # The resulting choices must still instantiate actual pipeline methods.
            config = g.build_config()
            self.assertEqual(
                {o.name for o in config[4]},
                {__import__("aeroendure.optimizer", fromlist=["OPTIMIZER_CATALOG"])
                 .OPTIMIZER_CATALOG[k]["class"]().name
                 for k in STUDY_FOCUS_METHODS[focus]},
            )

    def test_10_algorithm_study_runs_in_module5_and_publishes_plots(self):
        import time
        g = self.gui
        g.algo_study_category_var.set("Smooth single-objective optimization")
        g._on_algo_study_category_change()
        g.algo_benchmark_var.set("sphere")
        g._on_algo_benchmark_change()
        for var in g.algo_method_vars.values():
            var.set(False)
        g.algo_method_vars["L-BFGS-B"].set(True)
        g.algo_method_vars["Powell"].set(True)
        g._on_algo_method_change()
        g.run_algorithm_benchmark()
        deadline = time.time() + 20
        while time.time() < deadline and str(g.algo_run_btn.cget("state")) == "disabled":
            self.root.update()
            time.sleep(0.03)
        self.assertEqual(str(g.algo_run_btn.cget("state")), "normal")
        self.assertEqual(len(g.optimization_tree.get_children()), 2)
        self.assertEqual(len(g.optimization_tree["columns"]), 10)
        self.assertNotIn("status", g.optimization_tree["columns"])
        self.assertIn("ALGORITHM STUDY", g.optimization_context_label.cget("text"))
        self.assertIn("not aircraft data", g.optimization_context_label.cget("text"))
        session = g.extra_tabs["data"].session
        self.assertIn("algorithm_benchmark_results", session)
        tab = g.extra_tabs["plots"]
        tab.session_changed()
        available = available_plots(list(tab.data_tab.session.keys()))
        self.assertIn("algorithm_benchmark_history", available)
        self.assertIn("algorithm_benchmark_cost", available)
        self.assertIn("algorithm_benchmark_surface", available)
        tab.plot_var.set("algorithm_benchmark_history")
        tab.render()
        self.assertIsNotNone(tab.plot_display._ae_photo)
        tab.plot_var.set("algorithm_benchmark_cost")
        tab.render()
        self.assertIsNotNone(tab.plot_display._ae_photo)
        names = [g.nb.tab(i, "text") for i in range(g.nb.index("end"))]
        self.assertNotIn("Algorithm Lab", names)
        self.assertNotIn("Algo Lab", names)

    def test_11_about_text(self):
        text = self.gui.extra_tabs["about"]
        # the About tab built a Text widget with version + v2.4 lines
        # (verified by its constructor; here re-check the module version)
        from aeroendure import __version__
        self.assertTrue(__version__.startswith("2.5"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
