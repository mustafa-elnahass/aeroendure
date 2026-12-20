# -*- coding: utf-8 -*-
"""End-to-end GUI pipeline test: press Start simulation headlessly and
verify every result surface — profiles figure, table rows, log text,
animation data, and the new Plots-tab session push.

Run under Xvfb:  DISPLAY=:99 python tests/test_gui_e2e.py
"""
import os
import sys
import time
import unittest

import pytest

# Tk is an optional desktop dependency. Keep this module discoverable in
# minimal CI/headless installations, but do not turn an unavailable GUI stack
# into a false failure of the numerical package.
pytest.importorskip("tkinter", reason="GUI tests require Python Tk; run under a Tk/Xvfb environment")

import matplotlib
matplotlib.use("Agg")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


class GuiEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tkinter as tk
        from unittest import mock
        cls._di = mock.patch("tkinter.messagebox.showinfo", lambda *a, **k: "ok")
        cls._di.start()
        cls._de = mock.patch("tkinter.messagebox.showerror", lambda *a, **k: "err")
        cls._de.start()
        cls.root = tk.Tk()
        from aeroendure.gui import AeroEndureGUI
        cls.gui = AeroEndureGUI(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.root.update_idletasks()
        cls.root.destroy()
        cls._di.stop()
        cls._de.stop()

    def test_full_pipeline(self):
        g = self.gui
        # default configuration (turbulent env, loiter, fixed-wing, liion)
        g.run_pipeline()
        deadline = time.time() + 240
        while time.time() < deadline:
            g.root.update()
            if g.last_result is not None:
                break
            time.sleep(0.05)
        self.assertIsNotNone(g.last_result, "pipeline did not finish in 240 s")

        fw, result, _ = g.last_result
        # 1) table filled with the three-metric audit columns
        rows = result.all_rows()
        self.assertGreaterEqual(len(rows), 3)
        for r in rows:
            self.assertIn("saved_vs_baseline_pct", r)
        self.assertGreaterEqual(len(g.tree.get_children()), 3)
        # 2) profiles and optimization diagnostics rendered into responsive viewers
        self.assertIsNotNone(g.fig_photo)
        self.assertTrue(g.optimization_viewer.has_image)
        self.assertGreaterEqual(len(g.optimization_tree.get_children()), 3)
        # 3) log text summarizes the three metrics
        log = g.log.get("1.0", "end")
        self.assertIn("naive", log)
        self.assertIn("duration-matched", log)
        # 4) animation got the result
        self.assertIsNotNone(g.animator)
        # 5) new tabs: session got energy diagnostics + rows + vehicle
        session = g.extra_tabs["data"].session
        self.assertIn("energy_rows", session)
        self.assertIn("vehicle", session)
        if "diag" in session:
            self.assertIn("requested_power_W", session["diag"])
        # 6) Plots tab now offers the run-derived plots
        from aeroendure.visualization import available_plots
        avail = available_plots(list(session.keys()))
        self.assertIn("energy_balance", avail)
        self.assertIn("drag_polar", avail)
        self.assertIn("energy_diagnostics", avail)
        self.assertIn("optimizer_comparison", avail)
        self.assertIn("optimizer_histories", avail)
        # 7) render one run-derived plot through the real registry fn
        g.extra_tabs["plots"].plot_var.set("energy_balance")
        g.extra_tabs["plots"].render()
        self.assertIsNotNone(g.extra_tabs["plots"].plot_display._ae_photo)
        g.extra_tabs["plots"].plot_var.set("optimizer_comparison")
        g.extra_tabs["plots"].render()
        self.assertIsNotNone(g.extra_tabs["plots"].plot_display._ae_photo)
        g.extra_tabs["plots"].plot_var.set("optimizer_histories")
        g.extra_tabs["plots"].render()
        self.assertIsNotNone(g.extra_tabs["plots"].plot_display._ae_photo)


if __name__ == "__main__":
    unittest.main(verbosity=2)
