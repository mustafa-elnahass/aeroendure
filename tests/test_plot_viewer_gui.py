"""Tk GUI regression tests for responsive plot rendering.

Run under a display server, for example:
    xvfb-run -a python -m pytest tests/test_plot_viewer_gui.py -q
"""
import io
import os
import sys
import unittest

import pytest

# The viewer requires Tk and a display server; it is not a numerical-package
# dependency and should be skipped rather than fail in headless CI.
pytest.importorskip("tkinter", reason="GUI tests require Python Tk; run under a Tk/Xvfb environment")

from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


class PlotViewerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tkinter as tk
        cls.root = tk.Tk()
        cls.root.geometry("820x560")
        from aeroendure.plot_viewer import PlotViewer
        cls.viewer = PlotViewer(cls.root, placeholder="test placeholder")
        cls.viewer.pack(fill="both", expand=True)
        cls.root.update_idletasks()

    @classmethod
    def tearDownClass(cls):
        cls.root.destroy()

    def _png_bytes(self, size=(2400, 1600)):
        image = Image.new("RGB", size, "white")
        # Add visible non-white content so the renderer has a meaningful image.
        for x in range(100, size[0] - 100, 40):
            for y in range(100, size[1] - 100, 40):
                image.putpixel((x, y), (20, 70, 120))
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return buf.getvalue()

    def test_fit_mode_scales_image_inside_viewport(self):
        self.viewer.set_image_bytes(self._png_bytes())
        self.root.update_idletasks()
        self.root.update()
        width, height = self.viewer._display_size
        viewport_w = self.viewer.canvas.winfo_width()
        viewport_h = self.viewer.canvas.winfo_height()
        self.assertLessEqual(width, viewport_w)
        self.assertLessEqual(height, viewport_h)
        self.assertTrue(self.viewer.has_image)
        self.assertIsNotNone(self.viewer.photo)

    def test_actual_size_exposes_scroll_region(self):
        self.viewer.set_image_bytes(self._png_bytes())
        self.viewer.actual_size()
        self.root.update_idletasks()
        self.root.update()
        self.assertEqual(self.viewer._display_size, (2400, 1600))
        region = tuple(map(float, self.viewer.canvas.cget("scrollregion").split()))
        self.assertGreaterEqual(region[2], 2400)
        self.assertGreaterEqual(region[3], 1600)

    def test_zoom_and_fit_controls_change_display_size(self):
        self.viewer.set_image_bytes(self._png_bytes())
        self.viewer.fit()
        self.root.update_idletasks()
        fit_size = self.viewer._display_size
        self.viewer.actual_size()
        self.viewer.zoom_by(1.25)
        self.root.update_idletasks()
        self.assertGreater(self.viewer._display_size[0], 2400)
        self.viewer.fit()
        self.root.update_idletasks()
        self.assertLessEqual(self.viewer._display_size[0], fit_size[0] + 2)
        self.assertLessEqual(self.viewer._display_size[1], fit_size[1] + 2)

    def test_clear_resets_viewer(self):
        self.viewer.set_image_bytes(self._png_bytes((100, 80)))
        self.viewer.clear("cleared")
        self.assertFalse(self.viewer.has_image)
        self.assertIsNone(self.viewer.photo)


if __name__ == "__main__":
    unittest.main(verbosity=2)
