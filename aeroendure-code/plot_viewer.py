# -*- coding: utf-8 -*-
"""Responsive, scrollable scientific-plot viewer for the Tkinter GUI.

The viewer stores the original raster and supports:
- Fit to window (default; preserves aspect ratio and avoids off-screen plots)
- 100% pixel view with horizontal/vertical scrollbars
- zoom in/out with scrollbars when the image exceeds the viewport
- saving the original, full-resolution PNG

Pillow is an explicit package dependency because Tk's PhotoImage cannot
reliably resize large scientific figures to arbitrary viewport dimensions.
"""
from __future__ import annotations

import io
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Optional

from PIL import Image, ImageTk


class PlotViewer(ttk.Frame):
    """A fit-to-window plot viewer with scrollbars and simple zoom controls."""

    def __init__(self, master, placeholder: str = "No figure rendered yet.", **kwargs):
        super().__init__(master, **kwargs)
        self._original: Optional[Image.Image] = None
        self._original_bytes: Optional[bytes] = None
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._image_item = None
        self._resize_job = None
        self._mode = "fit"
        self._zoom = 1.0
        self._placeholder = placeholder
        self._display_size = (0, 0)
        self._build()

    def _build(self):
        toolbar = ttk.Frame(self)
        toolbar.pack(side="top", fill="x", pady=(0, 4))

        ttk.Button(toolbar, text="Fit to window", command=self.fit).pack(side="left")
        ttk.Button(toolbar, text="100%", command=self.actual_size).pack(side="left", padx=(5, 0))
        ttk.Button(toolbar, text="−", width=3, command=lambda: self.zoom_by(1 / 1.25)).pack(side="left", padx=(10, 0))
        ttk.Button(toolbar, text="+", width=3, command=lambda: self.zoom_by(1.25)).pack(side="left", padx=(3, 0))
        ttk.Button(toolbar, text="Save full-resolution PNG…", command=self.save_image).pack(side="left", padx=(10, 0))

        self.info = ttk.Label(toolbar, text="", anchor="e")
        self.info.pack(side="right", padx=(8, 2))

        body = ttk.Frame(self)
        body.pack(side="top", fill="both", expand=True)
        self.canvas = tk.Canvas(body, background="#f4f6f8", highlightthickness=0,
                                xscrollincrement=24, yscrollincrement=24)
        self.xbar = ttk.Scrollbar(body, orient="horizontal", command=self.canvas.xview)
        self.ybar = ttk.Scrollbar(body, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=self.xbar.set, yscrollcommand=self.ybar.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.ybar.grid(row=0, column=1, sticky="ns")
        self.xbar.grid(row=1, column=0, sticky="ew")
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)

        self._placeholder_item = self.canvas.create_text(
            12, 12, anchor="nw", text=self._placeholder,
            fill="#59636e", font=("TkDefaultFont", 10))
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)
        self.canvas.bind("<Shift-MouseWheel>", self._on_shift_mousewheel)
        self.canvas.bind("<Button-4>", self._on_mousewheel)
        self.canvas.bind("<Button-5>", self._on_mousewheel)

    @property
    def has_image(self) -> bool:
        return self._original is not None

    @property
    def photo(self):
        """Current Tk photo, retained for compatibility with existing callers/tests."""
        return self._photo

    @property
    def _ae_photo(self):
        """Compatibility alias for older GUI smoke tests."""
        return self._photo

    def set_image_bytes(self, data: bytes, name: str = "plot.png") -> None:
        """Load PNG/JPEG bytes and display them using the current view mode."""
        if not data:
            raise ValueError("The supplied plot image is empty.")
        try:
            with Image.open(io.BytesIO(data)) as img:
                img.load()
                self._original = img.convert("RGBA")
        except Exception as exc:
            raise ValueError("Could not read the plot image: %s" % exc) from exc
        self._original_bytes = bytes(data)
        self._image_name = os.path.basename(name) or "plot.png"
        self.canvas.delete(self._placeholder_item)
        self.update_idletasks()
        if self._image_item is None:
            self._image_item = self.canvas.create_image(0, 0, anchor="nw")
        self._mode = "fit"
        self._zoom = 1.0
        self._render()

    def set_image_file(self, path: str) -> None:
        with open(path, "rb") as fh:
            self.set_image_bytes(fh.read(), name=path)

    def clear(self, text: Optional[str] = None) -> None:
        self._original = None
        self._original_bytes = None
        self._photo = None
        self._image_item = None
        self.canvas.delete("all")
        self._placeholder = text or "No figure rendered yet."
        self._placeholder_item = self.canvas.create_text(
            12, 12, anchor="nw", text=self._placeholder,
            fill="#59636e", font=("TkDefaultFont", 10))
        self.canvas.configure(scrollregion=(0, 0, 1, 1))
        self.info.configure(text="")

    def fit(self) -> None:
        self._mode = "fit"
        self._zoom = 1.0
        self._render()

    def actual_size(self) -> None:
        self._mode = "manual"
        self._zoom = 1.0
        self._render()

    def zoom_by(self, factor: float) -> None:
        if self._original is None:
            return
        if self._mode == "fit":
            self._mode = "manual"
            self._zoom = self._fit_scale()
        self._zoom = min(4.0, max(0.10, self._zoom * float(factor)))
        self._render()

    def _fit_scale(self) -> float:
        if self._original is None:
            return 1.0
        vw = max(80, self.canvas.winfo_width() - 8)
        vh = max(80, self.canvas.winfo_height() - 8)
        iw, ih = self._original.size
        # Never upscale in Fit mode; preserve all pixels when the window is large.
        return min(1.0, vw / max(1, iw), vh / max(1, ih))

    def _render(self) -> None:
        if self._original is None:
            return
        if self._mode == "fit":
            scale = self._fit_scale()
        else:
            scale = self._zoom
        ow, oh = self._original.size
        dw = max(1, int(round(ow * scale)))
        dh = max(1, int(round(oh * scale)))
        if (dw, dh) == (ow, oh):
            shown = self._original
        else:
            resampling = getattr(Image, "Resampling", Image).LANCZOS
            shown = self._original.resize((dw, dh), resampling)
        self._photo = ImageTk.PhotoImage(shown, master=self.canvas)
        if self._image_item is None:
            self._image_item = self.canvas.create_image(0, 0, anchor="nw",
                                                        image=self._photo)
        else:
            self.canvas.itemconfigure(self._image_item, image=self._photo)
            self.canvas.coords(self._image_item, 0, 0)
        self._display_size = (dw, dh)
        self.canvas.configure(scrollregion=(0, 0, dw, dh))
        if self._mode == "fit":
            self.canvas.xview_moveto(0)
            self.canvas.yview_moveto(0)
        ow, oh = self._original.size
        self.info.configure(text="%d × %d px  |  view %d × %d px%s" % (
            ow, oh, dw, dh, "  (Fit)" if self._mode == "fit" else
            "  (%.0f%%)" % (100.0 * scale)))

    def _on_canvas_configure(self, _event=None):
        if self._mode != "fit" or self._original is None:
            return
        if self._resize_job is not None:
            try:
                self.after_cancel(self._resize_job)
            except tk.TclError:
                pass
        self._resize_job = self.after_idle(self._render)

    def _on_mousewheel(self, event):
        if getattr(event, "num", None) == 4:
            step = -3
        elif getattr(event, "num", None) == 5:
            step = 3
        else:
            delta = getattr(event, "delta", 0)
            step = -3 if delta > 0 else 3
        self.canvas.yview_scroll(step, "units")
        return "break"

    def _on_shift_mousewheel(self, event):
        delta = getattr(event, "delta", 0)
        self.canvas.xview_scroll(-3 if delta > 0 else 3, "units")
        return "break"

    def save_image(self) -> None:
        if self._original_bytes is None:
            messagebox.showinfo("No figure", "Render a figure before saving it.")
            return
        path = filedialog.asksaveasfilename(
            title="Save full-resolution plot",
            defaultextension=".png",
            initialfile=getattr(self, "_image_name", "aeroendure_plot.png"),
            filetypes=[("PNG image", "*.png"), ("All files", "*.*")])
        if not path:
            return
        with open(path, "wb") as fh:
            fh.write(self._original_bytes)
        messagebox.showinfo("Plot saved", "Full-resolution image saved to:\n%s" % path)
