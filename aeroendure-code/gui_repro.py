# -*- coding: utf-8 -*-
"""Paper Reproduction tab for the AeroEndure GUI.

Surfaces every experiment of the repro package (papers P1-P5): pick an
experiment, pick a preset (quick / default / paper), tweak the key parameters,
run it in a worker thread with progress and cancel, see the obtained-vs-paper
table, the figure, the reproducibility notes, and export JSON / CSV / PNG.

The P1 realistic cases can use the environment loaded in the Data tab (the
"use as environment" checkbox there sets gui_state["env_override"]).
"""
from __future__ import annotations

import os
import queue
import time
import traceback
import tkinter as tk
from tkinter import ttk, filedialog

from aeroendure.gui_tabs import _async, gui_state
from aeroendure.plot_viewer import PlotViewer
from aeroendure.repro import catalog as _catalog

PAPER_TITLES = {
    "paper_p1": "P1 — Energy-Optimized Planning in Non-Uniform Wind Fields (Duan et al. 2024)",
    "paper_p2": "P2 — Light Electric Flying-Wing UAS Energy During Holding (Kierzkowski et al. 2025)",
    "paper_p3": "P3 — Online Wind Mapping for Coupled Path Planning (Torok et al. 2026)",
    "paper_p4": "P4 — Logistics UAV Path Planning under Wind Uncertainty (Li et al. 2026)",
    "paper_p5": "P5 — WA-LPA*: Energy-Aware Path Planning in Dynamic Wind (Lian et al. 2025)",
}


class PaperReproTab:
    def __init__(self, notebook):
        self.tab = ttk.Frame(notebook, padding=6)
        notebook.add(self.tab, text="Paper Reproduction")
        self.result = None
        self._cancel = False
        self._ticks = __import__('queue').Queue()
        self._running = False
        self._build()

    # ---------------------------------------------------------------- build
    def _build(self):
        # row 0: paper + experiment + preset
        row = ttk.Frame(self.tab)
        row.pack(fill="x")
        ttk.Label(row, text="paper").pack(side="left")
        self.paper_var = tk.StringVar(value="paper_p1")
        self.paper_box = ttk.Combobox(row, textvariable=self.paper_var, width=9,
                                      values=list(PAPER_TITLES), state="readonly")
        self.paper_box.pack(side="left", padx=4)
        self.paper_box.bind("<<ComboboxSelected>>", lambda e: self._fill_experiments())
        ttk.Label(row, text="experiment").pack(side="left", padx=(10, 0))
        self.exp_var = tk.StringVar()
        self.exp_box = ttk.Combobox(row, textvariable=self.exp_var, width=26, state="readonly")
        self.exp_box.pack(side="left", padx=4)
        ttk.Label(row, text="preset").pack(side="left", padx=(10, 0))
        self.preset_var = tk.StringVar(value="default")
        ttk.Combobox(row, width=8, state="readonly", values=("quick", "default", "paper"),
                     textvariable=self.preset_var).pack(side="left", padx=4)
        self.use_env_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(row, text="use Data-tab environment (P1 realistic)",
                        variable=self.use_env_var).pack(side="left", padx=(12, 0))
        self.run_btn = ttk.Button(row, text="▶ Run experiment", command=self.run)
        self.run_btn.pack(side="left", padx=(12, 0))
        self.stop_btn = ttk.Button(row, text="■ Cancel", command=self.cancel, state="disabled")
        self.stop_btn.pack(side="left", padx=4)
        self.export_btn = ttk.Button(row, text="⤓ Export…", command=self.export, state="disabled")
        self.export_btn.pack(side="left", padx=4)

        # row 1: parameters (editable overrides) + progress
        row2 = ttk.Frame(self.tab)
        row2.pack(fill="x", pady=(6, 0))
        ttk.Label(row2, text="overrides").pack(side="left")
        self.over_var = tk.StringVar(value="{}")
        self.over_entry = ttk.Entry(row2, textvariable=self.over_var, width=52)
        self.over_entry.pack(side="left", padx=4)
        ttk.Label(row2, text='e.g. {"runs": 2, "max_iter": 4000}').pack(side="left")
        self.progress = ttk.Progressbar(row2, mode="determinate", length=200)
        self.progress.pack(side="left", padx=(14, 0))
        self.status = ttk.Label(row2, text="pick an experiment and press Run")
        self.status.pack(side="left", padx=(10, 0))

        # main area: table (top) + figure + notes (bottom)
        panes = ttk.Panedwindow(self.tab, orient="vertical")
        panes.pack(fill="both", expand=True, pady=(6, 0))
        top = ttk.Frame(panes)
        panes.add(top, weight=3)
        ttk.Label(top, text="obtained vs paper — the experiment's tables").pack(anchor="w")
        cols = [str(i) for i in range(12)]
        self.tree = ttk.Treeview(top, columns=cols, show="headings", height=10)
        self._set_columns(["(run an experiment to populate this table)"])
        self.tree.pack(fill="both", expand=True)
        sb = ttk.Scrollbar(top, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        bottom = ttk.Frame(panes)
        panes.add(bottom, weight=4)
        self.viewer = PlotViewer(bottom, placeholder="The experiment's figure appears here.")
        self.viewer.pack(fill="both", expand=True)
        self.notes = tk.Text(bottom, height=7, wrap="word", font=("TkDefaultFont", 9))
        self.notes.pack(fill="x", pady=(6, 0))
        self._fill_experiments()

    def _set_columns(self, headers):
        for c in self.tree["columns"]:
            self.tree.heading(c, text="")
        need = len(headers)
        for i in range(need):
            c = self.tree["columns"][i]
            self.tree.heading(c, text=headers[i])
            self.tree.column(c, width=max(70, 90 if i else 130), anchor="w",
                             stretch=(i == need - 1))
        for i in range(need, 12):
            self.tree.column(self.tree["columns"][i], width=0, stretch=False)

    # ---------------------------------------------------------------- logic
    def _fill_experiments(self):
        mod = self.paper_var.get()
        exps = _catalog.experiments().get(mod, [])
        self.exp_box["values"] = ["%s — %s" % (e["key"], e["label"]) for e in exps]
        if exps:
            self.exp_box.current(0)
        self.status.config(text="pick an experiment and press Run")

    def _selected(self):
        idx = self.exp_box.current()
        if idx < 0:
            return None
        exps = _catalog.experiments().get(self.paper_var.get(), [])
        return exps[idx]

    def _progress_hook(self):
        def hook(frac, info):
            if self._cancel:
                raise KeyboardInterrupt()
            # queue the tick; the Tk thread drains the queue in _pump()
            self._ticks.put_nowait((frac, info))
        return hook

    def _pump(self):
        """Drain the progress queue on the Tk thread (safe from any worker thread)."""
        while not self._ticks.empty():
            frac, info = self._ticks.get_nowait()
            try:
                self._tick(frac, info)
            except tk.TclError:
                break
        if self._running:
            try:
                self.tab.after(150, self._pump)
            except tk.TclError:
                pass

    def _tick(self, frac, info):
        try:
            self.progress["value"] = 100.0 * float(frac) if frac is not None else 0
            txt = ", ".join("%s %s" % (k, (round(v, 1) if isinstance(v, float) else v))
                            for k, v in (info or {}).items())
            self.status.config(text=txt[:120] or "working…")
        except tk.TclError:
            pass

    def run(self):
        exp = self._selected()
        if exp is None:
            self.status.config(text="select an experiment first")
            return
        try:
            overrides = {}
            txt = self.over_var.get().strip()
            if txt and txt != "{}":
                import json as _json
                parsed = _json.loads(txt)
                if not isinstance(parsed, dict):
                    raise ValueError("overrides must be a JSON object")
                overrides = parsed
        except ValueError as exc:
            self.status.config(text="bad overrides JSON: %s" % exc)
            return
        key, preset = exp["key"], self.preset_var.get()
        self.run_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self._cancel = False
        self._running = True
        with self._ticks.mutex:
            self._ticks.queue.clear()
        self.tab.after(150, self._pump)
        self.progress["value"] = 0
        use_env = self.use_env_var.get() and key.startswith("p1_realistic")
        kwargs = dict(exp["default"] if preset == "default" else
                      exp["quick"] if preset == "quick" else exp["paper"])
        kwargs.update(overrides)
        if use_env:
            env = gui_state.get("env_override")
            if env is None:
                self.status.config(text="no environment selected in the Data tab")
                self.run_btn.config(state="normal")
                self.stop_btn.config(state="disabled")
                return
            from aeroendure.repro.common import EnvironmentWind
            kwargs["wind"] = EnvironmentWind(env)

        def worker2():
            from aeroendure.repro import catalog as cat
            mod = __import__("aeroendure.repro." + exp["module"], fromlist=["x"])
            fn = getattr(mod, key, None) or mod.EXPERIMENTS[key][0]
            if "progress" in fn.__code__.co_varnames[:fn.__code__.co_argcount]:
                kwargs.setdefault("progress", self._progress_hook())
            if "cancel" in fn.__code__.co_varnames[:fn.__code__.co_argcount]:
                kwargs.setdefault("cancel", lambda: self._cancel)
            return fn(**kwargs)

        t0 = time.time()
        self.status.config(text="running %s (%s)…" % (key, preset))

        def done(res):
            self.run_btn.config(state="normal")
            self.stop_btn.config(state="disabled")
            self._running = False
            self.progress["value"] = 100
            if res is None:
                self.status.config(text="no result returned")
                return
            self.result = res
            self._render(res)
            self.export_btn.config(state="normal")
            self.status.config(text="done in %.1f s — %s" % (time.time() - t0, res.title))

        _async(self.tab, worker2, done, "running %s" % key, self.status)

    def cancel(self):
        self._cancel = True
        self.status.config(text="cancelling…")

    def _render(self, res):
        # first table of the result (the primary obtained-vs-paper table)
        self.tree.delete(*self.tree.get_children())
        if res.tables:
            t = res.tables[0]
            headers = [h for h in t.columns]
            self._set_columns(headers)
            for row in t.rows:
                vals = ["" if v is None else str(v) for v in row]
                vals += [""] * (len(headers) - len(vals))
                self.tree.insert("", "end", values=vals[:len(headers)])
        fig_bytes = None
        try:
            fig_bytes = res.figure_png_bytes(0)
        except Exception:
            fig_bytes = None
        if fig_bytes:
            self.viewer.set_image_bytes(fig_bytes, name=res.experiment + ".png")
        self.notes.delete("1.0", "end")
        from aeroendure.repro.common import STATUS_LABEL
        head = "%s\nstatus: %s | runtime %.1f s | seed %d\n\n" % (
            res.title, STATUS_LABEL.get(res.status, res.status), res.runtime_s, res.seed)
        self.notes.insert("1.0", head + "\n".join("• " + n for n in res.notes))

    def export(self):
        if self.result is None:
            return
        out = filedialog.askdirectory(title="export JSON / CSV / PNG to…",
                                      initialdir=os.path.expanduser("~"))
        if not out:
            return
        files = self.result.save_all(out)
        n = sum(len(v) for v in files.values())
        self.status.config(text="exported %d files to %s" % (n, out))
