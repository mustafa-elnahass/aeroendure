# -*- coding: utf-8 -*-
"""
AeroEndure GUI — data / analysis tabs (v2.4)
============================================

The supporting panels added to the GUI so every v2.4 subsystem is reachable
from the window (this is the file that answers "I cannot see any of the
new features in the GUI"):

  Data tab         load an environmental dataset (CSV / supported NetCDF) with the
                   real envdata loader, see provenance / bounds / missing
                   counts, use it as the pipeline environment, verify a
                   forecast against a reference, run the credential
                   scanner, and build the session dict for the Plots tab.
  Plots tab        the 23-plot visualization registry with live input
                   gating: only plots whose required inputs exist are
                   selectable; render any plot into the tab, or export
                   all available plots (png/pdf/svg).
  Module 5        select actual pipeline optimizer techniques, inspect plain-
                   language explanations, configure method-specific settings,
                   and view diagnostics through Optimization / Profiles / Plots.
  Monte Carlo      N-seed Monte-Carlo protocol with the three saving
                   metrics and validity flags, live progress, per-strategy
                   summary and the saved-% distribution figure.
  About            version, what v2.4 changed, optional integrations —
                   so the audit fixes are visible, not hidden.

Supporting tabs write into the real modules (envdata / visualization /
monte_carlo). Pipeline optimizers are selected in Module 5 in gui.py; this module handles
supporting data, visualization, Monte Carlo and About tabs. GUI work runs in
worker threads and only touches Tk widgets from the main thread.
"""

import io
import os
import threading
import traceback

import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from aeroendure import envdata
from aeroendure.envdata import (EnvDataRecord, EnvDataEnvironment,
                                 verify_forecast, scan_for_credentials)
from aeroendure.visualization import PLOT_REGISTRY, available_plots, export_all
from aeroendure import monte_carlo as mc_mod
from aeroendure import registry as reg
from aeroendure import __version__
from aeroendure.plot_viewer import PlotViewer

# ----------------------------------------------------------------
# small shared helpers
# ----------------------------------------------------------------
gui_state = {"env_override": None}   # Data tab "use as environment"


def _monospace(parent, text="", height=14):
    """Read-only scrollable text widget; returns the Text instance."""
    frame = ttk.Frame(parent)
    txt = tk.Text(frame, wrap="none", font=("Courier", 9), state="disabled",
                  height=height)
    ys = ttk.Scrollbar(frame, orient="vertical", command=txt.yview)
    txt.configure(yscrollcommand=ys.set)
    txt.pack(side="left", fill="both", expand=True)
    ys.pack(side="right", fill="y")
    frame.pack(fill="both", expand=True)
    if text:
        _set_text(txt, text)
    return txt


def _set_text(widget, text):
    widget.config(state="normal")
    widget.delete("1.0", "end")
    widget.insert("end", str(text))
    widget.config(state="disabled")


def _show_tb(tb):
    top = tk.Toplevel()
    top.title("Error detail")
    top.geometry("760x380")
    _monospace(top, tb, height=18)


def _async(tab, worker, on_done, caption, status=None):
    """worker() runs in a thread; on_done(result) runs on the Tk thread."""
    box = []

    def wrap():
        try:
            box.append(("ok", worker()))
        except Exception as exc:
            box.append(("error", exc, traceback.format_exc()))

    th = threading.Thread(target=wrap, daemon=True)
    th.start()

    def poll():
        if status is not None:
            status.config(text=caption + "…")
        if th.is_alive():
            tab.after(150, poll)
        else:
            msg = box[0]
            if msg[0] == "error":
                _show_tb(msg[2])
                if status is not None:
                    status.config(text="Failed — " + caption)
            else:
                on_done(msg[1])
    poll()


# ================================================================
# DATA TAB — envdata loading, summary, forecast verification
# ================================================================
class DataTab:
    def __init__(self, notebook):
        self.tab = ttk.Frame(notebook, padding=6)
        notebook.add(self.tab, text="Data")
        self.record = None          # EnvDataRecord currently loaded
        self.session = {}           # plot-input session (also fed by results)
        self._build()
        self._find_example()

    # ---------------- UI ----------------
    def _build(self):
        top = ttk.Frame(self.tab)
        top.pack(fill="x")
        ttk.Button(top, text="📂 Load dataset (CSV / NetCDF)…",
                   command=self.load_dataset).pack(side="left")
        ttk.Button(top, text="🧪 Load bundled example",
                   command=self.load_example).pack(side="left", padx=(8, 0))
        ttk.Button(top, text="⚡ Use as environment",
                   command=self.use_as_environment).pack(side="left", padx=(8, 0))
        ttk.Button(top, text="Clear environment override",
                   command=self.clear_environment_override).pack(side="left", padx=(8, 0))
        ttk.Button(top, text="🔬 Verify forecast…",
                   command=self.verify).pack(side="left", padx=(8, 0))
        ttk.Button(top, text="🔍 Credential scan…",
                   command=self.scan_creds).pack(side="left", padx=(8, 0))
        self.load_lbl = ttk.Label(top, text="no dataset loaded", foreground="#555")
        self.load_lbl.pack(side="left", padx=(12, 0))
        time_row = ttk.Frame(self.tab)
        time_row.pack(fill="x", pady=(6, 0))
        ttk.Label(time_row, text="Mission start time offset (s):").pack(side="left")
        self.time_offset_var = tk.StringVar(value="auto")
        ttk.Entry(time_row, textvariable=self.time_offset_var, width=20).pack(
            side="left", padx=(6, 8))
        ttk.Label(time_row, text="auto = first finite dataset time; enter a number to override").pack(side="left")
        interp_row = ttk.Frame(self.tab)
        interp_row.pack(fill="x", pady=(6, 0))
        ttk.Label(interp_row, text="Interpolation:").pack(side="left")
        self.interpolation_var = tk.StringVar(value="auto")
        ttk.Combobox(interp_row, textvariable=self.interpolation_var,
                     values=("auto", "multilinear", "idw", "nearest", "time", "vertical"),
                     state="readonly", width=16).pack(side="left", padx=(6, 8))
        ttk.Label(interp_row, text="auto selects from dataset structure; advanced users can override").pack(side="left")
        self.env_status = ttk.Label(self.tab, text="No environmental dataset is active in the simulation pipeline.",
                                    foreground="#555")
        self.env_status.pack(anchor="w", pady=(3, 0))
        ttk.Label(self.tab, text="Dataset summary (envdata.EnvDataRecord.summary())"
                 ).pack(anchor="w", pady=(8, 0))
        self.summary_txt = _monospace(self.tab, height=12)

    def _find_example(self):
        pkg_dir = os.path.dirname(os.path.abspath(__file__))
        for cand in (os.path.join(pkg_dir, "..", "examples", "envdata",
                                  "small_point_table.csv"),
                     os.path.join(pkg_dir, "examples", "envdata",
                                  "small_point_table.csv")):
            if os.path.exists(cand):
                self.example_path = os.path.normpath(cand)
                self.load_lbl.config(text="no dataset loaded — bundled example: "
                                           + self.example_path)
                return
        self.example_path = None

    # ---------------- actions ----------------
    def load_dataset(self):
        path = filedialog.askopenfilename(
            title="Environmental dataset",
            filetypes=[("AeroEndure data", ".csv .nc .nc3 .nc4 .grib .grb"),
                       ("CSV", ".csv"), ("NetCDF", ".nc .nc3 .nc4"),
                       ("all files", ".*")])
        if not path:
            return
        try:
            rec = EnvDataRecord.load(path)
        except Exception as exc:
            messagebox.showerror("Load failed", str(exc))
            return
        self.record = rec
        self._after_load(path)

    def load_example(self):
        if not self.example_path:
            messagebox.showinfo("No examples",
                                "Bundled examples not found in this install.")
            return
        try:
            rec = EnvDataRecord.load(self.example_path)
        except Exception as exc:
            messagebox.showerror("Load failed", str(exc))
            return
        self.record = rec
        self._after_load(self.example_path)

    def _after_load(self, path):
        import json
        info = self.record.summary()
        _set_text(self.summary_txt, "file: " + path + "\n\n" +
                  json.dumps(info, indent=2, default=str))
        self.load_lbl.config(text=os.path.basename(path) + " — " +
                             str(info.get("n_rows", "?")) + " rows")
        self._rebuild_session()

    # ---------------- session for the plots tab ----------------
    def _rebuild_session(self, report=None):
        """(Re)fill the plot-input session from the loaded record."""
        s = {}
        rec = self.record
        if rec is not None:
            speed = np.sqrt(rec.u**2 + rec.v**2)
            dirs = np.degrees(np.arctan2(-rec.u, -rec.v)) % 360
            s.update({"lats": rec.lat, "lons": rec.lon, "speed": speed,
                      "u": rec.u, "v": rec.v, "alt": rec.alt,
                      "times": rec.time,
                      "value": speed, "alts": rec.alt, "values": speed,
                      "dirs_deg": dirs, "speeds": speed, "records": [rec]})
        if report is not None:
            s["report"] = report
        self.session = s

    def add_result_session(self, extra):
        """Merge inputs from a finished simulation (called by gui.py)."""
        self.session.update(extra)

    # ---------------- use as environment ----------------
    def use_as_environment(self):
        if self.record is None:
            messagebox.showinfo("No dataset", "Load a dataset first.")
            return
        try:
            raw_offset = self.time_offset_var.get().strip()
            if raw_offset.lower() in ("", "auto"):
                finite_times = self.record.time[np.isfinite(self.record.time)]
                offset = float(np.min(finite_times)) if finite_times.size else 0.0
            else:
                offset = float(raw_offset)
                if not np.isfinite(offset):
                    raise ValueError("mission start time offset must be finite")
            requested_method = self.interpolation_var.get().strip().lower()
            env = EnvDataEnvironment(self.record, method=requested_method,
                                     time_offset_s=offset)
        except Exception as exc:
            messagebox.showerror("Environment error", str(exc))
            return
        gui_state["env_override"] = env
        n_rows = len(self.record.time)
        self.env_status.config(
            text=("ACTIVE: %s interpolation (%s); time_offset_s=%.3f. "
                  "Loaded dataset overrides Module 1 for subsequent runs. "
                  "Clear environment override to return to the selected synthetic model." %
                  (env.method, env.method_reason, offset)),
            foreground="#176b3a")
        messagebox.showinfo(
            "Environment set",
            "The loaded dataset (%d rows) is now the environment for simulation runs.\n"
            "Interpolation: %s (%s).\n"
            "Mission t=0 maps to dataset time %.3f s.\n"
            "Use Clear environment override to return to the Module 1 selection.\n"
            "Check extrapolation diagnostics after a run." %
            (n_rows, env.method, env.method_reason, offset))

    def clear_environment_override(self):
        gui_state["env_override"] = None
        self.env_status.config(
            text="No environmental dataset is active; Module 1 selection will be used.",
            foreground="#555")

    # ---------------- forecast verification ----------------
    def verify(self):
        if self.record is None:
            messagebox.showinfo("No dataset",
                                "Load the REFERENCE (observed) dataset first.")
            return
        ref_path = filedialog.askopenfilename(
            title="FORECAST dataset to verify",
            filetypes=[("AeroEndure data", ".csv .nc"), ("all files", ".*")])
        if not ref_path:
            return
        try:
            forecast = EnvDataRecord.load(ref_path)
            report = verify_forecast(forecast=forecast, reference=self.record)
        except Exception as exc:
            messagebox.showerror("Verification failed", str(exc))
            return
        import json
        d = report.to_dict()
        by_lead = d.pop("by_lead_time", [])
        d.pop("variable_metrics", None)
        txt = ["FORECAST VERIFICATION (envdata.verify_forecast)",
               "note: " + str(d.pop("note", "")),
               "pairs matched: %d   unmatched forecast/reference: %d / %d"
               % (d.pop("n_pairs"), d.pop("n_unmatched_forecast"),
                  d.pop("n_unmatched_reference")),
               "vector RMSE: %.3f m/s   direction MAE: %.2f deg (n=%d)"
               % (d.pop("vector_rmse_ms"), d.pop("direction_mae_deg"),
                  d.pop("n_direction_pairs"))]
        for k, v in sorted(d.items()):
            txt.append("%-28s %s" % (k, v))
        if by_lead:
            txt.append("\nby lead time (first 10):")
            for row in by_lead[:10]:
                txt.append("  " + json.dumps(row, default=str))
        _set_text(self.summary_txt, "\n".join(txt))
        # keep the verification report in the session for its plot
        s = dict(self.session)
        s["report"] = report
        s["times"], s["forecast"], s["reference"] = \
            forecast.time, forecast.u, self.record.u
        self.session = s

    # ---------------- credential scanner ----------------
    def scan_creds(self):
        root = filedialog.askdirectory(title="Directory to scan for secrets")
        if not root:
            return
        findings = scan_for_credentials(root)
        lines = ["CREDENTIAL SCAN of %s" % root,
                 "findings: %d%s" % (len(findings),
                                     "  (clean — the test suite asserts this)"
                                     if not findings else ""),
                 ""]
        for f in findings[:60]:
            lines.append("%s:%d  [%s]  %s" % (f["file"], f["line"],
                                              f["kind"], f["excerpt"]))
        _set_text(self.summary_txt, "\n".join(lines))


# ================================================================
# PLOTS TAB — the 23-plot registry with live gating
# ================================================================
class PlotsTab:
    def __init__(self, notebook, data_tab):
        self.data_tab = data_tab
        self.tab = ttk.Frame(notebook, padding=6)
        notebook.add(self.tab, text="Plots")
        self._build()
        self._refresh()

    def _build(self):
        top = ttk.Frame(self.tab)
        top.pack(fill="x")
        ttk.Label(top, text="Registry plot:").pack(side="left")
        self.plot_var = tk.StringVar(value="")
        self.combo = ttk.Combobox(top, state="readonly", width=28,
                                  textvariable=self.plot_var)
        self.combo.pack(side="left", padx=6)
        self.combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh())
        ttk.Button(top, text="Render", command=self.render).pack(side="left")
        ttk.Button(top, text="Export all available",
                   command=self.export_all).pack(side="left", padx=(8, 0))
        self.avail_lbl = ttk.Label(top, foreground="#555")
        self.avail_lbl.pack(side="left", padx=(12, 0))
        self.plot_display = PlotViewer(
            self.tab,
            placeholder=("Load a dataset in the Data tab or run a simulation.\n"
                         "Available plots will appear in the selector above."))
        self.plot_display.pack(fill="both", expand=True)

    def _refresh(self):
        session = self.data_tab.session
        avail = available_plots(list(session.keys()))
        self.combo["values"] = avail if avail else ["(no plot inputs yet)"]
        if not avail:
            self.plot_var.set("(no plot inputs yet)")
        elif self.plot_var.get() not in avail:
            self.plot_var.set(avail[0])
        self.avail_lbl.config(
            text="%d / %d plots available" % (len(avail), len(PLOT_REGISTRY)))

    def render(self):
        key = self.plot_var.get()
        if key not in PLOT_REGISTRY:
            messagebox.showinfo("Pick a plot",
                                "Choose a plot from the list first "
                                "(load data or run a simulation).")
            return
        session = self.data_tab.session
        spec = PLOT_REGISTRY[key]
        args = [session[r] for r in spec["requires"]]
        import tempfile
        out = os.path.join(tempfile.gettempdir(), "aeroendure_plot.png")
        try:
            spec["fn"](*args, out)
        except Exception as exc:
            messagebox.showerror("Plot failed",
                                  "%s: %s" % (type(exc).__name__, exc))
            return
        try:
            self.plot_display.set_image_file(out)
        except Exception as exc:
            messagebox.showerror("Plot display failed", str(exc))

    def export_all(self):
        out_dir = filedialog.askdirectory(title="Export plots into folder")
        if not out_dir:
            return
        session = self.data_tab.session
        if not session:
            messagebox.showinfo("No inputs",
                                "Load a dataset or run a simulation first.")
            return
        written = export_all(out_dir, session)
        messagebox.showinfo(
            "Export done", "%d files written to\n%s" % (len(written), out_dir))

    def session_changed(self):
        self._refresh()


# ================================================================
# GENERIC ALGORITHM BENCHMARK DIALOG (launched from Module 5)
# ================================================================
# MONTE CARLO TAB
# ================================================================
class MonteCarloTab:
    def __init__(self, notebook, plots_tab):
        self.plots_tab = plots_tab
        self.tab = ttk.Frame(notebook, padding=6)
        notebook.add(self.tab, text="Monte Carlo")
        self._build()

    def _build(self):
        row = ttk.Frame(self.tab)
        row.pack(fill="x")
        ttk.Label(row, text="seeds").pack(side="left")
        self.n_var = tk.StringVar(value="100")
        ttk.Entry(row, textvariable=self.n_var, width=6).pack(side="left", padx=4)
        ttk.Label(row, text="wind (m/s)").pack(side="left", padx=(10, 0))
        self.wind_var = tk.StringVar(value="8")
        ttk.Entry(row, textvariable=self.wind_var, width=6).pack(side="left", padx=4)
        ttk.Label(row, text="vehicle").pack(side="left", padx=(10, 0))
        self.vehicle_var = tk.StringVar(value="fixedwing")
        ttk.Combobox(row, values=["fixedwing", "multirotor"], width=10,
                     textvariable=self.vehicle_var, state="readonly").pack(
                         side="left", padx=4)
        ttk.Label(row, text="battery").pack(side="left", padx=(10, 0))
        self.battery_var = tk.StringVar(value="liion")
        ttk.Combobox(row, values=["liion", "ocv"], width=7,
                     textvariable=self.battery_var, state="readonly").pack(
                         side="left", padx=4)
        self.run_btn = ttk.Button(row, text="▶ Run Monte Carlo",
                                  command=self.run)
        self.run_btn.pack(side="left", padx=(10, 0))
        self.progress = ttk.Progressbar(row, mode="determinate", length=160)
        self.progress.pack(side="left", padx=(10, 0))
        self.status = ttk.Label(row, text="the protocol behind the paper's MC table")
        self.status.pack(side="left", padx=(10, 0))

        ttk.Label(self.tab, text="Per-strategy summary — the three saving "
                 "metrics (valid rows only)").pack(anchor="w", pady=(6, 2))
        cols = ("strategy", "metric", "n", "mean", "std", "p5", "p50", "p95",
                "valid%")
        self.tree = ttk.Treeview(self.tab, columns=cols, show="headings", height=9)
        for c, w in zip(cols, (170, 90, 45, 62, 62, 62, 62, 62, 60)):
            self.tree.heading(c, text=c)
            self.tree.column(c, width=w, anchor="e" if c != "strategy" else "w")
        self.tree.pack(fill="x")
        self.fig_lbl = PlotViewer(
            self.tab,
            placeholder="Run the Monte Carlo experiment to view its distribution.")
        self.fig_lbl.pack(fill="both", expand=True, pady=(6, 0))

    def run(self):
        try:
            n = int(self.n_var.get()); n = max(1, min(n, 2000))
            wind = float(self.wind_var.get())
        except ValueError:
            messagebox.showerror("Invalid input", "seeds / wind must be numbers")
            return
        vehicle = self.vehicle_var.get()
        battery = self.battery_var.get()
        self.run_btn.config(state="disabled")
        self.status.config(text="running 0/%d seeds…" % n)
        self.progress.config(maximum=n, value=0)
        ticks = []                                # progress ticks from worker

        def worker():
            rows = []
            for i, seed in enumerate(range(1000, 1000 + n)):
                rows.extend(mc_mod.run_one(seed, wind, vehicle=vehicle,
                                            battery=battery))
                ticks.append(i + 1)
            return rows

        def on_tick(k):
            self.progress.config(value=k)
            self.status.config(text="running %d/%d seeds…" % (k, n))

        def done(rows):
            self._fill_summary(rows)
            self._dist_figure(rows)
            self.plots_tab.data_tab.session["samples"] = \
                np.array([r["saved_pct"] for r in rows], dtype=float)
            self.plots_tab.session_changed()
            self.run_btn.config(state="normal")
            self.status.config(text="done — %d seeds (%d strategy rows)"
                               % (n, len(rows)))

        _async_ticks(self.tab, worker, done, ticks, on_tick)

    def _fill_summary(self, rows):
        import pandas as pd
        df = pd.DataFrame(rows)
        self._mc_df = df
        self.tree.delete(*self.tree.get_children())
        metrics = (("saved_pct", "naive"),
                   ("saved_vs_stallaware_pct", "vs-rule"),
                   ("saved_vs_stallaware_tm_pct", "duration-m"))
        for strat, grp in df.groupby("strategy"):
            if strat == "Baseline":
                continue
            for col, label in metrics:
                vals = grp[col].dropna().to_numpy(dtype=float)
                if not len(vals):
                    self.tree.insert("", "end", values=(strat, label, 0,
                                                         "—", "—", "—", "—",
                                                         "—", "0%"))
                    continue
                self.tree.insert("", "end", values=(
                    strat, label, len(vals), f"{vals.mean():.2f}",
                    f"{vals.std():.2f}", f"{np.percentile(vals, 5):.2f}",
                    f"{np.percentile(vals, 50):.2f}",
                    f"{np.percentile(vals, 95):.2f}",
                    f"{100 * len(vals) / max(1, len(grp)):.0f}%"))

    def _dist_figure(self, rows):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=110)
        plotted = 0
        for strat in dict.fromkeys([r["strategy"] for r in rows]):
            if strat == "Baseline":
                continue
            vals = [r["saved_pct"] for r in rows
                    if r["strategy"] == strat and
                    np.isfinite(r["saved_pct"])]
            if len(vals) > 1:
                ax.hist(vals, bins=min(40, max(10, len(vals) // 4)),
                        alpha=0.55, label=strat.split("(")[0].strip())
                plotted += 1
        ax.set_xlabel("naive saved (%)")
        ax.set_ylabel("runs")
        ax.set_title("Monte Carlo — naive saved-% distribution (valid rows)")
        if plotted:
            ax.legend(fontsize=8)
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        self.fig_lbl.set_image_bytes(buf.getvalue(), name="monte_carlo_saved_distribution.png")


def _async_ticks(tab, worker, on_done, ticks, on_tick):
    """_async with a progress callback driven by the worker's tick list."""
    box = []

    def wrap():
        try:
            box.append(("ok", worker()))
        except Exception as exc:
            box.append(("error", exc, traceback.format_exc()))

    th = threading.Thread(target=wrap, daemon=True)
    th.start()

    def poll():
        if ticks:
            on_tick(ticks[-1])
        if th.is_alive():
            tab.after(200, poll)
        else:
            if box and box[0][0] == "ok":
                on_done(box[0][1])
            elif box:
                _show_tb(box[0][2])
    poll()


# ================================================================
# ABOUT TAB — make the v2.4 fixes VISIBLE
# ================================================================
class AboutTab:
    def __init__(self, notebook):
        self.tab = ttk.Frame(notebook, padding=10)
        notebook.add(self.tab, text="About")
        try:
            integrations = reg.available_integrations()
        except Exception:
            integrations = {}
        lines = [
            "AeroEndure %s — UAV energy/endurance framework" % __version__,
            "",
            "Tabs: Simulate | Animation | Profiles | Optimization | Table | Log || "
            "Data | Plots | Monte Carlo | Paper Reproduction | About",
            "",
            "What this release exposes in the GUI:",
            "  • Data tab — envdata loader (CSV/NetCDF), provenance summary,",
            "    use-as-environment, forecast verification, credential scanner",
            "  • Plots tab — 23-plot registry with input gating and a responsive",
            "    viewer (Fit, 100%, zoom, scrollbars, full-resolution PNG save)",
            "  • Profiles and Monte Carlo figures use the same plot viewer",
            "  • Module 5 — select and configure pipeline optimizers by mission",
            "    recommendation or study focus; inspect results in Optimization,",
            "    Profiles, Animation, Table and the optimization plots in Plots.",
            "    Mission optimizer results appear in Optimization, Profiles,",
            "    Animation, Table and Plots.",
            "  • Monte Carlo — repeated-seed summaries and validity information",
            "  • Paper Reproduction — re-run the experiments of papers P1-P5 with",
            "    obtained-vs-paper tables, figures, notes and JSON/CSV/PNG export;",
            "    batch form: python -m aeroendure.repro (see docs/REPRODUCTION_GUIDE.md)",
            "  • Papers' tools in the main pipeline — paper wind fields (Module 1),",
            "    planner missions RRT*/A*/WA-LPA* (Module 2), paper vehicles",
            "    (Module 3); see docs/PAPER_TOOLS_INTEGRATION.md",
            "  • Data — dataset inspection, use-as-environment and verification",
            "",
            "Use the bundled USER_GUIDE_FOR_SUPERVISOR for installation and",
            "a structured review checklist. Tests verify software behaviour;",
            "they do not establish aircraft-level physical validation.",
            "",
            "Optional integrations (probed, not imported):",
        ]
        for name, info in integrations.items():
            lines.append("  %-12s %-10s %s" % (name,
                         "installed" if info["installed"] else "absent",
                         info["role"]))
        text = tk.Text(self.tab, wrap="word", font=("Courier", 9),
                       height=len(lines) + 4)
        text.insert("end", "\n".join(lines))
        text.config(state="disabled")
        text.pack(fill="both", expand=True)


# ================================================================
# attach() — called by gui.py after its own tabs exist
# ================================================================
def attach(notebook):
    """Attach supporting tabs; optimizer selection lives in gui.py Module 5."""
    data_tab = DataTab(notebook)
    plots_tab = PlotsTab(notebook, data_tab)
    mc_tab = MonteCarloTab(notebook, plots_tab)
    about_tab = AboutTab(notebook)
    return {"data": data_tab, "plots": plots_tab, "mc": mc_tab, "about": about_tab}
