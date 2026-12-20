# -*- coding: utf-8 -*-
"""
AeroEndure GUI (v2)
===================
Desktop interface (Tkinter, stdlib) for the AeroEndure framework. Every
control writes into the real modules — Start simulation executes the
genuine pipeline:

    Environment -> Mission -> Vehicle -> Battery -> Optimizers -> Results

v2 changes (user feedback):
  * window adapts to screen size + Windows DPI awareness — nothing clipped
  * Run/Save moved to an ALWAYS-VISIBLE top toolbar (with progress bar)
  * left parameter column is scrollable (mouse wheel)
  * each module shows ONLY the parameters its selected option uses
  * new ANIMATION tab: live mission playback (route, altitude, wind, SOC)
    with play/pause/reset + speed control (visualize_v1.MissionAnimator)
  * Data, Plots, Monte Carlo and About support tabs; algorithm selection,
    method explanations and method-specific settings live in the left Module 5
    pipeline. Run diagnostics appear in Optimization, Profiles, Animation and Plots.

Usage:  python gui_v1.py
Requires: numpy, pandas, scipy, matplotlib (same as the framework).
"""

import io
import os
import queue
import sys
import threading
import traceback

import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib
matplotlib.use("Agg")           # render headless-safe; displayed via tk.PhotoImage

from aeroendure.environment import (BaseEnvironment, WindyEnvironment,
                                    TurbulentEnvironment, UrbanEnvironment)
from aeroendure.paper_environments import PAPER_ENVIRONMENTS
from aeroendure.paper_vehicles import PAPER_VEHICLES, PaperFixedWing, PADAFlyingWing, QuadP3
from aeroendure.paper_planners import PAPER_MISSIONS, RRTStarMission, GridAStarMission, WALPAMission
from aeroendure.mission import (LoiterMission, ClimbCruiseMission, DeliveryMission,
                                MappingMission, SearchRescueMission)
from aeroendure.vehicles import Fixed_Wing, Multirotor, Hybrid_VTOL
from aeroendure.energy import (LithiumBattery, BatteryOCV1RC,
                               HydrogenFuelCell, HydrogenFuelCellPolarized,
                               SolarHybridSystem, HybridCombustionSystem)
from aeroendure.optimizer import (OPTIMIZER_CATALOG, build_optimizer)
from aeroendure.framework import AeroEndureFramework, ReportManager
from aeroendure.animator import MissionAnimator
from aeroendure.plot_viewer import PlotViewer
from aeroendure import gui_tabs, algolab
from aeroendure.gui_tabs import gui_state


# parameter visibility: which rows belong to which selected option
MISSION_FIELDS = {
    "LoiterMission":       ("radius", "n_loops", "cruise_alt"),
    "ClimbCruiseMission":  ("total_distance", "cruise_alt"),
    "DeliveryMission":     ("total_distance", "cruise_alt"),
    "MappingMission":      ("total_distance", "spacing", "cruise_alt"),
    "SearchRescueMission": ("total_distance", "cruise_alt"),
    "PathPlannerMission: RRTStar (P1)":  ("total_distance", "cruise_alt"),
    "PathPlannerMission: Grid A* (P4)": ("cruise_alt",),
    "PathPlannerMission: WA-LPA* (P5)":  ("cruise_alt",),
}
VEHICLE_FIELDS = {
    "Fixed_Wing":  ("mass", "S", "CD0", "k_ind", "eta", "CL_max"),
    "Multirotor":  ("mass", "n_rotors", "rotor_radius", "eta"),
    "Hybrid_VTOL": ("mass", "S", "CD0", "k_ind", "eta"),
    "PaperFixedWing (P1 Table I)":   ("mass", "S"),
    "PADAFlyingWing (P2 Tables 2-3)": ("mass", "S"),
    "QuadP3 (P3 Table 2)":           ("mass",),
}
BATTERY_FIELDS = {
    "LithiumBattery":              ("V_nom", "Q_nom"),
    "BatteryOCV1RC":               ("V_nom", "Q_nom"),
    "HydrogenFuelCell":            ("p_max", "m_fuel"),
    "HydrogenFuelCellPolarized":   ("m_fuel",),
    "SolarHybridSystem":           ("V_nom", "Q_nom", "A_pv"),
    "HybridCombustionSystem":      ("V_nom", "Q_nom", "m_fuel"),
}

# Study-focus filters keep the pipeline selector understandable. All listed
# methods operate on the same prescribed mission discretization; they do not
# change route geometry or constitute flight-control algorithms.
AUTO_STUDY_FOCUS = "Automatic (mission-specific recommendation)"
STUDY_FOCUS_METHODS = {
    "Core comparison (recommended)": ("lbfgsb", "slsqp", "mpc"),
    "Energy-minimization methods": ("lbfgsb", "powell"),
    "Constrained / time-limited study": ("lbfgsb", "slsqp"),
    "Sequential-scheduling comparison": ("lbfgsb", "mpc"),
    "Global-search comparison (advanced)": ("lbfgsb", "differential_evolution", "genetic"),
    "Energy-time trade-off study": ("slsqp", "multiobjective"),
}
MISSION_STUDY_GUIDANCE = {
    "PathPlannerMission: RRTStar (P1)": (
        "Core comparison (recommended)",
        "The RRT* route is a pre-planned path; the optimizers then schedule the speed "
        "along it exactly as for any other mission."),
    "PathPlannerMission: Grid A* (P4)": (
        "Core comparison (recommended)",
        "The A* route is fixed; optimizers schedule speed along it."),
    "PathPlannerMission: WA-LPA* (P5)": (
        "Core comparison (recommended)",
        "The WA-LPA* route is fixed; optimizers schedule speed along it."),
    "LoiterMission": (
        "Core comparison (recommended)",
        "A repeated circular path is useful for comparing full-horizon, constrained/time-limited, and sequential scheduling methods on one fixed geometry. Turn-power settings and the simplified curvature treatment must be interpreted separately.",
    ),
    "ClimbCruiseMission": (
        "Constrained / time-limited study",
        "The climb/cruise segments make mission-time and feasibility assumptions worth examining. Compare the constrained SLSQP method with the L-BFGS-B reference; the model's climb-power assumptions remain reduced-order.",
    ),
    "DeliveryMission": (
        "Constrained / time-limited study",
        "The delivery pattern can include changing payload mass. A constrained-method comparison is a useful starting point, but inspect pointwise lift and energy feasibility; do not interpret a solver result as an aircraft-safe delivery schedule.",
    ),
    "MappingMission": (
        "Energy-time trade-off study",
        "The prescribed mapping pattern is a useful setting for examining a weighted energy/time study. The methods compare schedules along the supplied coverage geometry; they do not redesign the coverage route or spacing.",
    ),
    "SearchRescueMission": (
        "Energy-minimization methods",
        "The generated search pattern can create a comparatively long discretized path. Start with local energy methods; population-based methods become expensive as the number of decision variables grows and should be treated as advanced numerical comparisons, not automatically preferred for this mission type.",
    ),
}

STUDY_FOCUS_EXPLANATIONS = {
    "Core comparison (recommended)": "Compare a full-horizon local baseline, a constrained/time-limited local method, and a sequential receding-window scheduling heuristic.",
    "Energy-minimization methods": "Compare gradient-based local search with bounded derivative-free local search. Both use the same prescribed mission and energy model.",
    "Constrained / time-limited study": "Use SLSQP for the declared time inequality and framework nonlinear constraint callback; retain L-BFGS-B as a box-bounded local reference.",
    "Sequential-scheduling comparison": "Compare full-horizon evaluation with a sequential local-window scheduling heuristic. The latter is not closed-loop MPC or a flight controller.",
    "Global-search comparison (advanced)": "Compare population-based search heuristics against a local reference. Expect higher computational cost; a finite run does not prove a global optimum.",
    "Energy-time trade-off study": "Use a weighted-sum energy/time sweep. Its sampled points are not guaranteed to form a complete Pareto frontier.",
}


# ============================================================
# Small helper: labeled numeric entry (gridded by the caller)
# ============================================================
class ParamRow(ttk.Frame):
    def __init__(self, parent, label, default, width=8):
        super().__init__(parent)
        self.var = tk.StringVar(value=str(default))
        ttk.Label(self, text=label, width=19, anchor="w").pack(side="left")
        ttk.Entry(self, textvariable=self.var, width=width).pack(side="left", padx=(2, 0))

    def value(self):
        try:
            return float(self.var.get())
        except ValueError:
            return None


class AeroEndureGUI:
    def __init__(self, root):
        self.root = root
        root.title("AeroEndure — UAV Energy–Endurance Framework")
        self._fit_window()
        self.result_queue = queue.Queue()
        self.last_result = None
        self._build_toolbar()
        self._build_layout()
        self._build_panels()
        self._apply_visibility()
        self._refresh_optimizer_choices(reset_selection=True)
        self._refresh_algo_study_algorithms(reset_selection=True)
        self._build_results_area()
        root.after(200, self._poll_queue)

    # ----------------------------------------------------
    # Window sizing: never clip, even on 1366x768 laptops
    # ----------------------------------------------------
    def _fit_window(self):
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        w, h = min(1320, sw - 40), min(900, sh - 70)
        self.root.geometry(f"{w}x{h}+8+8")
        self.root.minsize(980, 560)
        if sys.platform == "win32":
            try:
                self.root.state("zoomed")       # maximize on Windows
            except tk.TclError:
                pass

    # ----------------------------------------------------
    # Top toolbar — always visible, whatever the panel shows
    # ----------------------------------------------------
    def _build_toolbar(self):
        bar = ttk.Frame(self.root, padding=(8, 6))
        bar.pack(fill="x", side="top")
        self.run_btn = ttk.Button(bar, text="▶  Start simulation", width=20,
                                  command=self.run_pipeline)
        self.run_btn.pack(side="left")
        ttk.Button(bar, text="💾  Save report", width=16,
                   command=self.save_report).pack(side="left", padx=(8, 0))
        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=150)
        self.progress.pack(side="left", padx=(14, 0))
        self.status = ttk.Label(bar, text="Ready — configure the modules on the "
                                           "left, then press ▶ Start simulation.")
        self.status.pack(side="left", padx=(14, 0))

    def _build_layout(self):
        paned = ttk.PanedWindow(self.root, orient="horizontal")
        paned.pack(fill="both", expand=True)
        # ---- scrollable left column ----
        left_wrap = ttk.Frame(paned)
        self.canvas = tk.Canvas(left_wrap, highlightthickness=0, width=350)
        vsb = ttk.Scrollbar(left_wrap, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = ttk.Frame(self.canvas, padding=(6, 4))
        self.inner.bind("<Configure>",
                        lambda _e: self.canvas.configure(
                            scrollregion=self.canvas.bbox("all")))
        self._inner_win = self.canvas.create_window(
            (0, 0), window=self.inner, anchor="nw")
        self.canvas.bind("<Configure>",
                         lambda e: self.canvas.itemconfigure(
                             self._inner_win, width=e.width))
        self._bind_mousewheel(self.inner)
        self._bind_mousewheel(self.canvas)
        paned.add(left_wrap, weight=0)
        # ---- right results area ----
        self.right = ttk.Frame(paned, padding=(4, 0))
        paned.add(self.right, weight=1)

    def _bind_mousewheel(self, widget):
        widget.bind("<MouseWheel>", self._on_wheel)          # Windows/macOS
        widget.bind("<Button-4>", self._on_wheel)            # Linux
        widget.bind("<Button-5>", self._on_wheel)
        for child in widget.winfo_children():
            self._bind_mousewheel(child)

    def _on_wheel(self, event):
        if getattr(event, "num", None) == 4:
            step = -1
        elif getattr(event, "num", None) == 5:
            step = 1
        else:
            step = -1 if event.delta > 0 else 1
        self.canvas.yview_scroll(step, "units")

    # ----------------------------------------------------
    # Module panels (dynamic visibility per selected option)
    # ----------------------------------------------------
    def _add_labelframe(self, title):
        f = ttk.Labelframe(self.inner, text=title, padding=4)
        f.pack(fill="x", pady=4, anchor="n")
        f.columnconfigure(0, weight=1)
        return f

    def _add_row(self, parent, store, key, label, default, row):
        w = ParamRow(parent, label, default)
        w.grid(row=row, column=0, sticky="ew", padx=1, pady=1)
        store[key] = w

    def _build_panels(self):
        # ---------------- Environment (Module 1) ----------------
        f1 = self._add_labelframe("Module 1 — Environment")
        self.env_model = ttk.Combobox(f1, state="readonly", values=[
            "BaseEnvironment (calm)", "WindyEnvironment",
            "TurbulentEnvironment (Dryden-shaped approximation)", "TurbulentEnvironment (VonKarman)",
            "UrbanEnvironment", *PAPER_ENVIRONMENTS.keys()])
        self.env_model.current(2)
        self.env_model.grid(row=0, column=0, sticky="ew", pady=(0, 2))
        self.env_rows = {}
        self._add_row(f1, self.env_rows, "speed", "base wind speed (m/s)", 6.0, 1)
        self._add_row(f1, self.env_rows, "seed", "seed", 42, 2)

        # ---------------- Mission (Module 2) ----------------
        f2 = self._add_labelframe("Module 2 — Mission")
        self.mission_type = ttk.Combobox(f2, state="readonly", values=[
            "LoiterMission", "ClimbCruiseMission", "DeliveryMission",
            "MappingMission", "SearchRescueMission", *PAPER_MISSIONS.keys()])
        self.mission_type.current(0)
        self.mission_type.grid(row=0, column=0, sticky="ew", pady=(0, 2))
        self.mission_type.bind("<<ComboboxSelected>>", self._on_mission_change)
        self.mission_rows = {}
        for k, (key, lab, d) in enumerate([
                ("radius", "loiter radius (m)", 250.0),
                ("n_loops", "loiter loops", 2.0),
                ("total_distance", "total distance (m)", 10000.0),
                ("cruise_alt", "cruise altitude (m)", 500.0),
                ("spacing", "mapping spacing (m)", 200.0),
                ("v_nom", "nominal speed (m/s)", 15.0)]):
            self._add_row(f2, self.mission_rows, key, lab, d, k + 1)

        # ---------------- Vehicle (Module 3) ----------------
        f3 = self._add_labelframe("Module 3 — Vehicle")
        self.vehicle_type = ttk.Combobox(f3, state="readonly", values=[
            "Fixed_Wing", "Multirotor", "Hybrid_VTOL", *PAPER_VEHICLES.keys()])
        self.vehicle_type.current(0)
        self.vehicle_type.grid(row=0, column=0, sticky="ew", pady=(0, 2))
        self.vehicle_type.bind("<<ComboboxSelected>>", self._on_vehicle_change)
        self.vehicle_rows = {}
        for k, (key, lab, d) in enumerate([
                ("mass", "mass (kg)", 5.0),
                ("S", "wing area S (m2)", 0.4),
                ("CD0", "CD0", 0.03),
                ("k_ind", "k induced", 0.08),
                ("eta", "prop efficiency", 0.7),
                ("CL_max", "CL max (stall)", 1.2),
                ("n_rotors", "n rotors", 6),
                ("rotor_radius", "rotor radius (m)", 0.15)]):
            self._add_row(f3, self.vehicle_rows, key, lab, d, k + 1)

        # ---------------- Battery (Module 4) ----------------
        f4 = self._add_labelframe("Module 4 — Power System")
        self.battery_type = ttk.Combobox(f4, state="readonly", values=[
            "LithiumBattery", "BatteryOCV1RC", "HydrogenFuelCell",
            "HydrogenFuelCellPolarized", "SolarHybridSystem",
            "HybridCombustionSystem"])
        self.battery_type.current(0)
        self.battery_type.grid(row=0, column=0, sticky="ew", pady=(0, 2))
        self.battery_type.bind("<<ComboboxSelected>>", self._on_battery_change)
        self.battery_rows = {}
        for k, (key, lab, d) in enumerate([
                ("V_nom", "V nominal", 22.2),
                ("Q_nom", "Q nominal (Ah)", 10.0),
                ("p_max", "stack P max (W)", 600.0),
                ("A_pv", "PV area (m2)", 0.6),
                ("m_fuel", "H2 / fuel mass (kg)", 0.5)]):
            self._add_row(f4, self.battery_rows, key, lab, d, k + 1)

        # ---------------- Optimizers / Algorithms (Module 5) ----------------
        f5 = self._add_labelframe("Module 5 — Algorithms & Optimization")
        ttk.Label(
            f5,
            text=("Select the numerical methods that will actually run in this "
                  "simulation. The default focus follows the selected mission; "
                  "you can override it or reveal advanced alternatives."),
            wraplength=310, justify="left").grid(row=0, column=0, sticky="ew", pady=(0, 5))

        self.study_focus_var = tk.StringVar(value=AUTO_STUDY_FOCUS)
        ttk.Label(f5, text="Study focus:").grid(row=1, column=0, sticky="w")
        self.study_focus_combo = ttk.Combobox(
            f5, state="readonly", textvariable=self.study_focus_var,
            values=[AUTO_STUDY_FOCUS, *STUDY_FOCUS_METHODS], width=36)
        self.study_focus_combo.grid(row=2, column=0, sticky="ew", pady=(0, 4))
        self.study_focus_combo.bind("<<ComboboxSelected>>", self._on_study_focus_change)
        self.show_advanced_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            f5, text="Show advanced alternatives", variable=self.show_advanced_var,
            command=self._on_advanced_toggle).grid(row=3, column=0, sticky="w")

        self.optimizer_vars = {
            key: tk.BooleanVar(value=(key in STUDY_FOCUS_METHODS["Core comparison (recommended)"]))
            for key in ("lbfgsb", "slsqp", "mpc", "powell",
                        "differential_evolution", "genetic", "multiobjective")
        }
        short_labels = {
            "lbfgsb": "L-BFGS-B | full-horizon local",
            "slsqp": "SLSQP | constrained / time-limited",
            "mpc": "Receding-horizon scheduling heuristic",
            "powell": "Powell | derivative-free local",
            "differential_evolution": "Differential Evolution | population search",
            "genetic": "Genetic Algorithm | evolutionary search",
            "multiobjective": "Energy-time weighted-sum sweep",
        }
        self.optimizer_widgets = {}
        self.optimizer_visible_ids = set(STUDY_FOCUS_METHODS["Core comparison (recommended)"])
        row = 4
        ttk.Label(f5, text="Mission pipeline methods (Start simulation)",
                  font=("TkDefaultFont", 9, "bold")).grid(
                      row=row, column=0, sticky="w", pady=(4, 2))
        row += 1
        for key, label in short_labels.items():
            widget = ttk.Checkbutton(
                f5, text=label, variable=self.optimizer_vars[key],
                command=self._on_opt_change)
            widget.grid(row=row, column=0, sticky="w", pady=1)
            self.optimizer_widgets[key] = widget
            row += 1

        # Compatibility aliases for scripts written against older GUI names.
        self.opt_vars = {
            "Primary (L-BFGS-B)": self.optimizer_vars["lbfgsb"],
            "Secondary (SLSQP)": self.optimizer_vars["slsqp"],
            "MPC (receding horizon)": self.optimizer_vars["mpc"],
            "GA (endurance)": self.optimizer_vars["genetic"],
        }

        ttk.Label(f5, text="Explain a method:").grid(row=row, column=0, sticky="w", pady=(7, 1)); row += 1
        self.algorithm_focus_var = tk.StringVar(value=OPTIMIZER_CATALOG["lbfgsb"]["label"])
        visible_labels = [OPTIMIZER_CATALOG[k]["label"]
                          for k in self.optimizer_visible_ids]
        self.algorithm_focus = ttk.Combobox(
            f5, state="readonly", textvariable=self.algorithm_focus_var,
            values=visible_labels, width=37)
        self.algorithm_focus.grid(row=row, column=0, sticky="ew"); row += 1
        self.algorithm_focus.bind("<<ComboboxSelected>>", lambda _e: self._update_algorithm_details())
        detail_frame = ttk.Frame(f5)
        detail_frame.grid(row=row, column=0, sticky="ew", pady=(3, 5)); row += 1
        self.algorithm_detail = tk.Text(detail_frame, height=10, width=34,
                                        wrap="word", font=("TkDefaultFont", 8),
                                        relief="groove", bd=1)
        detail_scroll = ttk.Scrollbar(detail_frame, orient="vertical",
                                      command=self.algorithm_detail.yview)
        self.algorithm_detail.configure(yscrollcommand=detail_scroll.set,
                                        state="disabled")
        self.algorithm_detail.pack(side="left", fill="both", expand=True)
        detail_scroll.pack(side="right", fill="y")
        self.algorithm_recommendation = ttk.Label(f5, text="", wraplength=310,
                                                   justify="left", foreground="#1f5b86")
        self.algorithm_recommendation.grid(row=row, column=0, sticky="ew", pady=(1, 4)); row += 1
        self.selected_methods_label = ttk.Label(f5, text="", wraplength=310,
                                                  justify="left", foreground="#166534")
        self.selected_methods_label.grid(row=row, column=0, sticky="ew", pady=(1, 4)); row += 1
        action_row = ttk.Frame(f5)
        action_row.grid(row=row, column=0, sticky="ew", pady=(1, 4)); row += 1
        ttk.Button(action_row, text="Apply recommended set",
                   command=self.apply_recommended_optimizers).pack(side="left", fill="x", expand=True)
        ttk.Button(action_row, text="View optimization results",
                   command=self.show_optimization_results).pack(side="left", padx=(5, 0))

        self.opt_rows = {}
        self._add_row(f5, self.opt_rows, "v_lo", "minimum speed bound", 8.0, row); row += 1
        self._add_row(f5, self.opt_rows, "v_hi", "maximum speed bound", 28.0, row); row += 1
        self._add_row(f5, self.opt_rows, "maxiter", "local max iterations", 300, row); row += 1
        self._add_row(f5, self.opt_rows, "slsqp_lam", "SLSQP smoothness λ", 0.01, row); row += 1
        self._add_row(f5, self.opt_rows, "slsqp_time", "SLSQP time fraction", 1.05, row); row += 1
        self._add_row(f5, self.opt_rows, "mpc_horizon", "local horizon (points)", 12, row); row += 1
        self._add_row(f5, self.opt_rows, "powell_maxiter", "Powell max iterations", 120, row); row += 1
        self._add_row(f5, self.opt_rows, "powell_xtol", "Powell x tolerance", 0.001, row); row += 1
        self._add_row(f5, self.opt_rows, "powell_ftol", "Powell f tolerance", 0.00001, row); row += 1
        self._add_row(f5, self.opt_rows, "powell_smooth", "Powell smoothness λ", 0.0, row); row += 1
        self._add_row(f5, self.opt_rows, "de_maxiter", "DE generations", 12, row); row += 1
        self._add_row(f5, self.opt_rows, "de_popsize", "DE population factor", 5, row); row += 1
        self._add_row(f5, self.opt_rows, "de_seed", "DE random seed", 42, row); row += 1
        self._add_row(f5, self.opt_rows, "de_tol", "DE convergence tolerance", 0.01, row); row += 1
        self._add_row(f5, self.opt_rows, "ga", "GA population", 24, row); row += 1
        self._add_row(f5, self.opt_rows, "ga_generations", "GA generations", 30, row); row += 1
        self._add_row(f5, self.opt_rows, "ga_seed", "GA random seed", 42, row); row += 1
        self._add_row(f5, self.opt_rows, "ga_mutation", "GA mutation fraction", 0.08, row); row += 1
        self._add_row(f5, self.opt_rows, "ga_crossover", "GA crossover rate", 0.7, row); row += 1
        self._add_row(f5, self.opt_rows, "ga_smooth", "GA smoothness λ", 0.001, row); row += 1
        self._add_row(f5, self.opt_rows, "multi_lambdas", "Energy/time λ grid", "0.2,0.5,1.0,2.0,5.0", row); row += 1
        ttk.Separator(f5).grid(row=row, column=0, sticky="ew", pady=5); row += 1
        ttk.Label(f5, text="Physical study settings", font=("TkDefaultFont", 9, "bold")).grid(row=row, column=0, sticky="w"); row += 1
        self.opt_physics_vars = {}
        for key, label, default in [
            ("enforce_stall", "Apply stall-aware bounds (CLmax)", True),
            ("dynamic_wind", "Dynamic wind re-sampling", False),
            ("turn_power", "Include coordinated-turn power (recommended)", True),
        ]:
            var = tk.BooleanVar(value=default)
            ttk.Checkbutton(f5, text=label, variable=var,
                            command=self._on_opt_change).grid(row=row, column=0, sticky="w")
            self.opt_physics_vars[key] = var
            row += 1
        # Preserve the old flag names for extension code.
        self.opt_vars.update({
            "Stall-safe bounds (CL_max)": self.opt_physics_vars["enforce_stall"],
            "Dynamic wind re-sampling": self.opt_physics_vars["dynamic_wind"],
            "Banked-turn power": self.opt_physics_vars["turn_power"],
        })

        # Numerical-method learning is embedded in the same Module 5 toolbox.
        # It uses only generic mathematical benchmarks and does not change an
        # aircraft simulation schedule or mission geometry.
        af = ttk.Labelframe(f5, text="Algorithm comparison — mathematical benchmarks", padding=4)
        af.grid(row=row, column=0, sticky="ew", pady=(8, 3)); row += 1
        ttk.Label(af, text=("This is the algorithm-learning/comparison section inside Module 5. Choose a mathematical "
                            "problem, compare compatible methods, and inspect search paths, convergence and cost. "
                            "It does not change the aircraft simulation. To run the configured mission, select "
                            "the pipeline methods above and press Start simulation."),
                  wraplength=310, justify="left").grid(row=0, column=0, sticky="ew", pady=(0, 4))
        self.algo_study_category_var = tk.StringVar(
            value=algolab.STUDY_CATEGORIES["single_objective_continuous"]["label"])
        ttk.Label(af, text="Numerical study type:").grid(row=1, column=0, sticky="w")
        self.algo_study_category_combo = ttk.Combobox(
            af, state="readonly", textvariable=self.algo_study_category_var,
            values=[v["label"] for v in algolab.STUDY_CATEGORIES.values()], width=35)
        self._algo_study_category_labels = {
            v["label"]: k for k, v in algolab.STUDY_CATEGORIES.items()}
        self.algo_study_category_combo.grid(row=2, column=0, sticky="ew", pady=(0, 3))
        self.algo_study_category_combo.bind("<<ComboboxSelected>>", self._on_algo_study_category_change)
        self.algo_category_explanation = ttk.Label(
            af, text="", wraplength=310, justify="left", foreground="#555")
        self.algo_category_explanation.grid(row=3, column=0, sticky="ew", pady=(1, 4))

        self.algo_benchmark_var = tk.StringVar(value="sphere")
        ttk.Label(af, text="Benchmark function:").grid(row=4, column=0, sticky="w")
        self.algo_benchmark_combo = ttk.Combobox(
            af, state="readonly", textvariable=self.algo_benchmark_var, width=35)
        self.algo_benchmark_combo.grid(row=5, column=0, sticky="ew", pady=(0, 2))
        self.algo_benchmark_combo.bind("<<ComboboxSelected>>", self._on_algo_benchmark_change)
        self.algo_benchmark_explanation = ttk.Label(
            af, text="", wraplength=310, justify="left", foreground="#555")
        self.algo_benchmark_explanation.grid(row=6, column=0, sticky="ew", pady=(1, 4))

        self.algo_advanced_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(af, text="Show additional / advanced methods",
                        variable=self.algo_advanced_var,
                        command=self._refresh_algo_study_algorithms).grid(row=7, column=0, sticky="w")
        self.algo_method_vars = {name: tk.BooleanVar(value=False) for name in algolab.ALGORITHMS}
        self.algo_method_widgets = {}
        self.algo_method_group = ttk.Frame(af)
        self.algo_method_group.grid(row=8, column=0, sticky="ew", pady=(1, 3))
        algo_short = {
            "L-BFGS-B": "L-BFGS-B — gradient-based local",
            "SLSQP": "SLSQP — constrained nonlinear",
            "Powell": "Powell — derivative-free local",
            "DifferentialEvolution": "Differential Evolution — population search",
            "GeneticAlgorithm": "Genetic Algorithm — evolutionary",
            "GP-Bayesian (experimental)": "Gaussian-process Bayesian — experimental",
        }
        for idx, name in enumerate(algolab.ALGORITHMS):
            w = ttk.Checkbutton(self.algo_method_group, text=algo_short[name],
                                variable=self.algo_method_vars[name],
                                command=self._on_algo_method_change)
            w.grid(row=idx, column=0, sticky="w", pady=1)
            self.algo_method_widgets[name] = w

        ttk.Label(af, text="Explain a selected method:").grid(row=9, column=0, sticky="w", pady=(5, 1))
        self.algo_explain_var = tk.StringVar(value="L-BFGS-B")
        self.algo_explain_combo = ttk.Combobox(af, state="readonly",
                                               textvariable=self.algo_explain_var, width=35)
        self.algo_explain_combo.grid(row=10, column=0, sticky="ew")
        self.algo_explain_combo.bind("<<ComboboxSelected>>", lambda _e: self._update_algo_explanation())
        self.algo_explanation = tk.Text(af, height=8, width=34, wrap="word",
                                        font=("TkDefaultFont", 8), relief="groove", bd=1)
        self.algo_explanation.grid(row=11, column=0, sticky="ew", pady=(3, 4))
        self.algo_explanation.configure(state="disabled")

        self.algo_initial_point_var = tk.StringVar(value="2.0, 2.0")
        self.algo_bounds_var = tk.StringVar(value="-5.0, 5.0")
        for rr, label, var in [
            (12, "Initial point x₀ (two values)", self.algo_initial_point_var),
            (13, "Shared x₁/x₂ bounds (lower, upper)", self.algo_bounds_var),
        ]:
            line = ttk.Frame(af); line.grid(row=rr, column=0, sticky="ew", pady=1)
            ttk.Label(line, text=label, width=26).pack(side="left")
            ttk.Entry(line, textvariable=var, width=14).pack(side="right", fill="x", expand=True)

        self.algo_setting_rows = {}
        study_defaults = [
            ("maxiter", "Local solver max iterations", 250),
            ("slsqp_ftol", "SLSQP tolerance", 1e-10),
            ("powell_xtol", "Powell x tolerance", 1e-4),
            ("powell_ftol", "Powell f tolerance", 1e-6),
            ("de_maxiter", "DE generations", 40),
            ("de_pop", "DE population factor", 8),
            ("de_tol", "DE tolerance", 0.001),
            ("de_seed", "DE random seed", 7),
            ("ga_pop", "GA population", 24),
            ("ga_generations", "GA generations", 40),
            ("ga_mutation", "GA mutation fraction", 0.08),
            ("ga_crossover", "GA crossover rate", 0.7),
            ("ga_seed", "GA random seed", 7),
            ("gp_init", "GP initial samples", 8),
            ("gp_steps", "GP Bayesian steps", 24),
            ("gp_candidates", "GP candidate pool", 256),
            ("gp_seed", "GP random seed", 7),
        ]
        for i, (key, label, default) in enumerate(study_defaults, start=14):
            self._add_row(af, self.algo_setting_rows, key, label, default, i)
        self.algo_run_btn = ttk.Button(af, text="Run selected benchmark methods",
                                       command=self.run_algorithm_benchmark)
        self.algo_run_btn.grid(row=31, column=0, sticky="ew", pady=(6, 2))
        self.algo_study_status = ttk.Label(af, text="Select a study, benchmark and methods.",
                                           wraplength=310, foreground="#555")
        self.algo_study_status.grid(row=32, column=0, sticky="ew")

        # bind mouse wheel over every panel child (after rows exist)
        for f in (f1, f2, f3, f4, f5):
            self._bind_mousewheel(f)

    # -------- dynamic visibility handlers --------
    def _apply_visibility(self):
        self._on_mission_change()
        self._on_vehicle_change()
        self._on_battery_change()
        self._on_opt_change()

    def _show_rows(self, rows, fields):
        for key, w in rows.items():
            if key in fields:
                w.grid()
            else:
                w.grid_remove()

    def _on_mission_change(self, _e=None):
        mtype = self.mission_type.get()
        if mtype not in MISSION_FIELDS:
            mtype = mtype.split(" (")[0]
        fields = MISSION_FIELDS.get(mtype, ("total_distance", "cruise_alt")) + ("v_nom",)
        self._show_rows(self.mission_rows, fields)
        if hasattr(self, "algorithm_recommendation"):
            if self.study_focus_var.get() == AUTO_STUDY_FOCUS:
                self._refresh_optimizer_choices(reset_selection=True)
            else:
                self._update_algorithm_guidance()

    def _on_vehicle_change(self, _e=None):
        vtype = self.vehicle_type.get()
        self._show_rows(self.vehicle_rows,
                        VEHICLE_FIELDS.get(vtype, ("mass", "S")))
        if hasattr(self, "algorithm_recommendation"):
            self._update_algorithm_guidance()

    def _on_battery_change(self, _e=None):
        self._show_rows(self.battery_rows, BATTERY_FIELDS[self.battery_type.get()])

    def _selected_optimizer_ids(self):
        """Return only checked methods currently exposed by the study filter."""
        return [key for key, var in self.optimizer_vars.items()
                if key in self.optimizer_visible_ids and var.get()]

    def _effective_study_focus(self):
        focus = self.study_focus_var.get()
        if focus == AUTO_STUDY_FOCUS:
            mission = self.mission_type.get()
            return MISSION_STUDY_GUIDANCE.get(
                mission, ("Core comparison (recommended)", ""))[0]
        return focus

    def _recommendation_ids(self):
        return list(STUDY_FOCUS_METHODS.get(
            self._effective_study_focus(), STUDY_FOCUS_METHODS["Core comparison (recommended)"]))

    def _set_algorithm_detail(self, text):
        self.algorithm_detail.configure(state="normal")
        self.algorithm_detail.delete("1.0", "end")
        self.algorithm_detail.insert("1.0", text)
        self.algorithm_detail.configure(state="disabled")

    def show_optimization_results(self):
        """Switch to the result surface for the selected pipeline methods."""
        if not hasattr(self, "nb"):
            return
        for index in range(self.nb.index("end")):
            if str(self.nb.tab(index, "text")) == "Optimization":
                self.nb.select(index)
                return

    def _update_algorithm_details(self):
        label = self.algorithm_focus_var.get()
        allowed = [k for k in OPTIMIZER_CATALOG if k in self.optimizer_visible_ids]
        key = next((k for k in allowed if OPTIMIZER_CATALOG[k]["label"] == label),
                   allowed[0] if allowed else "lbfgsb")
        meta = OPTIMIZER_CATALOG[key]
        text = "\n".join([
            "METHOD FAMILY", meta.get("family", "Numerical optimization"), "",
            "WHAT IT DOES", meta["what"], "",
            "WHEN TO USE", meta["use"], "",
            "OBJECTIVE / DECISION", meta.get("objective", "See the optimization result record."), "",
            "CONSTRAINTS", meta["constraints"], "",
            "LIMITATIONS", meta["limits"], "",
            "COMPUTATIONAL COST", meta["cost"], "",
            "RESULTS / PLOTS", meta["plots"], "",
            "SETTINGS", meta["settings"]])
        self._set_algorithm_detail(text)

    def _update_algorithm_guidance(self):
        if not hasattr(self, "algorithm_recommendation"):
            return
        mission = self.mission_type.get()
        vehicle = self.vehicle_type.get()
        focus = self.study_focus_var.get()
        effective_focus = self._effective_study_focus()
        suggested_focus, mission_reason = MISSION_STUDY_GUIDANCE.get(
            mission, ("Core comparison (recommended)", "Use the core methods as a starting comparison."))
        selected = self._selected_optimizer_ids()
        selected_names = [OPTIMIZER_CATALOG[k]["label"].split(" — ")[0]
                          for k in selected]
        suggested_names = [OPTIMIZER_CATALOG[k]["label"].split(" — ")[0]
                           for k in STUDY_FOCUS_METHODS.get(suggested_focus, ())]
        focus_label = ("Automatic → " + effective_focus) if focus == AUTO_STUDY_FOCUS else focus
        note = ("Study focus: %s\nMission: %s | vehicle: %s\n"
                "Mission suggestion: %s (%s).\n"
                "Select one or more methods below; only checked methods run.\n"
                "Methods evaluate the same prescribed mission representation; they do not redesign its geometry.\n"
                "Optimization results include status, energy, duration, evaluation cost and method-specific progress plots.\n%s" %
                (focus_label, mission, vehicle, suggested_focus,
                 ", ".join(suggested_names), mission_reason))
        if vehicle in ("Multirotor", "Hybrid_VTOL"):
            note += "\nVehicle models are reduced-order; solver comparisons do not validate aircraft physics."
        self.algorithm_recommendation.config(text=note)
        selected_text = ("Selected methods for this run: " + ", ".join(selected_names)
                         if selected_names else
                         "No methods selected. Choose at least one checkbox before running.")
        self.selected_methods_label.config(text=selected_text)

    def _refresh_optimizer_choices(self, reset_selection=False):
        recommended = set(self._recommendation_ids())
        visible = set(OPTIMIZER_CATALOG) if self.show_advanced_var.get() else recommended
        self.optimizer_visible_ids = visible
        for key, widget in self.optimizer_widgets.items():
            if key in visible:
                widget.grid()
            else:
                widget.grid_remove()
                self.optimizer_vars[key].set(False)
        if reset_selection:
            for key, var in self.optimizer_vars.items():
                var.set(key in recommended and key in visible)
        labels = [OPTIMIZER_CATALOG[k]["label"] for k in OPTIMIZER_CATALOG if k in visible]
        self.algorithm_focus.configure(values=labels)
        if self.algorithm_focus_var.get() not in labels and labels:
            self.algorithm_focus_var.set(labels[0])
        self._on_opt_change()

    def _on_study_focus_change(self, _event=None):
        self._refresh_optimizer_choices(reset_selection=True)

    def _on_advanced_toggle(self):
        self._refresh_optimizer_choices(reset_selection=False)

    def apply_recommended_optimizers(self):
        self._refresh_optimizer_choices(reset_selection=True)

    def apply_mission_study_suggestion(self):
        """Apply the suggested mathematical comparison focus for the current mission.

        This is a starting recommendation, not an exclusive mission-to-solver
        rule. The same schedule optimizers can be compared on other prescribed
        mission geometries when the research question calls for it.
        """
        suggested_focus = MISSION_STUDY_GUIDANCE.get(
            self.mission_type.get(),
            ("Core comparison (recommended)", ""))[0]
        self.study_focus_var.set(suggested_focus)
        self._refresh_optimizer_choices(reset_selection=True)

    def _selected_algo_benchmark_methods(self):
        return [name for name in algolab.ALGORITHMS
                if self.algo_method_vars[name].get()
                and str(self.algo_method_widgets[name].winfo_manager()) == "grid"]

    def _algo_study_key(self):
        label = self.algo_study_category_var.get()
        return self._algo_study_category_labels.get(label, label)

    def _on_algo_study_category_change(self, _event=None):
        self._refresh_algo_study_algorithms(reset_selection=True)

    def _on_algo_benchmark_change(self, _event=None):
        key = self.algo_benchmark_var.get()
        spec = algolab.BENCHMARKS.get(key)
        info = algolab.BENCHMARK_INFO.get(key, {})
        if spec:
            self.algo_initial_point_var.set(", ".join(str(v) for v in spec["x0"]))
            b = spec["bounds"]
            self.algo_bounds_var.set("%.4g, %.4g" % (b[0][0], b[0][1]))
            self.algo_benchmark_explanation.configure(
                text="%s\n%s\n\nWHAT IT TESTS: %s\nINTERPRETATION: %s" %
                     (info.get("label", key), info.get("expression", ""),
                      info.get("tests", ""), info.get("interpretation", "")))

    def _refresh_algo_study_algorithms(self, reset_selection=False):
        study = self._algo_study_key()
        category = algolab.STUDY_CATEGORIES[study]
        self.algo_category_explanation.configure(
            text="WHY THIS STUDY: %s\nLIMITATION: %s" %
                 (category.get("why", ""), category.get("limits", "")))
        benchmark_values = category["benchmarks"]
        self.algo_benchmark_combo.configure(values=benchmark_values)
        if self.algo_benchmark_var.get() not in benchmark_values:
            self.algo_benchmark_var.set(benchmark_values[0])
        # Always refresh the benchmark explanation, including on first launch
        # when the default benchmark is already valid for the selected study.
        self._on_algo_benchmark_change()
        base = set(algolab.select_algorithms(study))
        advanced = set()
        if self.algo_advanced_var.get():
            if study == "constrained_nonlinear":
                # Differential Evolution receives the benchmark's explicit
                # nonlinear constraint; methods without constraint support stay hidden.
                advanced = {"DifferentialEvolution"}
            else:
                advanced = {"DifferentialEvolution", "GeneticAlgorithm",
                            "GP-Bayesian (experimental)"}
        visible = base | advanced
        for name, widget in self.algo_method_widgets.items():
            if name in visible:
                widget.grid()
            else:
                widget.grid_remove()
                self.algo_method_vars[name].set(False)
        if reset_selection:
            for name, var in self.algo_method_vars.items():
                var.set(name in base)
        visible_names = [name for name in algolab.ALGORITHMS if name in visible]
        self.algo_explain_combo.configure(values=visible_names)
        if self.algo_explain_var.get() not in visible_names and visible_names:
            self.algo_explain_var.set(visible_names[0])
        self._update_algo_explanation()
        self._update_algo_setting_visibility()
        self._on_algo_method_change()

    def _update_algo_explanation(self):
        name = self.algo_explain_var.get()
        rows = {r["algorithm"]: r for r in algolab.algorithm_report()}
        row = rows.get(name)
        if not row:
            return
        text = ("ALGORITHM FAMILY\n%s\n\nWHAT IT DOES\n%s\n\nWHEN TO USE IT\n%s\n\nLIMITATIONS\n%s\n\nAVAILABLE DIAGNOSTICS\n%s\n\nCOMPLETION NOTE\n%s" %
                (row["family"], row["what"], row["use"], row["limits"],
                 row["diagnostics"], row["completion_note"]))
        self.algo_explanation.configure(state="normal")
        self.algo_explanation.delete("1.0", "end")
        self.algo_explanation.insert("1.0", text)
        self.algo_explanation.configure(state="disabled")

    def _on_algo_method_change(self):
        selected = self._selected_algo_benchmark_methods()
        if selected and self.algo_explain_var.get() not in selected:
            self.algo_explain_var.set(selected[0])
            self._update_algo_explanation()
        self._update_algo_setting_visibility()
        self.algo_study_status.config(
            text=("Selected: " + ", ".join(selected) if selected
                  else "Select at least one compatible method. Methods hidden for this study are not supported here."))

    def _update_algo_setting_visibility(self):
        selected = set(self._selected_algo_benchmark_methods())
        needed = {
            "maxiter": {"L-BFGS-B", "SLSQP", "Powell"},
            "slsqp_ftol": {"SLSQP"},
            "powell_xtol": {"Powell"}, "powell_ftol": {"Powell"},
            "de_maxiter": {"DifferentialEvolution"},
            "de_pop": {"DifferentialEvolution"}, "de_tol": {"DifferentialEvolution"},
            "de_seed": {"DifferentialEvolution"},
            "ga_pop": {"GeneticAlgorithm"}, "ga_generations": {"GeneticAlgorithm"},
            "ga_mutation": {"GeneticAlgorithm"}, "ga_crossover": {"GeneticAlgorithm"},
            "ga_seed": {"GeneticAlgorithm"},
            "gp_init": {"GP-Bayesian (experimental)"},
            "gp_steps": {"GP-Bayesian (experimental)"},
            "gp_candidates": {"GP-Bayesian (experimental)"},
            "gp_seed": {"GP-Bayesian (experimental)"},
        }
        for key, methods in needed.items():
            if selected & methods:
                self.algo_setting_rows[key].grid()
            else:
                self.algo_setting_rows[key].grid_remove()

    def run_algorithm_benchmark(self):
        """Run selected methods on a generic mathematical test function only."""
        selected = self._selected_algo_benchmark_methods()
        if not selected:
            messagebox.showerror("No algorithms selected", "Select at least one visible algorithm.")
            return
        study = self._algo_study_key()
        benchmark = self.algo_benchmark_var.get()
        if benchmark not in algolab.STUDY_CATEGORIES[study]["benchmarks"]:
            messagebox.showerror("Benchmark mismatch", "Choose a benchmark belonging to the selected study type.")
            return
        try:
            x0 = [float(v.strip()) for v in self.algo_initial_point_var.get().split(",")]
            lo_hi = [float(v.strip()) for v in self.algo_bounds_var.get().split(",")]
            if len(x0) != 2 or len(lo_hi) != 2:
                raise ValueError("Enter two initial coordinates and one lower/upper bound pair.")
            if not np.all(np.isfinite(x0 + lo_hi)) or lo_hi[0] >= lo_hi[1]:
                raise ValueError("Initial point and bounds must be finite; lower bound must be smaller.")
            bounds = [(lo_hi[0], lo_hi[1]), (lo_hi[0], lo_hi[1])]
            if any(not (lo_hi[0] <= v <= lo_hi[1]) for v in x0):
                raise ValueError("Both initial coordinates must lie inside the selected bounds.")
            common = {"x0": x0, "bounds": bounds}
            per_method = {}
            for name in selected:
                settings = {}
                if name in {"L-BFGS-B", "SLSQP", "Powell"}:
                    settings["maxiter"] = max(1, int(self.algo_setting_rows["maxiter"].value()))
                if name == "SLSQP":
                    settings["ftol"] = float(self.algo_setting_rows["slsqp_ftol"].value())
                if name == "Powell":
                    settings["xtol"] = float(self.algo_setting_rows["powell_xtol"].value())
                    settings["ftol"] = float(self.algo_setting_rows["powell_ftol"].value())
                if name == "DifferentialEvolution":
                    settings.update(maxiter=int(self.algo_setting_rows["de_maxiter"].value()),
                                    popsize=int(self.algo_setting_rows["de_pop"].value()),
                                    tol=float(self.algo_setting_rows["de_tol"].value()),
                                    seed=int(self.algo_setting_rows["de_seed"].value()))
                if name == "GeneticAlgorithm":
                    settings.update(pop=int(self.algo_setting_rows["ga_pop"].value()),
                                    generations=int(self.algo_setting_rows["ga_generations"].value()),
                                    mutation_fraction=float(self.algo_setting_rows["ga_mutation"].value()),
                                    crossover_rate=float(self.algo_setting_rows["ga_crossover"].value()),
                                    seed=int(self.algo_setting_rows["ga_seed"].value()))
                if name == "GP-Bayesian (experimental)":
                    settings.update(n_init=int(self.algo_setting_rows["gp_init"].value()),
                                    n_bayes=int(self.algo_setting_rows["gp_steps"].value()),
                                    candidate_count=int(self.algo_setting_rows["gp_candidates"].value()),
                                    seed=int(self.algo_setting_rows["gp_seed"].value()))
                for key, value in settings.items():
                    if isinstance(value, float) and not np.isfinite(value):
                        raise ValueError("All algorithm settings must be finite.")
                per_method[name] = settings
        except (ValueError, TypeError, AttributeError) as exc:
            messagebox.showerror("Invalid algorithm-study input", str(exc))
            return

        # Domain-specific validation for budgets and tolerances.
        for name, cfg in per_method.items():
            if "maxiter" in cfg and cfg["maxiter"] < 1:
                messagebox.showerror("Invalid algorithm settings", "%s needs maxiter >= 1." % name); return
            if name == "SLSQP" and cfg.get("ftol", 0) <= 0:
                messagebox.showerror("Invalid algorithm settings", "SLSQP tolerance must be positive."); return
            if name == "Powell" and (cfg.get("xtol", 0) <= 0 or cfg.get("ftol", 0) <= 0):
                messagebox.showerror("Invalid algorithm settings", "Powell tolerances must be positive."); return
            if name == "DifferentialEvolution" and (cfg.get("maxiter", 0) < 1 or cfg.get("popsize", 0) < 4 or cfg.get("tol", 0) <= 0):
                messagebox.showerror("Invalid algorithm settings", "DE needs generations >= 1, population factor >= 4 and positive tolerance."); return
            if name == "GeneticAlgorithm" and (cfg.get("pop", 0) < 4 or cfg.get("generations", 0) < 1 or cfg.get("mutation_fraction", 0) < 0 or not 0 <= cfg.get("crossover_rate", -1) <= 1):
                messagebox.showerror("Invalid algorithm settings", "GA needs population >= 4, generations >= 1, mutation >= 0 and crossover in [0,1]."); return
            if name == "GP-Bayesian (experimental)" and (cfg.get("n_init", 0) < 3 or cfg.get("n_bayes", 0) < 1 or cfg.get("candidate_count", 0) < 32):
                messagebox.showerror("Invalid algorithm settings", "GP requires at least 3 initial samples, 1 Bayesian step and 32 candidates."); return
        config = {**common, "per_algorithm": per_method}
        self.algo_run_btn.configure(state="disabled")
        self.run_btn.configure(state="disabled")
        self.progress.start(12)
        self.status.configure(text="Running generic numerical benchmark study…")
        self.algo_study_status.configure(text="Running %s on %s…" % (", ".join(selected), benchmark))
        def worker():
            try:
                results = []
                for name in selected:
                    settings = dict(config)
                    settings.update(config["per_algorithm"].get(name, {}))
                    settings.pop("per_algorithm", None)
                    results.append(algolab.run_benchmark(name, benchmark, settings=settings))
                self.result_queue.put(("algorithm_ok", study, benchmark, selected, config, results))
            except Exception as exc:
                self.result_queue.put(("algorithm_error", exc, traceback.format_exc()))
        threading.Thread(target=worker, daemon=True).start()

    def _on_opt_change(self):
        if not hasattr(self, "opt_rows") or not hasattr(self, "algorithm_detail"):
            return
        selected = set(self._selected_optimizer_ids())
        field_map = {
            "maxiter": {"lbfgsb", "slsqp", "mpc", "multiobjective"},
            "slsqp_lam": {"slsqp"}, "slsqp_time": {"slsqp"},
            "mpc_horizon": {"mpc"},
            "powell_maxiter": {"powell"}, "powell_xtol": {"powell"},
            "powell_ftol": {"powell"}, "powell_smooth": {"powell"},
            "de_maxiter": {"differential_evolution"},
            "de_popsize": {"differential_evolution"},
            "de_seed": {"differential_evolution"}, "de_tol": {"differential_evolution"},
            "ga": {"genetic"}, "ga_generations": {"genetic"},
            "ga_seed": {"genetic"}, "ga_mutation": {"genetic"},
            "ga_crossover": {"genetic"}, "ga_smooth": {"genetic"},
            "multi_lambdas": {"multiobjective"},
        }
        for field, methods in field_map.items():
            if selected & methods:
                self.opt_rows[field].grid()
            else:
                self.opt_rows[field].grid_remove()
        self._update_algorithm_details()
        self._update_algorithm_guidance()

    # ----------------------------------------------------
    # Results area: Profiles / Optimization / Animation / Table / Log
    # ----------------------------------------------------
    def _build_results_area(self):
        nb = ttk.Notebook(self.right)
        nb.pack(fill="both", expand=True)
        self.nb = nb

        # Profiles tab
        tab_fig = ttk.Frame(nb)
        nb.add(tab_fig, text="Profiles")
        self.profiles_viewer = PlotViewer(
            tab_fig,
            placeholder="Press Start simulation to render the profile plots.\n"
                        "Use Fit to window, 100%, zoom and scroll controls to inspect them.")
        self.profiles_viewer.pack(fill="both", expand=True)
        # Backwards-compatible alias for extensions that referenced fig_label.
        self.fig_label = self.profiles_viewer
        self.fig_photo = None
        from matplotlib.figure import Figure
        self.fig = Figure(figsize=(9.6, 6.6), dpi=100)

        # Optimization diagnostics are part of the ordinary results pipeline,
        # not a separate Algorithm Lab. They summarize the selected methods
        # applied to the current offline simulation.
        tab_opt = ttk.Frame(nb)
        nb.add(tab_opt, text="Optimization")
        self.optimization_context_label = ttk.Label(
            tab_opt,
            text=("Mission simulation results. Numerical completion, convergence, "
                  "model validity and physical feasibility are separate."),
            wraplength=780, justify="left")
        self.optimization_context_label.pack(anchor="w", fill="x", padx=6, pady=(5, 3))
        # Keep the primary review columns inside an ordinary laptop window.
        # Detailed solver messages remain in the Log tab rather than forcing
        # every result table to scroll horizontally.
        opt_cols = ("method", "completed", "converged", "physical", "valid",
                    "metric_1", "metric_2", "runtime_s", "evaluations", "iterations")
        opt_table_frame = ttk.Frame(tab_opt)
        opt_table_frame.pack(side="top", fill="x", expand=False, padx=5)
        self.optimization_tree = ttk.Treeview(opt_table_frame, columns=opt_cols,
                                              show="headings", height=7)
        opt_widths = (150, 52, 54, 75, 45, 80, 78, 58, 55, 55)
        for col, width in zip(opt_cols, opt_widths):
            self.optimization_tree.heading(col, text=col)
            self.optimization_tree.column(col, width=width, minwidth=width,
                                          stretch=False,
                                          anchor="w" if col == "method" else "center")
        opt_y = ttk.Scrollbar(opt_table_frame, orient="vertical", command=self.optimization_tree.yview)
        opt_x = ttk.Scrollbar(tab_opt, orient="horizontal", command=self.optimization_tree.xview)
        self.optimization_tree.configure(yscrollcommand=opt_y.set, xscrollcommand=opt_x.set)
        self.optimization_tree.pack(side="left", fill="x", expand=True)
        opt_y.pack(side="right", fill="y")
        opt_x.pack(side="top", fill="x", padx=5)
        self.optimization_viewer = PlotViewer(
            tab_opt, placeholder=("Run the simulation to compare method energy, "
                                  "duration, objective histories and energy-time trade-offs."))
        self.optimization_viewer.pack(fill="both", expand=True, padx=5, pady=5)

        # Animation tab (live mission playback)
        tab_anim = ttk.Frame(nb)
        nb.add(tab_anim, text="Animation")
        self.animator = MissionAnimator()
        self.animator.attach(tab_anim)

        # Table tab
        tab_tbl = ttk.Frame(nb)
        nb.add(tab_tbl, text="Table")
        cols = ("vehicle", "strategy", "energy_Wh", "time_s", "soc_end",
                "saved_%", "vs-rule_%", "duration-m_%")
        self.tree = ttk.Treeview(tab_tbl, columns=cols, show="headings", height=22)
        widths = (110, 250, 90, 80, 80, 80, 90, 95)
        for c, w in zip(cols, widths):
            self.tree.heading(c, text=c)
            self.tree.column(c, width=w, anchor="e" if c != "strategy" else "w")
        ys = ttk.Scrollbar(tab_tbl, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=ys.set)
        self.tree.pack(side="left", fill="both", expand=True)
        ys.pack(side="right", fill="y")

        # Log tab
        tab_log = ttk.Frame(nb)
        nb.add(tab_log, text="Log")
        self.log = tk.Text(tab_log, height=25, wrap="word", state="disabled",
                           font=("Courier", 9))
        self.log.pack(fill="both", expand=True)

        # v2.4 tabs: Data / Plots / Monte Carlo / About.
        # Optimizer choice and algorithm education live in Module 5 at left.
        self.extra_tabs = gui_tabs.attach(nb)
        # v2.5 tab: Paper Reproduction (P1-P5 experiments of the repro package)
        from aeroendure.gui_repro import PaperReproTab
        self.extra_tabs["repro"] = PaperReproTab(nb)

    def _anim_tab_index(self):
        for i in range(self.nb.index("end")):
            if str(self.nb.tab(i, "text")) == "Animation":
                return i
        return 0

    # ----------------------------------------------------
    # Config extraction (widget values -> module objects)
    # ----------------------------------------------------
    def build_config(self):
        """Translate UI values into framework objects. Raises ValueError with
        a readable message on bad input. Main-thread only (Tk widgets)."""
        def need(row, name):
            v = row.value()
            if v is None:
                raise ValueError(f"invalid number for '{name}'")
            return v

        # environment
        model = self.env_model.get()
        base_speed = need(self.env_rows["speed"], "base wind speed")
        seed = int(need(self.env_rows["seed"], "seed"))
        if model.startswith("Base"):
            env = BaseEnvironment(seed=seed)
        elif model.startswith("Windy"):
            env = WindyEnvironment(base_speed=base_speed, seed=seed)
        elif model.startswith("Urban"):
            env = UrbanEnvironment(base_speed=base_speed, seed=seed)
        else:
            turb = "Dryden" if "Dryden" in model else "VonKarman"
            env = TurbulentEnvironment(turbulence_model=turb,
                                       base_speed=base_speed, seed=seed)

        # mission
        mr = self.mission_rows
        v_nom = need(mr["v_nom"], "nominal speed")
        mtype = self.mission_type.get()
        if mtype == "LoiterMission":
            mission = LoiterMission(center=(0, 0, need(mr["cruise_alt"], "alt")),
                                    radius=need(mr["radius"], "radius"),
                                    n_loops=need(mr["n_loops"], "loops"),
                                    v_nominal=v_nom)
        elif mtype == "ClimbCruiseMission":
            mission = ClimbCruiseMission(
                total_distance=need(mr["total_distance"], "dist"),
                cruise_alt=need(mr["cruise_alt"], "alt"), v_nominal=v_nom)
        elif mtype == "DeliveryMission":
            D = need(mr["total_distance"], "dist")
            A = need(mr["cruise_alt"], "alt")
            mission = DeliveryMission(
                waypoints=[(0.0, 0.0, A * 0.2), (0.5 * D, 0.0, A),
                           (D, 0.35 * D, A)],
                payload_on_leg=[2.0, 1.0], v_nominal=v_nom)
        elif mtype == "MappingMission":
            mission = MappingMission(
                width=0.5 * need(mr["total_distance"], "dist"),
                length=need(mr["total_distance"], "dist"),
                spacing=need(mr["spacing"], "spacing"),
                altitude=need(mr["cruise_alt"], "alt"), v_nominal=v_nom)
        elif mtype.startswith("PathPlannerMission: RRTStar"):
            mission = RRTStarMission(
                start=(-1000.0, -100.0, need(mr["cruise_alt"], "alt"), 0.0),
                goal=(2000.0, 100.0, need(mr["cruise_alt"], "alt"), 0.0),
                objective="eg", max_iter=600, v_nominal=v_nom, seed=seed)
        elif mtype.startswith("PathPlannerMission: Grid A*"):
            mission = GridAStarMission(objective="risk", seed=seed, v_nominal=v_nom)
        elif mtype.startswith("PathPlannerMission: WA-LPA*"):
            mission = WALPAMission(objective="wa_lpa", seed=seed, v_nominal=v_nom)
        else:  # SearchRescueMission
            mission = SearchRescueMission(
                area_x=0.7 * need(mr["total_distance"], "dist"),
                area_y=0.7 * need(mr["total_distance"], "dist"),
                altitude=need(mr["cruise_alt"], "alt"),
                seed=seed, v_nominal=v_nom)

        # vehicle
        vr = self.vehicle_rows
        vtype = self.vehicle_type.get()
        if vtype == "Fixed_Wing":
            uav = Fixed_Wing(mass=need(vr["mass"], "mass"), S=need(vr["S"], "S"),
                             CD0=need(vr["CD0"], "CD0"), k_ind=need(vr["k_ind"], "k"),
                             eta_prop=need(vr["eta"], "eta"),
                             CL_max=need(vr["CL_max"], "CL max"))
        elif vtype.startswith("PaperFixedWing"):
            uav = PaperFixedWing(mass=need(vr["mass"], "mass"),
                                S=need(vr["S"], "S"))
        elif vtype.startswith("PADAFlyingWing"):
            uav = PADAFlyingWing(mass=need(vr["mass"], "mass"),
                                 S=need(vr["S"], "S"))
        elif vtype.startswith("QuadP3"):
            uav = QuadP3(mass=need(vr["mass"], "mass"))
        elif vtype == "Multirotor":
            uav = Multirotor(mass=need(vr["mass"], "mass"),
                             n_rotors=int(need(vr["n_rotors"], "n rotors")),
                             rotor_radius=need(vr["rotor_radius"], "rotor radius"),
                             A_parasitic=0.15, Cd_parasitic=1.0,
                             eta=need(vr["eta"], "eta"))
        else:
            uav = Hybrid_VTOL(mass=need(vr["mass"], "mass"), S=need(vr["S"], "S"),
                              CD0=need(vr["CD0"], "CD0"), k_ind=need(vr["k_ind"], "k"),
                              eta_prop=need(vr["eta"], "eta"))

        # battery
        br = self.battery_rows
        btype = self.battery_type.get()
        if btype == "LithiumBattery":
            battery = LithiumBattery(V_nom=need(br["V_nom"], "V"),
                                     Q_nom_Ah=need(br["Q_nom"], "Q"))
        elif btype == "BatteryOCV1RC":
            battery = BatteryOCV1RC(V_nom=need(br["V_nom"], "V"),
                                    Q_nom_Ah=need(br["Q_nom"], "Q"))
        elif btype == "HydrogenFuelCell":
            battery = HydrogenFuelCell(P_max_W=need(br["p_max"], "stack P max"),
                                       eta_fc=0.5,
                                       m_H2_kg=need(br["m_fuel"], "H2 mass"))
        elif btype == "HydrogenFuelCellPolarized":
            battery = HydrogenFuelCellPolarized(
                m_H2_kg=need(br["m_fuel"], "H2 mass"))
        elif btype == "SolarHybridSystem":
            battery = SolarHybridSystem(V_nom=need(br["V_nom"], "V"),
                                        Q_nom_Ah=need(br["Q_nom"], "Q"),
                                        A_pv_m2=need(br["A_pv"], "PV area"))
        else:
            battery = HybridCombustionSystem(V_nom=need(br["V_nom"], "V"),
                                             Q_nom_Ah=need(br["Q_nom"], "Q"),
                                             m_fuel_kg=need(br["m_fuel"], "fuel mass"))

        # Build only the selected, pipeline-connected optimizers.
        selected = self._selected_optimizer_ids()
        if not selected:
            raise ValueError("Select at least one optimization method in Module 5.")
        method_settings = {}
        selected_set = set(selected)
        if selected_set & {"lbfgsb", "slsqp", "mpc", "multiobjective"}:
            common_maxiter = max(1, int(need(self.opt_rows["maxiter"], "maximum iterations")))
        else:
            common_maxiter = 300
        if "lbfgsb" in selected:
            method_settings["lbfgsb"] = {"maxiter": common_maxiter}
        if "slsqp" in selected:
            lam = need(self.opt_rows["slsqp_lam"], "SLSQP smoothness lambda")
            time_frac = need(self.opt_rows["slsqp_time"], "SLSQP time-limit fraction")
            if lam < 0 or time_frac <= 0:
                raise ValueError("SLSQP smoothness must be non-negative and time fraction must be positive.")
            method_settings["slsqp"] = {"maxiter": common_maxiter,
                                         "lam": lam, "time_frac": time_frac}
        if "mpc" in selected:
            horizon = int(need(self.opt_rows["mpc_horizon"], "local horizon"))
            if horizon < 2:
                raise ValueError("The receding-horizon window must contain at least two points.")
            method_settings["mpc"] = {"horizon": horizon, "maxiter": common_maxiter}
        if "powell" in selected:
            pmax = int(need(self.opt_rows["powell_maxiter"], "Powell maximum iterations"))
            pxtol = need(self.opt_rows["powell_xtol"], "Powell x tolerance")
            pftol = need(self.opt_rows["powell_ftol"], "Powell function tolerance")
            psmooth = need(self.opt_rows["powell_smooth"], "Powell smoothness penalty")
            if pmax < 1 or pxtol <= 0 or pftol <= 0 or psmooth < 0:
                raise ValueError("Powell requires positive tolerances/iteration count and non-negative smoothness.")
            method_settings["powell"] = {"maxiter": pmax, "xtol": pxtol,
                                          "ftol": pftol, "smooth_lam": psmooth}
        if "differential_evolution" in selected:
            de_iter = int(need(self.opt_rows["de_maxiter"], "DE generations"))
            de_pop = int(need(self.opt_rows["de_popsize"], "DE population factor"))
            de_seed = int(need(self.opt_rows["de_seed"], "DE random seed"))
            de_tol = need(self.opt_rows["de_tol"], "DE convergence tolerance")
            if de_iter < 1 or de_pop < 4 or de_tol < 1e-8:
                raise ValueError("Differential Evolution requires at least one generation, population factor >= 4 and tolerance >= 1e-8.")
            method_settings["differential_evolution"] = {
                "maxiter": de_iter, "popsize": de_pop,
                "seed": de_seed, "tol": de_tol}
        if "genetic" in selected:
            ga_pop = int(need(self.opt_rows["ga"], "GA population"))
            ga_gen = int(need(self.opt_rows["ga_generations"], "GA generations"))
            ga_seed = int(need(self.opt_rows["ga_seed"], "GA random seed"))
            ga_mut = need(self.opt_rows["ga_mutation"], "GA mutation fraction")
            ga_cross = need(self.opt_rows["ga_crossover"], "GA crossover rate")
            ga_smooth = need(self.opt_rows["ga_smooth"], "GA smoothness penalty")
            if ga_pop < 4 or ga_gen < 1 or ga_mut < 0 or not 0 <= ga_cross <= 1 or ga_smooth < 0:
                raise ValueError("GA requires population >= 4, generations >= 1, mutation >= 0, crossover in [0,1] and smoothness >= 0.")
            method_settings["genetic"] = {
                "pop_size": ga_pop, "generations": ga_gen, "seed": ga_seed,
                "mutation_sigma_frac": ga_mut, "crossover_rate": ga_cross,
                "smooth_lam": ga_smooth}
        if "multiobjective" in selected:
            raw_lambdas = self.opt_rows["multi_lambdas"].var.get()
            try:
                lambdas = tuple(float(part.strip()) for part in raw_lambdas.split(",") if part.strip())
            except (TypeError, ValueError):
                raise ValueError("Energy/time lambda grid must be comma-separated positive numbers, e.g. 0.2,0.5,1,2,5.")
            if not lambdas or any(not np.isfinite(v) or v <= 0 for v in lambdas):
                raise ValueError("Every energy/time lambda must be finite and positive.")
            if len(set(lambdas)) != len(lambdas):
                raise ValueError("Energy/time lambda values must be unique.")
            method_settings["multiobjective"] = {"maxiter": common_maxiter,
                                                  "lambdas": lambdas}
        optimizers = [build_optimizer(key, method_settings.get(key, {}))
                      for key in selected]

        v_lo = need(self.opt_rows["v_lo"], "minimum speed bound")
        v_hi = need(self.opt_rows["v_hi"], "maximum speed bound")
        if v_lo <= 0 or v_hi <= v_lo:
            raise ValueError("Speed bounds must satisfy 0 < minimum < maximum.")
        flags = {
            "enforce_stall": self.opt_physics_vars["enforce_stall"].get(),
            "wind_mode": "dynamic" if self.opt_physics_vars["dynamic_wind"].get() else "frozen",
            "include_turn_power": self.opt_physics_vars["turn_power"].get(),
        }
        return env, mission, uav, battery, optimizers, v_nom, (v_lo, v_hi), flags

    # ----------------------------------------------------
    # Pipeline execution (worker thread + queue)
    # ----------------------------------------------------
    def run_pipeline(self):
        # Tkinter is main-thread-only: read all widget values HERE,
        # then hand the plain-Python config to the worker thread.
        try:
            config = self.build_config()
        except ValueError as exc:
            messagebox.showerror("Invalid input", str(exc))
            return
        except Exception as exc:  # constructor errors (bad params, etc.)
            messagebox.showerror("Configuration error", f"{type(exc).__name__}: {exc}")
            return
        self.run_btn.config(state="disabled")
        self.status.config(text="Running pipeline — Environment → Mission → "
                                "Vehicle → Battery → Optimizers…")
        self.progress.start(12)
        worker = threading.Thread(target=self._worker, args=(config,), daemon=True)
        worker.start()

    def _worker(self, config):
        try:
            (env, mission, uav, battery, optimizers, v_base, bounds,
             flags) = config
            if gui_state.get("env_override") is not None:
                env = gui_state["env_override"]   # Data tab "use as environment"
            fw = AeroEndureFramework(env, mission, uav, battery,
                                     v_baseline=v_base, v_bounds=bounds,
                                     wind_mode=flags["wind_mode"],
                                     include_turn_power=flags["include_turn_power"],
                                     label="gui_run")
            result = fw.optimize(optimizers,
                                 enforce_stall=flags["enforce_stall"])
            report = ReportManager.generate([("gui_run", result)],
                                            out_dir=os.path.join(
                                                os.getcwd(),
                                                "report_assets_gui"),
                                            make_figures=False)
            self.result_queue.put(("ok", fw, result, report))
        except Exception as exc:
            self.result_queue.put(("error", exc, traceback.format_exc()))

    def _poll_queue(self):
        try:
            msg = self.result_queue.get_nowait()
        except queue.Empty:
            self.root.after(150, self._poll_queue)
            return
        self.progress.stop()
        kind = msg[0]
        if kind in ("error", "algorithm_error"):
            _, exc, tb = msg
            self._log("ERROR:\n" + tb)
            messagebox.showerror("Algorithm study failed" if kind == "algorithm_error" else "Pipeline error", str(exc))
            self.status.config(text="Failed — see Log tab.")
            if hasattr(self, "algo_run_btn"):
                self.algo_run_btn.configure(state="normal")
            self.run_btn.config(state="normal")
        elif kind == "algorithm_ok":
            _, study, benchmark, selected, config, results = msg
            try:
                self._show_algorithm_benchmark_results(study, benchmark, selected, config, results)
            except Exception as exc:
                self._log("Algorithm-result display warning: %s" % exc)
                messagebox.showerror("Algorithm result display failed", str(exc))
            self.algo_run_btn.configure(state="normal")
            self.run_btn.config(state="normal")
            self.status.config(text="Algorithm benchmark complete — see Optimization and Plots.")
        else:
            _, fw, result, report = msg
            self.last_result = (fw, result, report)
            self._draw_profiles(fw, result)
            self._fill_table(result)
            self._fill_optimization_diagnostics(fw, result)
            self._push_result_to_plots(fw, result)
            successful = [er for er in result.strategies
                          if bool(er.info.get("optimizer_success", False))]
            if successful:
                self.animator.set_data(fw, result, run="best")
                headline = result.best
            else:
                self.animator.set_data(fw, result, run="baseline")
                headline = result.baseline
            self.animator.play()
            self.nb.select(self._anim_tab_index())
            rows_txt = "\n".join(
                f"{r['strategy']:45s} E={r['energy_Wh']:8.2f} Wh "
                f"T={r['time_s']:7.1f} s naive={r['saved_vs_baseline_pct']:5.1f}% "
                f"vs-rule={self._fmt_pct(r.get('saved_vs_stallaware_pct'))} "
                f"duration-matched={self._fmt_pct(r.get('saved_vs_stallaware_tm_pct'))} "
                f"[{r.get('status', 'ok')}]"
                for r in result.all_rows())
            env_diag = result.environment_diagnostics or {}
            env_line = "Environment coverage: not reported."
            if env_diag.get("coverage_status") != "not_applicable":
                env_line = (
                    "Environment coverage: method=%s; queries=%d; extrapolated=%d "
                    "(%.1f%%; %s). %s" % (
                        env_diag.get("method", "n/a"),
                        env_diag.get("queries", 0),
                        env_diag.get("extrapolated_queries", 0),
                        100.0 * env_diag.get("extrapolation_fraction", 0.0),
                        env_diag.get("coverage_status", "unknown"),
                        env_diag.get("note", "")))
            self._log(f"Scenario: {result.scenario}\n"
                      f"Mission: {fw.plan.name}  distance {fw.plan.total_distance:.0f} m\n"
                      + env_line + "\n" + rows_txt
                      + "\nnaive = vs the constant-speed baseline; vs-rule = vs "
                        "the admissible constant-speed rule; duration-matched "
                        "= like-for-like at equal flight time.")
            if successful:
                tm = headline.info.get("saved_vs_stallaware_tm_pct", float("nan"))
                tm_text = (f"{tm:.1f}%" if np.isfinite(tm) else "n/a")
                coverage_status = env_diag.get("coverage_status", "not_applicable")
                coverage_fraction = float(env_diag.get("extrapolation_fraction", 0.0))
                warning = ""
                if coverage_fraction > 0.05:
                    warning = (" WARNING: %.1f%% of environment queries were outside "
                               "the dataset domain; treat this run as diagnostic." %
                               (100.0 * coverage_fraction))
                self.status.config(
                    text=f"Done — best numerically/physically feasible strategy: {headline.label} "
                         f"(naive {headline.saved_pct:.1f}% | duration-matched "
                         f"{tm_text}).{warning} Watch the selected run in Animation.")
            else:
                self.status.config(
                    text="Run completed, but no selected optimizer produced a "
                         "numerically successful and physically feasible result. "
                         "Inspect Optimization and Log; Animation shows baseline.")
            self.run_btn.config(state="normal")
        self.root.after(150, self._poll_queue)

    def _show_algorithm_benchmark_results(self, study, benchmark, selected, config, results):
        """Show generic numerical benchmark results in the existing Optimization surface."""
        import tempfile
        from aeroendure.visualization import plot_algorithm_benchmark_surface
        if not results:
            raise ValueError("The selected algorithm study returned no results.")
        headers = {
            "method": "method", "completed": "done", "converged": "conv.",
            "physical": "feasible", "valid": "finite", "metric_1": "f(x)",
            "metric_2": "|gap|", "runtime_s": "time s",
            "evaluations": "evals", "iterations": "steps",
        }
        for key, label in headers.items():
            self.optimization_tree.heading(key, text=label)
        self.optimization_tree.delete(*self.optimization_tree.get_children())
        display_names = {"DifferentialEvolution": "Differential Evolution",
                         "GeneticAlgorithm": "Genetic Algorithm",
                         "GP-Bayesian (experimental)": "GP-Bayesian (exp.)"}
        for r in results:
            feasible = "n/a" if r.feasible is None else bool(r.feasible)
            self.optimization_tree.insert("", "end", values=(
                display_names.get(r.algorithm, r.algorithm), r.completed, r.converged, feasible,
                bool(r.completed and np.isfinite(r.f)), "%.3e" % r.f,
                "%.3e" % abs(r.f - algolab.BENCHMARKS[benchmark]["fmin"]),
                "%.4f" % r.runtime_s, r.n_evaluations, len(r.history)))
        label = algolab.STUDY_CATEGORIES[study]["label"]
        self.optimization_context_label.config(
            text=("ALGORITHM STUDY — %s | %s | %d methods. "
                  "Synthetic mathematical benchmark only; not aircraft data." %
                  (label, benchmark, len(selected))))
        out = os.path.join(tempfile.gettempdir(), "aeroendure_algorithm_surface.png")
        plot_algorithm_benchmark_surface(results, benchmark, out)
        self.optimization_viewer.set_image_file(out)
        extra = {
            "algorithm_benchmark_results": list(results),
            "algorithm_benchmark_name": benchmark,
            "algorithm_benchmark_study": study,
            "algorithm_benchmark_selected": list(selected),
            "algorithm_benchmark_settings": dict(config),
            "algorithm_benchmark_summary": [r.as_row() for r in results],
        }
        data_session = self.extra_tabs["data"].session
        for stale_key in ("energy_rows", "optimizer_rows", "optimizer_histories",
                          "optimizer_method_ids", "optimizer_metadata", "diag", "dt"):
            data_session.pop(stale_key, None)
        self.extra_tabs["data"].add_result_session(extra)
        self.extra_tabs["plots"].session_changed()
        self.algo_study_status.config(
            text="Completed %d method(s) on %s. See Optimization for the objective-surface paths and Plots for convergence/cost charts." %
                 (len(results), benchmark))
        self.nb.select(next(i for i in range(self.nb.index("end"))
                            if str(self.nb.tab(i, "text")) == "Optimization"))
        self._log("Abstract algorithm benchmark\nStudy: %s\nFunction: %s\n%s" %
                  (label, benchmark, "\n".join(
                      "%s: f=%.8g; gap=%.6g; completed=%s; converged=%s; feasible=%s; nfev=%d; runtime=%.4fs" %
                      (r.algorithm, r.f, abs(r.f - algolab.BENCHMARKS[benchmark]["fmin"]),
                       r.completed, r.converged, r.feasible, r.n_evaluations, r.runtime_s)
                      for r in results)))

    # ----------------------------------------------------
    # Result rendering
    # ----------------------------------------------------
    @staticmethod
    def _fmt_pct(v):
        import math as _m
        if v is None or (isinstance(v, float) and _m.isnan(v)):
            return "  n/a "
        return f"{float(v):5.1f}%"

    def _draw_profiles(self, fw, result):
        self.fig.clear()
        axes = self.fig.subplots(2, 2)
        self.fig.suptitle(f"{result.scenario} — {result.uav_label} "
                          f"({result.battery_name})")
        dist = fw.plan.distance_m
        series = [("Baseline", result.baseline, "-")] + \
                 [(er.label, er, "--") for er in result.strategies]
        panels = [("Ground speed (m/s)", "v_g", "v"),
                  ("Airspeed (m/s)", "V_a", "Va"),
                  ("Total power (W)", "P", "P_total"),
                  ("SOC", "SOC", "SOC")]
        for ax, (title, ylab, attr) in zip(axes.flat, panels):
            for lbl, er, style in series:
                ax.plot(dist, getattr(er, attr), style,
                        label=lbl.split("(")[0].strip(),
                        marker="" if style == "-" else ".")
            ax.set_title(title)
            ax.set_xlabel("Distance (m)")
            ax.set_ylabel(ylab)
            ax.grid(True)
            ax.legend(fontsize=8)
        self.fig.tight_layout(rect=[0, 0, 1, 0.96])
        buf = io.BytesIO()
        self.fig.savefig(buf, format="png")
        self.profiles_viewer.set_image_bytes(buf.getvalue(), name="simulation_profiles.png")
        self.fig_photo = self.profiles_viewer.photo

    def _fill_optimization_diagnostics(self, fw, result):
        """Render status and cost diagnostics for the mission-pipeline methods."""
        from matplotlib.figure import Figure
        pipeline_headers = {
            "method": "method", "completed": "done", "converged": "conv.",
            "physical": "feasible", "valid": "valid", "metric_1": "energy Wh",
            "metric_2": "duration s", "runtime_s": "time s",
            "evaluations": "evals", "iterations": "steps",
        }
        for key, label in pipeline_headers.items():
            self.optimization_tree.heading(key, text=label)
        self.optimization_context_label.config(
            text=("MISSION PIPELINE — methods optimize the speed/trajectory schedule on the "
                  "prescribed mission geometry; they do NOT redesign the route. Separate from "
                  "the mathematical benchmark study. Completion, convergence, validity and "
                  "model feasibility are distinct."))
        self.optimization_tree.delete(*self.optimization_tree.get_children())
        run_results = [result.baseline, *result.strategies]
        all_rows = result.all_rows()
        for idx, (er, row) in enumerate(zip(run_results, all_rows)):
            is_base = idx == 0
            completed = "baseline" if is_base else bool(er.info.get(
                "solver_completed", np.all(np.isfinite(er.v))))
            converged = "n/a" if is_base else bool(er.info.get(
                "solver_converged", er.info.get("numerical_success", False)))
            physical = bool(er.info.get("physical_feasible",
                                       result._stall_feasible(er))) if not is_base else result._stall_feasible(er)
            valid = bool(row.get("valid", False))
            self.optimization_tree.insert("", "end", values=(
                er.label, completed, converged, physical, valid,
                "%.3f" % er.E_total_Wh, "%.2f" % er.time_s,
                "%.3f" % float(row.get("optimizer_runtime_s", 0.0)),
                int(row.get("optimizer_nfev", 0)), int(row.get("optimizer_nit", 0))))

        labels = [er.label for er in run_results]
        energy = np.asarray([float(er.E_total_Wh) for er in run_results])
        duration = np.asarray([float(er.time_s) for er in run_results])
        rows_no_base = all_rows[1:]
        runtime = np.asarray([float(r.get("optimizer_runtime_s", 0.0)) for r in rows_no_base])
        nfev = np.asarray([float(r.get("optimizer_nfev", 0.0)) for r in rows_no_base])
        nit = np.asarray([float(r.get("optimizer_nit", 0.0)) for r in rows_no_base])
        fig = Figure(figsize=(13.0, 7.6), dpi=105)
        axes = fig.subplots(2, 3)
        x = np.arange(len(labels))
        colors = []
        for i, er in enumerate(run_results):
            if i == 0:
                colors.append("#64748b")
            else:
                row = all_rows[i]
                good = (bool(row.get("valid", False))
                        and bool(er.info.get("physical_feasible", False))
                        and bool(er.info.get("solver_converged", False)))
                colors.append("#27864b" if good else "#c47728")

        panels = [
            (axes[0, 0], energy, "Primary-storage energy", "Energy (Wh)"),
            (axes[0, 1], duration, "Mission duration", "Duration (s)"),
            (axes[0, 2], runtime, "Optimizer wall-clock cost", "Runtime (s)"),
            (axes[1, 0], nfev, "Objective evaluations", "Function evaluations"),
            (axes[1, 1], nit, "Iterations / generations / windows", "Reported count"),
        ]
        for ax, values, title, ylabel in panels:
            panel_x = x if len(values) == len(labels) else np.arange(len(values))
            panel_colors = colors if len(values) == len(labels) else colors[1:]
            ax.bar(panel_x, values, color=panel_colors)
            ax.set_title(title, fontsize=9)
            ax.set_ylabel(ylabel, fontsize=8)
            names = labels if len(values) == len(labels) else labels[1:]
            ax.set_xticks(panel_x)
            ax.set_xticklabels([v.split("(")[0].strip() for v in names],
                               rotation=22, ha="right", fontsize=6.5)
            ax.grid(True, axis="y", alpha=0.25)

        ax = axes[1, 2]
        ax.scatter(energy[0], duration[0], marker="s", color=colors[0], label="Baseline")
        for i, er in enumerate(result.strategies, start=1):
            ax.scatter(energy[i], duration[i], color=colors[i], label=er.label.split("(")[0].strip())
        for er in result.strategies:
            scan = er.info.get("pareto_scan")
            if scan:
                successful = [q for q in scan if np.isfinite(float(q.get("energy_Wh", np.nan)))
                              and np.isfinite(float(q.get("time_s", np.nan)))]
                if successful:
                    sx = [float(q["energy_Wh"]) for q in successful]
                    sy = [float(q["time_s"]) for q in successful]
                    ax.plot(sx, sy, "--o", markersize=3,
                            label="weighted-sum samples (not guaranteed Pareto front)")
                break
        ax.set_title("Energy-time comparison", fontsize=9)
        ax.set_xlabel("Primary-storage energy (Wh)", fontsize=8)
        ax.set_ylabel("Duration (s)", fontsize=8)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=6, loc="best")
        fig.suptitle("Selected optimizer pipeline — cost, outcome and feasibility diagnostics", fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
        self.optimization_viewer.set_image_bytes(buf.getvalue(),
                                                 name="optimization_diagnostics.png")

    def _fill_table(self, result):
        self.tree.delete(*self.tree.get_children())
        for row in result.all_rows():
            self.tree.insert("", "end", values=(
                row["vehicle"], row["strategy"], f"{row['energy_Wh']:.3f}",
                f"{row['time_s']:.1f}", f"{row['soc_end']:.4f}",
                f"{row['saved_vs_baseline_pct']:.1f}",
                self._fmt_pct(row.get("saved_vs_stallaware_pct")).strip(),
                self._fmt_pct(row.get("saved_vs_stallaware_tm_pct")).strip()))

    def _push_result_to_plots(self, fw, result):
        """Expose run diagnostics to Data/Plots using method-specific history metadata."""
        try:
            import numpy as _np
            best = result.best
            diag = best.info.get("energy_diagnostics", {})
            rows = result.all_rows()
            extra = {}
            if diag:
                extra["diag"] = diag
                extra["dt"] = _np.asarray(best.dt, dtype=float)
            extra["energy_rows"] = rows
            extra["optimizer_rows"] = rows
            histories = {}
            for er in result.strategies:
                label = er.label.split("(")[0].strip()
                multi = er.info.get("objective_histories_by_lambda")
                if isinstance(multi, dict) and multi:
                    for lam, values in multi.items():
                        key = "%s | λ=%s" % (label, lam)
                        histories[key] = {
                            "values": values,
                            "kind": "weighted-sum objective evaluations",
                            "x_label": "Objective function evaluation",
                            "y_label": "Normalized energy-time scalar objective",
                            "subtitle": "λ controls the energy/time weighting; values are not directly comparable across λ.",
                        }
                    continue
                hist = er.info.get("objective_history", er.info.get("fitness_history"))
                if hist is None:
                    continue
                kind = str(er.info.get("history_kind", "method-specific progress"))
                x_label = str(er.info.get("history_x_label", "Method-specific step"))
                y_label = str(er.info.get("history_y_label", "Method-specific objective"))
                histories[label] = {"values": hist, "kind": kind,
                                    "x_label": x_label, "y_label": y_label}
            if histories:
                extra["optimizer_histories"] = histories
            extra["optimizer_method_ids"] = list(self._selected_optimizer_ids())
            extra["optimizer_metadata"] = {
                key: {k: v for k, v in meta.items()
                      if k in ("label", "family", "what", "use", "limits", "constraints", "cost", "plots", "settings")}
                for key, meta in OPTIMIZER_CATALOG.items()
                if key in self._selected_optimizer_ids()
            }
            extra["vehicle"] = fw.uav
            data_session = self.extra_tabs["data"].session
            for stale_key in ("algorithm_benchmark_results", "algorithm_benchmark_name",
                              "algorithm_benchmark_study", "algorithm_benchmark_selected",
                              "algorithm_benchmark_settings", "algorithm_benchmark_summary"):
                data_session.pop(stale_key, None)
            self.extra_tabs["data"].add_result_session(extra)
            self.extra_tabs["plots"].session_changed()
        except Exception as exc:  # never break the main result display
            self._log("Plots-session warning: %s" % exc)

    def _log(self, text):
        self.log.config(state="normal")
        self.log.insert("end", text.rstrip() + "\n\n")
        self.log.see("end")
        self.log.config(state="disabled")

    # ----------------------------------------------------
    # Report saving (delegates to the real ReportManager)
    # ----------------------------------------------------
    def save_report(self):
        if self.last_result is None:
            messagebox.showinfo("No results", "Start a simulation first.")
            return
        fw, result, _ = self.last_result
        out = filedialog.askdirectory(title="Choose report output folder") or \
            os.path.join(os.getcwd(), "report_assets_gui")
        rep = ReportManager.generate([("gui_run", result)], out_dir=out,
                                     make_figures=True)
        self._log(f"Report saved: {rep['csv']}")
        self.status.config(text=f"Report saved to {out}")


def main():
    # Windows high-DPI: render crisp instead of blurry-and-misaligned
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    AeroEndureGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
