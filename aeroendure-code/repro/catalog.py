# -*- coding: utf-8 -*-
"""Experiment catalog for the paper reproduction package.

Every experiment of papers P1-P5 with a label, the module/function that runs
it, the recommended parameter presets and a rough runtime.  Used by the batch
CLI (``python -m aeroendure.repro``) and by the GUI's Paper Reproduction tab.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

# (module, experiment key, label, default kwargs, quick kwargs, paper kwargs)
CATALOG: List[Tuple[str, str, str, Dict, Dict, Dict]] = [
    ("paper_p1", "p1_model_checks", "P1 model checks (Eqs. 7-12, Table I)",
     {}, {}, {}),
    ("paper_p1", "p1_shear_table", "P1 Table II -- Horizontal Shear (2/5/10/15 m/s)",
     {"runs": 1, "max_iter": 1500}, {"runs": 1, "max_iter": 600},
     {"runs": 5, "max_iter": None, "budget_s": 30.0}),
    ("paper_p1", "p1_updraft_table", "P1 Table II -- Updraft (5 m/s band)",
     {"runs": 1, "max_iter": 4000}, {"runs": 1, "max_iter": 1200},
     {"runs": 5, "max_iter": None, "budget_s": 30.0}),
    ("paper_p1", "p1_realistic", "P1 realistic case 1 -- stand-in wind",
     {"case": 1, "max_iter": 3000}, {"case": 1, "max_iter": 1200},
     {"case": 1, "max_iter": None, "budget_s": 60.0}),
    ("paper_p1", "p1_realistic2", "P1 realistic case 2 -- stand-in wind",
     {"case": 2, "max_iter": 3000}, {"case": 2, "max_iter": 1200},
     {"case": 2, "max_iter": None, "budget_s": 60.0}),

    ("paper_p2", "p2_holding_table", "P2 Table 4 / Eqs. 22-28 -- holding geometry and energy",
     {}, {}, {}),
    ("paper_p2", "p2_flight_reference", "P2 Table 10 / Eqs. 29-31 -- flight-test reference energies",
     {}, {}, {}),
    ("paper_p2", "p2_battery", "P2 Eqs. 32-34 -- battery sizing",
     {}, {}, {}),
    ("paper_p2", "p2_turn_model", "P2 Eqs. 9-21 -- steady turn / cruise model (calibrated)",
     {}, {}, {}),
    ("paper_p2", "p2_consistency", "P2 internal consistency flags",
     {}, {}, {}),

    ("paper_p3", "p3_model_checks", "P3 Eqs. 5-12 checks with the Table 2 parameters",
     {}, {}, {}),
    ("paper_p3", "p3_estimator", "P3 Exp I -- NDOB estimator validation (sim stand-in)",
     {"trials": 3}, {"trials": 1}, {"trials": 3}),
    ("paper_p3", "p3_ablation", "P3 Exp II -- 2x2 ablation (sim stand-in, config 1)",
     {"config": 1, "legs": 12}, {"config": 1, "legs": 4}, {"config": 1, "legs": 55}),

    ("paper_p4", "p4_model_checks", "P4 Table 2 / Prop. 1 / Eqs. 3-8 closed-form checks",
     {}, {}, {}),
    ("paper_p4", "p4_discretisation", "P4 Eqs. 21-24 -- discretisation-error Monte Carlo",
     {"n_samples": 4194304}, {"n_samples": 262144}, {"n_samples": 4194304}),
    ("paper_p4", "p4_strategies", "P4 Table 5 -- planning strategies (synthetic stand-in)",
     {}, {}, {}),
    ("paper_p4", "p4_alpha_sweep", "P4 Fig. 8 -- alpha sweep (synthetic stand-in)",
     {}, {}, {}),
    ("paper_p4", "p4_grid_sensitivity", "P4 Table 4 -- grid sensitivity (synthetic stand-in)",
     {}, {}, {}),

    ("paper_p5", "p5_energy_checks", "P5 Eqs. 19-26 checks with the Table 1 parameters",
     {}, {}, {}),
    ("paper_p5", "p5_steady", "P5 Table 3 -- steady wind at 4 directions",
     {}, {}, {}),
    ("paper_p5", "p5_comparison", "P5 Tables 5-7 -- A* vs LPA* vs WA-LPA* (dynamic wind)",
     {"dynamic_wind": True, "obstacles": True}, {}, {"dynamic_wind": True, "obstacles": True}),
    ("paper_p5", "p5_comparison5", "P5 Table 5 -- steady wind + static obstacles",
     {"dynamic_wind": False, "obstacles": True}, {"dynamic_wind": False, "obstacles": True},
     {"dynamic_wind": False, "obstacles": True}),
    ("paper_p5", "p5_comparison7", "P5 Table 7 -- dynamic wind + moving obstacle",
     {"dynamic_wind": True, "obstacles": True, "moving_obstacle": True},
     {"dynamic_wind": True, "obstacles": True, "moving_obstacle": True},
     {"dynamic_wind": True, "obstacles": True, "moving_obstacle": True}),
    ("paper_p5", "p5_dynamic", "P5 Table 4 -- dynamic replanning (stand-in)",
     {"scenarios": 5}, {"scenarios": 2}, {"scenarios": 5}),
    ("paper_p5", "p5_sensitivity", "P5 Table 2 -- trigger sensitivity (stand-in)",
     {"runs": 3}, {"runs": 1}, {"runs": 10}),
]


def experiments() -> Dict[str, List[Dict]]:
    """Catalog grouped by module (paper)."""
    out: Dict[str, List[Dict]] = {}
    for module, key, label, default, quick, paper in CATALOG:
        out.setdefault(module, []).append({
            "module": module, "key": key, "label": label,
            "default": default, "quick": quick, "paper": paper})
    return out


def find(key: str) -> Dict:
    for module, k, label, default, quick, paper in CATALOG:
        if k == key:
            return {"module": module, "key": key, "label": label,
                    "default": default, "quick": quick, "paper": paper}
    raise KeyError("unknown experiment %r (see catalog.CATALOG)" % key)


def run_experiment(key: str, preset: str = "default", **overrides):
    """Import the module lazily, resolve the preset kwargs, apply overrides and run."""
    import importlib
    entry = find(key)
    if key == "p1_realistic2":
        entry = dict(entry)
        entry["key"] = "p1_realistic"
        overrides = dict(overrides or {})
        overrides.setdefault("case", 2)
        key = "p1_realistic"
    if key in ("p5_comparison5", "p5_comparison7"):
        entry = dict(entry)
        entry["key"] = "p5_comparison"
        key = "p5_comparison"
    mod = importlib.import_module("aeroendure.repro." + entry["module"])
    fn = getattr(mod, key) if hasattr(mod, key) else None
    if fn is None:
        fn = mod.EXPERIMENTS[key][0]
    kwargs = dict(entry["default"] if preset == "default" else
                  entry["quick"] if preset == "quick" else entry["paper"])
    kwargs.update(overrides)
    return fn(**kwargs), entry


__all__ = ["CATALOG", "experiments", "find", "run_experiment"]
