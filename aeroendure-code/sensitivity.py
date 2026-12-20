# -*- coding: utf-8 -*-
"""
AeroEndure sensitivity study (v2)
=================================
Parameter-importance ranking for UAV endurance predictions: sample the
input space (aero drag, induced factor, mass, prop efficiency, battery
resistance, capacity, wind severity), run the pipeline, and correlate each
parameter against (a) baseline energy and (b) optimizer savings.

Method: random global sampling + Spearman rank correlation -- a transparent
"Sobol-lite" screen that needs no special library. Sufficient to answer
"which parameter actually drives endurance?" and to prioritize where
model fidelity must be spent (the T3 paper question).

Usage:
    python -m aeroendure.sensitivity --runs 40
    python -m aeroendure.sensitivity --runs 200 --seed 7
    python -m aeroendure.sensitivity --runs 40 --fast   # baseline energy only

Outputs (report_assets_sens/):
    sensitivity_results.csv   per-run rows (params + E_base + saved%)
    sensitivity_summary.csv   Spearman rho per parameter (E_base, saved%)
    sensitivity_tornado.png   tornado chart of |rho|
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aeroendure.environment import TurbulentEnvironment
from aeroendure.mission import LoiterMission
from aeroendure.vehicles import Fixed_Wing, Multirotor
from aeroendure.energy import LithiumBattery
from aeroendure.optimizer import FullHorizonEnergyOptimizer
from aeroendure.framework import AeroEndureFramework

# parameter space: name -> (low, high) -- ranges chosen around the v1
# reference case (5 kg fixed-wing loiter, Li-ion 6S 10 Ah)
PARAM_SPACE = {
    "CD0":      (0.020, 0.050),
    "k_ind":    (0.050, 0.120),
    "mass_kg":  (3.5, 7.0),
    "eta_prop": (0.60, 0.80),
    "R_int_ohm": (0.010, 0.060),
    "Q_nom_Ah": (6.0, 14.0),
    "wind_max_mps": (5.0, 14.0),
}

# v2.4: diagnostic stall limit of the study's naive protocol (the vehicle
# itself carries no CL_max here; this only bounds the reference rules)
REF_CL_MAX = 1.2


def sample_parameters(n_runs: int, seed: int = 42) -> list:
    """Uniform random samples over PARAM_SPACE."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(int(n_runs)):
        rows.append({k: float(rng.uniform(lo, hi))
                     for k, (lo, hi) in PARAM_SPACE.items()})
    return rows


def build_case(p: dict):
    env = TurbulentEnvironment(turbulence_model="VonKarman",
                               base_speed=p["wind_max_mps"],
                               seed=42)
    mission = LoiterMission(center=(0, 0, 500), radius=250, n_loops=2,
                            v_nominal=15)
    uav = Fixed_Wing(mass=p["mass_kg"], S=0.4, CD0=p["CD0"],
                     k_ind=p["k_ind"], eta_prop=p["eta_prop"])
    battery = LithiumBattery(V_nom=22.2, Q_nom_Ah=p["Q_nom_Ah"],
                             R_int_ohm=p["R_int_ohm"])
    return env, mission, uav, battery


def run_one(p: dict, fast: bool = False) -> dict:
    """One sensitivity sample -> one CSV row with the v2.4 audit trail.

    The vehicle carries no CL_max (the v2.3 protocol); the diagnostic
    reference CL_max of the study (1.2) still gives the stall-aware and
    duration-matched metrics, and ``valid``/``optimizer_success``/
    ``baseline_energy_feasible`` say which rows may enter a mean (v2.3
    silently averaged every row, including infeasible ones).
    """
    env, mission, uav, battery = build_case(p)
    fw = AeroEndureFramework(env, mission, uav, battery, v_baseline=15.0,
                             label="sens", ref_cl_max=REF_CL_MAX)
    row = dict(p)
    # baseline energy (constant 15 m/s schedule)
    v0 = np.full(fw.N, fw.v_baseline)
    row["E_baseline_Wh"] = float(fw.evaluate(v0).E_total_Wh)
    row["loiter_km"] = float(fw.plan.total_distance) / 1000.0
    if not fast:
        res = fw.optimize([FullHorizonEnergyOptimizer()], enforce_stall=False)
        er = res.strategies[0]
        fl = res.row_flags(er)
        row.update({
            "E_best_Wh": float(er.E_total_Wh),
            "saved_pct": float(er.saved_pct),
            "saved_vs_stallaware_pct": fl["saved_vs_stallaware_pct"],
            "saved_vs_stallaware_tm_pct": fl["saved_vs_stallaware_tm_pct"],
            "alpha_tm": fl["stallaware_tm_alpha"],
            "optimizer_success": fl["optimizer_success"],
            "physical_feasible": fl["physical_feasible"],
            "valid": fl["valid"],
            "valid_vs_stallaware": fl["valid_vs_stallaware"],
            "valid_vs_stallaware_tm": fl["valid_vs_stallaware_tm"],
            "baseline_energy_feasible": fl["baseline_energy_feasible"],
            "unmet_energy_Wh": fl["unmet_energy_Wh"],
            "status": fl["status"],
        })
    return row


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    """Spearman rank correlation of every parameter vs outputs.

    v2.4: the naive ``saved_pct`` is correlated over VALID rows only (rows
    whose baseline delivered its energy; invalid rows are listed, never
    silently averaged), and the stall-aware / duration-matched metrics are
    correlated over the rows where they are defined."""
    from scipy.stats import spearmanr
    rows = []
    n_all = len(df)
    if "valid" in df.columns:
        keep = df["valid"].astype(bool)
    elif "saved_pct" in df.columns:
        keep = df["saved_pct"].notna()
    else:
        keep = df["E_baseline_Wh"].notna()      # fast mode: baseline only
    sub = df[keep]
    n_valid = len(sub)
    targets = ["E_baseline_Wh"]
    for extra in ("saved_pct", "saved_vs_stallaware_pct",
                  "saved_vs_stallaware_tm_pct"):
        if extra in df.columns and sub[extra].notna().any():
            targets.append(extra)
    for param in PARAM_SPACE:
        out = {"parameter": param, "low": PARAM_SPACE[param][0],
               "high": PARAM_SPACE[param][1], "n_valid": n_valid, "n_rows": n_all}
        for tgt in targets:
            data = sub[[param, tgt]].dropna()
            if len(data) < 3 or data[tgt].nunique() < 2:
                out[f"rho_{tgt}"] = np.nan
                out[f"p_{tgt}"] = np.nan
                continue
            rho, p = spearmanr(data[param], data[tgt])
            out[f"rho_{tgt}"] = round(float(rho), 3)
            out[f"p_{tgt}"] = round(float(p), 4)
        rows.append(out)
    return pd.DataFrame(rows)


def tornado(summary: pd.DataFrame, out_path: str):
    targets = [c for c in summary.columns if c.startswith("rho_")]
    fig, axes = plt.subplots(1, len(targets), figsize=(5.2 * len(targets), 4.2),
                             constrained_layout=True)
    if len(targets) == 1:
        axes = [axes]
    for ax, tgt in zip(axes, targets):
        s = summary.reindex(summary[tgt].abs().sort_values(ascending=False).index)
        colors = ["#d62728" if v < 0 else "#1f77b4" for v in s[tgt]]
        ax.barh(s["parameter"], s[tgt], color=colors, edgecolor="white")
        ax.axvline(0, color="0.3", lw=1)
        ax.set_title(f"Spearman rho vs {tgt.replace('rho_', '').replace('_', ' ')}")
        ax.set_xlabel("rank correlation (-1..1)")
        ax.grid(True, axis="x", alpha=.3)
        ax.invert_yaxis()
    fig.suptitle("AeroEndure sensitivity tornado (random global sampling)")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="AeroEndure sensitivity study")
    ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fast", action="store_true",
                    help="baseline energy only (skip the optimizer)")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    out_dir = args.out or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "report_assets_sens")
    os.makedirs(out_dir, exist_ok=True)

    print(f"AeroEndure sensitivity: {args.runs} random samples "
          f"(seed {args.seed}, {'fast' if args.fast else 'with optimizer'})")
    t0 = time.time()
    rows = []
    for i, p in enumerate(sample_parameters(args.runs, args.seed), 1):
        rows.append(run_one(p, fast=args.fast))
        if i % 10 == 0 or i == args.runs:
            print(f"  {i}/{args.runs} done ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "sensitivity_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"results -> {csv_path}")

    summary = analyze(df)
    summary_path = os.path.join(out_dir, "sensitivity_summary.csv")
    summary.to_csv(summary_path, index=False)
    print("\n=== Spearman rank correlations ===")
    print(summary.to_string(index=False))

    fig_path = os.path.join(out_dir, "sensitivity_tornado.png")
    tornado(summary, fig_path)
    print(f"figure  -> {fig_path}")

    meta = {"n_runs": args.runs, "seed": args.seed, "fast": bool(args.fast),
            "runtime_s": round(time.time() - t0, 1),
            "param_space": {k: list(v) for k, v in PARAM_SPACE.items()}}
    with open(os.path.join(out_dir, "sensitivity_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"total runtime {meta['runtime_s']} s")


if __name__ == "__main__":
    main()
