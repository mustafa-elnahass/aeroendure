# -*- coding: utf-8 -*-
"""
AeroEndure Monte-Carlo study (v2.4)
===================================
Uncertainty quantification of the optimizer benefit: run the full pipeline
over N randomized environments (Von Karman turbulence seeds + wind-speed
dispersion) and report the three saving metrics of the v2.4 audit trail.

Three saving metrics are reported (audit AE-126)
------------------------------------------------
saved_pct                  vs the naive constant-speed baseline.  Only a
                           number when that baseline delivered its energy
                           (baseline_energy_feasible); v2.3's ~50% headline
                           came from this comparison against a schedule that
                           flies below the stall margin.
saved_vs_stallaware_pct   vs the admissible constant-speed rule
                           clip(v_baseline, lo_i, hi_i).
saved_vs_stallaware_tm_pct vs the DURATION-MATCHED admissible rule
                           clip(alpha v_baseline, lo_i, hi_i) with alpha
                           bisected so the rule's flight time equals the
                           strategy's (the like-for-like headline).  NaN when
                           no admissible rule reproduces the duration.

Protocols
---------
naive     (--prefix mc100):  v2.3 protocol, no stall bound enforced, the
                             reference CL_max is a *diagnostic* only.
stall-safe (--stall-safe --cl-max 1.2): the vehicle carries CL_max, the
                             optimizers are bound by the stall-safe box.

Outputs (per prefix):
    <prefix>results.csv     per-run rows with all audit-trail columns
    <prefix>summary.csv      mean/sigma/percentiles per strategy (3 metrics)
    <prefix>savings.png      histograms of the naive metric (legacy view)
    <prefix>savings_stallaware.png
    <prefix>savings_stallaware_tm.png   (the headline view)
    <prefix>meta.json        protocol + runtime metadata

Usage:
    python -m aeroendure.monte_carlo --seeds 100
    python -m aeroendure.monte_carlo --seeds 100 --stall-safe --cl-max 1.2
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aeroendure.environment import TurbulentEnvironment
from aeroendure.mission import LoiterMission
from aeroendure.vehicles import Fixed_Wing, Multirotor
from aeroendure.energy import LithiumBattery, BatteryOCV1RC
from aeroendure.optimizer import (FullHorizonEnergyOptimizer,
                          SmoothedTimeConstrainedOptimizer,
                          MPCRecedingHorizonOptimizer)
from aeroendure.framework import AeroEndureFramework


def build_case(seed: int, wind: float, vehicle: str = "fixedwing",
               battery: str = "liion", stall_safe: bool = False,
               cl_max: float = None):
    env = TurbulentEnvironment(turbulence_model="VonKarman",
                               base_speed=wind, seed=seed)
    mission = LoiterMission(center=(0, 0, 500), radius=250, n_loops=2,
                            v_nominal=15)
    if vehicle == "multirotor":
        uav = Multirotor(mass=4.0, n_rotors=6, rotor_radius=0.15,
                         A_parasitic=0.15, Cd_parasitic=1.0, eta=0.7)
    else:
        uav = Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08, eta_prop=0.7,
                         CL_max=(cl_max if stall_safe else None))
    if battery == "ocv":
        bat = BatteryOCV1RC(V_nom=22.2, Q_nom_Ah=10.0)
    else:
        bat = LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0)
    return env, mission, uav, bat


def run_one(seed: int, wind: float, vehicle: str = "fixedwing",
            battery: str = "liion", wind_mode: str = "frozen",
            include_turn_power: bool = False, stall_safe: bool = False,
            cl_max: float = None) -> list:
    """One Monte-Carlo run; returns one row per strategy incl. the audit
    trail (three saving metrics, validity flags, status reasons)."""
    env, mission, uav, battery = build_case(seed, wind, vehicle=vehicle,
                                            battery=battery,
                                            stall_safe=stall_safe,
                                            cl_max=cl_max)
    fw = AeroEndureFramework(env, mission, uav, battery,
                             v_baseline=15.0, label=f"mc_seed{seed}",
                             wind_mode=wind_mode,
                             include_turn_power=include_turn_power,
                             ref_cl_max=(None if stall_safe else cl_max))
    result = fw.optimize([FullHorizonEnergyOptimizer(),
                          SmoothedTimeConstrainedOptimizer(),
                          MPCRecedingHorizonOptimizer(horizon=12)],
                         enforce_stall=stall_safe)
    rows = []
    for r in result.all_rows():
        rows.append({
            "seed": seed, "wind_mps": round(wind, 2),
            "vehicle": r["vehicle"], "strategy": r["strategy"],
            "energy_Wh": round(r["energy_Wh"], 4),
            "time_s": round(r["time_s"], 2),
            "soc_end": round(r["soc_end"], 5),
            "saved_pct": round(r["saved_vs_baseline_pct"], 3),
            "valid": bool(r["valid"]),
            "valid_vs_stallaware": bool(r["valid_vs_stallaware"]),
            "valid_vs_stallaware_tm": bool(r["valid_vs_stallaware_tm"]),
            "baseline_energy_feasible": bool(r["baseline_energy_feasible"]),
            "baseline_stall_feasible": bool(r["baseline_stall_feasible"]),
            "stallaware_reference_energy_feasible":
                bool(r["stallaware_reference_energy_feasible"]),
            "stallaware_tm_energy_feasible":
                bool(r["stallaware_tm_energy_feasible"]),
            "stallaware_reference_Wh": r["stallaware_reference_Wh"],
            "T_saref_s": r["T_saref_s"],
            "saved_vs_stallaware_pct": r["saved_vs_stallaware_pct"],
            "saved_vs_stallaware_tm_pct": r["saved_vs_stallaware_tm_pct"],
            "stallaware_tm_alpha": r["stallaware_tm_alpha"],
            "unmet_energy_Wh": r["unmet_energy_Wh"],
            "stall_envelope_empty": bool(r["stall_envelope_empty"]),
            "optimizer_success": bool(r["optimizer_success"]),
            "status": r["status"],
        })
    return rows


# ---- row filters (the honest "which rows may enter a mean") -------------
def valid_rows(df):
    """Strategy rows that converged AND whose baseline delivered its
    energy (saved_pct is a number)."""
    m = (df["strategy"] != "Baseline") & df["valid"].astype(bool)
    return df[m]


def valid_sa_rows(df):
    """Rows additionally meaningful against the stall-aware reference."""
    m = (df["strategy"] != "Baseline") & df["valid_vs_stallaware"].astype(bool)
    return df[m]


def valid_tm_rows(df):
    """Rows whose DURATION-MATCHED metric is defined (the headline set)."""
    import pandas as pd
    m = (df["strategy"] != "Baseline") & \
        df["valid_vs_stallaware_tm"].astype(bool) & \
        df["saved_vs_stallaware_tm_pct"].notna()
    return df[m]


def summarize(results_csv_path: str, out_dir: str, prefix: str = "monte_carlo_"):
    """Legacy + stall-aware + duration-matched summaries and three figures."""
    import pandas as pd
    df = pd.read_csv(results_csv_path)
    strat = [s for s in df["strategy"].unique() if s != "Baseline"]

    def agg(frame, col):
        d = frame.groupby("strategy")[col]
        out = d.agg(["count", "mean", "std", "min", "max"]).round(2)
        for p in (5, 50, 95):
            out[f"p{p}"] = d.quantile(p / 100).round(2)
        return out.reset_index()

    parts = []
    legacy = agg(df[df["strategy"] != "Baseline"], "saved_pct")
    legacy.insert(1, "metric", "saved_vs_baseline_pct (naive)")
    parts.append(legacy)
    for col, tag in (("saved_vs_stallaware_pct", "saved_vs_stallaware_pct"),
                     ("saved_vs_stallaware_tm_pct",
                      "saved_vs_stallaware_tm_pct (duration-matched)")):
        sub = df[(df["strategy"] != "Baseline") & df[col].notna()]
        if len(sub):
            sa = agg(sub, col)
            sa.insert(1, "metric", tag)
            parts.append(sa)
        else:
            empty = legacy.iloc[0:0].copy()
            empty.insert(1, "metric", tag)
            parts.append(empty)
    summary = pd.concat(parts, ignore_index=True)
    summary_path = os.path.join(out_dir, f"{prefix}summary.csv")
    summary.to_csv(summary_path, index=False)

    # three figures, one per metric
    figures = []
    for col, fname, note in (
            ("saved_pct", f"{prefix}savings.png",
             "vs naive constant-speed baseline (only meaningful when that "
             "baseline is energy- and stall-feasible)"),
            ("saved_vs_stallaware_pct", f"{prefix}savings_stallaware.png",
             "vs the admissible constant-speed rule clip(v_base, lo, hi)"),
            ("saved_vs_stallaware_tm_pct", f"{prefix}savings_stallaware_tm.png",
             "vs the DURATION-MATCHED admissible rule (like-for-like; NaN "
             "when no rule reproduces the duration)")):
        fig, axes = plt.subplots(1, len(strat),
                                  figsize=(4.2 * len(strat), 3.8),
                                  sharey=True, constrained_layout=True)
        if len(strat) == 1:
            axes = [axes]
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        for ax, name, c in zip(axes, strat, colors):
            vals = df.loc[df["strategy"] == name, col].dropna().values
            if len(vals) == 0:
                ax.set_visible(False)
                continue
            ax.hist(vals, bins=14, color=c, alpha=.75, edgecolor="white")
            ax.axvline(vals.mean(), color="k", ls="--", lw=1.4,
                       label=f"mean {vals.mean():.1f}%")
            ax.axvline(np.percentile(vals, 5), color="0.4", ls=":", lw=1.2,
                       label=f"p5 {np.percentile(vals, 5):.1f}%")
            ax.axvline(np.percentile(vals, 95), color="0.4", ls=":", lw=1.2,
                       label=f"p95 {np.percentile(vals, 95):.1f}%")
            short = name.split("(")[0].strip()
            ax.set_title(f"{short}\n$\\mu$={vals.mean():.1f}%  "
                         f"$\\sigma$={vals.std(ddof=1):.1f}%  n={len(vals)}")
            ax.set_xlabel("Energy saved (%)")
            ax.legend(fontsize=8)
        axes[0].set_ylabel("runs")
        fig.suptitle(f"AeroEndure Monte-Carlo - {df['seed'].nunique()} runs\n"
                     f"saving metric: {note}", fontsize=11)
        p = os.path.join(out_dir, fname)
        fig.savefig(p, dpi=150)
        plt.close(fig)
        figures.append(p)
    return summary, figures


def main():
    ap = argparse.ArgumentParser(description="AeroEndure Monte-Carlo study")
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--wind-min", type=float, default=3.0)
    ap.add_argument("--wind-max", type=float, default=12.0)
    ap.add_argument("--vehicle", choices=["fixedwing", "multirotor"],
                    default="fixedwing")
    ap.add_argument("--battery", choices=["liion", "ocv"], default="liion")
    ap.add_argument("--wind-mode", choices=["frozen", "dynamic"],
                    default="frozen",
                    help="frozen = v1 paper case; dynamic = re-sample wind "
                         "at each candidate schedule (honest MPC)")
    ap.add_argument("--turn-power", action="store_true",
                    help="include banked-turn load-factor power")
    ap.add_argument("--stall-safe", action="store_true",
                    help="stall-safe protocol: vehicle carries CL_max and "
                         "optimizers are bound by the stall-safe speed box "
                         "(naive protocol = v2.3 behaviour, diagnostic "
                         "reference only)")
    ap.add_argument("--cl-max", type=float, default=1.2,
                    help="CL_max for the stall-safe protocol / the naive "
                         "protocol's diagnostic reference")
    ap.add_argument("--out-dir", type=str, default=None,
                    help="output directory (default: ../report_assets_mc)")
    ap.add_argument("--prefix", type=str, default="monte_carlo_",
                    help="output file prefix")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "report_assets_mc")
    os.makedirs(out_dir, exist_ok=True)

    protocol = ("stall-safe (CL_max %.2f, margin 1.05, optimizers bound by "
                "the stall-safe box)" % args.cl_max) if args.stall_safe else \
        ("naive (no stall bound enforced, v2.3 protocol; the reference "
         "CL_max %.2f is diagnostic only)" % args.cl_max)
    print(f"AeroEndure Monte-Carlo: {args.seeds} runs, wind "
          f"{args.wind_min}-{args.wind_max} m/s (uniform), vehicle="
          f"{args.vehicle}, battery={args.battery}, wind_mode="
          f"{args.wind_mode}, turn_power={args.turn_power}")
    print(f"protocol: {protocol}")
    t0 = time.time()
    all_rows = []
    for i, seed in enumerate(range(1, args.seeds + 1), 1):
        rng = np.random.default_rng(seed)
        wind = float(rng.uniform(args.wind_min, args.wind_max))
        all_rows.extend(run_one(seed, wind, vehicle=args.vehicle,
                                battery=args.battery,
                                wind_mode=args.wind_mode,
                                include_turn_power=args.turn_power,
                                stall_safe=args.stall_safe,
                                cl_max=args.cl_max))
        if i % 10 == 0 or i == args.seeds:
            print(f"  {i}/{args.seeds} done ({time.time() - t0:.0f}s)",
                  flush=True)

    import pandas as pd
    df = pd.DataFrame(all_rows)
    csv_path = os.path.join(out_dir, f"{args.prefix}results.csv")
    df.to_csv(csv_path, index=False)
    print(f"results -> {csv_path}")

    summary, figures = summarize(csv_path, out_dir, prefix=args.prefix)
    print("\n=== Monte-Carlo summary (three saving metrics) ===")
    print(summary.to_string(index=False))

    meta = {
        "n_runs": args.seeds,
        "wind_range_mps": [args.wind_min, args.wind_max],
        "scenario": f"Loiter(250m,2 loops,500m) + {args.vehicle} + "
                    f"{args.battery} battery",
        "optimizers": ["Primary L-BFGS-B", "Secondary SLSQP", "MPC horizon-12"],
        "wind_mode": args.wind_mode,
        "include_turn_power": bool(args.turn_power),
        "protocol": protocol,
        "stall_safe": bool(args.stall_safe),
        "cl_max": float(args.cl_max),
        "saving_metrics": {
            "saved_pct": "vs naive constant-speed baseline (valid only "
                         "when that baseline delivered all energy)",
            "saved_vs_stallaware_pct": "vs admissible constant-speed rule "
                                       "clip(v_baseline, lo_i, hi_i)",
            "saved_vs_stallaware_tm_pct": "vs duration-matched admissible "
                                          "rule clip(alpha*v_baseline, lo_i, "
                                          "hi_i), alpha from bisection",
        },
        "runtime_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, f"{args.prefix}meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    for p in figures:
        print(f"figure  -> {p}")
    print(f"total runtime {meta['runtime_s']} s")


if __name__ == "__main__":
    main()
