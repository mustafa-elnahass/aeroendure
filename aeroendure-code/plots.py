# -*- coding: utf-8 -*-
"""
AeroEndure plots (v2): small plotting helpers beyond ReportManager.
Currently: the energy-vs-time Pareto front for MultiObjectiveEnergyTimeOptimizer.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_pareto(pareto_scan, out_path: str, title: str = "Energy vs time Pareto scan"):
    """
    Plot the lambda sweep produced by MultiObjectiveEnergyTimeOptimizer
    (`result.info["pareto_scan"]`): energy on x, flight time on y, points
    annotated with lambda. Saves a PNG and returns the path.
    """
    E = [row["energy_Wh"] for row in pareto_scan]
    T = [row["time_s"] for row in pareto_scan]
    lam = [row["lambda"] for row in pareto_scan]

    fig, ax = plt.subplots(figsize=(7.0, 4.6), constrained_layout=True)
    ax.plot(E, T, "-o", color="#1f77b4", lw=1.6, ms=6)
    for e, t, l in zip(E, T, lam):
        ax.annotate(f"$\\lambda$={l:g}", (e, t), textcoords="offset points",
                    xytext=(8, 5), fontsize=9)
    ax.set_xlabel("Total energy (Wh)")
    ax.set_ylabel("Total flight time (s)")
    ax.set_title(title)
    ax.grid(True, alpha=.3)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path
