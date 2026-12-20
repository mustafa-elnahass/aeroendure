"""Reproduce the loiter geometry and speed-scheduling verification.

This test is intentionally zero-wind and uses a generic fixed-wing/battery
parameter set. It verifies the prescribed circular path and the optimizer's
speed schedule on that path; it is not flight-controller validation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))

from aeroendure.environment import BaseEnvironment
from aeroendure.energy import LithiumBattery
from aeroendure.framework import AeroEndureFramework
from aeroendure.mission import LoiterMission
from aeroendure.optimizer import AccelerationConstrainedEnergyOptimizer
from aeroendure.vehicles import Fixed_Wing


def run(outdir: Path) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    center = (0.0, 0.0, 120.0)
    radius_m = 80.0
    loops = 2.0
    n_points = 100
    mission = LoiterMission(center=center, radius=radius_m, n_loops=loops,
                            v_nominal=18.0)
    plan = mission.build(N=n_points)
    radial = np.hypot(plan.positions[:, 0] - center[0],
                      plan.positions[:, 1] - center[1])
    radius_error = np.abs(radial - radius_m)
    analytic_length = 2.0 * np.pi * radius_m * loops

    aircraft = Fixed_Wing(mass=5.0, S=0.45, CD0=0.032, k_ind=0.075,
                          eta_prop=0.78, CL_max=1.35)
    battery = LithiumBattery(V_nom=22.2, Q_nom_Ah=20.0, R_int_ohm=0.025)
    fw = AeroEndureFramework(
        BaseEnvironment(), mission, aircraft, battery,
        v_baseline=18.0, v_bounds=(12.0, 28.0), N=n_points,
        include_climb_power=False, include_turn_power=True,
        stall_margin=1.05, label="loiter_geometry_verification",
    )
    results = fw.optimize([
        AccelerationConstrainedEnergyOptimizer(max_accel_mps2=0.75,
                                                maxiter=300, ftol=1e-8)
    ], enforce_stall=True)
    optimized = next((r for r in results.strategies
                      if r.info.get("optimizer_success", False)), None)
    if optimized is None:
        raise RuntimeError("Loiter speed-schedule optimiser did not converge")

    optimized_accel = np.diff(optimized.v ** 2) / (2.0 * np.diff(plan.distance_m))
    metrics = {
        "mission": "LoiterMission",
        "pattern": "circle",
        "radius_m": radius_m,
        "loops": loops,
        "sampled_points": n_points,
        "radius_max_abs_error_m": float(np.max(radius_error)),
        "path_length_m": float(plan.total_distance),
        "analytic_length_m": float(analytic_length),
        "path_length_abs_error_m": float(abs(plan.total_distance - analytic_length)),
        "turn_power_enabled": True,
        "turn_load_factor_min": float(np.min(fw._load_factors(np.full(n_points, 18.0)))),
        "turn_load_factor_max": float(np.max(fw._load_factors(np.full(n_points, 18.0)))),
        "results": [
            {
                "strategy": "Baseline",
                "energy_Wh": float(results.baseline.E_total_Wh),
                "time_s": float(results.baseline.time_s),
                "soc_end": float(results.baseline.soc_end),
            },
            {
                "strategy": optimized.label,
                "energy_Wh": float(optimized.E_total_Wh),
                "time_s": float(optimized.time_s),
                "soc_end": float(optimized.soc_end),
                "optimizer_success": bool(optimized.info.get("optimizer_success")),
                "stall_feasible": bool(optimized.info.get("stall_feasible")),
                "acceleration_limit_mps2": 0.75,
                "max_abs_longitudinal_accel_mps2": float(np.max(np.abs(optimized_accel))),
                "acceleration_feasible": bool(optimized.info.get("acceleration_feasible")),
            },
        ],
        "limitations": [
            "The optimizer changes the speed schedule on fixed circular geometry; it does not design the loiter path.",
            "Zero-wind synthetic/ISA environment; no aircraft-level or closed-loop controller validation.",
        ],
    }
    (outdir / "loiter_verification.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(plan.positions[:, 0], plan.positions[:, 1], label="generated loiter path")
    theta = np.linspace(0, 2 * np.pi, 400)
    ax.plot(center[0] + radius_m * np.cos(theta),
            center[1] + radius_m * np.sin(theta), linestyle="--",
            label="analytic reference circle")
    ax.set_aspect("equal", adjustable="box")
    ax.set(title="LoiterMission geometry verification",
           xlabel="Local east coordinate x (m)", ylabel="Local north coordinate y (m)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "loiter_geometry_verification.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(plan.distance_m, results.baseline.v, label="constant-speed baseline")
    ax.plot(plan.distance_m, optimized.v, label="optimized speed schedule")
    ax.set(title="Speed scheduling along the prescribed circular loiter path",
           xlabel="Along-path distance (m)", ylabel="Ground speed (m/s)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "loiter_speed_schedule.png", dpi=180)
    plt.close(fig)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    print(json.dumps(run(args.output), indent=2))
