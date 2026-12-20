"""Run AeroEndure's coastal fixed-wing delivery research case.

This executable example runs *inside the AeroEndure package*. It compares
frozen/pre-sampled and dynamic/time-updated environmental queries, then
performs a bounded waypoint-geometry sweep with a nested speed-trajectory
optimisation for each candidate. The route sweep is discrete and finite; it
is NOT a continuous path planner, obstacle-avoidance system, or flight-control
algorithm.

The included environmental grid is a deterministic synthetic coastal-like
field for software/method testing. It is not a real observation, forecast, or
reanalysis. See DATA_SOURCES.md for real coastal data options and the format
limitations of the present importer.

Run from ``software/AeroEndure_v2``::

    python examples/coastal_delivery_pipeline/run_pipeline.py --output /path/to/output
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Permit direct execution from a source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aeroendure.envdata import EnvDataEnvironment, EnvDataRecord
from aeroendure.energy import LithiumBattery
from aeroendure.framework import AeroEndureFramework
from aeroendure.mission import DeliveryMission
from aeroendure.optimizer import (FullHorizonEnergyOptimizer,
                                  AccelerationConstrainedEnergyOptimizer,
                                  SmoothedTimeConstrainedOptimizer)
from aeroendure.vehicles import Fixed_Wing

HERE = Path(__file__).resolve().parent
ORIGIN = (36.80, -76.05)
MIDPOINT_Y_CANDIDATES_M = (500.0, 1750.0, 3000.0, 4250.0, 5500.0)
REFERENCE_MIDPOINT_Y_M = 3000.0
WIND_MODES = ("frozen",)


def load_record() -> EnvDataRecord:
    return EnvDataRecord.from_csv(str(HERE / "coastal_benchmark.csv"))


def make_framework(record: EnvDataRecord, midpoint_y_m: float,
                   wind_mode: str, *, N: int = 60) -> AeroEndureFramework:
    env = EnvDataEnvironment(record, method="auto", origin=ORIGIN,
                             time_offset_s=0.0, extrapolation="flag-nearest")
    mission = DeliveryMission(
        waypoints=[
            (0.0, 0.0, 100.0),
            (5000.0, float(midpoint_y_m), 120.0),
            (10000.0, 3000.0, 120.0),
        ],
        payload_on_leg=[1.5, 0.5],
        v_nominal=18.0,
    )
    aircraft = Fixed_Wing(
        mass=5.0, S=0.45, CD0=0.032, k_ind=0.075,
        eta_prop=0.78, CL_max=1.35,
    )
    battery = LithiumBattery(
        V_nom=22.2, Q_nom_Ah=20.0, R_int_ohm=0.025,
    )
    return AeroEndureFramework(
        env, mission, aircraft, battery,
        v_baseline=18.0, v_bounds=(12.0, 28.0), N=N,
        wind_mode=wind_mode, include_climb_power=True,
        include_turn_power=True, stall_margin=1.05, truth_seed=42,
        label=f"Delivery_y{midpoint_y_m:.0f}_{wind_mode}",
    )


def run_candidate(record: EnvDataRecord, midpoint_y_m: float,
                  wind_mode: str) -> tuple[AeroEndureFramework, object]:
    fw = make_framework(record, midpoint_y_m, wind_mode, N=30)
    results = fw.optimize(
        [AccelerationConstrainedEnergyOptimizer(
            max_accel_mps2=0.75, maxiter=300, ftol=1e-8)],
        enforce_stall=True,
    )
    return fw, results


def row_for(fw, results, route_y: float, wind_mode: str, strategy: str) -> dict:
    row = next(r for r in results.all_rows() if r["strategy"] == strategy)
    row = dict(row)
    row.update({
        "wind_mode": wind_mode,
        "route_midpoint_y_m": float(route_y),
        "route_start_xyz_m": [0.0, 0.0, 100.0],
        "route_midpoint_xyz_m": [5000.0, float(route_y), 120.0],
        "route_end_xyz_m": [10000.0, 3000.0, 120.0],
    })
    return row


def plot_environment_field(record: EnvDataRecord, outdir: Path):
    lats = np.unique(record.lat[np.isfinite(record.lat)])
    lons = np.unique(record.lon[np.isfinite(record.lon)])
    x = np.empty((len(lats), len(lons)))
    y = np.empty_like(x)
    uu = np.empty_like(x)
    vv = np.empty_like(x)
    t_ref, alt_ref = 1800.0, 120.0
    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            q = record.interp((t_ref, float(lat), float(lon), alt_ref), method="multilinear")
            uu[i, j] = q["values"]["u"]
            vv[i, j] = q["values"]["v"]
            from aeroendure.envdata import R_EARTH_M
            x[i, j] = R_EARTH_M * np.deg2rad(lon - ORIGIN[1]) * np.cos(np.deg2rad(ORIGIN[0]))
            y[i, j] = R_EARTH_M * np.deg2rad(lat - ORIGIN[0])
    fig, ax = plt.subplots(figsize=(8, 6))
    cs = ax.contourf(x, y, uu, levels=14)
    fig.colorbar(cs, ax=ax, label="Eastward wind u (m/s)")
    ax.quiver(x, y, uu, vv, color="black", alpha=0.75)
    ax.set(title="Synthetic coastal-like wind field (t = 1800 s, z = 120 m)",
           xlabel="Local east coordinate x (m)", ylabel="Local north coordinate y (m)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(outdir / "environment_wind_field.png", dpi=170)
    plt.close(fig)


def save_route_geometry(outdir: Path):
    fig, ax = plt.subplots(figsize=(8, 6))
    for y_mid in MIDPOINT_Y_CANDIDATES_M:
        pts = np.array([[0.0, 0.0], [5000.0, y_mid], [10000.0, 3000.0]])
        ax.plot(pts[:, 0], pts[:, 1], marker="o", label=f"midpoint y = {y_mid:.0f} m")
    ax.scatter([0, 10000], [0, 3000], marker="s", label="fixed endpoints", zorder=5)
    ax.set(title="Bounded waypoint route candidates (geometry sweep)",
           xlabel="Local east coordinate x (m)", ylabel="Local north coordinate y (m)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "route_candidates.png", dpi=170)
    plt.close(fig)


def plot_route_tradeoff(rows: list[dict], outdir: Path):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    markers = {"frozen": "o", "dynamic": "s"}
    for mode in WIND_MODES:
        block = [r for r in rows if r["wind_mode"] == mode and r["strategy"] != "Baseline"]
        ok = [r for r in block if r["optimizer_success"] and r["stall_feasible"]
              and r["unmet_energy_Wh"] <= 1e-9 and r["environment_extrapolation_fraction"] == 0.0]
        if ok:
            ax.scatter([r["time_s"] for r in ok], [r["energy_Wh"] for r in ok],
                       marker=markers[mode], label=f"{mode} (feasible/converged)")
            for r in ok:
                ax.annotate(f"y={r['route_midpoint_y_m']:.0f}",
                            (r["time_s"], r["energy_Wh"]), xytext=(4, 4),
                            textcoords="offset points", fontsize=7)
        else:
            ax.plot([], [], marker=markers[mode], linestyle="", label=f"{mode}: no valid cases")
    ax.set(title="Delivery candidate energy–time trade-off",
           xlabel="Optimized mission duration (s)", ylabel="Battery energy drawn (Wh)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "route_energy_time_tradeoff.png", dpi=170)
    plt.close(fig)


def plot_speed_profiles(reference_run, outdir: Path):
    fw, res = reference_run
    chosen = next((r for r in res.strategies
                   if r.info.get("optimizer_success", False)
                   and r.info.get("acceleration_feasible", False)), None)
    if chosen is None:
        raise RuntimeError("Reference route has no converged acceleration-bounded schedule")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(fw.plan.distance_m, chosen.v,
            label="acceleration-bounded optimized schedule")
    ax.plot(fw.plan.distance_m, res.baseline.v, linestyle="--",
            alpha=0.75, label="constant-speed baseline")
    ax.set(title="Speed schedule on the prescribed reference delivery path",
           xlabel="Along-path distance (m)", ylabel="Ground speed (m/s)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "speed_schedule_comparison.png", dpi=170)
    plt.close(fig)


def plot_wind_mode_comparison(comparison: dict, outdir: Path):
    names = ["Constant-speed baseline", "Optimized schedule"]
    frozen = [comparison["baseline"]["frozen"]["energy_Wh"],
              comparison["optimized_schedule"]["frozen"]["energy_Wh"]]
    dynamic = [comparison["baseline"]["dynamic"]["energy_Wh"],
               comparison["optimized_schedule"]["dynamic"]["energy_Wh"]]
    x = np.arange(len(names))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.bar(x - width / 2, frozen, width, label="frozen wind")
    ax.bar(x + width / 2, dynamic, width, label="time-updated wind")
    ax.set_xticks(x, names)
    ax.set_ylabel("Battery energy drawn (Wh)")
    ax.set_title("Wind-mode effect on identical speed schedules")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "wind_mode_energy_comparison.png", dpi=170)
    plt.close(fig)


def generate_summary(payload: dict, outdir: Path):
    route = payload["best_sampled_route"]
    lines = [
        "# AeroEndure coastal electric fixed-wing delivery study",
        "",
        "**Scope:** synthetic-data research benchmark; offline simulation only.",
        "",
        "## Configuration",
        "",
        "- Aircraft: 5.0 kg electric fixed-wing model; wing area 0.45 m².",
        "- Battery: lithium model, 22.2 V, 20 Ah, 0.025 Ω internal resistance (444 Wh nominal energy).",
        "- Payload schedule: 1.5 kg on leg 1, 0.5 kg on leg 2.",
        "- Reference path: (0, 0, 100) → (5000, 3000, 120) → (10000, 3000, 120) m.",
        "- Optimized variable: ground-speed schedule on each prescribed waypoint geometry, with a piecewise-constant tangential-acceleration bound of 0.75 m/s² (an explicit illustrative assumption, not aircraft-calibrated).",
        "- Additional path study: discrete comparison of five intermediate waypoint northings.",
        "- Wind cases: frozen/pre-sampled and dynamic/time-updated; both use deterministic interpolated synthetic fields.",
        "- Wind treatment: full wind vector is transformed into the local path frame; crosswind contributes to relative-airspeed magnitude and the wind-aware stall bound.",
        "- Physical checks: wind-aware stall margin, payload-dependent mass, climb power, coordinated-turn load factor, and bounded tangential acceleration.",
        "",
        "## Best tested route candidate",
        "",
    ]
    if route.get("valid_result"):
        lines += [
            f"- Wind mode: **{route['wind_mode']}**.",
            f"- Midpoint northing: **{route['route_midpoint_y_m']:.0f} m**.",
            f"- Energy: **{route['energy_Wh']:.3f} Wh**.",
            f"- Duration: **{route['time_s']:.2f} s**.",
            f"- Route distance: **{route['distance_m']:.1f} m**.",
            f"- Optimizer: **{route['optimizer_method']}** (converged; stall feasible; no environmental extrapolation).",
        ]
    else:
        lines.append("No route candidate met all declared validity conditions; inspect the CSV diagnostics.")
    wind_cmp = payload.get("wind_mode_comparison", {})
    if wind_cmp:
        f_opt = wind_cmp["optimized_schedule"]["frozen"]["energy_Wh"]
        d_opt = wind_cmp["optimized_schedule"]["dynamic"]["energy_Wh"]
        delta_pct = 100.0 * (d_opt - f_opt) / max(f_opt, 1e-12)
        lines += [
            "",
            "## Frozen versus time-updated wind on identical schedules",
            "",
            f"- Constant-speed baseline: {wind_cmp['baseline']['frozen']['energy_Wh']:.3f} Wh (frozen) versus {wind_cmp['baseline']['dynamic']['energy_Wh']:.3f} Wh (time-updated).",
            f"- Acceleration-bounded optimized schedule: {f_opt:.3f} Wh (frozen) versus {d_opt:.3f} Wh (time-updated).",
            f"- Time-updated wind changes the optimized-schedule energy by {delta_pct:+.3f}% in this synthetic field.",
            "- Both schedules are re-evaluated with the same geometry and speed profile within each paired comparison; this isolates wind sampling mode rather than comparing two different optimizer outputs.",
        ]
    lines += [
        "",
        "## Interpretation limits",
        "",
        "This is a numerical software benchmark, not an aircraft performance certification or field validation. The environmental field is synthetic and deliberately contains smooth spatial, temporal, and altitude gradients. The geometry study is a finite waypoint sweep, not continuous route optimisation. It does not include obstacle avoidance, terrain clearance, actuator dynamics, structural loads, no-fly constraints, or flight-control commands. The coordinated-turn power term is a reduced-order curvature-based penalty and does not impose a bank-angle or minimum-turn-radius constraint. The waypoint geometry remains a polyline; instantaneous heading changes at waypoint corners are not replaced with turn-radius-constrained fillets. The aircraft aerodynamic and battery parameters are illustrative, not identified from a real aircraft test campaign.",
        "",
        "Energy differences are meaningful only within this declared model and dataset. Do not interpret them as expected real-world savings. Use real, appropriately resolved and vertically representative data plus model calibration for a stronger study.",
        "",
        "## Included outputs",
        "",
        "- `coastal_results.json`: full case configuration and summarized metrics.",
        "- `route_candidate_comparison.csv`: baseline and optimized rows for every mode/route candidate.",
        "- `optimizer_comparison.csv`: L-BFGS-B and SLSQP on the reference path (solver status retained).",
        "- `route_candidates.png`, `route_energy_time_tradeoff.png`, `speed_schedule_comparison.png`, `environment_wind_field.png`.",
        "- `DATA_SOURCES.md`: links to real environmental data sources and compatibility notes.",
        "",
    ]
    (outdir / "study_summary.md").write_text("\n".join(lines), encoding="utf-8")


def run(outdir: Path) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    record = load_record()
    if record.recommend_interpolation()[0] != "multilinear":
        raise RuntimeError("The coastal benchmark is expected to form a complete multi-axis tensor grid.")

    print("[study] plotting input environment and candidate geometry", flush=True)
    save_route_geometry(outdir)
    plot_environment_field(record, outdir)

    route_rows = []
    runs = {}

    # Discrete geometry sweep under one fixed (pre-sampled) environment.
    for y_mid in MIDPOINT_Y_CANDIDATES_M:
        print(f"[study] running frozen route candidate y={y_mid:.0f} m", flush=True)
        fw, result = run_candidate(load_record(), y_mid, "frozen")
        runs[("frozen", y_mid)] = (fw, result)
        for r in result.all_rows():
            row = dict(r)
            row["wind_mode"] = "frozen"
            row["route_midpoint_y_m"] = float(y_mid)
            route_rows.append(row)
        opt_row = next((r for r in result.all_rows() if r["strategy"] != "Baseline"), {})
        print(f"[study] completed frozen y={y_mid:.0f}: {opt_row.get('status', 'no optimizer row')}", flush=True)

    # Controlled wind-mode comparison: evaluate identical speed schedules
    # under frozen and time-updated environmental samples. This avoids
    # confounding a changed optimizer schedule with a changed wind query mode.
    print("[study] evaluating identical reference schedules under frozen and dynamic wind", flush=True)
    frozen_ref_fw, frozen_ref_result = runs[("frozen", REFERENCE_MIDPOINT_Y_M)]
    acceleration_result = next((r for r in frozen_ref_result.strategies
                                if r.info.get("acceleration_feasible", False)
                                and r.info.get("optimizer_success", False)), None)
    if acceleration_result is None:
        raise RuntimeError("Reference geometry has no valid acceleration-bounded solution")
    reference_schedules = {
        "baseline": np.asarray(frozen_ref_result.baseline.v, dtype=float),
        "optimized_schedule": np.asarray(acceleration_result.v, dtype=float),
    }

    def one_evaluation(mode: str, schedule: np.ndarray, label: str):
        fw_eval = make_framework(load_record(), REFERENCE_MIDPOINT_Y_M, mode, N=30)
        evaluated = fw_eval.evaluate(schedule, label=label)
        diag = fw_eval._environment_diagnostics()
        return {
            "energy_Wh": float(evaluated.E_total_Wh),
            "time_s": float(evaluated.time_s),
            "soc_end": float(evaluated.soc_end),
            "stall_feasible": bool(evaluated.info.get("stall_feasible", False)),
            "unmet_energy_Wh": float(evaluated.info.get("unmet_energy_Wh", 0.0)),
            "environment_diagnostics": diag,
        }

    wind_mode_comparison = {}
    for case_name, schedule in reference_schedules.items():
        # Frozen baseline is the ordinary pipeline result; for the optimized
        # schedule use the frozen framework's own full evaluation.
        if case_name == "baseline":
            frozen_metric = {
                "energy_Wh": float(frozen_ref_result.baseline.E_total_Wh),
                "time_s": float(frozen_ref_result.baseline.time_s),
                "soc_end": float(frozen_ref_result.baseline.soc_end),
                "stall_feasible": bool(frozen_ref_result.baseline.info.get("stall_feasible", False)),
                "unmet_energy_Wh": float(frozen_ref_result.baseline.info.get("unmet_energy_Wh", 0.0)),
                "environment_diagnostics": dict(frozen_ref_result.environment_diagnostics),
            }
        else:
            frozen_metric = {
                "energy_Wh": float(acceleration_result.E_total_Wh),
                "time_s": float(acceleration_result.time_s),
                "soc_end": float(acceleration_result.soc_end),
                "stall_feasible": bool(acceleration_result.info.get("stall_feasible", False)),
                "unmet_energy_Wh": float(acceleration_result.info.get("unmet_energy_Wh", 0.0)),
                "environment_diagnostics": dict(frozen_ref_result.environment_diagnostics),
            }
        dynamic_metric = one_evaluation("dynamic", schedule,
                                        f"{case_name} schedule under dynamic wind")
        wind_mode_comparison[case_name] = {
            "frozen": frozen_metric,
            "dynamic": dynamic_metric,
            "relative_energy_change_pct": 100.0 * (
                dynamic_metric["energy_Wh"] - frozen_metric["energy_Wh"]
            ) / max(frozen_metric["energy_Wh"], 1e-12),
        }

    # Compare unconstrained speed scheduling, bounded acceleration, and the
    # existing smoothed/time-limited formulation on the same reference path.
    print("[study] comparing speed optimizers on the reference geometry", flush=True)
    comparison_fw = make_framework(load_record(), REFERENCE_MIDPOINT_Y_M, "frozen", N=30)
    comparison_result = comparison_fw.optimize([
        FullHorizonEnergyOptimizer(maxiter=25),
        AccelerationConstrainedEnergyOptimizer(
            max_accel_mps2=0.75, maxiter=300, ftol=1e-8),
        SmoothedTimeConstrainedOptimizer(lam=0.01, time_frac=1.05, maxiter=25),
    ], enforce_stall=True)
    optimizer_rows = []
    for r in comparison_result.all_rows():
        row = dict(r)
        row["wind_mode"] = "frozen"
        row["route_midpoint_y_m"] = REFERENCE_MIDPOINT_Y_M
        optimizer_rows.append(row)

    def valid_candidate(row):
        return (row.get("strategy") != "Baseline"
                and bool(row.get("optimizer_success"))
                and bool(row.get("stall_feasible"))
                and bool(row.get("acceleration_feasible"))
                and float(row.get("unmet_energy_Wh", 0.0)) <= 1e-9
                and float(row.get("environment_extrapolation_fraction", 1.0)) == 0.0)

    candidate_rows = [r for r in route_rows if valid_candidate(r)]
    best_row = min(candidate_rows, key=lambda r: float(r["energy_Wh"])) if candidate_rows else None
    print("[study] generating plots and tabular outputs", flush=True)
    plot_route_tradeoff(route_rows, outdir)
    plot_speed_profiles((frozen_ref_fw, frozen_ref_result), outdir)
    plot_wind_mode_comparison(wind_mode_comparison, outdir)

    route_csv = outdir / "route_candidate_comparison.csv"
    with route_csv.open("w", newline="", encoding="utf-8") as fh:
        fields = sorted({k for row in route_rows for k in row if not isinstance(row[k], (list, dict))})
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in route_rows:
            writer.writerow({k: row.get(k) for k in fields})

    optimizer_csv = outdir / "optimizer_comparison.csv"
    with optimizer_csv.open("w", newline="", encoding="utf-8") as fh:
        fields = sorted({k for row in optimizer_rows for k in row if not isinstance(row[k], (list, dict))})
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in optimizer_rows:
            writer.writerow({k: row.get(k) for k in fields})

    wind_csv = outdir / "wind_mode_comparison.csv"
    with wind_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=(
            "schedule", "wind_mode", "energy_Wh", "time_s", "soc_end",
            "stall_feasible", "unmet_energy_Wh", "extrapolated_queries",
            "extrapolation_fraction", "relative_energy_change_pct"))
        writer.writeheader()
        for case_name, pair in wind_mode_comparison.items():
            for mode in ("frozen", "dynamic"):
                m = pair[mode]
                diag = m.get("environment_diagnostics", {})
                writer.writerow({
                    "schedule": case_name, "wind_mode": mode,
                    "energy_Wh": m["energy_Wh"], "time_s": m["time_s"],
                    "soc_end": m["soc_end"], "stall_feasible": m["stall_feasible"],
                    "unmet_energy_Wh": m["unmet_energy_Wh"],
                    "extrapolated_queries": diag.get("extrapolated_queries"),
                    "extrapolation_fraction": diag.get("extrapolation_fraction"),
                    "relative_energy_change_pct": pair["relative_energy_change_pct"] if mode == "dynamic" else 0.0,
                })

    route_summaries = []
    for y_mid in MIDPOINT_Y_CANDIDATES_M:
        fw, res = runs[("frozen", y_mid)]
        best = next((r for r in res.strategies
                     if r.info.get("optimizer_success", False)
                     and r.info.get("acceleration_feasible", False)), None)
        route_summaries.append({
            "wind_mode": "frozen",
            "route_midpoint_y_m": float(y_mid),
            "distance_m": float(fw.plan.total_distance),
            "baseline_energy_Wh": float(res.baseline.E_total_Wh),
            "baseline_time_s": float(res.baseline.time_s),
            "best_optimizer_energy_Wh": float(best.E_total_Wh) if best is not None else None,
            "best_optimizer_time_s": float(best.time_s) if best is not None else None,
            "optimizer_converged": bool(best is not None),
            "acceleration_limit_mps2": 0.75,
            "max_abs_longitudinal_accel_mps2": float(best.info.get("max_abs_longitudinal_accel_mps2")) if best is not None else None,
            "environment_diagnostics": dict(res.environment_diagnostics),
            "all_rows": res.all_rows(),
        })

    comparison_summaries = []
    for row in optimizer_rows:
        comparison_summaries.append({k: row.get(k) for k in (
            "strategy", "energy_Wh", "time_s", "saved_vs_baseline_pct",
            "saved_vs_stallaware_pct", "saved_vs_stallaware_tm_pct", "valid",
            "optimizer_success", "solver_completed", "solver_converged",
            "stall_feasible", "unmet_energy_Wh", "status",
            "optimizer_method", "optimizer_nfev", "optimizer_nit",
            "acceleration_model", "acceleration_limit_mps2",
            "max_abs_longitudinal_accel_mps2", "acceleration_feasible",
            "environment_method", "environment_extrapolated_queries",
            "environment_extrapolation_fraction", "environment_coverage_status")})

    best_route = ({k: best_row.get(k) for k in (
        "wind_mode", "route_midpoint_y_m", "energy_Wh", "time_s", "distance_m",
        "optimizer_method", "optimizer_success", "stall_feasible",
        "acceleration_limit_mps2", "max_abs_longitudinal_accel_mps2",
        "acceleration_feasible", "environment_extrapolation_fraction")}
        if best_row else {"valid_result": False})
    best_route["valid_result"] = bool(best_row)

    payload = {
        "study": "AeroEndure coastal electric fixed-wing delivery research benchmark",
        "study_scope": "offline simulation; fixed-geometry speed-trajectory optimization with discrete waypoint sweep and controlled frozen-vs-time-updated wind evaluation",
        "environment_dataset": {
            "file": "coastal_benchmark.csv",
            "kind": "synthetic deterministic coastal-like field; not observations/reanalysis/forecast",
            "rows": int(len(record.time)),
            "grid_shape": record.grid_shape(),
            "bounds": record.bounds(),
            "interpolation_recommendation": record.recommend_interpolation(),
        },
        "aircraft": {"type": "electric fixed-wing model", "mass_kg": 5.0,
                     "wing_area_m2": 0.45, "CD0": 0.032, "induced_drag_factor": 0.075,
                     "propulsive_efficiency": 0.78, "CL_max": 1.35},
        "battery": {"chemistry": "lithium model", "nominal_voltage_V": 22.2,
                    "capacity_Ah": 20.0, "nominal_energy_Wh": 444.0,
                    "internal_resistance_ohm": 0.025},
        "mission": {"type": "delivery", "start_xyz_m": [0, 0, 100],
                    "intermediate_x_m": 5000, "end_xyz_m": [10000, 3000, 120],
                    "payload_per_leg_kg": [1.5, 0.5], "nominal_ground_speed_mps": 18.0},
        "simulation": {"N": 30, "ground_speed_bounds_mps": [12.0, 28.0],
                       "stall_margin": 1.05, "include_climb_power": True,
                       "include_coordinated_turn_power": True,
                       "longitudinal_acceleration_limit_mps2": 0.75,
                       "acceleration_limit_status": "explicit illustrative benchmark assumption; not identified from aircraft data",
                       "environmental_time_reference": "mission-relative seconds; offset=0"},
        "route_study": {"description": "five sampled midpoint northings under frozen wind; not a continuous path optimizer",
                        "midpoint_y_candidates_m": list(MIDPOINT_Y_CANDIDATES_M),
                        "candidates": route_summaries},
        "wind_mode_comparison": wind_mode_comparison,
        "optimizer_comparison_reference_geometry": comparison_summaries,
        "best_sampled_route": best_route,
        "artifacts": [p.name for p in sorted(outdir.iterdir()) if p.is_file()],
        "validation_notes": [
            "No real meteorological data are bundled; the environment is synthetic and reproducible.",
            "Only finite, converged, stall-feasible, energy-feasible, acceleration-bounded, in-domain candidates are eligible for the best-sampled-route summary.",
            "The route study is discrete waypoint sampling; it is not continuous path optimization.",
            "The 0.75 m/s^2 longitudinal acceleration limit is a transparent illustrative assumption, not calibrated aircraft data.",
            "Crosswind contributes to relative-airspeed magnitude, but lateral flight-path feasibility, crab angle, sideslip and control-authority limits are not modelled.",
            "No obstacle avoidance, terrain clearance, bank-angle constraints, aircraft calibration, flight control, or field test is claimed.",
        ],
    }
    (outdir / "coastal_results.json").write_text(json.dumps(payload, indent=2, allow_nan=True), encoding="utf-8")
    generate_summary(payload, outdir)
    print("[study] complete", flush=True)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "outputs")
    args = parser.parse_args()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run(args.output)
    print(json.dumps({
        "output": str(args.output),
        "best_sampled_route": result["best_sampled_route"],
        "route_candidates": len(result["route_study"]["candidates"]),
        "optimizer_comparison": result["optimizer_comparison_reference_geometry"],
        "warnings": [str(w.message) for w in caught],
    }, indent=2))
