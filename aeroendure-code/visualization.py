# -*- coding: utf-8 -*-
"""
AeroEndure scientific visualization modules (v2.4)
====================================================
Part IV (environmental visualization) + Part V (model-diagnostics
plotting registry) of the v2.4 mandate.

Every figure is a *scientific quantity* with units, a descriptive title, a
legend and source attribution; comparison figures share color scales.  All
exports go to PNG / PDF / SVG.  This module never produces decorative plots.

Plot registry (Part V): ``PLOT_REGISTRY`` maps a plot key -> (category,
function, requires); the GUI/CLI enumerates only plots whose inputs exist
in the current session (no dead buttons).
"""
from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_STYLE = {
    "figure.dpi": 130,
    "savefig.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
}

_CMAP_WIND = "viridis"          # speed magnitude maps share this scale


def _apply_style():
    plt.rcParams.update(DEFAULT_STYLE)


def _finish(fig, out_path, title_meta: str = ""):
    """Save a finished figure and close it (single exit path)."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# ================================================================
# A. Horizontal wind-field maps (Part IV)
# ================================================================
def plot_speed_contour(lats, lons, speed, out_path, level_alt: Optional[float] = None,
                      source: str = "user dataset", vmin=None, vmax=None):
    """Filled contour of wind speed (m/s) at one level."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(7.5, 5.5), constrained_layout=True)
    lat_g, lon_g, s_g = map(np.asarray, (lats, lons, speed))
    cs = ax.tricontourf(lon_g, lat_g, s_g, levels=14, cmap=_CMAP_WIND,
                        vmin=vmin, vmax=vmax)
    cb = fig.colorbar(cs, ax=ax)
    cb.set_label("wind speed (m/s)")
    ax.set_xlabel("longitude (degrees east)")
    ax.set_ylabel("latitude (degrees north)")
    lvl = f" at {level_alt:g} m MSL" if level_alt is not None else ""
    ax.set_title(f"Horizontal wind speed{lvl}")
    _annotate_source(ax, source)
    return _finish(fig, out_path)


def plot_wind_quiver(lats, lons, u, v, out_path, level_alt: Optional[float] = None,
                     speed=None, source: str = "user dataset"):
    """Vector quiver map of the horizontal wind at one level."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(7.5, 5.5), constrained_layout=True)
    lat_g, lon_g, u_g, v_g = map(np.asarray, (lats, lons, u, v))
    spd = speed if speed is not None else np.hypot(u_g, v_g)
    q = ax.quiver(lon_g, lat_g, u_g, v_g, spd, cmap=_CMAP_WIND, pivot="mid",
                  scale=60, width=0.0022)
    fig.colorbar(q, ax=ax).set_label("wind speed (m/s)")
    ax.set_xlabel("longitude (degrees east)")
    ax.set_ylabel("latitude (degrees north)")
    lvl = f" at {level_alt:g} m MSL" if level_alt is not None else ""
    ax.set_title(f"Horizontal wind vectors{lvl} (length ~ speed, color = speed)")
    _annotate_source(ax, source)
    return _finish(fig, out_path)


def plot_wind_barbs(lats, lons, u, v, out_path, level_alt: Optional[float] = None,
                    source: str = "user dataset", stride: int = 2):
    """Wind barbs (standard meteorological convention)."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(7.5, 5.5), constrained_layout=True)
    lat_g, lon_g, u_g, v_g = map(np.asarray, (lats, lons, u, v))
    s = slice(None, None, max(int(stride), 1))
    ax.barbs(lon_g[s], lat_g[s], u_g[s], v_g[s], length=5.2, linewidth=0.5)
    ax.set_xlabel("longitude (degrees east)")
    ax.set_ylabel("latitude (degrees north)")
    lvl = f" at {level_alt:g} m MSL" if level_alt is not None else ""
    ax.set_title(f"Horizontal wind barbs{lvl} (barb = 5 m/s)")
    _annotate_source(ax, source)
    return _finish(fig, out_path)


def plot_streamlines(lats, lons, u, v, out_path, level_alt: Optional[float] = None,
                     source: str = "user dataset"):
    """Streamline map (only for well-populated grids; interpolation is
    linear on the regular grid built from the samples)."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(7.5, 5.5), constrained_layout=True)
    lon_g, lat_g = np.meshgrid(np.linspace(min(lons), max(lons), 60),
                               np.linspace(min(lats), max(lats), 60))
    from scipy.interpolate import griddata
    ug = griddata((lons, lats), u, (lon_g, lat_g), method="linear")
    vg = griddata((lons, lats), v, (lon_g, lat_g), method="linear")
    spd = np.hypot(ug, vg)
    strm = ax.streamplot(lon_g, lat_g, ug, vg, color=spd, cmap=_CMAP_WIND,
                        density=1.1, linewidth=0.9)
    fig.colorbar(strm.lines, ax=ax).set_label("wind speed (m/s)")
    ax.set_xlabel("longitude (degrees east)")
    ax.set_ylabel("latitude (degrees north)")
    lvl = f" at {level_alt:g} m MSL" if level_alt is not None else ""
    ax.set_title(f"Horizontal wind streamlines{lvl} (grid-linear interpolation)")
    _annotate_source(ax, source)
    return _finish(fig, out_path)


def _annotate_source(ax, source: str):
    ax.text(0.99, 0.01, f"source: {source}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7, color="0.35")


# ================================================================
# B. Vertical atmospheric structure (Part IV)
# ================================================================
def plot_profile(alt, value, out_path, quantity="wind speed", unit="m/s",
                 site: str = "", source: str = "user dataset",
                 compare: Optional[Tuple[str, np.ndarray]] = None):
    """Vertical profile of any scalar quantity; optional second series
    (e.g. reanalysis vs sounding) on shared axes."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(5.6, 6.4), constrained_layout=True)
    ax.plot(np.asarray(value), np.asarray(alt), "-o", ms=2.4, lw=1.2,
            label=quantity)
    if compare is not None:
        ax.plot(np.asarray(compare[1]), np.asarray(alt), "--s", ms=2.2, lw=1.1,
                color="0.5", label=compare[0])
        ax.legend()
    ax.set_xlabel(f"{quantity} ({unit})")
    ax.set_ylabel("altitude (m MSL)")
    site_s = f" — {site}" if site else ""
    ax.set_title(f"{quantity} profile{site_s}")
    _annotate_source(ax, source)
    return _finish(fig, out_path)


def plot_time_height(times, alts, values, out_path, quantity="wind speed",
                     unit="m/s", source: str = "user dataset"):
    """Time-height (Hovmuller) diagram of one quantity."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
    t_g, a_g = np.meshgrid(np.asarray(times), np.asarray(alts))
    pcm = ax.pcolormesh(t_g, a_g, np.asarray(values), cmap=_CMAP_WIND,
                        shading="nearest")
    fig.colorbar(pcm, ax=ax).set_label(f"{quantity} ({unit})")
    ax.set_xlabel("time (s since dataset epoch)")
    ax.set_ylabel("altitude (m MSL)")
    ax.set_title(f"{quantity} time-height diagram")
    _annotate_source(ax, source)
    return _finish(fig, out_path)


# ================================================================
# C. Temporal wind behaviour (Part IV)
# ================================================================
def plot_time_series(times, value, out_path, quantity="wind speed",
                     unit="m/s", compare=None, source: str = "user dataset"):
    """Time series with optional second dataset for comparison."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(8.2, 4.2), constrained_layout=True)
    ax.plot(times, value, "-o", ms=2.0, lw=1.1, label=quantity)
    if compare is not None:
        ax.plot(times, compare, "--", lw=1.0, color="0.5",
                label=quantity + " (reference)")
    ax.set_xlabel("time (s since dataset epoch)")
    ax.set_ylabel(f"{quantity} ({unit})")
    ax.set_title(f"{quantity} time series")
    if compare is not None:
        ax.legend()
    _annotate_source(ax, source)
    return _finish(fig, out_path)


def plot_direction_series(times, dirs_deg, out_path, source: str = "user dataset"):
    """Meteorological 'from' direction time series (circular axis)."""
    _apply_style()
    fig = plt.figure(figsize=(8.2, 4.2))
    ax = fig.add_subplot(1, 1, 1)
    sc = ax.scatter(times, np.asarray(dirs_deg) % 360.0, c=times,
                    cmap="twilight", s=8)
    ax.set_ylim(0, 360)
    ax.set_yticks([0, 90, 180, 270, 360])
    ax.set_yticklabels(["N (0)", "E (90)", "S (180)", "W (270)", "N (360)"])
    ax.set_xlabel("time (s since dataset epoch)")
    ax.set_ylabel("wind direction (from)")
    ax.set_title("Wind-direction time series (meteorological from-convention)")
    _annotate_source(ax, source)
    fig.tight_layout()
    return _finish(fig, out_path)


# ================================================================
# D. Turbulence diagnostics (Part IV) — support numerical verification
# ================================================================
def plot_autocorrelation(series, dt, out_path, theory_tau: Optional[float] = None,
                         label="component", source: str = "model"):
    """Empirical autocorrelation with optional exponential fit marker."""
    _apply_style()
    x = np.asarray(series, dtype=float) - np.mean(series)
    n = len(x)
    lags = np.arange(0, n // 2)
    ac = np.array([np.dot(x[:n - lag], x[lag:]) / (np.var(x) * (n - lag) or 1.0)
                   for lag in lags])
    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    ax.plot(lags * dt, ac, "-o", ms=2.0, lw=1.0, label=label)
    if theory_tau is not None:
        ax.plot(lags * dt, np.exp(-lags * dt / theory_tau), "--", lw=1.0,
                color="0.4", label=f"exp(-t/tau), tau={theory_tau:g} s (theory)")
    ax.axhline(0.0, color="0.6", lw=0.6)
    ax.set_xlabel("lag (s)")
    ax.set_ylabel("autocorrelation (-)")
    ax.set_title(f"Autocorrelation of {label} (timestep {dt:g} s)")
    ax.legend()
    _annotate_source(ax, source)
    return _finish(fig, out_path)


def plot_psd_comparison(series, dt, out_path, theory_phi=None, theory_omega=None,
                        label="component", source: str = "model"):
    """Welch PSD of a generated series against the intended theoretical
    spectrum (numerical model verification, Part IV D)."""
    from scipy.signal import welch
    _apply_style()
    f, P = welch(np.asarray(series, dtype=float), fs=1.0 / dt, nperseg=min(512, len(series) // 2))
    fig, ax = plt.subplots(figsize=(6.6, 4.2), constrained_layout=True)
    ax.loglog(f, P, label=label + " (Welch)")
    if theory_phi is not None and theory_omega is not None:
        ax.loglog(theory_omega / (2 * np.pi), theory_phi, "--", lw=1.0,
                  color="0.4", label="target spectrum")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("PSD ((m/s)^2/Hz)")
    ax.set_title(f"Power spectral density of {label} vs intended spectrum")
    ax.legend()
    _annotate_source(ax, source)
    return _finish(fig, out_path)


# ================================================================
# E. Forecast / reference comparison (Part IV)
# ================================================================
def plot_forecast_vs_reference(times, forecast, reference, out_path,
                               quantity="wind speed", unit="m/s",
                               lead_times=None, source: str = "user datasets"):
    """Forecast series against a reference series (e.g. reanalysis/sounding),
    plus error panel and bias/RMSE annotation."""
    _apply_style()
    f = np.asarray(forecast, dtype=float)
    r = np.asarray(reference, dtype=float)
    err = f - r
    bias = float(np.mean(err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 6.2), sharex=True,
                             constrained_layout=True)
    axes[0].plot(times, r, "-o", ms=2, lw=1.0, color="0.4", label="reference")
    axes[0].plot(times, f, "-o", ms=2, lw=1.0, color="#d62728",
                label="forecast")
    axes[0].set_ylabel(f"{quantity} ({unit})")
    axes[0].legend()
    axes[0].set_title(f"Forecast vs reference — bias {bias:+.3g} {unit}, "
                      f"RMSE {rmse:.3g} {unit}")
    axes[1].plot(times, err, "-o", ms=2, lw=1.0, color="#1f77b4")
    axes[1].axhline(0.0, color="0.6", lw=0.6)
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel(f"error forecast - reference ({unit})")
    if lead_times is not None:
        axes[1].set_xlabel("forecast lead time (h)")
    _annotate_source(axes[1], source)
    return _finish(fig, out_path)


# ================================================================
# F. Model-diagnostics registry (Part V)
# ================================================================
def plot_drag_polar(vehicle, out_path, Va_grid=None, load_factor=1.0,
                    rho=1.225, source="model (illustrative parameters)"):
    """CL vs alpha (from CL_req), CD vs CL, CD vs alpha, L/D vs alpha —
    4-panel aerodynamic model card for the *analytic model*."""
    from aeroendure.vehicles import EnvironmentState, Fixed_Wing
    _apply_style()
    if Va_grid is None:
        Va_grid = np.linspace(12.0, 30.0, 60)
    env = EnvironmentState(wind_vec=(0, 0, 0), air_density=rho)
    Va, CD, CL = vehicle.coff(Va_grid, env, load_factor=load_factor)
    # recover alpha implicitly via CL
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), constrained_layout=True)
    axes[0, 0].plot(Va, CL, "-o", ms=2)
    axes[0, 0].set_xlabel("airspeed Va (m/s)")
    axes[0, 0].set_ylabel("CL required (-)")
    axes[0, 0].set_title("Lift coefficient requirement vs airspeed")
    axes[0, 1].plot(Va, CD, "-o", ms=2)
    axes[0, 1].set_xlabel("airspeed Va (m/s)")
    axes[0, 1].set_ylabel("CD (-)")
    axes[0, 1].set_title("Drag coefficient vs airspeed")
    with np.errstate(divide="ignore", invalid="ignore"):
        ld = np.where(CD > 0, CL / CD, np.nan)
    axes[1, 0].plot(Va, CL, "-o", ms=2)
    axes[1, 0].plot(Va, vehicle.CD0 + vehicle.k_ind * Va * 0, "--", lw=0.8)
    axes[1, 0].set_xlabel("airspeed Va (m/s)")
    axes[1, 0].set_ylabel("CL (-)")
    axes[1, 0].set_title("CL vs airspeed (stall-clamped)")
    axes[1, 1].plot(Va, ld, "-o", ms=2)
    axes[1, 1].set_xlabel("airspeed Va (m/s)")
    axes[1, 1].set_ylabel("L/D (-)")
    axes[1, 1].set_title("Lift-to-drag ratio vs airspeed")
    for ax in axes.flat:
        _annotate_source(ax, source)
    fig.suptitle("Analytic aerodynamic model diagnostics "
                 f"(CD0={vehicle.CD0}, k={vehicle.k_ind}; "
                 "ILLUSTRATIVE parameters — not measured)")
    return _finish(fig, out_path)


def plot_isa_profiles(out_path, h_grid=None, source="U.S. Standard Atmosphere 1976"):
    """Density/pressure/temperature vs altitude from the ISA module."""
    from aeroendure.environment import BaseEnvironment
    _apply_style()
    h = h_grid if h_grid is not None else np.linspace(0, 11000, 80)
    rho = np.empty_like(h); T = np.empty_like(h); p = np.empty_like(h)
    for i, hh in enumerate(h):
        rho[i], T[i], p[i] = BaseEnvironment.isa_troposphere(hh)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2), constrained_layout=True)
    for ax, (vals, name, unit) in zip(axes, ((rho, "density", "kg/m^3"),
                                             (p, "pressure", "Pa"),
                                             (T, "temperature", "K"))):
        ax.plot(vals, h, "-")
        ax.set_xlabel(f"{name} ({unit})")
        ax.set_ylabel("altitude (m)")
        ax.set_title(f"ISA {name} profile (0-11 km)")
        _annotate_source(ax, source)
    return _finish(fig, out_path)


def plot_energy_diagnostics(diag, dt, out_path, title="Energy accounting"):
    """Requested vs delivered power; storage draw/charge; unmet demand;
    conversion losses (from any last_diagnostics dict)."""
    _apply_style()
    P = np.asarray(diag["requested_power_W"], dtype=float)
    D = np.asarray(diag["delivered_power_W"], dtype=float)
    U = np.asarray(diag.get("unmet_power_W", np.zeros_like(P)), dtype=float)
    draw = np.asarray(diag["storage_draw_Wh"], dtype=float)
    loss = np.asarray(diag.get("conversion_loss_Wh", np.zeros_like(P)), dtype=float)
    t = np.cumsum(np.asarray(dt, dtype=float))
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2), constrained_layout=True)
    axes[0, 0].plot(t, P, label="requested")
    axes[0, 0].plot(t, D, "--", label="delivered")
    axes[0, 0].set_xlabel("time (s)")
    axes[0, 0].set_ylabel("power (W)")
    axes[0, 0].set_title("Requested vs delivered power")
    axes[0, 0].legend()
    axes[0, 1].plot(t, draw, label="storage draw (Wh/segment)")
    axes[0, 1].plot(t, loss, "--", label="conversion loss (Wh/segment)")
    axes[0, 1].set_xlabel("time (s)")
    axes[0, 1].set_ylabel("energy per segment (Wh)")
    axes[0, 1].set_title("Storage draw and losses")
    axes[0, 1].legend()
    axes[1, 0].plot(t, U, color="#d62728")
    axes[1, 0].set_xlabel("time (s)")
    axes[1, 0].set_ylabel("unmet power (W)")
    axes[1, 0].set_title(f"Unmet demand (total {np.trapezoid(U, t)/3600:.3g} Wh)")
    charge = np.asarray(diag.get("storage_charge_Wh", np.zeros_like(P)), dtype=float)
    axes[1, 1].plot(t, charge, color="#2ca02c")
    axes[1, 1].set_xlabel("time (s)")
    axes[1, 1].set_ylabel("stored charge (Wh/segment)")
    axes[1, 1].set_title("Battery charging")
    fig.suptitle(title)
    return _finish(fig, out_path)


def plot_mc_distributions(samples, out_path, label="saved (%)",
                          reference: Optional[Dict[str, np.ndarray]] = None):
    """Monte-Carlo distributions with mean/p5/p95 and optional reference
    series (Part V statistical diagnostics)."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(6.8, 4.4), constrained_layout=True)
    ax.hist(np.asarray(samples), bins=15, alpha=0.75, edgecolor="white",
            color="#1f77b4", label=label)
    x = np.asarray(samples)
    ax.axvline(x.mean(), color="k", ls="--", lw=1.3,
               label=f"mean {x.mean():.1f}")
    ax.axvline(np.percentile(x, 5), color="0.4", ls=":", lw=1.1,
               label=f"p5 {np.percentile(x, 5):.1f}")
    ax.axvline(np.percentile(x, 95), color="0.4", ls=":", lw=1.1,
               label=f"p95 {np.percentile(x, 95):.1f}")
    ax.set_xlabel(label)
    ax.set_ylabel("runs")
    ax.set_title(f"Monte-Carlo distribution ({len(x)} runs)")
    ax.legend()
    return _finish(fig, out_path)


# ================================================================
# G. The plotting registry (Part V)
# ================================================================
PLOT_REGISTRY: Dict[str, dict] = {
    # environmental (Part IV)
    "wind_speed_contour":  {"category": "environment", "fn": plot_speed_contour,
                            "requires": ("lats", "lons", "speed")},
    "wind_quiver":         {"category": "environment", "fn": plot_wind_quiver,
                            "requires": ("lats", "lons", "u", "v")},
    "wind_barbs":          {"category": "environment", "fn": plot_wind_barbs,
                            "requires": ("lats", "lons", "u", "v")},
    "wind_streamlines":    {"category": "environment", "fn": plot_streamlines,
                            "requires": ("lats", "lons", "u", "v")},
    "vertical_profile":    {"category": "environment", "fn": plot_profile,
                            "requires": ("alt", "value")},
    "time_height":         {"category": "environment", "fn": plot_time_height,
                            "requires": ("times", "alts", "values")},
    "time_series":         {"category": "environment", "fn": plot_time_series,
                            "requires": ("times", "value")},
    "direction_series":    {"category": "environment", "fn": plot_direction_series,
                            "requires": ("times", "dirs_deg")},
    "autocorrelation":     {"category": "turbulence", "fn": plot_autocorrelation,
                            "requires": ("series", "dt")},
    "psd_comparison":      {"category": "turbulence", "fn": plot_psd_comparison,
                            "requires": ("series", "dt")},
    "forecast_vs_reference": {"category": "comparison", "fn": plot_forecast_vs_reference,
                              "requires": ("times", "forecast", "reference")},
    # model diagnostics (Part V)
    "drag_polar":          {"category": "aero", "fn": plot_drag_polar,
                            "requires": ("vehicle",)},
    "isa_profiles":        {"category": "atmosphere", "fn": plot_isa_profiles,
                            "requires": ()},
    "energy_diagnostics":  {"category": "energy", "fn": plot_energy_diagnostics,
                            "requires": ("diag", "dt")},
    "mc_distributions":    {"category": "statistics", "fn": plot_mc_distributions,
                            "requires": ("samples",)},
}


def available_plots(session_inputs: Sequence[str]) -> List[str]:
    """Plot keys whose required inputs exist in the current session."""
    have = set(session_inputs)
    return [k for k, spec in PLOT_REGISTRY.items()
            if set(spec["requires"]) <= have]


# ================================================================
# H. Mandate Part IV/V additions (v2.4 final)
# ================================================================
def plot_direction_rose(dirs_deg, speeds, out_path, level_alt=None,
                        n_bins=16, source="user dataset"):
    """Wind-direction rose: frequency by direction sector, coloured by the
    mean speed in the sector (meteorological FROM convention)."""
    _apply_style()
    d = np.asarray(dirs_deg, dtype=float)
    s = np.asarray(speeds, dtype=float)
    ok = np.isfinite(d) & np.isfinite(s)
    d, s = d[ok], s[ok]
    width = 360.0 / n_bins
    centers = np.arange(width / 2.0, 360.0, width)          # n_bins centers
    counts, _ = np.histogram(d, bins=np.arange(0, 361, width))
    counts = counts[:n_bins]                       # drop the 360 duplicate
    mean_s = np.zeros(n_bins)
    for i in range(n_bins):
        m = (d >= i * 360.0 / n_bins) & (d < (i + 1) * 360.0 / n_bins)
        if np.any(m):
            mean_s[i] = s[m].mean()
    freq = counts / max(len(d), 1) * 100.0
    theta = np.radians(centers)
    fig = plt.figure(figsize=(6.6, 6.0))
    ax = fig.add_subplot(111, projection="polar")
    colors = plt.get_cmap(_CMAP_WIND)(mean_s / max(mean_s.max(), 1e-9)) \
        if mean_s.max() > 0 else None
    ax.bar(theta, freq, width=np.radians(360.0 / n_bins) * 0.9,
           bottom=0.0, color=colors, edgecolor="white", alpha=0.9)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)             # FROM-north at the top
    ax.set_xlabel("")
    ttl = "Wind-direction rose (from-direction, %d sectors)" % n_bins
    if level_alt is not None:
        ttl += " @ %.0f m" % level_alt
    ax.set_title(ttl + "\n(n=%d samples, sector width %.0f deg)"
                 % (len(d), 360.0 / n_bins))
    _annotate_source(ax, source)
    return _finish(fig, out_path)


def plot_level_comparison(records, out_path, quantity="wind_speed",
                         labels=None, source="user dataset"):
    """Side-by-side contour comparison of one quantity at two levels (or
    two datasets): shared colour scale so the eye can judge the difference."""
    _apply_style()
    n = len(records)
    if n < 2:
        raise ValueError("need at least two records to compare")
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.2),
                             sharex=True, sharey=True,
                             constrained_layout=True)
    if n == 1:
        axes = [axes]
    all_v = np.concatenate([np.asarray(r["values"], dtype=float) for r in records])
    vmin, vmax = np.nanpercentile(all_v, 2), np.nanpercentile(all_v, 98)
    for ax, rec, lab in zip(axes, records,
                            labels or [r.get("label", "level %d" % i)
                                       for i, r in enumerate(records)]):
        lats = np.asarray(rec["lats"], dtype=float)
        lons = np.asarray(rec["lons"], dtype=float)
        v = np.asarray(rec["values"], dtype=float)
        tri = ax.tricontourf(lons, lats, v, levels=14, cmap=_CMAP_WIND,
                              vmin=vmin, vmax=vmax)
        ax.plot(lons, lats, ".", ms=2, color="0.3", alpha=0.5)
        ax.set_xlabel("lon (deg)")
        ax.set_ylabel("lat (deg)")
        ax.set_title("%s\n%s (n=%d)" % (lab, quantity, len(v)))
    cb = fig.colorbar(tri, ax=axes, shrink=0.85,
                      label="%s (shared scale)" % quantity)
    fig.suptitle("Level / dataset comparison - %s (shared colour scale)"
                 % quantity)
    _annotate_source(axes[0], source)
    return _finish(fig, out_path)


def plot_cross_section(lats, lons, alts, values, out_path,
                       quantity="wind speed", unit="m/s",
                       source="user dataset"):
    """Vertical cross-section: values on the lat/lon/alt point cloud,
    binned onto the (horizontal distance, altitude) plane along the mean
    bearing of the samples."""
    _apply_style()
    lats = np.asarray(lats, dtype=float)
    lons = np.asarray(lons, dtype=float)
    alts = np.asarray(alts, dtype=float)
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(lats) & np.isfinite(lons) & np.isfinite(alts) & np.isfinite(v)
    lats, lons, alts, v = lats[ok], lons[ok], alts[ok], v[ok]
    # project onto the mean bearing: use the first principal axis in x-y
    xy = np.column_stack((lons, lats))
    centred = xy - xy.mean(axis=0)
    u, s, vt = np.linalg.svd(centred, full_matrices=False)
    d = centred @ vt[0]                     # distance along the section (deg)
    fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    sc = ax.scatter(d, alts, c=v, s=14, cmap=_CMAP_WIND)
    ax.set_xlabel("distance along section (deg, PCA axis)")
    ax.set_ylabel("altitude (m)")
    ax.set_title("%s cross-section (n=%d points)\ncolour = %s (%s)"
                 % (quantity, len(v), quantity, unit))
    fig.colorbar(sc, ax=ax, label="%s (%s)" % (quantity, unit))
    _annotate_source(ax, source)
    return _finish(fig, out_path)


def plot_forecast_verification(report, out_path, lead_key=None):
    """ForecastVerification report -> three panels: u/v bias with error bars,
    circular direction error histogram, and metrics-by-lead-time.

    ``report`` is the ForecastVerification dataclass returned by
    aeroendure.envdata.verify_forecast."""
    _apply_style()
    vm = report.variable_metrics
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.2),
                             constrained_layout=True)
    # panel 1: per-variable bias and RMSE
    names = [k for k in vm if isinstance(vm[k], dict) and "bias" in vm[k]]
    biases = [vm[k]["bias"] for k in names]
    rmses = [vm[k]["rmse"] for k in names]
    pos = np.arange(len(names))
    axes[0].bar(pos - 0.2, biases, width=0.4, label="bias")
    axes[0].bar(pos + 0.2, rmses, width=0.4, label="RMSE")
    axes[0].set_xticks(pos)
    axes[0].set_xticklabels(names)
    axes[0].set_ylabel("m/s")
    axes[0].set_title("Per-variable bias and RMSE\n(n=%d pairs, %d unmatched)"
                      % (report.n_pairs, report.n_unmatched_forecast
                         + report.n_unmatched_reference))
    axes[0].legend()
    # panel 2: direction error: a circular summary rendered as text + the
    # resultant length bar
    axes[1].bar(["MAE", "|bias|"], [report.direction_mae_deg,
                                    abs(report.direction_bias_deg)],
                color=["#1f77b4", "#ff7f0e"], width=0.5)
    axes[1].set_ylabel("degrees")
    axes[1].set_title("Direction error (circular)\nresultant length %.3f "
                      "(1 = perfectly concentrated)"
                      % report.direction_resultant_length)
    # panel 3: by lead time if available
    blt = report.by_lead_time or []
    if len(blt):
        # by_lead_time is a list of per-bin dicts with lead_time_h and
        # vector_rmse keys (envdata.verify_forecast contract)
        blt = sorted(blt, key=lambda b: b.get("lead_time_h", 0.0))
        leads = [b.get("lead_time_h", i) for i, b in enumerate(blt)]
        vals = [b.get("vector_rmse", b.get("vector_rmse_ms", np.nan))
                for b in blt]
        axes[2].plot(leads, vals, "o-")
        axes[2].set_xlabel("lead time (h)")
        axes[2].set_ylabel("vector RMSE (m/s)")
        axes[2].set_title("Error growth with lead time")
    else:
        axes[2].axis("off")
        axes[2].text(0.5, 0.5, "no lead-time declaration\n(no "
                      "initialization_time in the forecast record)",
                      ha="center", va="center", transform=axes[2].transAxes)
    fig.suptitle("Forecast verification - vector RMSE %.3g m/s"
                 % report.vector_rmse_ms)
    return _finish(fig, out_path)


def plot_ecdf(samples, out_path, label="saved (%)", ci=95,
              reference=None, source="Monte-Carlo study"):
    """Empirical CDF with a bootstrap confidence band on the median and
    reference lines (Part V statistical diagnostics)."""
    _apply_style()
    x = np.sort(np.asarray(samples, dtype=float))
    n = len(x)
    if n < 3:
        raise ValueError("need at least 3 samples for an ECDF")
    p = np.arange(1, n + 1) / n
    rng = np.random.default_rng(7)
    meds = np.array([np.median(rng.choice(x, n, replace=True))
                     for _ in range(400)])
    lo, hi = np.percentile(meds, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    fig, ax = plt.subplots(figsize=(6.8, 4.4), constrained_layout=True)
    ax.step(x, p, where="post", label="ECDF (n=%d)" % n)
    med = float(np.median(x))
    ax.axvline(med, color="k", ls="--",
               label="median %.2f (95%% CI %.2f-%.2f)" % (med, lo, hi))
    ax.axvline(np.mean(x), color="#1f77b4", ls=":",
               label="mean %.2f" % np.mean(x))
    if reference is not None:
        for name, val in (reference.items() if isinstance(reference, dict)
                          else []):
            ax.axvline(float(val), color="0.4", lw=1.0, label="%s = %.2f"
                       % (name, float(val)))
    ax.set_xlabel(label)
    ax.set_ylabel("cumulative probability")
    ax.set_title("Empirical CDF with %d%% CI on the median" % ci)
    ax.legend()
    _annotate_source(ax, source)
    return _finish(fig, out_path)


def plot_energy_balance(energy_rows, out_path, title="Energy balance"):
    """Sankey-style stacked bar: requested vs served vs losses vs unmet per
    strategy (from FrameworkResult.all_rows() style dicts with unmet/energy)."""
    _apply_style()
    names = [r.get("strategy", "?") for r in energy_rows]
    served = np.array([float(r.get("energy_Wh", np.nan)) for r in energy_rows])
    unmet = np.array([float(r.get("unmet_energy_Wh", 0.0)) for r in energy_rows])
    order = np.argsort(names)
    names = [names[i] for i in order]
    served, unmet = served[order], unmet[order]
    pos = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    ax.bar(pos, served, width=0.6, label="served energy (Wh)")
    ax.bar(pos, unmet, width=0.6, bottom=served, color="#d62728",
           label="unmet energy (Wh)")
    ax.set_xticks(pos)
    ax.set_xticklabels([n.split("(")[0].strip() for n in names], rotation=15)
    ax.set_ylabel("energy (Wh)")
    ax.set_title(title + " (n=%d strategies)" % len(names))
    ax.legend()
    return _finish(fig, out_path)



# ================================================================
# I. Optimizer diagnostics from the real simulation pipeline
# ================================================================
def plot_optimizer_comparison(optimizer_rows, out_path):
    """Energy/time comparison of pipeline methods on one prescribed mission.

    Rows are ``FrameworkResult.all_rows()`` records. Status is visualized so
    a lower energy result is not mistaken for a feasible result.
    """
    _apply_style()
    rows = list(optimizer_rows)
    if not rows:
        raise ValueError("optimizer_rows is empty")
    names = [str(r.get("strategy", "?")) for r in rows]
    energy = np.asarray([float(r.get("energy_Wh", np.nan)) for r in rows])
    times = np.asarray([float(r.get("time_s", np.nan)) for r in rows])
    valid = np.asarray([bool(r.get("valid", False)) for r in rows])
    physical = np.asarray([bool(r.get("physical_feasible", False)) for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.4), constrained_layout=True)
    colours = ["#64748b" if "baseline" in n.lower() else
               ("#27864b" if v and p else "#c47728")
               for n, v, p in zip(names, valid, physical)]
    x = np.arange(len(names))
    axes[0].bar(x, energy, color=colours)
    axes[0].set_ylabel("primary-storage energy (Wh)")
    axes[0].set_title("Energy by method")
    axes[1].bar(x, times, color=colours)
    axes[1].set_ylabel("mission duration (s)")
    axes[1].set_title("Duration by method")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([n.split("(")[0].strip() for n in names],
                           rotation=24, ha="right", fontsize=7)
        ax.grid(True, axis="y", alpha=0.25)
    from matplotlib.patches import Patch
    axes[0].legend(handles=[
        Patch(facecolor="#64748b", label="baseline"),
        Patch(facecolor="#27864b", label="valid and physically feasible"),
        Patch(facecolor="#c47728", label="validity/feasibility warning")],
        fontsize=7)
    fig.suptitle("Optimizer comparison on a prescribed mission (not route optimization)")
    return _finish(fig, out_path)


def plot_optimizer_histories(optimizer_histories, out_path):
    """Plot each method's progress history in its own axis.

    Histories from different algorithms are not directly comparable in absolute
    value: for example, GA fitness can include a regularizer, SLSQP may include
    a time constraint/penalty, and MPC records one value per local window.
    Each series can therefore provide ``values``, ``kind``, ``x_label`` and
    ``y_label`` metadata. Legacy raw arrays remain supported.
    """
    _apply_style()
    if not isinstance(optimizer_histories, dict) or not optimizer_histories:
        raise ValueError("optimizer_histories must be a non-empty mapping")

    prepared = []
    for name, payload in optimizer_histories.items():
        if isinstance(payload, dict):
            sequence = payload.get("values", [])
            kind = str(payload.get("kind", "method-reported progress"))
            x_label = str(payload.get("x_label", "Method-specific step"))
            y_label = str(payload.get("y_label", "Method-specific objective"))
            subtitle = str(payload.get("subtitle", ""))
        else:
            sequence = payload
            kind = "legacy history (method-specific)"
            x_label = "Method-specific step"
            y_label = "Reported objective / fitness"
            subtitle = ""
        values = np.asarray(sequence, dtype=float).reshape(-1)
        finite = np.isfinite(values)
        values = values[finite]
        if values.size:
            prepared.append((str(name), values, kind, x_label, y_label, subtitle))
    if not prepared:
        raise ValueError("no finite objective-history values are available")

    count = len(prepared)
    columns = 2 if count > 1 else 1
    rows = int(np.ceil(count / float(columns)))
    fig, axes = plt.subplots(rows, columns,
                             figsize=(11.2, max(3.2, 3.05 * rows)),
                             squeeze=False, constrained_layout=True)
    flat = list(axes.ravel())
    for ax, item in zip(flat, prepared):
        name, values, kind, x_label, y_label, subtitle = item
        x = np.arange(1, values.size + 1)
        ax.plot(x, values, linewidth=1.35)
        ax.set_title(name + "\n" + kind, fontsize=9)
        ax.set_xlabel(x_label, fontsize=8)
        ax.set_ylabel(y_label, fontsize=8)
        ax.grid(True, alpha=0.25)
        if subtitle:
            ax.text(0.02, 0.02, subtitle, transform=ax.transAxes,
                    fontsize=7, va="bottom", ha="left")
    for ax in flat[len(prepared):]:
        ax.set_visible(False)
    fig.suptitle("Optimizer progress diagnostics — separate axes, not a cross-method objective ranking",
                 fontsize=11)
    _annotate_source(flat[0], "AeroEndure pipeline result metadata")
    return _finish(fig, out_path)


def plot_optimizer_computational_cost(optimizer_rows, out_path):
    """Compare runtime, objective evaluations and reported iterations.

    Baseline rows are excluded because they are not optimizer runs and have no
    meaningful solver runtime/evaluation count.
    """
    _apply_style()
    rows = [r for r in list(optimizer_rows)
            if "baseline" not in str(r.get("strategy", "")).lower()
            and (r.get("optimizer_runtime_s") is not None
                 or r.get("optimizer_nfev") is not None
                 or r.get("optimizer_nit") is not None)]
    if not rows:
        raise ValueError("optimizer_rows contains no optimizer diagnostics")
    labels = [str(r.get("strategy", "?")) for r in rows]
    runtime = np.asarray([float(r.get("optimizer_runtime_s", 0.0) or 0.0)
                          for r in rows])
    nfev = np.asarray([float(r.get("optimizer_nfev", 0) or 0)
                       for r in rows])
    nit = np.asarray([float(r.get("optimizer_nit", 0) or 0)
                      for r in rows])
    colours = []
    for row in rows:
        good = bool(row.get("solver_converged", False)) and bool(row.get("valid", False)) and bool(row.get("physical_feasible", False))
        colours.append("#27864b" if good else "#c47728")
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.5))
    metrics = [(runtime, "wall-clock runtime (s)", "Runtime"),
               (nfev, "objective evaluations", "Function evaluations"),
               (nit, "iterations / generations / windows", "Iterations / generations")]
    x = np.arange(len(labels))
    for ax, (values, ylabel, title) in zip(axes, metrics):
        ax.bar(x, values, color=colours)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([v.split("(")[0].strip() for v in labels],
                           rotation=24, ha="right", fontsize=7)
        ax.grid(True, axis="y", alpha=0.25)
    from matplotlib.patches import Patch
    axes[0].legend(handles=[
        Patch(facecolor="#27864b", label="converged, valid and physically feasible"),
        Patch(facecolor="#c47728", label="other / warning")], fontsize=7)
    fig.suptitle("Computational cost of selected pipeline optimizers")
    _annotate_source(axes[0], "AeroEndure pipeline result metadata")
    return _finish(fig, out_path)



def _algorithm_results_payload(payload):
    """Normalize abstract algorithm benchmark result objects or row dictionaries."""
    results = list(payload or [])
    if not results:
        raise ValueError("algorithm_benchmark_results is empty")
    return results


def plot_algorithm_benchmark_surface(results, benchmark, out_path):
    """Show abstract 2-D objective contours and recorded algorithm search paths."""
    from aeroendure.algolab import BENCHMARKS, BENCHMARK_INFO
    _apply_style()
    results = _algorithm_results_payload(results)
    if benchmark not in BENCHMARKS:
        raise ValueError("unknown algorithm benchmark %r" % benchmark)
    spec = BENCHMARKS[benchmark]
    all_bounds = [getattr(r, "bounds", None) for r in results]
    bounds = next((b for b in all_bounds if b), spec["bounds"])
    if len(bounds) != 2:
        raise ValueError("benchmark surface requires exactly two coordinate bounds")
    xlo, xhi = map(float, bounds[0])
    ylo, yhi = map(float, bounds[1])
    if not (np.isfinite([xlo, xhi, ylo, yhi]).all() and xlo < xhi and ylo < yhi):
        raise ValueError("benchmark surface bounds must be finite increasing intervals")
    xx, yy = np.meshgrid(np.linspace(xlo, xhi, 140), np.linspace(ylo, yhi, 140))
    zz = np.empty_like(xx, dtype=float)
    for i in range(xx.shape[0]):
        pts = np.column_stack([xx[i], yy[i]])
        zz[i] = [spec["fn"](point) for point in pts]
    # Limit the color range for highly multimodal surfaces while retaining
    # the complete function values in the contour data.
    zplot = np.clip(zz, np.nanpercentile(zz, 1), np.nanpercentile(zz, 98))
    fig, ax = plt.subplots(figsize=(8.5, 6.0), constrained_layout=True)
    contour = ax.contourf(xx, yy, zplot, levels=32, cmap="viridis")
    fig.colorbar(contour, ax=ax, label="objective value f(x, y)")
    if benchmark == "disk":
        theta = np.linspace(0, 2*np.pi, 400)
        ax.plot(np.cos(theta), np.sin(theta), color="white", linewidth=2.0,
                linestyle="--", label="feasible boundary: x² + y² = 1")
    for result in results:
        path = np.asarray(getattr(result, "trajectory", []), dtype=float)
        if path.ndim == 2 and path.shape[1] >= 2 and len(path):
            ax.plot(path[:, 0], path[:, 1], marker="o", markersize=2.5,
                    linewidth=1.2, label=str(getattr(result, "algorithm", "method")))
            ax.scatter(path[0, 0], path[0, 1], marker="s", s=34,
                       edgecolor="black", linewidth=0.5)
            ax.scatter(path[-1, 0], path[-1, 1], marker="*", s=85,
                       edgecolor="black", linewidth=0.5)
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_title("%s — objective surface and algorithm search traces" %
                 BENCHMARK_INFO.get(benchmark, {}).get("label", benchmark))
    ax.grid(True, alpha=0.18)
    ax.legend(fontsize=7, loc="best")
    _annotate_source(ax, "AeroEndure abstract mathematical benchmark; not aircraft data")
    return _finish(fig, out_path)


def plot_algorithm_benchmark_history(results, out_path):
    """Show best-so-far progress in separate axes because step definitions differ."""
    _apply_style()
    results = _algorithm_results_payload(results)
    count = len(results); cols = 2 if count > 1 else 1
    rows = int(np.ceil(count / float(cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(8.5, max(3.2, 3.0*rows)),
                             squeeze=False)
    flat = list(axes.ravel())
    display_names = {"DifferentialEvolution": "Differential Evolution",
                     "GeneticAlgorithm": "Genetic Algorithm",
                     "GP-Bayesian (experimental)": "GP-Bayesian (experimental)"}
    step_names = {"L-BFGS-B": "iteration", "SLSQP": "iteration",
                  "Powell": "iteration", "DifferentialEvolution": "generation",
                  "GeneticAlgorithm": "generation", "GP-Bayesian (experimental)": "sample"}
    for ax, result in zip(flat, results):
        hist = np.asarray(getattr(result, "history", []), dtype=float)
        hist = hist[np.isfinite(hist)]
        if hist.size:
            ax.plot(np.arange(1, len(hist)+1), hist, linewidth=1.4)
        method_name = str(getattr(result, "algorithm", "method"))
        ax.set_title("%s — %s" % (display_names.get(method_name, method_name),
                                  "converged" if getattr(result, "converged", False) else "budget/exit status"),
                     fontsize=9)
        ax.set_xlabel("Recorded %s" % step_names.get(method_name, "step"), fontsize=8)
        ax.set_ylabel("Best-so-far objective f(x)", fontsize=8)
        ax.grid(True, alpha=0.25)
    for ax in flat[count:]:
        ax.set_visible(False)
    fig.suptitle("Abstract benchmark convergence histories — separate method axes", fontsize=11)
    fig.tight_layout(rect=[0.0, 0.045, 1.0, 0.94])
    fig.text(0.5, 0.012,
             "Source: AeroEndure abstract mathematical benchmark; same objective per run.",
             ha="center", va="bottom", fontsize=7, color="0.35")
    return _finish(fig, out_path)


def plot_algorithm_benchmark_cost(results, out_path):
    """Compare evaluation count, runtime, final objective and feasibility flags."""
    _apply_style()
    results = _algorithm_results_payload(results)
    display_names = {"DifferentialEvolution": "Differential Evolution",
                     "GeneticAlgorithm": "Genetic Algorithm",
                     "GP-Bayesian (experimental)": "GP-Bayesian (exp.)"}
    names = [display_names.get(str(getattr(r, "algorithm", "method")),
                               str(getattr(r, "algorithm", "method")))
             for r in results]
    evaluations = np.asarray([float(getattr(r, "n_evaluations", 0)) for r in results])
    runtime = np.asarray([float(getattr(r, "runtime_s", 0.0)) for r in results])
    from aeroendure.algolab import BENCHMARKS
    benchmark_names = {str(getattr(r, "benchmark", "")) for r in results}
    if len(benchmark_names) != 1:
        raise ValueError("algorithm cost plot requires results from one benchmark")
    benchmark_name = next(iter(benchmark_names))
    fmin = float(BENCHMARKS[benchmark_name]["fmin"])
    final = np.asarray([float(getattr(r, "f", np.nan)) for r in results])
    gaps = np.abs(final - fmin)
    # A log axis makes small residual errors legible. Exact numerical matches
    # are shown at a clearly disclosed plotting floor, not as measured error.
    gap_floor = 1e-14
    plot_gaps = np.maximum(gaps, gap_floor)
    colors = ["#27864b" if (getattr(r, "completed", False)
                            and getattr(r, "converged", False)
                            and getattr(r, "feasible", True) is not False)
              else "#c47728" for r in results]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 4.7))
    for ax, vals, title, ylabel in [
        (axes[0], evaluations, "Objective evaluations", "Function evaluations"),
        (axes[1], runtime, "Wall-clock cost", "Runtime (s)"),
        (axes[2], plot_gaps, "Absolute gap to known minimum", "|f(x*) − f*| (log scale)"),
    ]:
        ax.bar(x, vals, color=colors)
        ax.set_title(title); ax.set_ylabel(ylabel)
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha="right", fontsize=7)
        ax.grid(True, axis="y", alpha=0.25)
    axes[2].set_yscale("log")
    if np.any(gaps == 0):
        axes[2].text(0.98, 0.96, "Exact matches displayed at 1e−14 floor",
                     transform=axes[2].transAxes, ha="right", va="top", fontsize=7)
    from matplotlib.patches import Patch
    axes[0].legend(handles=[
        Patch(facecolor="#27864b", label="completed, converged and feasible"),
        Patch(facecolor="#c47728", label="other / warning")], fontsize=7)
    fig.suptitle("Abstract optimizer computational cost and optimality gap")
    fig.tight_layout(rect=[0.0, 0.075, 1.0, 0.92])
    fig.text(0.5, 0.015,
             "Source: AeroEndure abstract benchmark; runtime is machine-dependent; gap is relative to the known benchmark minimum.",
             ha="center", va="bottom", fontsize=7, color="0.35")
    return _finish(fig, out_path)

def export_all(out_dir, session, formats=("png", "pdf", "svg")):
    """Render every registry plot whose inputs exist in ``session`` into
    ``out_dir`` in the requested formats; returns the written paths.

    ``session`` is a dict of named arrays/objects (the GUI/CLI keeps one);
    only plots whose ``requires`` are satisfied are produced - the same
    gating as ``available_plots``.
    """
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for key in available_plots(list(session.keys())):
        spec = PLOT_REGISTRY[key]
        fn = spec["fn"]
        req = spec["requires"]
        args = [session[r] for r in req]
        for fmt in formats:
            out_path = os.path.join(out_dir, "%s.%s" % (key, fmt))
            try:
                written.append(fn(*args, out_path))
            except Exception as e:
                print("export_all: %s failed (%s)" % (key, e))
    return written


# register the additions
PLOT_REGISTRY.update({
    "direction_rose":     {"category": "environment", "fn": plot_direction_rose,
                           "requires": ("dirs_deg", "speeds")},
    "level_comparison":   {"category": "environment", "fn": plot_level_comparison,
                           "requires": ("records",)},
    "cross_section":      {"category": "environment", "fn": plot_cross_section,
                           "requires": ("lats", "lons", "alts", "values")},
    "forecast_verification": {"category": "comparison",
                              "fn": plot_forecast_verification,
                              "requires": ("report",)},
    "ecdf":               {"category": "statistics", "fn": plot_ecdf,
                           "requires": ("samples",)},
    "energy_balance":     {"category": "energy", "fn": plot_energy_balance,
                           "requires": ("energy_rows",)},
    "optimizer_comparison": {"category": "optimization", "fn": plot_optimizer_comparison,
                             "requires": ("optimizer_rows",)},
    "optimizer_histories": {"category": "optimization", "fn": plot_optimizer_histories,
                            "requires": ("optimizer_histories",)},
    "optimizer_computational_cost": {"category": "optimization",
                                      "fn": plot_optimizer_computational_cost,
                                      "requires": ("optimizer_rows",)},
    "algorithm_benchmark_surface": {"category": "numerical algorithms",
                                    "fn": plot_algorithm_benchmark_surface,
                                    "requires": ("algorithm_benchmark_results", "algorithm_benchmark_name")},
    "algorithm_benchmark_history": {"category": "numerical algorithms",
                                    "fn": plot_algorithm_benchmark_history,
                                    "requires": ("algorithm_benchmark_results",)},
    "algorithm_benchmark_cost": {"category": "numerical algorithms",
                                  "fn": plot_algorithm_benchmark_cost,
                                  "requires": ("algorithm_benchmark_results",)},
})
