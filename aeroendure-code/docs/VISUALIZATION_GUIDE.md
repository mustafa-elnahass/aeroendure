# Visualization Guide — AeroEndure v2.4

Scientific figures for wind-environment data, model diagnostics and
Monte-Carlo statistics. Every plot is a *quantity with units*, carries a
title and source attribution, and comparison plots share colour scales.
Module: `aeroendure.visualization`.

## The registry (input-gated)

`PLOT_REGISTRY` maps a key -> `{"category", "fn", "requires"}`. A plot is
only offered when its inputs exist in the session:

```python
from aeroendure.visualization import available_plots, export_all

session = {"lats": ..., "lons": ..., "u": ..., "v": ...}
available_plots(list(session))       # -> ["wind_quiver", "wind_barbs", ...]
export_all("figs/", session, formats=("png", "pdf", "svg"))
```

`export_all` writes every gated plot in every format and reports (never
hides) individual failures.

## Environmental figures (Part IV)

| key | figure |
| --- | --- |
| `wind_speed_contour` | filled speed contours at one level |
| `wind_quiver` / `wind_barbs` / `wind_streamlines` | vector fields |
| `vertical_profile` | any quantity vs altitude |
| `time_height` | time-height cross-fields |
| `time_series` / `direction_series` | evolution at a point |
| `direction_rose` | wind-direction rose, 16 sectors, coloured by mean sector speed |
| `level_comparison` | two levels/datasets side by side on a *shared* colour scale |
| `cross_section` | vertical section on the lat/lon/alt cloud (PCA axis) |
| `autocorrelation` / `psd_comparison` | turbulence statistics vs theory |

## Comparison and verification figures

`forecast_vs_reference` overlays two series; `forecast_verification`
renders a full `verify_forecast` report: per-variable bias/RMSE bars,
circular direction-error summary (MAE and |bias| with the mean resultant
length), and error growth with lead time. The synthetic example pair in
`examples/envdata/` plants a +1.5 m/s speed bias and a 12° direction
offset — the figure shows both recovered.

## Model-diagnostics figures (Part V)

| key | figure |
| --- | --- |
| `drag_polar` | CL/CD vs CL for the analytic vehicle model |
| `isa_profiles` | density/pressure/temperature vs altitude |
| `energy_diagnostics` | requested/delivered power, storage draw, losses, unmet, charging from a `last_diagnostics` dict |
| `energy_balance` | served vs unmet energy stacked per strategy |
| `optimizer_comparison` | energy and duration by pipeline strategy, with validity/feasibility status |
| `optimizer_histories` | method-reported objective or fitness histories; absolute values may have method-specific units |
| `mc_distributions` | histogram with mean/p5/p95 |
| `ecdf` | empirical CDF with a bootstrap 95% CI on the median |

## Style guarantees

- One shared wind colour map (`viridis`) and shared scales across panels of
  the same quantity — differences are visible by design.
- Blank figures are a bug: the test suite computes a non-white-pixel ratio
  for every figure (`test_visualization_additions.py`).
- All exports PNG/PDF/SVG through `export_all`; individual failures are
  printed, not swallowed.

## Optimizer and algorithm diagnostics in v2.4.5

The left-hand Module 5 selects the methods used by the real simulation pipeline.
After a run, the **Optimization** results tab summarizes numerical completion,
convergence reporting, physical feasibility, validity, energy and mission time.
The Plots registry also exposes `optimizer_comparison` and
`optimizer_histories` when the run has populated those inputs. The generic
mathematical benchmark dialog is launched from Module 5 and is deliberately
not a separate result tab; its functions are synthetic mathematical tests,
not aircraft or mission performance.
