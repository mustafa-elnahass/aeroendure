# Coastal electric fixed-wing delivery benchmark

This research example executes the coastal environmental-data to delivery-
mission pipeline inside AeroEndure. It includes a synthetic coastal-like
environment, an electric fixed-wing reduced-order model, a lithium battery,
payload-dependent delivery mass, wind-aware stall checks, a speed-trajectory
optimizer with an explicit acceleration bound, a finite waypoint-candidate
sweep, and controlled frozen-versus-time-updated wind evaluations. The full
wind vector is transformed into a local path frame, so crosswind affects
relative-airspeed magnitude; lateral crab-angle and control-authority
feasibility are still outside this reduced-order model.

**Important:** `coastal_benchmark.csv` is synthetic, deterministic test data.
It is not a weather observation, forecast, or reanalysis. The example is an
offline computational study, not a flight plan or validated aircraft model.

## Run the study

From `software/AeroEndure_v2`:

```bash
python examples/coastal_delivery_pipeline/run_pipeline.py \
  --output examples/coastal_delivery_pipeline/results
```

The script writes result JSON/CSVs and plots. The accompanying study report is
`results/COASTAL_PIPELINE_STUDY.pdf`; its editable source is the corresponding
`.tex` file. Rebuild the PDF with `pdflatex` (run twice for the cross-references)
from the results directory.

To reproduce the separate loiter geometry and speed-scheduling check:

```bash
python examples/coastal_delivery_pipeline/verify_loiter_geometry.py \
  --output examples/coastal_delivery_pipeline/results
```

## Configuration

| Item | Setting |
|---|---|
| Mission | Delivery, three prescribed waypoints |
| Route geometry | `(0,0,100) -> (5000,y,120) -> (10000,3000,120)` m; five candidate values of `y` |
| Payload | 1.5 kg on first leg, 0.5 kg on second leg |
| Aircraft model | 5.0 kg; wing area 0.45 m²; `CD0=0.032`; induced factor 0.075; propulsive efficiency 0.78; `CLmax=1.35` |
| Battery | Lithium model; 22.2 V; 20 Ah; internal resistance 0.025 Ω; nominal 444 Wh |
| Speed | Ground-speed bounds 12–28 m/s; nominal baseline 18 m/s |
| Discretization | 30 path samples |
| Stall | Enabled, margin 1.05 |
| Power terms | Climb and coordinated-turn terms enabled |
| Optimizer | SLSQP with piecewise-constant tangential-acceleration bound 0.75 m/s² |
| Environment | 375 points: 5 times × 5 latitudes × 5 longitudes × 3 heights; automatic interpolation resolves to multilinear |

The acceleration cap is illustrative and not identified from a real aircraft.
The battery and aerodynamic parameters are likewise benchmark assumptions,
not calibrated values.

## How to interpret the route and optimizer results

The route experiment tests five predeclared intermediate waypoint positions.
It identifies the best result **among those five**, not a globally optimal
free-form route. The optimizer schedules ground speed along each fixed
polyline; it does not move arbitrary path nodes or solve obstacle avoidance.
Waypoint corners are not replaced with turn-radius-constrained fillets.

The wind-mode comparison evaluates identical baseline and optimized speed
schedules under frozen/pre-sampled and time-updated environmental queries.
It isolates the effect of time sampling in this synthetic field; it is not an
online adaptive flight-control or receding-horizon demonstration.

The model evaluates relative airspeed with along-track and perpendicular
wind components in a local orthonormal path frame. It assumes the prescribed
ground path is maintained and does not solve crab angle, sideslip, lateral
control authority or operational crosswind limits.

A solver must converge, satisfy stall/energy/acceleration constraints, and
remain inside the sampled environmental domain to count as a valid optimizer
result. A non-converged strategy is retained in diagnostics but is not called
an optimum.

## Real environmental data

See [`DATA_SOURCES.md`](DATA_SOURCES.md). It documents ERA5, Open-Meteo, NOAA
HRRR, NOAA ISD and NDBC, plus the Open-Meteo conversion helper. The synthetic
dataset is kept for reproducible software tests; it should not be replaced or
relabelled as real weather. Downloaded data should be kept separate and only
redistributed after its licence is checked.
