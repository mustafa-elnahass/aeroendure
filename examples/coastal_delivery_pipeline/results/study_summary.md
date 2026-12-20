# AeroEndure coastal electric fixed-wing delivery study

**Scope:** synthetic-data research benchmark; offline simulation only.

## Configuration

- Aircraft: 5.0 kg electric fixed-wing model; wing area 0.45 m².
- Battery: lithium model, 22.2 V, 20 Ah, 0.025 Ω internal resistance (444 Wh nominal energy).
- Payload schedule: 1.5 kg on leg 1, 0.5 kg on leg 2.
- Reference path: (0, 0, 100) → (5000, 3000, 120) → (10000, 3000, 120) m.
- Optimized variable: ground-speed schedule on each prescribed waypoint geometry, with a piecewise-constant tangential-acceleration bound of 0.75 m/s² (an explicit illustrative assumption, not aircraft-calibrated).
- Additional path study: discrete comparison of five intermediate waypoint northings.
- Wind cases: frozen/pre-sampled and dynamic/time-updated; both use deterministic interpolated synthetic fields.
- Wind treatment: full wind vector is transformed into the local path frame; crosswind contributes to relative-airspeed magnitude and the wind-aware stall bound.
- Physical checks: wind-aware stall margin, payload-dependent mass, climb power, coordinated-turn load factor, and bounded tangential acceleration.

## Best tested route candidate

- Wind mode: **frozen**.
- Midpoint northing: **1750 m**.
- Energy: **17.612 Wh**.
- Duration: **479.54 s**.
- Route distance: **10451.3 m**.
- Optimizer: **SLSQP** (converged; stall feasible; no environmental extrapolation).

## Frozen versus time-updated wind on identical schedules

- Constant-speed baseline: 20.514 Wh (frozen) versus 20.514 Wh (time-updated).
- Acceleration-bounded optimized schedule: 18.432 Wh (frozen) versus 18.478 Wh (time-updated).
- Time-updated wind changes the optimized-schedule energy by +0.251% in this synthetic field.
- Both schedules are re-evaluated with the same geometry and speed profile within each paired comparison; this isolates wind sampling mode rather than comparing two different optimizer outputs.

## Interpretation limits

This is a numerical software benchmark, not an aircraft performance certification or field validation. The environmental field is synthetic and deliberately contains smooth spatial, temporal, and altitude gradients. The geometry study is a finite waypoint sweep, not continuous route optimisation. It does not include obstacle avoidance, terrain clearance, actuator dynamics, structural loads, no-fly constraints, or flight-control commands. The coordinated-turn power term is a reduced-order curvature-based penalty and does not impose a bank-angle or minimum-turn-radius constraint. The waypoint geometry remains a polyline; instantaneous heading changes at waypoint corners are not replaced with turn-radius-constrained fillets. The aircraft aerodynamic and battery parameters are illustrative, not identified from a real aircraft test campaign.

Energy differences are meaningful only within this declared model and dataset. Do not interpret them as expected real-world savings. Use real, appropriately resolved and vertically representative data plus model calibration for a stronger study.

## Included outputs

- `coastal_results.json`: full case configuration and summarized metrics.
- `route_candidate_comparison.csv`: baseline and optimized rows for every mode/route candidate.
- `optimizer_comparison.csv`: L-BFGS-B and SLSQP on the reference path (solver status retained).
- `route_candidates.png`, `route_energy_time_tradeoff.png`, `speed_schedule_comparison.png`, `environment_wind_field.png`, `wind_mode_energy_comparison.png`, `loiter_geometry_verification.png`, and `loiter_speed_schedule.png`.
- `COASTAL_PIPELINE_STUDY.tex`, `.bib`, and compiled `.pdf` manuscript.
- `DATA_SOURCES.md`: links to real environmental data sources and compatibility notes.

## Separate loiter verification

The 80 m two-loop circle is verified geometrically (maximum radial error 0.001085 m; path-length difference 0.0046 m). On that fixed geometry, the acceleration-constrained speed schedule used 1.8323 Wh over 62.407 s versus the 1.8780 Wh, 55.850 s baseline. The duration-matched energy difference is about 0.0006%, effectively neutral. The optimizer schedules speed; it does not redesign the circular path.
