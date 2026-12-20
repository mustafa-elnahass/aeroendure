# AeroEndure v2.4.6 verification record

**Verification date:** 2026-12-19  
**Source:** corrected working copy derived from the uploaded v2.4.5 full project archive.  
**Runtime used:** Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, Matplotlib 3.10.8, Pillow 12.3.0.  
**Claim boundary:** software and numerical regression evidence only. No aircraft-level physical validation is claimed.

## Focused regression tests

Command:

```bash
xvfb-run -a python -m pytest -q \
  tests/test_path_frame_wind.py \
  tests/test_coastal_converter.py \
  tests/test_framework.py \
  tests/test_envdata_dedicated.py \
  tests/test_data_integrity_followup.py
```

Result: **79 passed, 0 failed, 14 warnings in 19.28 s**. Warnings include documented surface-layer model caps, a deliberately empty stall envelope, and tests that explicitly exercise extrapolation. This is a focused partition, not the complete test suite.

## GUI smoke tests and setup checker

```bash
xvfb-run -a python -m pytest -q tests/test_gui_tabs_smoke.py -k 'not mc_small_run'
xvfb-run -a python check_setup.py
```

GUI tab result: **10 passed, 1 deselected**. The deselected test is the long Monte Carlo GUI run. The setup checker passed all checks, including module imports and creating Tk windows under Xvfb. `compileall` completed successfully for the package and coastal example.

## Mission-selection integration

The actual GUI worker method was exercised with Loiter, Climb/Cruise, Delivery, Mapping, and Search/Rescue mission objects while the uploaded synthetic environmental dataset was active. All five returned through the worker/report path without the previous undefined-wind exception. The optimiser iteration limit was deliberately set to two; **none of these five smoke optimisations converged**, so this verifies pipeline construction, error handling and report generation only—not a valid optimised schedule or physical performance.

For those exact smoke configurations, the fraction of environmental queries outside the synthetic example grid was: Loiter **74.0%**, Climb/Cruise **47.0%**, Delivery **31.3%**, Mapping **41.3%**, Search/Rescue **47.8%**. These runs are not in-domain coastal studies. AeroEndure records the extrapolation fraction and warns when coverage is poor. A meaningful data-driven run requires a dataset spanning the mission's spatial, temporal and vertical domain.

## Environmental regression and path-frame wind

The tests cover both incomplete multilinear wind corners and out-of-domain fallback when the nearest grid location has missing horizontal wind. A fallback selects one source row with both horizontal wind components finite, or fails clearly when no such row exists.

The framework transforms the full inertial wind vector into an orthonormal local path frame. Cross-track wind therefore contributes to relative-airspeed magnitude and the calculated stall lower bound. This is still a reduced-order prescribed-ground-track model: it does not solve crab angle, sideslip, lateral control authority or crosswind operational limits.

## Coastal delivery benchmark

Executed from the package itself:

```bash
python examples/coastal_delivery_pipeline/run_pipeline.py \
  --output examples/coastal_delivery_pipeline/results
```

The five prescribed waypoint candidates converged under the acceleration-constrained SLSQP solver. The best sampled candidate is midpoint northing **1,750 m**, at **17.612 Wh**, **479.54 s**, and **10,451.3 m**, with stall/acceleration feasibility and zero environmental extrapolation. The 0.75 m/s² acceleration limit is a declared illustrative assumption, not calibrated aircraft data. This is a finite geometry sweep on synthetic data, not a global route optimum or measured aircraft result.

On the separate reference geometry, acceleration-constrained SLSQP converged at 18.432 Wh and 498.11 s; maximum sampled tangential acceleration was 0.2133 m/s² against the 0.75 m/s² assumed limit. The comparison SLSQP smoothing run stopped at 25 iterations without convergence and is retained only as a diagnostic. At matched duration the reported energy difference is about 0.214%; the larger roughly 10.15% comparison against the constant-speed baseline is strongly affected by the shorter mission duration.

The paired time-updated-wind calculation uses identical fixed speed schedules. In the synthetic field, the optimized schedule energy changes by about **+0.251%** with time-updated wind. This is a case-specific sensitivity result, not a general forecast benefit or a real-weather measurement.

## Loiter geometry

For an 80 m radius, two-loop LoiterMission with 100 path samples, the maximum radial discretization error was 0.001085 m. The path length was 1,005.305 m versus an analytic circumference of 1,005.310 m, differing by about 0.0046 m. The energy optimizer changes speed along the prescribed circle; it does not design the loiter geometry. The geometry check is not a full closed-loop aircraft loiter-controller validation. In a separate zero-wind/ISA speed-scheduling run, the constant-speed baseline used 1.8780 Wh over 55.850 s, while acceleration-constrained SLSQP used 1.8323 Wh over 62.407 s and converged at the stated 0.75 m/s² bound (maximum sampled acceleration 0.7500 m/s²). The lower raw energy is accompanied by a longer duration; the duration-matched energy difference is approximately 0.0006%, effectively neutral.

## Real environmental data

No real meteorological file was downloaded or used in the benchmark. The package includes source-selection guidance and an Open-Meteo CSV conversion helper, with automated tests for wind-direction conversion, speed units and AGL-to-MSL metadata. See `examples/coastal_delivery_pipeline/DATA_SOURCES.md`.

## Broader partitioned verification

The remaining non-long-running test partitions were also executed separately:

| Partition | Result |
|---|---:|
| `test_audit_regressions.py` | 8 passed |
| `test_audit_regressions_v24.py -k 'not monte_carlo_rows'` | 60 passed, 2 deselected |
| Energy, mission, optimizer, solar, vehicle and physics-integrity modules | 55 passed |
| Algorithm selection, v2.4 module, sensitivity and visualization modules | 61 passed |
| Plot-viewer GUI | 4 passed |
| GUI end-to-end | 1 passed |
| Focused environment/framework/path/converter partition above | 79 passed |
| GUI tab smoke | 10 passed, 1 deselected |
| **Total across completed partitions** | **278 passed, 3 deselected** |

The 3 deselected tests are the two long Monte Carlo-row tests and one long Monte Carlo GUI smoke test. These partitions cover all 281 collected tests by count; the 278 executed tests passed. However, the combined one-shot pytest run repeatedly exceeded the available runtime window. Therefore this is a **partitioned pass**, not a claim that one monolithic invocation completed. No result is claimed for the deselected Monte Carlo tests. The checks were run on Python 3.13.5 only; other supported Python versions and operating systems remain unverified.

## Build and package status

A v2.4.6 wheel and source distribution were built using the locally available setuptools backend without build isolation because package-network access was unavailable. The wheel was installed into a clean target directory with dependencies suppressed and imported from outside the source checkout. The imported version was 2.4.6, and the automatic interpolation API and acceleration-constrained optimizer were importable. The source distribution was inspected to confirm that it contains the coastal dataset, pipeline scripts, tests, LaTeX source/PDF, tables and plots. This verifies package metadata/importability, not every optional integration.
