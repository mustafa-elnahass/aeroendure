# AeroEndure v2.5.0 — Verification and Release Notes

**Release:** 2.5.0  
**Verification date:** 2026-12-20  
**Scope:** packaging correction, paper-tools integration, reproduction workflow, optimizer/algorithm-lab regression, and inherited v2.4.6 core evidence.

## Focused v2.5.0 test result

The professor-review copy recorded the following focused test partition:

```text
56 passed in 28.41s
```

The focused group covers paper integration, the reproduction package, optimizer functionality, and algorithm-lab selection. This is a targeted integration/regression result, not a claim that every test in the repository passed in a single invocation.

## Packaging correction

The initial v2.5.0 review archive listed only the top-level `aeroendure` package in `pyproject.toml`, which omitted `aeroendure.repro` from a built wheel. The reviewed package metadata now explicitly includes both:

```toml
[tool.setuptools]
packages = ["aeroendure", "aeroendure.repro"]
```

A rebuilt wheel was inspected and installed into an isolated target directory. The reproduction package imported successfully and `python -m aeroendure.repro list` ran. This is a packaging-only correction; it does not change scientific models or optimization algorithms.

## Inherited core verification

The v2.4.6 core verification record is retained in [`VERIFICATION_v2.4.6.md`](VERIFICATION_v2.4.6.md). It documents **278 passed and 3 long Monte Carlo tests deselected** across completed partitions. The single monolithic pytest run exceeded the available runtime window. Therefore, the result must be described as a partitioned pass, not an uninterrupted full-suite pass.

The v2.4.6 verification was run on Python 3.13.5 only; compatibility with all other declared Python versions and operating systems is not established by that record.

## Scientific claim boundaries

- The coastal benchmark uses a synthetic deterministic environment; it is not a real weather observation, forecast, or reanalysis.
- The coastal route comparison evaluates a finite list of prescribed route geometries, not a continuous globally optimal route.
- The speed-scheduling and receding-horizon routines are not a complete flight-control or closed-loop MPC system.
- Vehicle, propulsion, and battery models are reduced-order and not calibrated to a specific aircraft.
- No aircraft-level physical validation or flight validation is claimed.
- Paper-reproduction cases distinguish exact/model/protocol/stand-in/reference evidence. Original data that are unavailable are not silently represented as reproduced data.

## Recommended verification before a formal journal submission or safety-related use

Run the full test suite in a documented supported environment, record the exact Python and dependency versions, execute all long Monte Carlo tests, independently review model equations and units, validate selected models against authoritative measurements or published benchmarks, and keep the provenance of any external data explicit. The current release is intended for educational and offline research use only.
