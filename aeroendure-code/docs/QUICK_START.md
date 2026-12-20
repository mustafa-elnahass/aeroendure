# AeroEndure 2.5.0 — Quick Start and Reviewer Guide

## 1. What AeroEndure is

AeroEndure is a Python research and educational framework for studying environmental conditions, mission representations, simplified vehicle/performance models, energy-storage systems, and numerical optimization. Version 2.5.0 integrates selected tools from five published studies into the main application and includes a separate paper-reproduction workflow.

It is intended for offline research, model comparison, and reproducible experimentation. It is not a flight-control system, an aircraft-certified performance tool, or a safety-critical operational system.

## 2. Main capabilities

- Environmental, mission, vehicle, energy, optimization, visualization, experiment, and reporting modules.
- Fixed-wing and multirotor-oriented reduced-order vehicle models.
- Mission-level energy/endurance and speed-scheduling optimization.
- Selected paper-derived wind fields, path planners, reference vehicles, and a wind-estimation component integrated into the main interfaces.
- A five-study reproduction catalogue with quick/default/paper presets, parameter overrides, and JSON/CSV/PNG exports.
- A deterministic synthetic coastal delivery benchmark.

## 3. Optimization methods

- **L-BFGS-B:** bounded local minimization of integrated energy over speed schedules.
- **SLSQP:** constrained speed-schedule optimization, including smoothing, timing, and selected reduced-order acceleration constraints.
- **Powell:** derivative-free local search.
- **Differential Evolution:** population-based global optimization.
- **Genetic algorithm:** compact evolutionary heuristic for exploratory endurance optimization.
- **Weighted energy/time scalarization:** compares selected scalarization weights; it is not a formal Pareto-front algorithm.
- **Altitude-layer evaluation:** compares a finite set of candidate altitude offsets.
- **Receding-horizon speed-scheduling heuristic:** sequential local-window optimization; it is not a closed-loop MPC flight controller.

The separate algorithm laboratory compares optimizers on mathematical benchmark functions. Those results are not vehicle-level optimization results.

## 4. Install and launch

Python 3.9 or later is required. From the extracted repository root:

### Windows

```bat
py -m venv .venv
.venv\\Scripts\\activate
py -m pip install --upgrade pip
py -m pip install -e ".[dev]"
py -m aeroendure.gui
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m aeroendure.gui
```

## 5. Paper reproduction

```bash
python -m aeroendure.repro list
python -m aeroendure.repro run all --preset quick --out repro_results
```

The full `paper` preset may be computationally expensive. Start with `quick` or `default`. GUI users can select **Paper Reproduction**, choose a study and experiment, run the chosen preset, and export the outputs.

Reproduction labels matter: exact, model-level, protocol-level, stand-in, and reference-only results are not interchangeable. Some original WRF, CFD/FNO, or flight-test data are not included; clearly labelled stand-ins are used where the original inputs are unavailable.

## 6. Coastal delivery example

```bash
python examples/coastal_delivery_pipeline/run_pipeline.py \
  --output examples/coastal_delivery_pipeline/results
```

The benchmark uses a synthetic deterministic wind field. It compares a finite list of prescribed route geometries and speed schedules; it is not a global free-form path planner, obstacle-avoidance system, live-weather service, or online adaptive flight controller.

## 7. Reading results responsibly

- Check solver status, convergence, feasibility flags, units, and objective definitions.
- Check environmental coverage and any extrapolation warnings.
- A completed run is not automatically a converged optimum or a global optimum.
- Synthetic environmental data must not be described as observation, forecast, or reanalysis.
- The reduced-order vehicle, propulsion, and battery models are not calibrated to a specific physical aircraft.
- No aircraft-level physical validation or flight validation is claimed.

## 8. Verification and limitations

The v2.5.0 focused integration/reproduction/optimizer/algorithm-lab test group recorded 56 passing tests. The broader v2.4.6 core verification is documented as partitioned: 278 passed and 3 long Monte Carlo tests deselected. The combined monolithic test run timed out in the available verification environment, so no uninterrupted full-suite pass is claimed. See [`VERIFICATION_v2.5.0.md`](VERIFICATION_v2.5.0.md) and [`VERIFICATION_v2.4.6.md`](VERIFICATION_v2.4.6.md).

The framework's current verification evidence concerns software and numerical regression. It is not independent validation against measured performance of a particular aircraft.
