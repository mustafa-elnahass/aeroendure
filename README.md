# AeroEndure 2.5.0

**A modular computational aerospace framework for environmental modelling, mission analysis, energy/endurance optimization, and research-method evaluation.**

AeroEndure is an educational and research-oriented Python framework for comparing simplified aerospace vehicle models, mission representations, environmental conditions, energy-storage models, and numerical optimization methods. The current release focuses on fixed-wing and UAV mission energy/endurance analysis, with a reproducible research-tools integration and experiment workflow.

> **Scientific-use boundary.** AeroEndure is intended for offline education and research. Its reduced-order models are not calibrated for a particular aircraft, battery, motor, propeller, or operating environment. No aircraft-level physical or flight validation is claimed. Do not use its outputs to operate an aircraft or make safety-critical decisions. Read the model-credibility register and verification notes before interpreting results.

## What the framework contains

- A modular Python package and desktop GUI for environmental, mission, vehicle, energy, optimization, visualization, experiment, and reporting workflows.
- Environmental inputs and models, including atmospheric properties, wind data, gust/turbulence representations, solar/environmental utilities, and imported space-time data.
- Mission representations for prescribed routes and mission profiles, including delivery, loiter, climb/cruise, mapping, and selected research path-planning missions.
- Reduced-order vehicle models and a shared energy-accounting interface, including fixed-wing and multirotor-oriented configurations.
- Mission-level energy/endurance and speed-scheduling optimization, including bounded, constrained, derivative-free, evolutionary, weighted energy/time, altitude-layer, and receding-horizon heuristic approaches.
- Sensitivity and Monte Carlo tools, reporting, plotting, animation, and experiment orchestration.
- Selected tools from five published studies integrated into the main pipeline, plus a separate paper-reproduction catalogue with 25 experiment entries and explicit evidence labels.
- A reproducible coastal delivery benchmark using a declared **synthetic** environmental field, with finite route-candidate and speed-schedule comparisons.

## Optimization capabilities

The optimization layer evaluates candidate mission schedules against the selected environment, vehicle, mission, and energy model. Implemented method families include:

| Method | Role in the current framework |
|---|---|
| L-BFGS-B | Bounded local minimization of mission energy over speed schedules |
| SLSQP | Constrained optimization, including smoothing, timing, and selected reduced-order acceleration constraints |
| Powell | Derivative-free local search |
| Differential Evolution | Population-based global search |
| Genetic algorithm | Compact evolutionary heuristic for exploratory endurance scheduling |
| Weighted-sum energy/time analysis | Compares selected scalarization weights; it is not a formal Pareto-front algorithm |
| Altitude-layer evaluation | Compares a finite set of candidate altitude levels |
| Receding-horizon speed-scheduling heuristic | Sequential local-window optimization; it is not a closed-loop MPC flight controller |

A separate algorithm laboratory also compares optimizers on mathematical benchmark functions. Those benchmark results must not be confused with vehicle-level performance results. Solver success, feasibility, objective units, model assumptions, and environmental-domain coverage should be checked for every study.

## Selected research-tools integration

The v2.5.0 integration makes selected paper-derived tools available through the normal environment, mission, and vehicle interfaces. These include selected wind-field models, path planners (including RRT*-Dubins, grid-based A*, and WA-LPA* variants), reference vehicle models, and an NDOB-based wind-estimation component. The separate `aeroendure.repro` package provides a catalogue of 25 experiments across five studies, exposed through both the GUI's **Paper Reproduction** tab and a command-line interface.

Reproduction status is explicitly classified (for example: exact, model-level, protocol-level, stand-in, or reference-only). Some original WRF, CFD/FNO, or flight-test inputs are not publicly available in this package; clearly labelled stand-ins are used where necessary. See [`docs/PAPER_TOOLS_INTEGRATION.md`](docs/PAPER_TOOLS_INTEGRATION.md) and [`docs/REPRODUCTION_GUIDE.md`](docs/REPRODUCTION_GUIDE.md).

## Installation

Python 3.9 or later is required. From the repository root:

### Windows

```bat
py -m venv .venv
.venv\Scripts\activate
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

The repository also includes `run_gui.bat`, `run_demo.bat`, and `check_setup.py` for Windows-oriented setup checks.

## Run the paper-reproduction experiments

From the repository root:

```bash
python -m aeroendure.repro list
python -m aeroendure.repro run all --preset quick --out repro_results
```

The GUI provides the same workflow through **Paper Reproduction**: choose a paper, experiment, and preset; optionally provide parameter overrides; run; then export JSON, CSV, and figures.

## Run the coastal delivery benchmark

```bash
python examples/coastal_delivery_pipeline/run_pipeline.py \
  --output examples/coastal_delivery_pipeline/results
```

The accompanying source data, scripts, result tables, LaTeX study, and generated outputs are in `examples/coastal_delivery_pipeline/`.

**Interpretation boundary:** the included coastal grid is synthetic and deterministic, not a weather observation, forecast, or reanalysis. The route study evaluates a finite set of prescribed waypoint geometries; it is not a continuous global path planner or obstacle-avoidance system. The wind-mode calculation evaluates preloaded environmental information; it is not a live forecast client or online adaptive flight-control system. The reduced-order model does not resolve all lateral control, crab-angle, sideslip, or crosswind-authority constraints.

## Tests and verification

Install the development extra and run:

```bash
python -m pytest -q tests
```

The v2.5.0 focused integration/reproduction/optimizer/algorithm-lab test group recorded **56 passed**. The broader v2.4.6 core verification was executed in partitions: **278 passed and 3 long Monte Carlo tests deselected**. A single monolithic suite run timed out in the available verification environment, so this is not represented as one uninterrupted full-suite pass. See [`docs/VERIFICATION_v2.5.0.md`](docs/VERIFICATION_v2.5.0.md) and [`docs/VERIFICATION_v2.4.6.md`](docs/VERIFICATION_v2.4.6.md).

## Documentation map

- [`docs/QUICK_START.md`](docs/QUICK_START.md) — installation and first-run guide.
- [`docs/ALGORITHM_STUDY_GUIDE.md`](docs/ALGORITHM_STUDY_GUIDE.md) — optimizer and algorithm comparison guide.
- [`docs/ENVIRONMENTAL_DATA_GUIDE.md`](docs/ENVIRONMENTAL_DATA_GUIDE.md) — environmental data and interpolation.
- [`docs/ENVIRONMENTAL_DATA_GUIDE.md`](docs/ENVIRONMENTAL_DATA_GUIDE.md) and [`examples/coastal_delivery_pipeline/DATA_SOURCES.md`](examples/coastal_delivery_pipeline/DATA_SOURCES.md) — data provenance and import guidance.
- [`docs/PAPER_TOOLS_INTEGRATION.md`](docs/PAPER_TOOLS_INTEGRATION.md) — integration of selected published-study tools.
- [`docs/REPRODUCTION_GUIDE.md`](docs/REPRODUCTION_GUIDE.md) — reproduction scope and evidence labels.
- [`docs/MODEL_CREDIBILITY_REGISTER.md`](docs/MODEL_CREDIBILITY_REGISTER.md) — assumptions, evidence, and limitations.
- [`docs/REFERENCES.md`](docs/REFERENCES.md) — scientific and software references.
- [`docs/ROADMAP_RESEARCH_CAPABILITIES.md`](docs/ROADMAP_RESEARCH_CAPABILITIES.md) — future research-development directions.

## Citation and license

Citation metadata is provided in [`CITATION.cff`](CITATION.cff). The project source is distributed under the MIT License; see [`LICENSE`](LICENSE). Third-party software and source datasets remain subject to their own licenses and terms. No downloaded real-weather dataset is bundled in this release.
