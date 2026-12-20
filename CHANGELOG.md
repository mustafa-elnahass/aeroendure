# Changelog

## 2.5.0 — paper tools IN the main pipeline (integration)

- The papers' algorithms are no longer a separate package: they are first-class
  pipeline citizens, selectable where the built-ins are.
  - `aeroendure/paper_environments.py`: 5 paper wind fields (P1 shear / updraft /
    WRF-stand-in, P4 FNO-uncertainty stand-in, P5 dynamic vortices) as
    `BaseEnvironment` subclasses — selectable in GUI Module 1 (Environment).
  - `aeroendure/paper_planners.py`: P1 RRT*-Dubins, P4 26-neighbour A* and P5
    WA-LPA* as `MissionPlan`-producing missions — selectable in GUI Module 2
    (Mission, "PathPlannerMission: …"); the framework plans them inside the
    selected environment (new `build_for_environment` hook) and the optimizers
    then schedule speed along the planned route like any other mission.
  - `aeroendure/paper_vehicles.py`: P1 Table-I fixed-wing, P2 PADA flying wing,
    P3 quadrotor with the framework vehicle interface — GUI Module 3.
  - `aeroendure/paper_estimators.py`: P3 NDOB estimator + online wind map as a
    reusable component for any flown trajectory.
- Verified end-to-end through the real GUI headlessly (P1 stack: shear wind +
  RRT* route + paper vehicle + L-BFGS-B) and headlessly for the P4 stack.
  Reported objective values are scenario-specific model results, not measured
  aircraft performance.
- One source of truth: the reproduction package and the main pipeline share the
  physics; the wind fields agree numerically (integration-tested).
- New docs: `docs/PAPER_TOOLS_INTEGRATION.md` (where things live, how to mix
  them). The focused v2.5.0 integration/reproduction/optimizer/algorithm-lab
  test group recorded 56 passing tests; see `docs/VERIFICATION_v2.5.0.md` for
  the precise verification boundary. No monolithic full-suite pass is claimed.

## 2.5.0 - Paper reproduction package (P1-P5)

- Added `aeroendure/repro/`: a self-contained reproduction package for the five
  research papers studied in this project (P1 fixed-wing energy-optimal planning,
  P2 holding-maneuvre energy, P3 online wind mapping, P4 logistics UAV planning
  under wind uncertainty, P5 WA-LPA*). Each module transcribes the paper's
  equations and parameters, re-runs its experiments, and reports obtained-vs-paper
  comparisons with an explicit status taxonomy (exact / model / protocol /
  stand-in / reference).
- Added the batch CLI `python -m aeroendure.repro` (list / run / presets
  quick-default-paper; JSON+CSV+PNG export) and the experiment catalog.
- Added the GUI tab **Paper Reproduction**: paper/experiment/preset pickers, JSON
  parameter overrides, background run with progress and cancel, obtained-vs-paper
  table, figure viewer, reproducibility notes, and export; P1's realistic cases
  can read an environment loaded in the Data tab.
- Deterministic parts reproduce the papers exactly (P1 d_g times to 0.5 %, P2
  Table 4 energies to 0.1 %, P4 closed forms and the 4.19M-sample discretisation
  Monte Carlo to three decimals). Stochastic planners reproduce statistically
  (protocol level); unavailable data (WRF fields, CFD+FNO Macao data, flight
  tests) are replaced by clearly labelled stand-ins, never silently.
- The reproduction modules also flag the internal inconsistencies of the papers
  (P2: 11 numeric flags; P5: swapped Table-1 labels; P1: the 15 m/s
  ground-relative feasibility limit).
- Docs: `docs/REPRODUCTION_GUIDE.md` (the honest what/how/why of reproduction);
  README and version bump 2.4.6 -> 2.5.0.

## 2.4.6 - Environmental interpolation, mission robustness and coastal pipeline study

- Fixed the multilinear missing-wind fallback for both incomplete interpolation
  corners and out-of-domain queries. Horizontal u/v are now selected together
  from one sample with both components finite; the associated state values are
  kept from that same source row. No horizontal wind is invented when no valid
  paired sample exists.
- Added structural automatic interpolation recommendations with an advanced
  explicit-method override in the GUI, including singleton-axis grids.
- Added environmental query coverage diagnostics and GUI warnings for missions
  that extend beyond the supplied dataset domain.
- Hardened report generation when every requested optimizer is invalid or has
  not converged; baseline and diagnostic rows are retained without dereferencing
  a nonexistent best result.
- Added an acceleration-constrained speed-trajectory optimizer using a declared
  piecewise-constant tangential-acceleration bound. This is a reduced-order
  longitudinal scheduling constraint, not full aircraft dynamics or actuator
  validation.
- Clarified that mission/loiter optimizers schedule speed along prescribed
  geometry; they do not redesign the route. Added a loiter geometry regression
  and clearer prescribed-path labels in the animator.
- Added an executable synthetic coastal delivery benchmark, route-candidate
  comparison, frozen/time-updated wind sensitivity, real-data source guide,
  Open-Meteo CSV conversion helper, and a LaTeX study report with plots.
- Preserved the full wind vector in an orthonormal local path frame so
  crosswind contributes to airspeed and the stall lower-bound calculation;
  explicitly documented that lateral crab-angle/control-authority feasibility
  remains outside this reduced-order model.
- Added regression coverage for northbound/crosswind paths, near-vertical path
  frames, crosswind-aware stall bounds, and the real-data CSV converter.
- Partitioned verification: 278 tests passed and 3 long Monte Carlo tests were
  deselected. The combined one-shot suite timed out, so no monolithic full-suite
  pass is claimed. No aircraft-level physical validation is claimed. See
  `docs/VERIFICATION_v2.4.6.md` and the coastal study report.
