# Paper tools in the main pipeline — integration guide (v2.5.0)

The papers' algorithms, models and wind fields are **first-class citizens of
the AeroEndure pipeline**, not a separate tool: you select them exactly where
you select the built-in pieces, and every downstream stage (optimizers,
plots, animator, reports, Monte Carlo) works on them unchanged.

## Where each paper tool lives now

| Paper tool | Code home | GUI home (selectable) |
|---|---|---|
| P1 horizontal shear / updraft / WRF-stand-in wind, P4 FNO-uncertainty field, P5 vortex wind | `aeroendure/paper_environments.py` (subclasses of `BaseEnvironment`) | **Module 1 — Environment** dropdown |
| P1 RRT\*-Dubins planner (objectives d_g/t_g/e_g/t_a/e_a), P4 26-neighbour A\* (energy/risk/geometric), P5 WA-LPA\* (and LPA\*/A\* baselines) | `aeroendure/paper_planners.py` (missions producing `MissionPlan`) | **Module 2 — Mission** dropdown ("PathPlannerMission: …") |
| P1 fixed-wing (Table I, Eqs. 9-11), P2 PADA flying wing (Tables 2-3), P3 quadrotor (Table 2) | `aeroendure/paper_vehicles.py` (framework vehicle interface) | **Module 3 — Vehicle** dropdown |
| P3 NDOB wind estimator + online wind map | `aeroendure/paper_estimators.py` | headless API (any simulation) |
| All five papers' experiment suites (obtained-vs-paper tables) | `aeroendure/repro/` | **Paper Reproduction** tab + `python -m aeroendure.repro` |

Registries for scripts: `PAPER_ENVIRONMENTS`, `PAPER_MISSIONS`,
`PAPER_VEHICLES` in the respective modules; the GUI dropdowns are populated
from the same dicts.

## How the pieces plug in

* **Wind fields** subclass `BaseEnvironment`, so `update_state` /
  `step` / ISA density work as for any environment. The planner missions
  receive the selected environment through the framework (see below).
* **Planners are missions.** `RRTStarMission`, `GridAStarMission` and
  `WALPAMission` subclass `BaseMission`; their `build(N)` plans once and
  returns a sampled `MissionPlan` — the same object LoiterMission and
  DeliveryMission produce. `AeroEndureFramework.__init__` now calls
  `mission.build_for_environment(env, N)` when a mission offers it, so the
  route is planned *in the wind you selected*, then evaluated like any
  other mission. The plan's `meta` carries the planner statistics
  (planner, length, planner energy estimate, iterations, nodes).
* **Vehicles** implement the framework interface (`eval_power` /
  `power_profile` / `thrust_and_power`), inheriting the stall-aware
  machinery where it applies (the paper vehicles subclass `Fixed_Wing`).
* **One source of truth:** the reproduction package and the main pipeline
  share the physics. The repro `HorizontalShear` / `UpdraftBand` /
  `SyntheticTerrainWind` fields and the framework environments agree
  numerically (verified by `tests/test_paper_integration.py`).

## Two ways to use them

**1. Repeat a paper's own experiments** — the Paper Reproduction tab or the
batch CLI (`python -m aeroendure.repro run all --preset paper`) reproduce the
papers' tables; `docs/REPRODUCTION_GUIDE.md` records what matches exactly,
statistically or as a labelled stand-in.

**2. New simulations with the paper tools** — configure the main pipeline
exactly as always:

```
Module 1: P1 HorizontalShearEnvironment        (base wind speed row = shear m/s)
Module 2: PathPlannerMission: RRTStar (P1)      (cruise altitude row)
Module 3: PaperFixedWing (P1 Table I)           (mass / wing area rows)
Module 4: any battery
Module 5: any optimizers (L-BFGS-B, MPC, ...)
▶ Start simulation
```

The RRT\* route is planned in the shear field, then the framework and the
selected optimizers schedule speed along it: on the P1 Table I vehicle over
the 3 km Fig. 3a scenario, the L-BFGS-B schedule saves ~25–46 % of the
energy versus the constant-speed baseline (runs in seconds). The same
pattern works for the P4 stack (uncertainty field + A\* route + risk-aware
cost) and the P5 stack (vortex wind + WA-LPA\* route).

Headless equivalent:

```python
from aeroendure.paper_environments import HorizontalShearEnvironment
from aeroendure.paper_planners import RRTStarMission
from aeroendure.paper_vehicles import PaperFixedWing
from aeroendure.energy import LithiumBattery
from aeroendure.framework import AeroEndureFramework

fw = AeroEndureFramework(
    HorizontalShearEnvironment(5.0),
    RRTStarMission(start=(-1000, -100, 300, 0), goal=(2000, 100, 300, 0),
                   objective="eg", max_iter=900, seed=2024),
    PaperFixedWing(), LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0),
    v_baseline=15.0, v_bounds=(10.0, 20.0))
result = fw.optimize()            # default optimizer set
```

The P3 estimator attaches to any flown trajectory:

```python
from aeroendure.paper_estimators import WindEstimationRun
run = WindEstimationRun()
for pos, vel, acc, true_wind, dt in steps:   # from your simulation
    run.step(pos, vel, acc, true_wind, dt)
print(run.report())     # bias / RMSE per axis, map coverage
```

## Mixing rules and honest labels

* Paper wind fields are **synthetic stand-ins or the papers' synthetic
  scenarios** — the WRF/CFD/FNO data of the papers are not public. The
  P1-realistic and P4 fields say so in their names and docstrings.
* Planner-mission routes resample to the framework's N points
  (planner statistics stay in `meta`), so energy values shown by the
  pipeline's own battery accounting are the framework's evaluation, not
  the planner's internal estimate — both are kept and both are labelled.
* The vehicles keep the papers' own constants as defaults (P1 Table I,
  P2 Tables 2-3, P3 Table 2) and stay overridable per row in Module 3.
* `tests/test_paper_integration.py` pins the whole contract: registries,
  environment behaviour, repro-vs-framework wind agreement, planner missions
  through the real framework, paper vehicle power values, NDOB convergence.
