# AeroEndure research capability roadmap (v2.4.6)

This document separates capabilities demonstrated by the v2.4.6 source and
coastal study from capabilities that remain future work. It is not a claim
that the framework is flight-ready or a complete aircraft trajectory planner.

## Demonstrated in v2.4.6

- Environmental point-table ingestion and interpolation, including an
  automatic method recommendation and an advanced explicit-method override.
- Jointly valid horizontal wind fallback and visible provenance/coverage
  diagnostics when an interpolation query is incomplete or outside the data
  domain.
- Time-indexed environmental sampling from a dataset already loaded by the
  user. The framework distinguishes frozen and time-updated sampling modes.
- Mission-plan construction for the supported mission classes, including
  delivery and circular loiter geometry.
- Fixed-wing power/energy evaluation coupled to a lithium-battery model,
  stall-aware speed bounds, crosswind contribution to relative-airspeed
  magnitude, climb and reduced-order turn-power terms.
- Speed-schedule optimization on a prescribed path. The coastal study uses
  acceleration-constrained SLSQP and reports solver status, feasibility,
  environment coverage and energy/time outcomes.
- A finite, five-candidate waypoint-geometry comparison and repeatable
  synthetic coastal delivery example with CSV/JSON outputs and plots.

## Important capabilities not yet demonstrated or implemented end-to-end

### 1. Continuous route geometry and true 2D/3D path optimization

The coastal route study evaluates five prescribed intermediate waypoint
locations. It does not continuously optimize arbitrary waypoint coordinates,
fit a smooth spline, or produce a globally optimal route. The speed optimizer
changes speed along the selected geometry; it does not change that geometry.

A future route-design layer should parameterize a smooth path (for example,
a cubic B-spline or clothoid-connected segments) and optimize its control
points under fixed endpoints, a declared corridor, altitude bounds, curvature
limits, and environmental/vehicle constraints. Any resulting route should be
re-evaluated by the existing mission/energy pipeline, rather than relying only
on geometric path length.

### 2. Turn feasibility and aircraft dynamics

The current mission path is sampled from waypoint polylines. A reduced-order
curvature-based turn-power term is present, but instantaneous polyline corners
are not filleted into flyable turns and the study does not enforce a minimum
turn radius, bank-angle limit, lateral acceleration limit, or coordinated-turn
control law. Crosswind contributes to airspeed and stall-margin calculations,
but the software does not solve crab angle, sideslip, or lateral control
authority. There is no full 6-DoF simulation, actuator model, jerk constraint,
or closed-loop guidance/navigation/control system in this study.

A path-planning extension should first add curvature-continuous geometry and
explicit bank/load-factor constraints. Only then should it claim dynamically
feasible fixed-wing trajectories.

### 3. Forecast-aware adaptation and online replanning

The existing framework can query a preloaded time-indexed environment at
mission time. The included frozen/time-updated comparison re-evaluates the
same speed schedules against different sampling modes. It does not retrieve a
live forecast, assimilate new observations, update a forecast during flight,
or run receding-horizon route replanning.

A forecast-aware research extension needs archived forecast initialization
and lead-time metadata, a forecast provider/import adapter, update cadence,
forecast uncertainty, a replanning policy, and a tested online optimizer.
Historical reanalysis must not be presented as a forecast that was available
at the mission decision time.

### 4. Environmental data format and scale limits

The current importer supports CSV and selected classic NetCDF paths. It does
not directly parse GRIB or NetCDF4/HDF5 in the current package configuration;
those sources need conversion. The example Open-Meteo converter handles
specified 100 m wind speed/direction CSV exports, but it does not create
missing vertical profiles or infer missing wind observations. Spatial and
vertical coverage must match the full mission domain.

### 5. Aircraft and battery identification

The coastal case uses illustrative aerodynamic, propulsion-efficiency and
battery parameters. It is not a calibrated aircraft model. A higher-confidence
study needs measured/identified drag polar and lift limits, motor/propeller
performance maps, propulsion efficiency versus operating point, battery
voltage/resistance/capacity behaviour versus SOC and temperature, payload
integration, and explicit uncertainty ranges.

### 6. Optimization and research reporting

The present coastal case compares a finite set of geometries and reports
energy and time. Future work should add a genuine multi-objective route/time/
energy Pareto front, robust or stochastic optimization over wind uncertainty,
sensitivity of route ranking to model parameters, and reproducible confidence
intervals. A named algorithm should not be called a winner unless solver
convergence, constraint feasibility, comparable stopping criteria and
objective values are all reported.

Useful additional figures for those extensions include: path curvature and
bank/load-factor profiles; altitude and terrain-clearance profiles; battery
SOC, voltage, current and power versus mission time; route- and
speed-schedule Pareto fronts; forecast issue-time/lead-time error bands; and
Monte Carlo distributions of feasible route energy and completion time.

## Recommended development sequence

1. Import an actual, appropriately resolved coastal wind dataset and validate
   its time, horizontal coordinates, vertical datum, units, and coverage.
2. Add smooth path parameterization, curvature continuity, bank/turn-radius
   constraints and continuous route geometry optimization.
3. Add a forecast archive provider with explicit run initialization and lead
   time; compare forecast information sets without look-ahead leakage.
4. Add rolling-horizon environment updates and route replanning, with separate
   tests for update timing and optimizer feasibility.
5. Calibrate aircraft, propulsion and battery models against appropriate
   reference data; quantify uncertainty.
6. Add robust/multi-objective studies and the expanded diagnostic figures.

Until these steps are completed, describe AeroEndure v2.4.6 as a modular
research and educational analysis framework with prescribed-path
speed-schedule optimization—not as a real-time adaptive flight planner or a
flight-certified trajectory generator.
