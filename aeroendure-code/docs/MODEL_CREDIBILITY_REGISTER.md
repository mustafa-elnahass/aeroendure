# AeroEndure v2.4 — Model Credibility Register

Every physically important model in AeroEndure, one row per model, with the
governing formulation, its source, its assumptions, its parameters' origin,
its validity domain, what verification exists, and what validation does NOT
exist.  This register distinguishes four levels of evidence (mandate Part IX):

1. **Software verification** — the code does what its docstring says (tests).
2. **Model verification** — the implementation reproduces its *documented*
   equations/statistics (analytic comparisons in tests).
3. **Independent validation** — outputs compared with external measurements.
4. **Aircraft-level validation** — end-to-end physical flight data. **NOT
   performed anywhere in this project and not claimed.**

Only levels 1 and 2 exist for AeroEndure models.  Level 3 exists nowhere for
AeroEndure parameters (they are illustrative).  No level-4 claim is made.

| Model | Governing formulation & source | Assumptions | Parameters & origin | Validity domain | Verification evidence | Validation status |
|---|---|---|---|---|---|---|
| ISA troposphere (`BaseEnvironment.isa_troposphere`) | T=T0−Lh, p=p0(T/T0)^(g/RL), ρ=p/RT — U.S. Standard Atmosphere 1976 (NOAA/NASA/USAF) | hydrostatic, dry ideal gas, lapse 6.5 K/km | standard constants | 0–11 km (values clipped at 11 km) | `test_v24_modules` ISA profile plot; closed-form matches handbook values | equations verified; no site-specific validation |
| Neutral log wind profile (`WindyEnvironment`) | u(z)=(u\*/k)ln(z/z0) — Stull 1988 ch. 9; Cole & Wickenheiser 2019 Eq. 2.1 | neutral stability, constant u\*, homogeneous surface | base speed at z_ref=6 m, z0=0.1 m default | surface layer z0<z≤100 m; **above: value HELD + flagged** (audit AE-108) | `test_audit_regressions_v24` hold-flag test | reduced-order; no measured-site validity |
| 1-cos discrete gusts (`WindyEnvironment`) | amplitude (52/43)U−1/8, duration 2–5 s — Siqueira et al. 2017 Eq. 28; MIL-F-8785C lineage | gusts independent, +x direction | intensity from base speed | synthetic; **trigger is per unit time (AE-114)** | `test_audit_regressions_v24` gust-rate test | illustrative |
| Dryden-shaped turbulence (`TurbulentEnvironment`, model='Dryden') | σ_w=0.1·u20, σ_u=σ_w/(0.177+0.000823 z_ft)^0.4 (Siqueira 2017 Eqs. 20–22); first-order OU shaping filter | stationary, Gaussian, reduced order | u20 from intensity string | reduced-order **approximation** — NOT a handling-qualities Dryden (MIL-HDBK-1797) implementation | `test_audit_regressions_v24` cadence test; model card AE-113 | not validated |
| Von Kármán spectral turbulence (model='VonKarman') | component PSDs of Cole & Wickenheiser 2019 Table 3.1 with random-phase synthesis; amplitude normalization derived in audit AE-112 | frozen turbulence (spatial phase kx), stationarity, 100-frequency band 0.01–8 Hz | σ from 0.1·U(z) | realized σ matches declared σ to <1% (AE-112 fix) | `test_audit_regressions_v24` σ-calibration test (u, v, w all <1% error) | synthetic; spectrum shape is reduced-order |
| Urban shear zones (`UrbanEnvironment`) | W = T·(r−r0) inside zones — Siqueira et al. 2017 Eqs. 30–36 | user-defined tensor zones | user zones | inside zones | software test only | illustrative |
| Custom environment (`CustomEnvironment`) | user CSV points; nearest / true multilinear / IDW (AE-110) | honest interpolation, extrapolation flagged | user dataset | sampled domain | `test_audit_regressions_v24` interpolation tests | depends on user data quality |
| Solar position (`solar.py`) | NOAA solar calculator equations (general solar position, degrees form) | geometric sun position | NOAA constants | all dates/latitudes | self-test vs NOAA calculator values (summer/winter noon Beijing) | ephemeris verified, weather not included |
| Clear-sky GHI (`clear_sky_irradiance`) | Haurwitz 1945: GHI=1098 cos z · exp(−0.057/cos z) | clear sky, no aerosol/aerosol-load variation | model constants | clear-sky conditions only | magnitude checks vs known noon irradiances | not site-validated |
| POA transposition (`poa_irradiance`) | beam+sky+ground decomposition, DNI≈0.9·GHI/cosz — Sandia PVPMC POA definitions | reduced-order beam/diffuse split; NOT Perez; NOT single-diode PV | albedo 0.2 default | clear-sky, fixed orientation | unit tests on tilt limits | reduced-order; do not call it a PV electrical model |
| Diurnal temperature (`SunEnvironment`) | blend of ISA aloft + diurnal offset near ground (v2.4 AE-109) | surface-layer diurnal cycle | t_day/t_night defaults | documented blend | `test_audit_regressions_v24` ISA/diurnal tests | illustrative |
| Fixed-wing drag polar (`Fixed_Wing`) | CD=CD0+k CL²; CL_req=n·2mg/(ρVa²S) — standard (Raymer/Anderson) | steady level flight, parabolic polar, unclamped drag (v2.1) | CD0=0.03, k=0.08, S=0.4 m² **illustrative** | attached flow, small angles | dimensional-consistency test (S in denominator) | **parameters not calibrated to any aircraft** |
| Stall speed (`Fixed_Wing.stall_speed`) | v_stall=√(2mg/(ρS·CL_max)) | steady, level, stall-margin 1.05 | CL_max=1.2 default | CL_max regime | bounds test `test_stall_bounds_close_the_stall_hole` | illustrative |
| Propulsion (`Fixed_Wing._prop_power`) | P=D·Va/η; optional η(J) map | constant η or measured η(J) | η=0.7 illustrative; map from user bench data | steady | map interpolation test | η(J) maps need bench data to be real |
| Multirotor momentum model (`Multirotor`) | vi=√(T/2ρA), P=(P_i+P_p+P_par)/η — Leishman momentum theory | hover-centric, profile power proxy | disc/rotor geometry defaults | momentum-theory regime | hover-power sanity checks | not validated against a specific vehicle |
| Alternate multirotor models (`dorling`, `stolaroff`, `tseng`) | literature regression forms (Dorling 2017; Stolaroff 2018; Kirschstein 2020) | each is a *literature regression*, kept for comparison | as published | their published regimes | software tests only | documented as alternates, not validated here |
| LithiumBattery | terminal-voltage sag η_dis=V_term/V_nom; sequential finite-storage integration (v2.4 AE-102) | constant V_nom, linear temp derate | R_int, Q_nom defaults illustrative | small-UAS pack regimes | depletion/conservation tests (AE-102 suite) | **not calibrated to any measured pack** |
| BatteryOCV1RC | OCV(SOC) + R0 + 1 RC branch — Chen & Rincon-Mora 2006 circuit family (1-RC) | forward-Euler, fixed grid | OCV curve illustrative LCO-like | 0–1 SOC, mild C-rates | conservation + partial-delivery tests (AE-104) | illustrative parameters |
| HydrogenFuelCell | fixed η_fc, finite H2 constraint (v2.4 AE-103) | constant efficiency | η=0.5 illustrative | stack regimes | endurance test = E_avail/η exactly | illustrative |
| HydrogenFuelCellPolarized | linear polarization v(i)=V0−(a+R)i; Faraday H2 use (v2.4 AE-106) | linear polarization, auxiliary fraction | V0, a, R illustrative | low-to-moderate current density | depletion test; fuel budget test | illustrative |
| SolarHybridSystem | P_pv=η_pv·A·G (capped); sequential storage with capacity + curtailment | efficiency×area proxy (NOT a PV circuit model) | η_pv=0.22, A=0.6 m² | clear sky | curtailment + capacity tests (existing suite) | reduced-order |
| HybridCombustionSystem | battery C-rate limit + generator η_gen; unified accounting (v2.4 AE-107) | instantaneous split | I_bat_max, P_gen_max, η_gen illustrative | design power regimes | unified-accounting test (AE-107) | illustrative |
| Mission geometry (`mission.py`) | analytic stadium/circle/lines; arclength-parameterized sampling (v2.4 AE-101) | constant-altitude patterns; payload step schedule | radii/loops per config | geometry as declared | racetrack join/length/closure tests (AE-101) | geometry verified; nothing physical |
| Wind projection (`framework._sample_environment`) | w_along = wind · tangent | frozen field at nominal schedule (or dynamic w/ truth seed) | — | as documented | frozen/dynamic gap test = 0 at nominal schedule (AE-115) | — |
| Climb power (`_climb_power`) | P=m·g·(dz/dt)/η | no regen on descent | — | energy-only bookkeeping | software tests | — |
| Load factor (`_load_factors`) | n=√(1+(V²κ/g)²) from path curvature | coordinated turns, small κ | — | loiter radii | manuscript Eq. matches code (sqrt present in .tex; PDF rebuilt) | — |
| Optimizers (`optimizer.py`) | L-BFGS-B (Byrd et al. 1995), SLSQP, Powell, GA, weighted-sum multi-objective | each per scipy/vendor docs; GA completion ≠ convergence | — | box/constrained problems | algolab abstract-benchmark matrix (v2.4) | numerical properties characterized; no flight-ops claims |
| Algorithm lab (`algolab.py`) | classic benchmark functions (sphere/Rosenbrock/Himmelblau/Rastrigin/unit-disk) | pure mathematics, no aircraft | — | as declared | matrix test separates completion/convergence/feasibility | — |
| Environmental data import (`envdata.py`, v2.4) | CSV point tables + NetCDF3 (scipy.io); declared-units→SI; Provenance with file SHA-256 | units declared, never guessed; unknown unit = error; NetCDF4/GRIB refused naming the optional library | dataset-specific | as declared by the file | `test_envdata_dedicated` (35 tests: units, ISA inversion, NetCDF I/O, adapter, verification, scanner, provenance) | machinery verified; the DATA carries its own provenance, not validated by AeroEndure |
| envdata interpolation | nearest / tensor-grid multilinear / IDW / 1-D time or vertical axis | multilinear degrades to nearest WITH a note on non-tensor grids; out-of-domain queries flagged + counted | scales (s, deg, deg, m) | sampled domain only | `test_envdata_dedicated` interpolation block; extrapolation flags asserted | honest interpolation; no spectral/4D-var methods |
| envdata forecast verification (`verify_forecast`) | per-variable bias/RMSE/MAE/corr, vector RMSE, circular direction error with resultant length, per-lead-time | unpaired rows counted, never dropped; direction errors only for speeds ≥0.5 m/s | pair tolerance (s, deg, deg, m) | any paired records | planted signals (+1.5 m/s bias, 12° offset) recovered exactly | metrics verified on synthetic data; no real NWP archive verified |
| Credential scanner (`scan_for_credentials`) | high-entropy token + api_key-style sweep | heuristic patterns; safety net, not a guarantee | — | text files | planted-key test finds a 32-hex key; clean tree = [] | hygiene tool, no security claim |
| Stall-aware reference & duration-matched rule (`framework.py`, AE-126) | clip(v_base, lo_i, hi_i); alpha-bisection matching the strategy's duration | constant-speed admissible rules; the naive baseline is stall-infeasible relative to them | box from CL_max, margin 1.05 | within the speed box | `TestStallAwareReference` (14 tests) | reference rules verified; the 3 saving metrics are definitions, not measurements |
| Visualization registry (`visualization.py`, v2.4) | 21 input-gated figures; shared colour scales; PNG/PDF/SVG export | figures are quantitative diagnostics, not decoration | — | as declared | `test_visualization_additions` (11 tests incl. non-blank pixel ratio) | plots verified as rendered artifacts; the underlying models keep their own rows |

**Key honesty statements (unchanged from v2.3, still true):**

- No AeroEndure parameter set is calibrated to any physical aircraft,
  battery, fuel cell, propeller or site wind field.
- No aircraft-level physical validation (level 4) exists or is claimed.
- The "MPC" label denotes a frozen-field receding-horizon *scheduling
  heuristic*, not closed-loop model-predictive control.
- Sensitivity results are Spearman rank screens, not Sobol indices.
- Solar irradiance is a reduced-order clear-sky POA estimate, not a
  single-diode or Perez sky model.


## Paper reproduction package (v2.5.0) — credibility rows

| model | source | status in this codebase | evidence |
|---|---|---|---|
| P1 wind triangle + power model (Eqs. 7-12) | P1 Table I + equations | exact | `p1_model_checks` (7/7 exact: 310 W level, 735.9 W climb, V_G head/tail, W+) |
| P1 d_g baseline (Table II) | P1 Table II | exact to 0.5 % | 235.1/305.3/609.3 s vs 235/305/609 s; infeasible at 15 m/s as published |
| P1 RRT* planners | this codebase (self-contained, not OMPL) | protocol | single-run spread ±15 % vs the paper's 100x30 s mean |
| P1 realistic cases | synthetic terrain wind (WRF data not public) | stand-in | order of magnitude only; user environment can be plugged in |
| P2 holding arithmetic (Eqs. 22-28, Table 4) | P2 printed values | exact to 0.1 % | round energies 412.7/753.0 Ws vs 412.39/760.07 Ws |
| P2 flight-test values | P2 Tables 7/9 | reference only | measurements of specific flights; never generated |
| P3 NDOB + wind map + A* | P3 equations (Table 2) | exact model checks / stand-in experiments | hardware numbers (Tables 3/4) are reference values |
| P4 closed forms + discretisation MC | P4 Table 2, Prop. 1, Eqs. 21-24 | exact | 3.396/2.913/2.873... percent vs 3.40/2.91/8.17 |
| P4 route experiments | synthetic field (CFD+FNO data on request only) | stand-in | qualitative trade-off only |
| P5 energy model | P5 Table 1 (labels swapped; both readings exposed) | model | 858.6 J per 50 m step with the swapped reading vs the paper's ~900 J scale |
| P5 planners | this codebase | protocol/stand-in | lengths 1613-1637 m as published; energies depend on unprinted wind amplitudes |

The reproduction package never presents a stand-in as a match: every comparison row
carries one of the statuses exact / model / protocol / stand-in / reference, and the
GUI and exports keep those labels.
