# AeroEndure — Reference Library and Model-Scope Register

This catalogue records literature and technical documentation associated with
selected model families in the package. A citation supports only the equation,
relationship, or model family named in its row. It does **not** establish that
all implementation details, parameter values, interpolation choices, or the
integrated simulation have been independently validated. Several package models
are reduced-order or project-created approximations; those must be described as
such in research outputs. Source availability and bibliographic metadata were
checked during the v2.4.2 repair, but users should re-check the original source
before publication and cite the primary work directly.

**Important distinction:** software verification, equation-level verification,
parameter calibration, component validation, and aircraft-level validation are
different evidence levels. AeroEndure does not claim aircraft-level physical
validation. A reference in this file must not be interpreted as a validation
certificate for a model or result.

**How to cite AeroEndure itself:** cite the released software version and the
primary references supporting the particular model used. Do not cite this
reference catalogue as a substitute for reading the original source.

---

## Module 1 — Environment (environment_v1.py)

| # | Reference | Supports | Where to get it |
|---|---|---|---|
| R1 | K. Cole, A. Wickenheiser, *Spatio-Temporal Wind Modeling for UAV Simulations*, arXiv:1905.09954, 2019 | Von Kármán PSD (Table 3.1), spatial phase (Eq. 4.14, 5.5), scale lengths & intensities | [arxiv.org/abs/1905.09954](https://arxiv.org/abs/1905.09954) |
| R2 | J. C. D. Siqueira, *Modeling of Wind Phenomena and Analysis of Their Effects on UAV Trajectory Tracking Performance*, M.S. thesis, West Virginia University, 2017 | Log-profile + gust probabilities, Dryden intensities (u20 map), shear tensor (Eqs. 30–36) | [WVU repository (free PDF)](https://researchrepository.wvu.edu/etd/7347) |
| R3 | J. D. C. Siqueira, M. G. Perhinschi, G. Al-Sinbol, *Simplified atmospheric model for UAV simulation and evaluation*, Int. J. Intell. Unmanned Syst., 5(2/3), 63–82, 2017 | Dryden Eqs. 20–22, gust shape Eq. 28 | [Emerald](https://www.emerald.com/ijius/article/5/2-3/63/133143/Simplified-atmospheric-model-for-UAV-simulation) |
| R4 | MIL-HDBK-1797, *Flying Qualities of Piloted Aircraft* (U.S. Dept. of Defense) | Canonical Dryden turbulence model definition (scale lengths, intensities) | [MathWorks implementation guide](https://www.mathworks.com/help/aeroblks/drydenwindturbulencemodelcontinuous.html) |
| R5 | NASA, *Verifying Implementation of the Dryden Turbulence Model and MIL-STD-1797 Correlations*, NTRS 20190000875, 2019 | Validation reference for Dryden implementations | [ntrs.nasa.gov PDF](https://ntrs.nasa.gov/api/citations/20190000875/downloads/20190000875.pdf) |
| R6 | MIL-F-8785C, *Flying Qualities of Piloted Airplanes*, 1980 | 1-cos discrete gust specification | [everyspec.com](https://everyspec.com/MIL-SPECS/MIL-SPECS-MIL-F/MIL-F-8785C_5295) |
| R7 | T. von Kármán, L. Howarth, *On the Statistical Theory of Isotropic Turbulence*, Proc. R. Soc. Lond. A, 164(917), 192–215, 1938 | Von Kármán turbulence spectral form | [Royal Society](https://royalsocietypublishing.org/rspa/article/164/917/192/5750/On-the-Statistical-Theory-of-Isotropic-Turbulence) · [free PDF](https://www.ams.jhu.edu/~eyink/Turbulence/classics/KarmanHowarth38.pdf) |
| R8 | R. B. Stull, *An Introduction to Boundary Layer Meteorology*, Kluwer, 1988 | Logarithmic mean wind profile u(z) = (u*/k)·ln(z/z0) | [Springer book page](https://link.springer.com/book/10.1007/978-94-009-3027-8) · [free PDF](https://ftp.soest.hawaii.edu/kelvin/OCN665/OCN665_full/An+Introduction+to+Boundary+Layer+Meteor.pdf) |
| R9 | NOAA/NASA/USAF, *U.S. Standard Atmosphere, 1976* | ISA density/temperature/pressure equations (BaseEnvironment) | [NOAA full PDF](https://www.ngdc.noaa.gov/stp/space-weather/online-publications/miscellaneous/us-standard-atmosphere-1976/us-standard-atmosphere_st76-1562_noaa.pdf) · [NTRS entry](https://ntrs.nasa.gov/citations/19770009539) |

## Module 3 — Vehicles (vehicles_v1.py)

| # | Reference | Supports | Where to get it |
|---|---|---|---|
| R10 | R. W. Beard, T. W. McLain, *Small Unmanned Aircraft: Theory and Practice*, Princeton University Press, 2012 | Small-UAV aerodynamic model conventions, Dryden discretization (Ch. 4) | [Princeton UP](https://press.princeton.edu/books/hardcover/9780691149219/small-unmanned-aircraft) · [free uavbook PDF + code](https://github.com/byu-magicc/mavsim_public) |
| R11 | J. G. Leishman, *Principles of Helicopter Aerodynamics*, 2nd ed., Cambridge University Press, 2006 | Momentum theory induced velocity vi = √(T/2ρA), induced/profile power | [Cambridge front matter](https://assets.cambridge.org/97811070/13353/frontmatter/9781107013353_frontmatter.pdf) |
| R12 | D. P. Raymer / J. D. Anderson, *Aircraft Performance and Design*, McGraw-Hill, 1999 | Drag polar CD = CD0 + k·CL², steady level flight L = W | [PDF copy](https://soaneemrana.org/onewebmedia/AIRCRAFT%20PERFORMANCE%20AND%20DESIGN1.pdf) (use the print book when citing) |
| R13 | K. Dorling, J. Heinrichs, G. G. Messier, S. Magierowski, *Vehicle Routing Problems for Drone Delivery*, IEEE Trans. SMC: Systems, 47(1), 70–85, 2017 | `Multirotor(model='dorling')` hover power (m·g)^1.5/√(2nρζ) | [IEEE Xplore](https://ieeexplore.ieee.org/document/7513397) · [free arXiv PDF](https://arxiv.org/pdf/1608.02305) |
| R14 | J. K. Stolaroff, C. Samaras, E. R. O'Neill, A. Lubers, A. S. Figliozzi? — authors as listed on page, *Energy use and life cycle greenhouse gas emissions of drones for commercial package delivery*, Nature Communications, 9:409, 2018 | Drone delivery energy model context (`model='stolaroff'` T(V·sinα+vi)/η form — check the SI before citing the exact equation) | [nature.com](https://www.nature.com/articles/s41467-017-02411-5) |
| R15 | T. Kirschstein, *Comparison of energy demands of drone-based and ground-based parcel delivery services*, Socio-Economic Planning Sciences, 2020 | Quadrotor energy regressions (`model='kirchstein'`) | [Semantic Scholar](https://www.semanticscholar.org/paper/Comparison-of-energy-demands-of-drone-based-and-Kirschstein/c2a1d4af98457b53d76319123a2f0e83806b6d06) |
| R16 | J. Zhang et al., *Energy consumption models for delivery drones: A comparison and assessment*, Transportation Research Part D, 2021 | **The "370" constant** in `d_andrea_power`: 370 = 3600/9.81, i.e. P = m·g·V/(η·L/D) with V in km/h and P in kW | [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1361920920308531) (corrigendum: [S1361920923000068](https://www.sciencedirect.com/science/article/pii/S1361920923000068)) |
| R17 | A. Otto, N. Agatz, J. Campbell, B. Golden, J. Pesch, *Optimization approaches for civil applications of unmanned aerial vehicles*, Networks, 72(2), 422–458, 2018 | Survey of drone energy & routing models — use to justify model choices in papers | [Wiley DOI 10.1002/net.21818](https://onlinelibrary.wiley.com/doi/abs/10.1002/net.21818) |
| R18 | P. Beigi, M. S. Rajabi, S. Aghakhani, *An Overview of Drone Energy Consumption Factors and Models*, arXiv:2206.10775, 2022 | Modern open-access survey comparing all the power models above | [arxiv.org/abs/2206.10775](https://arxiv.org/abs/2206.10775) |

## Module 4 — Power & Energy (energy_v1.py)

| # | Reference | Supports | Where to get it |
|---|---|---|---|
| R19 | M. Chen, G. A. Rincon-Mora, *Accurate Electrical Battery Model Capable of Predicting Runtime and I–V Performance*, IEEE Trans. Energy Conversion, 21(2), 504–511, 2006 | The 2nd-order RC equivalent-circuit battery model (your next fidelity step; `CustomPowerSystem` accepts it) | [free PDF (author's page)](https://rincon-mora.gatech.edu/publicat/jrnls/tec05_batt_mdl.pdf) |
| R20 | O. Tremblay, L.-A. Dessaint, *A Generic Battery Model for the Dynamic Simulation of Hybrid Electric Vehicles*, IEEE VPPC 2007 (+ WEVJ 4(1) 2009 experimental validation) | Generic SOC/discharge parameterized battery model | [ÉTS repository](https://espace2.etsmtl.ca/id/eprint/17507) |
| R21 | T. H. Bradley et al., *Flight Test Results for a Fuel Cell Unmanned Aerial Vehicle*, AIAA 2007-32 (+ *Development and experimental characterization of a fuel cell powered aircraft*, J. Power Sources, 2009) | `HydrogenFuelCell`: fuel-cell UAV stack efficiency & power limits | [AIAA](https://arc.aiaa.org/doi/10.2514/6.2007-32) · [J. Power Sources](https://www.sciencedirect.com/science/article/abs/pii/S0378775307013213) |
| R22 | P. Oettershagen et al., *Design of small hand-launched solar-powered UAVs: From concept study to a multi-day world endurance record flight*, J. Field Robotics, 34(7), 1352–1377, 2017 | `SolarHybridSystem`: η_pv·A·G model, PV sizing for UAVs | [ResearchGate entry](https://www.researchgate.net/publication/317211362_Design_of_small_hand-launched_solar-powered_UAVs_From_concept_study_to_a_multi-day_world_endurance_record_flight) |
| R23 | H₂ lower heating value 33.33 kWh/kg | `HydrogenFuelCell` energy density constant | standard property; see any fuel-cell text, e.g. R21's supplementary material |

## Module 5 — Optimization & Control (optimizer_v1.py)

| # | Reference | Supports | Where to get it |
|---|---|---|---|
| R24 | R. H. Byrd, P. Lu, J. Nocedal, C. Zhu, *A Limited Memory Algorithm for Bound Constrained Optimization*, SIAM J. Sci. Comput., 16(5), 1190–1208, 1995 | L-BFGS-B (`FullHorizonEnergyOptimizer`) — the algorithm SciPy's `minimize` implements | cited by [SciPy optimize docs](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html) |
| R25 | SciPy Optimize & Signal documentation (v1.10+) | `minimize`, `cont2discrete`, `lfilter` as used throughout | [optimize](https://docs.scipy.org/doc/scipy/reference/optimize.html) · [signal](https://docs.scipy.org/doc/scipy/reference/signal.html) |
| R26 | J. B. Rawlings, D. Q. Mayne, M. M. Diehl, *Model Predictive Control: Theory, Computation, and Design*, 2nd ed., Nob Hill Publishing, 2017 | `MPCRecedingHorizonOptimizer` (receding-horizon principle) | [free 2nd-edition PDF (author page)](https://sites.engineering.ucsb.edu/~jbraw/mpc/MPC-book-2nd-edition-1st-printing.pdf) |
| R27 | D. E. Goldberg, *Genetic Algorithms in Search, Optimization and Machine Learning*, Addison-Wesley, 1989 | `GeneticEnduranceOptimizer` (selection/crossover/mutation) | [free PDF copy](https://www2.fiit.stuba.sk/~kvasnicka/Free%20books/Goldberg_Genetic_Algorithms_in_Search.pdf) |
| R28 | K. Deb, A. Pratap, S. Agarwal, T. Meyarivan, *A fast and elitist multiobjective genetic algorithm: NSGA-II*, IEEE Trans. Evolutionary Computation, 6(2), 182–197, 2002 | Multi-objective background for `MultiObjectiveEnergyTimeOptimizer` (weighted-sum vs Pareto) | [free PDF](https://sci2s.ugr.es/sites/default/files/files/Teaching/OtherPostGraduateCourses/Metaheuristicas/Deb_NSGAII.pdf) |

## Framework / mission modules

| # | Reference | Supports | Where to get it |
|---|---|---|---|
| R29 | The two PDFs in your project: *AeroEndure Architecture Blueprint* (2026) and *Demo Mini Paper* (2025) | The 5-module architecture, integration skeleton, demo results | project files |
| R30 | Your own code references block in `environment_v1.py` | = R1, R2, R3 above | — |

## Module 7 — Solar position and irradiance (solar.py)

| # | Reference | Supports | Where to get it |
|---|---|---|---|
| R36 | B. Haurwitz, “Insolation in Relation to Cloudiness and Cloud Density,” *Journal of Meteorology*, 2(3), 154–166, 1945 | Empirical clear-sky GHI relation as implemented by `clear_sky_irradiance`; it is a simple zenith-only clear-sky model, not an all-sky forecast | [AMS DOI 10.1175/1520-0469(1945)002<0154:IIRTCA>2.0.CO;2](https://doi.org/10.1175/1520-0469(1945)002%3C0154:IIRTCA%3E2.0.CO;2) |
| R37 | D. G. Erbs, S. A. Klein, J. A. Duffie, “Estimation of the Diffuse Radiation Fraction for Hourly, Daily and Monthly-Average Global Radiation,” *Solar Energy*, 28(4), 293–302, 1982 | Hourly diffuse-fraction decomposition used when only GHI is available; empirical correlation with a calibration/validity scope | [DOI 10.1016/0038-092X(82)90302-4](https://doi.org/10.1016/0038-092X(82)90302-4) |
| R38 | B. Y. H. Liu, R. C. Jordan, “The Interrelationship and Characteristic Distribution of Direct, Diffuse and Total Solar Radiation,” *Solar Energy*, 4(3), 1–19, 1960 | Historical isotropic-sky diffuse transposition basis; AeroEndure uses a reduced isotropic term, not Perez anisotropic sky modelling | [DOI 10.1016/0038-092X(60)90062-1](https://doi.org/10.1016/0038-092X(60)90062-1) |
| R39 | NOAA Global Monitoring Laboratory, *General Solar Position Calculations* | Fractional-year angle, equation of time, declination, true solar time and solar zenith calculations in `solar_position` | [NOAA calculation PDF](https://gml.noaa.gov/grad/solcalc/solareqns.PDF) |

**Solar-model scope:** the package's Haurwitz GHI is a clear-sky empirical estimate. GHI-only POA conversion uses the Erbs decomposition and isotropic-sky transposition. When measured DNI/DHI are supplied, those components take precedence. Neither path is a calibrated cloud-aware irradiance forecast or a PV single-diode electrical model.

---


## Module 5 — Numerical algorithm study (algolab.py)

| # | Reference | Supports | Where to get it |
|---|---|---|---|
| R40 | R. H. Byrd, P. Lu, J. Nocedal, C. Zhu, “A Limited Memory Algorithm for Bound Constrained Optimization,” *SIAM Journal on Scientific Computing*, 16(5), 1190–1208, 1995 | L-BFGS-B method family used by the abstract benchmark wrapper; supports gradient-based bound-constrained quasi-Newton description, not this project's wrapper validation | [DOI 10.1137/0916069](https://doi.org/10.1137/0916069) |
| R41 | D. Kraft, *A Software Package for Sequential Quadratic Programming*, DFVLR-FB 88-28, 1988 | Original SLSQP implementation lineage; the current wrapper calls SciPy's SLSQP interface | [SciPy SLSQP documentation and references](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html) |
| R42 | M. J. D. Powell, “An Efficient Method for Finding the Minimum of a Function of Several Variables without Calculating Derivatives,” *The Computer Journal*, 7(2), 155–162, 1964 | Powell derivative-free direction-set method | [DOI 10.1093/comjnl/7.2.155](https://doi.org/10.1093/comjnl/7.2.155) |
| R43 | R. Storn, K. Price, “Differential Evolution — A Simple and Efficient Heuristic for Global Optimization over Continuous Spaces,” *Journal of Global Optimization*, 11, 341–359, 1997 | Differential Evolution algorithm family; this project uses SciPy's implementation with an explicit benchmark constraint object where supported | [DOI 10.1023/A:1008202821328](https://doi.org/10.1023/A:1008202821328) · [SciPy documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.differential_evolution.html) |
| R44 | D. E. Goldberg, *Genetic Algorithms in Search, Optimization, and Machine Learning*, Addison-Wesley, 1989 | General genetic-algorithm background; AeroEndure's real-coded GA is a compact project implementation, not a direct reproduction of the book's canonical examples | bibliographic record: publisher/library catalogues |
| R45 | C. E. Rasmussen, C. K. I. Williams, *Gaussian Processes for Machine Learning*, MIT Press, 2006 | Gaussian-process regression background used by the experimental surrogate method; not a claim that the simplified acquisition wrapper is a production Bayesian optimizer | [Official GPML book site](https://gaussianprocess.org/gpml/) |
| R46 | D. R. Jones, M. Schonlau, W. J. Welch, “Efficient Global Optimization of Expensive Black-Box Functions,” *Journal of Global Optimization*, 13, 455–492, 1998 | Expected-improvement / efficient global optimization background for the experimental GP method | [DOI 10.1023/A:1008306431147](https://doi.org/10.1023/A:1008306431147) |
| R47 | SciPy, `scipy.optimize.minimize` method documentation | Current method-interface details, stopping parameters, bounds and constraint semantics for L-BFGS-B, SLSQP and Powell | [SciPy Optimize documentation](https://docs.scipy.org/doc/scipy/reference/optimize.html) |

**Algorithm-study scope:** these sources support algorithm-family descriptions. They do not validate AeroEndure's custom wrappers, default settings, benchmark histories, or performance claims. The benchmark study is a generic mathematical exercise, separate from the prescribed-mission simulation.

### Unverified / use-with-care items (flagged honestly)

1. **`Multirotor(model='tseng')`** — the linear regression `P = −2.595·Va + 0.197·payload_g + 251.7` has an unverified attribution ("tseng"). Treat it as an illustrative regression until you locate the original source; R15/R16/R17 are the verified alternatives.
2. **Stolaroff exact equation** — the T·(V·sinα+vi)/η form tagged `model='stolaroff'` should be checked against the Nature Communications SI (R14) before publishing.
3. **D'Andrea attribution** — the *formula* is verified (it is the classic P = m·g·V/(η·L/D) in km/h units, R16), but the "D'Andrea" name tag in the code is not a verified citation. Rename it in papers to the R16 source or "steady-level-flight ideal power".
4. Parameter values (Dryden σ, L; battery V/Q; PV η) are **demo placeholders** — tune to your operational envelope and cite the source you tuned them from.
