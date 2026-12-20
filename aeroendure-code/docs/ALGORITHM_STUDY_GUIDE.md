# Numerical Algorithm Study — User and Interpretation Guide

**AeroEndure version:** 2.4.5  
**Location:** Left-hand Toolbox → Module 5 — Algorithms & Optimization → Algorithm comparison — mathematical benchmarks

## 1. Why this section exists

The numerical algorithm study is an educational comparison facility. It helps a reviewer see how different numerical methods behave on known mathematical objective functions. It is embedded in Module 5; it is not a separate tab, popup, or dialog.

There are two distinct workflows in Module 5:

1. **Mission pipeline methods:** methods selected for the existing offline simulation of the prescribed mission. These are run with **Start simulation** and their results appear in Optimization, Profiles, Table, Log, Animation, and the Plots registry.
2. **Numerical algorithm study:** generic mathematical benchmarks that compare search methods. These are run with **Run selected benchmark methods**. They do not modify the aircraft, environment, mission geometry, or the simulation's speed schedule. Their two-dimensional search paths are mathematical coordinates, not flight paths.

Keep these result types separate when exporting figures or discussing results with a supervisor.

## 2. Where to find it

Scroll down within the left-hand parameter toolbox to **Module 5 — Algorithms & Optimization**. The first part controls the methods selected for the mission-pipeline simulation. The lower part is titled **Algorithm comparison — mathematical benchmarks**.

The left parameter toolbox scrolls independently from the right result tabs. If a control is below the visible area, scroll the left panel; do not resize the plot or result tab to find it.

## 3. Choose a mathematical study type

The study-type selector controls which benchmark functions and compatible algorithms are displayed.

- **Smooth single-objective optimization:** Sphere and Rosenbrock. This examines behaviour on smooth objectives with a known global minimum; Rosenbrock adds a narrow, curved valley.
- **Constrained nonlinear optimization:** the unit-disk problem. This examines whether a method receives and respects an explicit nonlinear inequality constraint.
- **Multimodal objective search:** Himmelblau and Rastrigin. This examines behaviour when many local minima or several equivalent global minima exist.

Only implemented study types are shown as selectable controls. Multi-objective Pareto optimization, stochastic/robust optimization, parameter estimation, and formal sensitivity-design studies are not implemented in this laboratory. The separate AeroEndure sensitivity module is an exploratory rank-correlation screen, not a Sobol sensitivity analysis.

## 4. Benchmark functions

All current benchmarks are two-dimensional mathematical functions. They are intentionally not aircraft or mission models.

### 4.1 Sphere

\[
f(x_1,x_2)=x_1^2+x_2^2
\]

- Known global minimum: \((0,0)\), with \(f=0\).
- Shape: smooth, convex bowl.
- Use: a basic check that a method can descend towards a simple minimum.
- Interpretation: a method that struggles here may have an unsuitable setting, scaling issue, or implementation problem.

### 4.2 Rosenbrock

\[
f(x_1,x_2)=(1-x_1)^2+100(x_2-x_1^2)^2
\]

- Known global minimum: \((1,1)\), with \(f=0\).
- Shape: a narrow curved valley.
- Use: demonstrate that a smooth objective can still be numerically difficult because the valley is narrow and curved.
- Interpretation: objective reduction can become slow near the valley; inspect the search trace and final gap, not only the completion flag.

### 4.3 Himmelblau

\[
f(x_1,x_2)=(x_1^2+x_2-11)^2+(x_1+x_2^2-7)^2
\]

- Known global minimum value: \(f=0\), attained at four points in the standard domain.
- Shape: multiple basins of attraction.
- Use: illustrate how a local method can converge to different minima depending on its initial point.
- Interpretation: different final coordinates can both be correct when the objective value is essentially zero. Compare objective values and known minima, not coordinates alone.

### 4.4 Rastrigin

\[
f(\mathbf{x})=10n+\sum_{i=1}^{n}\left[x_i^2-10\cos(2\pi x_i)\right]
\]

The current two-dimensional study uses \(n=2\).

- Known global minimum: the origin, with \(f=0\).
- Shape: many regularly spaced local minima.
- Use: compare local search with population-based or surrogate-based exploratory methods.
- Interpretation: stochastic methods may explore more basins but normally require more objective evaluations. A finite run is not proof of global optimality.

### 4.5 Unit-disk constrained problem

\[
\begin{aligned}
\min_{x_1,x_2}\quad & f(x_1,x_2)=x_1+x_2\\
\text{subject to}\quad & x_1^2+x_2^2\leq 1
\end{aligned}
\]

- Known solution: \((-1/\sqrt{2},-1/\sqrt{2})\), with \(f=-\sqrt{2}\).
- Shape: linear objective over a circular feasible region.
- Use: demonstrate the difference between box bounds and an actual nonlinear inequality constraint.
- Interpretation: only methods that receive the nonlinear constraint are enabled for this study. Inspect the returned feasibility value. An unconstrained solver result must not be presented as a constrained solution.

## 5. What the algorithms do

The application displays an explanation for the selected method. The summaries below explain the terminology and expected use.

### L-BFGS-B — gradient-based local quasi-Newton method

**Idea:** uses objective gradients and a limited-memory approximation to curvature to choose local improvement steps. The “B” indicates simple variable bounds are supported.

**Useful for:** smooth, bounded problems where gradients are informative and a local solution is appropriate.

**Limitations:** it is a local method; the answer can depend on the starting point. The current wrapper supports box bounds but does not pass a general nonlinear constraint. Do not select it for the unit-disk problem.

**Read its plots:** the best-so-far objective history should generally decrease. The search trace shows the path through the two-dimensional benchmark surface.

### SLSQP — Sequential Least Squares Programming

**Idea:** forms a sequence of local quadratic-programming subproblems to handle a smooth objective with equality/inequality constraints and bounds.

**Useful for:** the current unit-disk example, where a nonlinear inequality must be respected.

**Limitations:** it is a local constrained method. Results can depend on the starting point, scaling, and tolerances. A successful solver exit is not the same as proof of a global minimum. Check constraint feasibility separately.

**Read its plots:** inspect the final point relative to the feasible boundary, the objective history, constraint flag, and objective gap.

### Powell — derivative-free local direction-set method

**Idea:** performs successive one-dimensional searches along a set of directions. It does not require the user to provide derivatives.

**Useful for:** smooth or moderately irregular scalar objectives when gradients are unavailable or undesirable.

**Limitations:** it is still a local method and can require many objective evaluations. In this application it respects box bounds, not the unit-disk nonlinear constraint. Do not select it for that constrained benchmark.

**Read its plots:** compare its trajectory and function-evaluation count with the gradient-based local method. Do not infer that derivative-free means globally searching.

### Differential Evolution — population-based evolutionary search

**Idea:** maintains a population of candidate points. Mutation and recombination create trial points; selection retains candidates with better objective values.

**Useful for:** exploratory search on multimodal or rugged bounded functions. The current wrapper also passes the unit-disk nonlinear constraint to SciPy's Differential Evolution implementation.

**Limitations:** stochastic and often evaluation-intensive. A fixed number of generations does not prove a global optimum. Record the random seed and repeat trials before making statistical statements. Runtime depends on hardware and numerical-library load.

**Read its plots:** inspect the best-so-far history, candidate trace, objective-evaluation count, and final gap. A flat history can mean convergence, stagnation, or exhausted budget; interpret it with the completion message.

### Genetic Algorithm — real-coded evolutionary heuristic

**Idea:** keeps a population of candidate vectors and applies tournament selection, elitism, blend crossover, and random mutation.

**Useful for:** educational comparison of population-based search on multimodal functions.

**Limitations:** this is a compact project implementation, not a general-purpose or independently benchmarked evolutionary library. The current wrapper does not enforce the unit-disk nonlinear constraint. Reaching the final generation means the budget completed; it does not mean convergence or global optimality.

**Read its plots:** the history is best-so-far fitness by generation. Record the seed and repeat runs to examine variability.

### Gaussian-process Bayesian method — experimental

**Idea:** fits a Gaussian-process surrogate to sampled objective values and chooses additional sample points using an expected-improvement-style criterion.

**Useful for:** illustrating surrogate-based sampling on low-dimensional objective functions when evaluating the objective is expensive.

**Limitations:** the AeroEndure implementation is explicitly experimental and compact. Its kernel and acquisition settings are simplified; it does not enforce the unit-disk nonlinear constraint. It should not be treated as a production Bayesian-optimization implementation.

**Read its plots:** samples are recorded against the best observed value. The x-axis is sample number, not an iteration count equivalent to L-BFGS-B or Powell iterations.

## 6. Input fields and settings

### Initial point

The two comma-separated values define the starting coordinates \((x_{1,0},x_{2,0})\). The point must be finite and lie inside the selected coordinate bounds. The selected benchmark's default point is a useful first run.

### Shared coordinate bounds

The lower and upper values define the same interval for both coordinates in the current GUI. They are box bounds. They are not a substitute for the circular nonlinear constraint in the unit-disk benchmark.

### Local solver maximum iterations

Budget cap used by the local methods in this interface. Increasing it permits more work, but does not guarantee a better result or prove convergence.

### SLSQP tolerance

Controls the solver's stopping/accuracy target. A smaller tolerance can demand tighter numerical conditions and may increase computation. Results should be checked against constraint residual and benchmark gap.

### Powell coordinate and objective tolerances

- Coordinate tolerance (`xtol`) concerns changes in the candidate coordinates.
- Objective tolerance (`ftol`) concerns relative change in the objective.

These are stopping criteria, not physical accuracy tolerances.

### Differential Evolution settings

- Maximum generations: upper budget for population evolution.
- Population size: controls the number of candidate vectors retained per population dimension; larger populations cost more evaluations.
- Tolerance: controls the convergence spread test used by SciPy.
- Seed: makes the pseudorandom sequence repeatable within the declared software/numerical environment.

A fixed seed aids repeatability but does not demonstrate that the result is representative. Use multiple seeds for a statistical comparison.

### Genetic Algorithm settings

- Population size: number of candidate vectors per generation.
- Generations: fixed iteration budget.
- Mutation fraction: scale of random variation applied to selected candidates.
- Crossover rate: probability controlling recombination.
- Seed: repeatability control.

Completion is not convergence. Repeat with multiple seeds before discussing average performance.

### Gaussian-process settings

- Initial samples: number of initial design points.
- Bayesian steps: number of additional surrogate-guided samples.
- Candidate count: size of the candidate set considered when choosing the next sample.
- Seed: repeatability control.

This is an experimental demonstrator. Do not draw production-level conclusions from one run.

## 7. Running a comparison

1. Scroll to Module 5 in the left toolbox.
2. Find **Algorithm comparison — mathematical benchmarks**.
3. Choose a study type.
4. Choose one benchmark from that study type.
5. Read the benchmark explanation: what is being tested and how to interpret it.
6. Select the compatible methods. The ordinary list shows the recommended subset; **Show additional / advanced methods** reveals more compatible candidates.
7. Select a method in **Explain a selected method** and read its limitations and diagnostics.
8. Check the initial point, bounds, and each selected method's settings.
9. Press **Run selected benchmark methods**.
10. Review the Optimization table, objective-surface plot, Log, and the three algorithm plots in Plots.

The study does not change the active mission or vehicle. To run the separate prescribed-mission simulation, select the pipeline methods in the upper part of Module 5 and use **Start simulation**.

## 8. Interpret the Optimization result table

The embedded study writes its rows into the existing Optimization results surface. The columns mean:

- **Method:** algorithm implementation used for the row.
- **Done:** the call returned a finite result without an execution failure. It does not imply convergence.
- **Conv.:** the solver's convergence flag or the method's documented stopping heuristic. For GA/GP and finite-budget stochastic methods, inspect the completion note; this is not a global-optimality guarantee.
- **Feasible:** whether the benchmark's explicit nonlinear constraint is satisfied. `n/a` means the benchmark has no nonlinear constraint.
- **Finite:** whether the returned coordinates and objective are finite numerical values.
- **f(x):** objective value at the returned point. Lower is better for these minimization problems.
- **Gap:** absolute difference between the returned objective and the benchmark's documented minimum value.
- **Time (s):** wall-clock time for that run; machine-dependent.
- **Evaluations:** counted objective evaluations. Methods may count diagnostics and internal evaluations differently; use this as an implementation-level cost indicator.
- **Steps:** number of recorded history points. This is not a common iteration unit across all methods.

A completed result can fail to converge. A converged result may still be infeasible if a method does not handle a particular constraint. A small objective gap is meaningful only relative to the known benchmark minimum and the correct problem definition.

## 9. The three algorithm plots

The Plots registry shows these entries after a benchmark study has populated its data session.

### `algorithm_benchmark_surface`

Shows the objective contour map, starting point, recorded search path, and returned point. The unit-disk plot also draws the feasible boundary. This image is a two-dimensional mathematical surface, not a geographic or aircraft path.

### `algorithm_benchmark_history`

Shows best-so-far objective histories in separate axes. Methods have different progress units: local iterations, evolutionary generations, or Bayesian samples. Separate axes deliberately avoid implying that one “step” is identical across algorithms.

### `algorithm_benchmark_cost`

Shows function evaluations, machine-dependent runtime, and absolute gap to the known benchmark minimum. The gap panel uses a logarithmic axis. Exact matches are displayed at a stated plotting floor so that zero can be shown on a logarithmic scale; the floor is a visualization convention, not a measured residual.

### Plot display

The viewer defaults to **Fit to window**. Use **100%** for original pixels, then the horizontal/vertical scrollbars or mouse wheel for inspection. Use **Save full-resolution PNG** to export the original figure rather than the reduced on-screen preview.

## 10. Good comparison practice

- Compare algorithms on the same benchmark, initial point, bounds, and declared objective.
- Record settings and random seeds.
- Do not compare raw iteration counts between algorithms with different step definitions.
- Use function-evaluation count and runtime as complementary computational-cost indicators.
- Runtime is hardware/load dependent; do not treat a single timing as a general ranking.
- Repeat stochastic algorithms with multiple seeds before reporting means, spreads, or success rates.
- State whether the known minimum is global, local, or an equivalent minimum value.
- Do not say that a method is globally optimal because it reached a small gap in one run.
- Keep mathematical benchmark outputs separate from mission simulation outputs in reports and presentations.

## 11. Current scope and not-yet-implemented studies

The current laboratory does not implement:

- A genuine multi-objective problem with a Pareto-front algorithm such as NSGA-II.
- Stochastic/robust optimization with a stochastic objective or uncertainty constraints.
- Calibrated parameter estimation from measured residual data.
- Formal variance-based sensitivity analysis such as Sobol indices.

These are documented as future research categories, not hidden selectable options. Do not infer that a method exists because its name appears in a literature reference or roadmap.

## 12. References

1. Byrd, R. H., Lu, P., Nocedal, J., & Zhu, C. (1995). A limited memory algorithm for bound constrained optimization. *SIAM Journal on Scientific Computing*, 16(5), 1190–1208. https://doi.org/10.1137/0916069
2. Kraft, D. (1988). *A software package for sequential quadratic programming*. DFVLR-FB 88-28. Deutsche Forschungs- und Versuchsanstalt für Luft- und Raumfahrt. The SciPy SLSQP documentation identifies this implementation source: https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html
3. Powell, M. J. D. (1964). An efficient method for finding the minimum of a function of several variables without calculating derivatives. *The Computer Journal*, 7(2), 155–162. https://doi.org/10.1093/comjnl/7.2.155
4. Storn, R., & Price, K. (1997). Differential evolution — a simple and efficient heuristic for global optimization over continuous spaces. *Journal of Global Optimization*, 11, 341–359. https://doi.org/10.1023/A:1008202821328
5. Goldberg, D. E. (1989). *Genetic algorithms in search, optimization, and machine learning*. Addison-Wesley.
6. Rasmussen, C. E., & Williams, C. K. I. (2006). *Gaussian processes for machine learning*. MIT Press. https://gaussianprocess.org/gpml/
7. Jones, D. R., Schonlau, M., & Welch, W. J. (1998). Efficient global optimization of expensive black-box functions. *Journal of Global Optimization*, 13, 455–492. https://doi.org/10.1023/A:1008306431147
8. SciPy documentation, `scipy.optimize.minimize`, `differential_evolution`, and method-specific references. https://docs.scipy.org/doc/scipy/reference/optimize.html

The references describe the algorithm families. They do not validate AeroEndure's particular wrappers, parameter settings, or benchmark results. Implementation-specific limitations are described above.
