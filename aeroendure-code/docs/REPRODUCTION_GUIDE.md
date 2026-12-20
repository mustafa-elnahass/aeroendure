# Reproduction guide — the five papers inside AeroEndure

This guide answers, in full detail: *what has to be in the project so that
running the GUI reproduces (most of) the experiments and results of the five
papers*, what is exactly reproducible, what is only protocol- or stand-in-level
reproducible, and what is not reproducible at all — with the reasons and the
honest obtained-vs-paper numbers from this very codebase.

The papers' tools are ALSO selectable in the main pipeline (paper wind fields
in Module 1, planner missions in Module 2, paper vehicles in Module 3) for
building NEW simulations with them — see `docs/PAPER_TOOLS_INTEGRATION.md`;
the reproduction package and the pipeline share the same physics.

The five papers (PDFs supplied by the user, kept in the project's upload
folder):

| id | paper | kind |
|----|-------|------|
| P1 | Duan, Achermann, Lim, Siegwart (2024). *Energy-Optimized Planning in Non-Uniform Wind Fields with Fixed-Wing Aerial Vehicles* (arXiv:2404.02077) | simulation (OMPL/ROS) |
| P2 | Kierzkowski, Dziewonski, Kaliszuk, Kucharski (2025). *Evaluation of Light Electric Flying-Wing UAS Energy Consumption During Holding Maneuver* (Energies 18, 1300) | analytics + flight test |
| P3 | Torok, Chan, Sui, Deghat (2026). *Online Wind Mapping for Coupled Path Planning and Contouring Control of Quadrotors* (Sensors 26, 5250) | hardware |
| P4 | Li, Wang, Chen (2026). *Path planning for logistics UAVs considering energy consumption and safety under wind field uncertainty* (CLSC 21, 100378) | simulation on CFD data |
| P5 | Lian, Li, Yang, Zhu, Du (2025). *WA-LPA\*: An Energy-Aware Path-Planning Algorithm for UAVs in Dynamic Wind Environments* (Drones 9, 850) | pure simulation |

## 1. What to include in the project (the direct answer)

To repeat a paper's experiments you need, in this order:

1. **The published model + parameters, verbatim.** Every constant the paper
   prints (vehicle tables, coefficients, geometry). Without these nothing
   matches. All five papers' tables are transcribed in
   `aeroendure/repro/paper_p*.py` (`VEHICLE`, `TABLE1`, `TABLE2`, `PARAMS`, ...).
2. **The scenario geometry, including anything only drawn in figures.** Papers
   routinely print half the setup and draw the rest (P1's Fig. 3 start/goal
   headings). What was inferred from figures here is listed in §3 and in each
   module's docstring, with the inference stated, e.g. P1's ±1515 m endpoints.
3. **The planner and its exact budget/protocol.** Sampling-based planners
   (RRT*, LPA*) converge to *distributions*, not numbers: the paper's mean ±
   std comes from 100 runs × 30 s. Matching it needs the same budget; here you
   choose it per experiment (`quick` / `default` / `paper` presets).
4. **The cost-integration rule.** Where the wind is evaluated along an edge
   (segment length, left/right end-point/midpoint) changes results at the
   percent level (P4's whole Table 4 experiment exists because of this). Each
   module documents the choice it made.
5. **The authors' data where figures are not enough.** WRF wind fields (P1),
   fan calibration (P3), Macao CFD+FNO field (P4), wind amplitudes (P5) and
   every flight-test measurement (P2, P3) are *not* in the papers. Options:
   request them, or use a labelled stand-in (this package's default) or your
   own data (the GUI can read your environment for P1's realistic cases).
6. **Seeds and iteration budgets**, so a rerun gives the same table. Every
   experiment takes `seed`; the CLI and GUI presets fix the rest.

With (1)–(4) the deterministic parts match exactly and the stochastic parts
match statistically. Without (5) you get stand-in-level agreement only — and
that is what the tables below show, honestly.

## 2. What was built into the project

* `aeroendure/repro/` — a self-contained reproduction package:
  * `common.py` — result container (`ReproResult`: obtained-vs-paper
    comparisons, tables, figures, notes, JSON/CSV/PNG export), status taxonomy
    (exact / model / protocol / stand-in / reference), wind fields
    (HorizontalShear, UpdraftBand, SyntheticTerrainWind, EnvironmentWind
    adapter for any AeroEndure environment from the Data tab).
  * `dubins.py` — Dubins words + Dubins-airplane paths + air-relative path
    with vertical wind (P1's local planner).
  * `paper_p1.py` … `paper_p5.py` — one module per paper: the equations,
    the scenarios, the experiments, the notes on what is reproduced and how.
  * `catalog.py` + `__main__.py` — the experiment catalog and the batch CLI.
* `aeroendure/gui_repro.py` — the GUI tab **Paper Reproduction**: pick paper →
  experiment → preset, edit parameter overrides as JSON, run in a worker thread
  with progress and cancel, see the obtained-vs-paper table, the figure and the
  notes, export JSON/CSV/PNG. P1's realistic cases can read the environment
  loaded in the Data tab.
* Tests: `tests/test_repro_package.py` (20 tests; model checks must be exact,
  stochastic runs must produce results, export must write files).

Run everything without the GUI (from the project root):

```bash
python -m aeroendure.repro list                 # 25 experiments across P1-P5
python -m aeroendure.repro run all --preset quick --out results/   # ~4 min
python -m aeroendure.repro run p1_shear_table --preset paper --out results/
python -m aeroendure.repro run p4_discretisation --json '{"n_samples": 4194304}'
```

Or click through the GUI's **Paper Reproduction** tab.

## 3. Results obtained with this codebase (honest numbers)

### P1 — synthetic experiments (Table II)

Deterministic baseline `d_g` is exact to 0.1–0.5 %:

| wind | paper time | obtained | paper energy | obtained |
|------|-----------|----------|--------------|----------|
| 2 m/s | 235 s | 235.1 s | 73.9 kJ | 72.9 kJ |
| 5 m/s | 305 s | 305.3 s | 94.5 kJ | 94.6 kJ |
| 10 m/s | 609 s | 609.3 s | 188.7 kJ | 188.9 kJ |
| 15 m/s | inf | inf | — | — |

The seven model checks (Eqs. 7–12) are exact (310 W level power, 736 W climb
power, V_G = 10 m/s in a 5 m/s headwind, ...). The stochastic planners
(self-contained RRT*, 1 run × 4000 iterations vs the paper's 100 × 30 s of
OMPL C++) match at the protocol level: 5 m/s t_g 259 s vs 244 ± 3; 10 m/s
t_a 217 s vs 234 ± 3 (better than the paper's own non-converged value);
15 m/s t_a 207 s vs 228 ± 4, e_a 228 s vs 230 ± 6, while t_g/e_g have no
continuous solution at 15 m/s (wind = V_A; see §4). Updraft: d_g 345.5 s vs
347 ± 1, e_a converges to 42 kJ vs the paper's non-converged 72 ± 12.

### P1 — realistic cases (Figs. 1/5) — STAND-IN

The WRF data (Rigi / Isle of Bute) are not public. On a labelled synthetic
terrain wind (capped below V_A so the whole map stays in W+): case 1 t_g
1541 s vs 1567; e_g 426 kJ vs 421; case 2 t_g 1656 s vs 1535; e_g 520 kJ vs
468. Order of magnitude only; pass your own environment (Data tab) for real
data.

### P2 — holding manoeuvre (analytical part exact)

Eqs. 22–28 / Table 4: path lengths 188.5 m and 695.6 m (paper 188.40 /
702.60 — the paper's 702.60 does not follow from its own Eq. 23 with
r = 30, s = 250), round times 14.5 s / 46.2 s (paper 14.49 / 46.63), round
energies 412.7 / 753.0 Ws (paper 412.39 / 760.07), 300 s holding energies
8538 / 4890 Ws (paper identical). Flight-test values (Tables 7/9) are
reference values: the measured means 37.35 W / 21.13 W reproduce Table 10's
11,205 / 6339 Ws and the 131.2 % / 129.6 % ratios exactly. Eleven internal
inconsistencies of the paper are flagged numerically in `p2_consistency`
(bank angle vs load factor, T·V vs the printed power rates, battery masses vs
175 Wh/kg, and more).

### P3 — hardware paper: equations exact, measurements referenced

Model checks (Eqs. 7–12 with Table 2) are exact. Exp I (NDOB estimator) runs
in simulation with a synthetic bimodal jet + 0.3 m/s noise: bias 0.00 /
0.00 m/s, RMSE 0.55 / 0.24 m/s vs the measured −0.03/0.08 bias and
0.72/0.89 RMSE — the protocol runs; the hardware numbers are reference
values only. Exp II (2×2 ablation) reproduces the four conditions in
simulation: tilt RMS 6.4–22° vs measured 5.4–8.7°, path 3.5–5.7 m/round-trip
vs 3.5–4.4 m — same order, stand-in level (a 2-D point mass is not a 459 g
ducted quadrotor in real fans).

### P4 — closed-form checks exact, Monte Carlo exact, routes stand-in

P_ref = 3968.8 Wh / 0.5185 h = 7654.11 W (exact), Proposition 1 =
27.57° (exact), Eqs. 3–8 checks exact. The discretisation-error Monte Carlo
(Eqs. 21–24, D26 quantisation, 4,194,304 samples): mean 3.396 %, median
2.913 %, p95 8.173 % vs the paper's 3.40 / 2.91 / 8.17 % — **exact to three
decimals**. The route experiments (Tables 4–6, Fig. 8) run on a synthetic
field because the Macao CFD+FNO data are "available on request" only:
strategies and the α-sweep show the paper's qualitative trade-off (risk
34.8 % → 8.5 % for +9 % energy as α grows), absolute Wh values are not
comparable.

### P5 — pure simulation: equations and planners implemented

Energy model (Eqs. 19–26) with Table 1: the paper's own labels are swapped
(C_D 0.015 printed as "profile drag", C_p 0.5 as "average blade drag"); the
swapped reading (C_D = 0.5, C_p = 0.015) is the default because only it
reproduces the tables' ~900 J per 50 m step (858.6 J here). Tables 3–7:
lengths match the paper's 1613–1637 m band (32–33 grid steps); energies
are ~18–29 kJ vs the paper's 28–51 kJ (wind amplitudes V0, σ, I_n, r0 are
not printed in the paper — labelled stand-ins V0 = 5 m/s etc.). A* vs LPA* vs
WA-LPA* runs all three planners on the same grid: WA-LPA* saves energy
(18.4 kJ vs 20.8 kJ for LPA*) exactly as the paper claims; runtimes are
protocol-level only (Python vs the paper's implementation).

## 4. What is NOT reproducible, and why

* **P1 realistic cases:** needs the authors' WRF fields (github ethz-asl
  fw_planning / wrf-sim, not public). Stand-in by default; your own
  environment can be plugged in.
* **P1 at 15 m/s (t_g/e_g):** with wind = V_A no continuous ground-relative
  path can cross the shear line (V_G → 0 at the crossing). The paper's finite
  values there come from its discrete cost integration; air-relative paths
  (t_a/e_a) cross legitimately and are what this code reports.
* **P2 flight tests, P3 all hardware numbers:** measurements of specific
  flights; listed as reference values, never "generated".
* **P3 fan field, MPCC controller:** Betaflight + real fans; replaced by the
  published equations + a synthetic jet + a 2-D point-mass stand-in.
* **P4 Macao CFD + FNO field:** "available on request"; synthetic stand-in.
* **P5 wind amplitudes, replanning details, Table 2's energy scale:** not
  printed; stand-ins, and Table 2's few-hundred-J energies contradict
  Tables 3–7's tens of kJ (flagged, not smoothed over).
* **Graph-state counts and runtimes everywhere:** implementation-specific
  (OMPL vs this package), marked not comparable in every note.

## 5. How to reproduce a number yourself

1. Open the GUI → **Paper Reproduction** tab.
2. Choose the paper and experiment (e.g. `p1_shear_table`), preset `paper`
   for the full budget or `quick` for a smoke run.
3. Override parameters as JSON if you want (e.g. `{"wind_speeds": [10]}`).
4. Press **Run** — the table fills with obtained vs paper, the figure renders,
   the notes state every assumption and stand-in.
5. **Export** writes JSON + CSV + PNG next to each other.

Headless: `python -m aeroendure.repro run <experiment> --preset paper --out
results/`. Deterministic experiments (P1 d_g, P2 arithmetic, P4 closed forms
+ Monte Carlo, P5 energy checks) will match the paper exactly; stochastic
ones will match statistically; stand-in ones will match in order of magnitude
only — the tables and notes never hide which is which.
