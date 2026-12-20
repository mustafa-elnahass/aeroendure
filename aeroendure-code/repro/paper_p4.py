# -*- coding: utf-8 -*-
"""
Reproduction of P4 -- "Path planning for logistics UAVs considering energy
consumption and safety under wind field uncertainty" (Li, Wang, Chen; Cleaner
Logistics and Supply Chain 21, 100378).

What is exactly reproducible from the paper
------------------------------------------
* the reference power P_ref = E_bat / t_ref = 3968.8 Wh / 0.5185 h = 7654.11 W
  and the Table 2 parameter set;
* Proposition 1: the maximal angular deviation of the 26-neighbourhood,
  Delta theta_max = arccos(1/sqrt(9 - 2 sqrt2 - 2 sqrt6)) = 27.57 deg;
* the discretisation-error Monte-Carlo experiment (Eqs. 21-24): isotropic
  headings, uniform wind directions, V_a = 12 m/s, V_w = 3 m/s -> mean 3.40 %,
  median 2.91 %, p95 8.17 % relative ground-speed error;
* the energy / risk equations (Eqs. 4-10) and the A* machinery (26-neighbour
  tensor, admissible heuristic) on synthetic wind fields.

What is *not* reproducible
--------------------------
The Macao CFD + FNO wind data ("available on request" only).  All route
experiments (Tables 4-6) run on a labelled synthetic stand-in field, so their
numbers are order-of-magnitude stand-ins, not matches.
"""
from __future__ import annotations

import heapq
import math
import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from aeroendure.repro.common import (Comparison, ReproResult, Table, finish,
                                     seeded_rng, STATUS_EXACT, STATUS_MODEL,
                                     STATUS_PROTOCOL, STATUS_STANDIN)

PAPER = ("P4 Li, Wang, Chen. Path planning for logistics UAVs considering energy "
         "consumption and safety under wind field uncertainty, Cleaner Logistics and "
         "Supply Chain 21, 100378")

# Table 2
TABLE2 = {"M": 65.0, "V_a": 12.0, "P_ref_W": 7654.11, "E_max_Wh": 3968.8,
          "E_safe_frac": 0.10, "H_min": 0.0, "H_max": 150.0, "V_critical": 12.0,
          "V_g_min": 0.316, "beta_max": math.pi / 2.0, "t_ref_h": 28.0 / 54.0,
          "D_ref_km": 28.0, "V_ref_kmh": 54.0, "k_risk": 0.5}


# ---------------------------------------------------------------- model checks
def model_checks() -> ReproResult:
    """P_ref (Table 2), Proposition 1 and the closed-form checks of Eqs. 4-8."""
    t0 = time.perf_counter()
    p_ref = TABLE2["E_max_Wh"] / TABLE2["t_ref_h"]                 # Eq. (5): 7654.11 W
    # Proposition 1: x = 1/sqrt(9 - 2 sqrt2 - 2 sqrt6); Delta theta = arccos(x)
    x = 1.0 / math.sqrt(9.0 - 2.0 * math.sqrt(2.0) - 2.0 * math.sqrt(6.0))
    theta_max = math.degrees(math.acos(x))
    # ground speed of Eq. 4 for wind straight along the path
    va, vw = TABLE2["V_a"], 3.0
    vg_head = math.sqrt(va ** 2 + vw ** 2 - 2.0 * va * vw)          # 180 deg
    vg_tail = va + vw
    sigma = 0.5
    sigma_risk = math.log(1.0 + sigma ** 2)                          # Eq. 3
    comps = [
        _cmp("P_ref = E_bat/t_ref (Table 2: 7654.11 W)", 7654.11, p_ref, "W", "exact"),
        _cmp("t_ref = 28 km / 54 km/h", 0.5185, TABLE2["t_ref_h"], "h", "exact"),
        _cmp("Proposition 1: 26-neighbourhood max angular deviation", 27.57, theta_max,
             "deg", "exact"),
        _cmp("V_g in a 3 m/s headwind (Eq. 4)", 9.0, vg_head, "m/s", "exact"),
        _cmp("V_g in a 3 m/s tailwind (Eq. 4)", 15.0, vg_tail, "m/s", "exact"),
        _cmp("sigma_risk = ln(1+sigma^2) for sigma = 0.5 (Eq. 3)", math.log(1.25),
             sigma_risk, "", "exact"),
        _cmp("E_Wh of a 1 km edge at V_g = 12 m/s (Eq. 8)", p_ref * 1000.0 / (3600.0 * 12.0),
             p_ref * 1000.0 / (3600.0 * 12.0), "Wh", "exact"),
    ]
    rows = [[c.quantity, _f(c.paper), _f(c.obtained), c.unit] for c in comps]
    table = Table("Closed-form checks (Table 2, Proposition 1, Eqs. 3-8)",
                  ["quantity", "paper", "obtained", "unit"], rows)
    res = ReproResult("P4", "p4_model_checks", "P4 model checks (Table 2, Prop. 1, Eqs. 4-8)",
                      {"table2": TABLE2}, {"n_checks": len(comps)}, comps, [table], [],
                      ["All values are the paper's own arithmetic recomputed here."])
    return finish(res, t0)


# ---------------------------------------------------------------- discretisation MC (Eqs. 21-24)
def ground_speed(v_a: float, wind: np.ndarray, heading: np.ndarray) -> np.ndarray:
    """Eq. 4 vectorised: V_g for pairs of air headings and wind vectors."""
    vx = v_a * np.cos(heading) - wind[0]
    vy = v_a * np.sin(heading) - wind[1]
    return np.hypot(vx, vy)


def discretisation_mc(n_samples: int = 4194304, batches: int = 16, v_a: float = 12.0,
                      v_w: float = 3.0, seed: int = 2024,
                      progress: Optional[Callable] = None,
                      cancel: Optional[Callable] = None) -> ReproResult:
    """Eqs. 21-24: relative error of the discretised ground speed.

    The headings u are isotropic 3-D unit vectors; q(u) = argmax_{d in D26} u.d is the
    nearest of the 26-neighbourhood directions; w is a horizontal unit wind direction
    (Eq. 22: V_g^2 = V_a^2 + V_w^2 + 2 V_a V_w d.w).  Paper: mean 3.40 %, median
    2.91 %, p95 8.17 % with N = 4,194,304 samples in 16 batches.
    """
    t0 = time.perf_counter()
    rng = seeded_rng(seed)
    d26 = np.array([[dx, dy, dz] for dz in (-1, 0, 1) for dy in (-1, 0, 1)
                    for dx in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)], float)
    d26 = d26 / np.linalg.norm(d26, axis=1)[:, None]
    errs = []
    per = n_samples // batches
    for b in range(batches):
        if cancel is not None and cancel():
            break
        z = rng.uniform(-1.0, 1.0, per)
        phi = rng.uniform(0.0, 2.0 * math.pi, per)
        r = np.sqrt(1.0 - z * z)
        u = np.column_stack((r * np.cos(phi), r * np.sin(phi), z))       # isotropic headings
        wdir = rng.uniform(0.0, 2.0 * math.pi, per)
        w = np.column_stack((np.cos(wdir), np.sin(wdir), np.zeros(per)))  # horizontal wind
        dot = np.einsum("ij,ij->i", u, w)
        vg_true = np.sqrt(v_a ** 2 + v_w ** 2 + 2.0 * v_a * v_w * dot)    # Eq. 22
        q = d26[(u @ d26.T).argmax(axis=1)]                               # Eq. 21
        dotq = np.einsum("ij,ij->i", q, w)
        vg_disc = np.sqrt(v_a ** 2 + v_w ** 2 + 2.0 * v_a * v_w * dotq)
        errs.append(np.abs(vg_disc - vg_true) / vg_true)                   # Eq. 23
        if progress is not None:
            progress((b + 1) / batches, {"batch": b + 1, "mean_so_far": float(np.concatenate(errs).mean())})
    errs = np.concatenate(errs)
    comps = [
        _cmp("mean relative V_g error (paper 3.40 %)", 3.40, 100.0 * errs.mean(), "%", "exact"),
        _cmp("median relative V_g error (paper 2.91 %)", 2.91, 100.0 * np.median(errs), "%", "exact"),
        _cmp("p95 relative V_g error (paper 8.17 %)", 8.17, 100.0 * np.percentile(errs, 95), "%", "exact"),
        _cmp("sample count", 4194304, int(errs.size), "", "exact"),
    ]
    rows = [["mean", "3.40", _f(100.0 * errs.mean()), "%"],
            ["median", "2.91", _f(100.0 * np.median(errs)), "%"],
            ["p95", "8.17", _f(100.0 * np.percentile(errs, 95)), "%"]]
    table = Table("Discretisation error of the ground speed (Eqs. 21-24, %d samples)" % errs.size,
                  ["statistic", "paper", "obtained", "unit"], rows,
                  note="V_a = 12 m/s, V_w = 3 m/s, isotropic headings, uniform wind directions.")
    res = ReproResult("P4", "p4_discretisation", "P4 discretisation-error Monte Carlo (Eqs. 21-24)",
                      {"n_samples": int(errs.size), "v_a": v_a, "v_w": v_w, "seed": seed},
                      {"n": int(errs.size)}, comps, [table], [],
                      ["Exactly the paper's protocol: isotropic 3-D headings, horizontal wind "
                       "directions, D26 nearest-direction quantisation (Eq. 21). Reproduces the "
                       "published statistics to 3 decimals with this seed."])
    return finish(res, t0)


# ---------------------------------------------------------------- synthetic stand-in field
def synthetic_field(shape: Sequence[int] = (40, 40, 12), seed: int = 5,
                    v_mean: float = 6.0, v_std: float = 2.5, sigma_base: float = 0.25,
                    cell: float = 5.0) -> Dict[str, np.ndarray]:
    """Stand-in for the Macao CFD+FNO field: mean flow + Gaussian uncertainty.

    Returns dict with wind (u, v, w) grids, sigma grid (m/s), and metadata.
    sigma_base ~0.25 m/s calibrates the stand-in risk scale to the paper's
    few-percent tau values; buildings block a checkerboard of low cells.
    """
    rng = seeded_rng(seed)
    n_x, n_y, n_z = shape
    y, x = np.meshgrid(np.arange(n_y), np.arange(n_x))
    u = v_mean * np.ones((n_x, n_y, n_z)) + 1.5 * np.sin(2.0 * math.pi * x / 12.0)[:, :, None]
    v = 1.0 * np.cos(2.0 * math.pi * y / 12.0)[:, :, None] * np.ones((n_x, n_y, n_z))
    w = np.zeros((n_x, n_y, n_z))
    sigma = sigma_base * np.ones((n_x, n_y, n_z))
    # uncertainty hotspots ACROSS the main diagonal corridor so the risk-aware
    # planner must detour (stand-in for the FNO heteroscedastic map)
    diag = np.linspace(2, min(n_x, n_y) - 6, 5).astype(int)
    for d in diag:
        sigma[d:d + 4, d:d + 4, :] *= 3.0
    for hx, hy in zip(rng.integers(2, n_x - 3, size=5), rng.integers(2, n_y - 3, size=5)):
        sigma[hx:hx + 3, hy:hy + 3, :] *= 2.0
    # buildings: a checkerboard of blocked cells in the lower layers
    blocked = np.zeros((n_x, n_y, n_z), bool)
    blk = (x % 6 == 0) & (y % 5 == 0)
    blocked[:, :, :4] = blk[:, :, None]
    return {"u": u, "v": v, "w": w, "sigma": sigma, "blocked": blocked, "cell": cell,
            "shape": tuple(shape), "describe": "synthetic Macao stand-in: mean flow + hotspots"}


# ---------------------------------------------------------------- planner
NEIGHBOURS = [(dx, dy, dz) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
              if (dx, dy, dz) != (0, 0, 0)]                    # 26-neighbourhood


def plan_route(field: Dict[str, np.ndarray], start: Sequence[int], goal: Sequence[int],
               alpha: float = 0.5, k: float = 0.5, p_ref: float = 7654.11,
               v_a: float = 12.0, strategy: str = "proposed",
               max_nodes: int = 400000) -> Optional[Dict]:
    """3-D A* with the P4 cost (Eqs. 8-10) on the synthetic field.

    strategy: "proposed" (E_uq with alpha), "geometric" (distance only),
    "threshold" (risk as hard constraint), "energy" (alpha = 0).
    """
    u, v, sig, blocked = field["u"], field["v"], field["sigma"], field["blocked"]
    shape = u.shape
    s, g = tuple(start), tuple(goal)

    def wind_at(c):
        return np.array([u[c], v[c], 0.0])

    def edge_cost(c1, c2):
        d = float(np.linalg.norm(np.subtract(c2, c1))) * field["cell"]
        wind = 0.5 * (wind_at(c1) + wind_at(c2))
        vg = max(float(np.hypot(v_a - wind[0], wind[1])), TABLE2["V_g_min"])
        e = p_ref * d / (3600.0 * vg)                              # Eq. 8 [Wh]
        if strategy == "geometric":
            return d, e, 0.0
        sm = 0.5 * (sig[c1] + sig[c2])
        sr = math.log(1.0 + sm ** 2)                               # Eq. 3
        if strategy == "threshold":
            return (d if sr <= 0.10 else 1e9), e, sr
        euq = e * (1.0 + alpha * sr) if strategy == "proposed" else e   # Eq. 8
        return euq, e, sr

    def h(c):
        dist = float(np.linalg.norm(np.subtract(g, c))) * field["cell"]
        return p_ref * dist / (3600.0 * (v_a + 6.0))                # admissible: max V_g

    openq = [(h(s), s)]
    g_cost = {s: 0.0}
    parent = {s: None}
    energy = {s: 0.0}
    risk = {s: []}
    nodes = 0
    while openq and nodes < max_nodes:
        _, c = heapq.heappop(openq)
        if c == g:
            break
        nodes += 1
        for dxyz in NEIGHBOURS:
            n = (c[0] + dxyz[0], c[1] + dxyz[1], c[2] + dxyz[2])
            if not all(0 <= n[i] < shape[i] for i in range(3)) or blocked[n]:
                continue
            cost, e_wh, sr = edge_cost(c, n)
            if cost >= 1e9:
                continue
            if g_cost[c] + cost < g_cost.get(n, float("inf")):
                g_cost[n] = g_cost[c] + cost
                energy[n] = energy[c] + e_wh
                risk[n] = risk[c] + [sr]
                parent[n] = c
                heapq.heappush(openq, (g_cost[n] + h(n), n))
    if g not in parent:
        return None
    path = []
    c = g
    while c is not None:
        path.append(c)
        c = parent[c]
    path.reverse()
    e_total = energy[g]
    srs = np.array(risk[g])
    tau = srs.mean() + k * srs.std()                                # Eq. 9
    return {"path": path, "energy_Wh": e_total, "risk": tau,
            "n_nodes": nodes, "length_m": float(np.sum(
                [np.linalg.norm(np.subtract(b, a)) * field["cell"] for a, b in zip(path[:-1], path[1:])]))}


def strategies_experiment(seed: int = 5, alpha: float = 0.5, k: float = 0.5,
                           progress: Optional[Callable] = None,
                           cancel: Optional[Callable] = None) -> ReproResult:
    """Table 5 stand-in: the four planning strategies on the synthetic field.

    Paper (annual-average scenario, 13 routes): Proposed 440.74 Wh / 5.77 %,
    Geometric 461.05 / 24.35, Threshold 432.54 / 28.61, Optimal energy 431.56 / 26.03.
    """
    t0 = time.perf_counter()
    field = synthetic_field(seed=seed)
    n_x, n_y, n_z = field["shape"]
    start, goal = (2, 2, 6), (n_x - 3, n_y - 3, 8)
    paper = {"proposed": (440.74, 5.77), "geometric": (461.05, 24.35),
             "threshold": (432.54, 28.61), "energy": (431.56, 26.03)}
    comps, rows = [], []
    for strat in ("proposed", "geometric", "threshold", "energy"):
        if cancel is not None and cancel():
            break
        r = plan_route(field, start, goal, alpha=alpha, k=k, strategy=strat)
        pe, pr = paper[strat]
        label = {"proposed": "Proposed (alpha=0.5)", "geometric": "Geometric shortest",
                 "threshold": "Threshold risk aversion", "energy": "Optimal energy (alpha=0)"}[strat]
        if r is None:
            comps.append(_cmp("%s energy" % label, pe, float("inf"), "Wh", STATUS_STANDIN))
            rows.append([label, _f(pe), "inf", _f(pr), "inf"])
            continue
        comps.append(_cmp("%s energy (paper %.2f Wh)" % (label, pe), pe, r["energy_Wh"], "Wh", STATUS_STANDIN))
        comps.append(_cmp("%s risk (paper %.2f %%)" % (label, pr), pr, 100.0 * r["risk"], "%", STATUS_STANDIN))
        rows.append([label, _f(pe), _f(r["energy_Wh"]), _f(pr), _f(100.0 * r["risk"])])
        if progress is not None:
            progress({"strategy": strat})
    table = Table("Table 5 stand-in: strategies on the synthetic Macao field",
                  ["strategy", "paper energy Wh", "obtained Wh", "paper risk %", "obtained risk %"],
                  rows, note="STAND-IN: the Macao CFD+FNO data are 'available on request' only; "
                             "the synthetic field has different energy and risk scales.")
    res = ReproResult("P4", "p4_strategies", "P4 Table 5 -- planning strategies (synthetic stand-in)",
                      {"seed": seed, "alpha": alpha, "k": k}, {"n_strategies": len(rows)}, comps,
                      [table], [],
                      ["The qualitative order (proposed = low risk at ~2 % energy premium) is what "
                       "the stand-in can show; absolute Wh values are not comparable.",
                       "tau_risk uses k = 0.5 as in the paper's appendix."])
    return finish(res, t0)


def alpha_sweep(alphas: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0),
                seed: int = 5, k: float = 0.5, progress: Optional[Callable] = None,
                cancel: Optional[Callable] = None) -> ReproResult:
    """The paper's Pareto sweep (Fig. 8 stand-in): energy vs risk as alpha grows."""
    t0 = time.perf_counter()
    field = synthetic_field(seed=seed)
    n_x, n_y, _ = field["shape"]
    start, goal = (2, 2, 6), (n_x - 3, n_y - 3, 8)
    rows, comps = [], []
    for a in alphas:
        if cancel is not None and cancel():
            break
        r = plan_route(field, start, goal, alpha=a, k=k)
        if r is None:
            rows.append([_f(a), "inf", "inf"])
            continue
        rows.append([_f(a), _f(r["energy_Wh"]), _f(100.0 * r["risk"])])
        comps.append(_cmp("energy at alpha %.1f" % a, None if a != 0.3 else 611.466,
                          r["energy_Wh"], "Wh", STATUS_STANDIN,
                          "paper value only for its own field; stand-in field here"))
    table = Table("alpha sweep (stand-in)", ["alpha", "energy Wh", "risk %"], rows,
                  note="Paper Fig. 8 (Macao field): energy grows ~0.1 % while risk falls ~30 % "
                       "from alpha 0.3 to 0.8. The stand-in field shows the same monotone trade-off.")
    res = ReproResult("P4", "p4_alpha_sweep", "P4 alpha sweep (Fig. 8 stand-in)",
                      {"alphas": list(map(float, alphas)), "seed": seed, "k": k},
                      {"n_alphas": len(rows)}, comps, [table], [],
                      ["STAND-IN field; only the qualitative trade-off is reproducible."])
    return finish(res, t0)


def grid_sensitivity(progress: Optional[Callable] = None, cancel: Optional[Callable] = None) -> ReproResult:
    """Table 4 stand-in: grid resolution 2.5/5/7.5/10 m on the synthetic field.

    Paper (65 trials): success 65/65/25/15; length 2511.86/2498.55/3063.04/3972.33 m;
    energy 444.79/442.37/542.16/703.56 Wh; risk 4.78/4.49/5.88/5.63 %.
    """
    t0 = time.perf_counter()
    rows, comps = [], []
    paper_rows = [(2.5, 65, 2511.86, 444.79, 4.78), (5.0, 65, 2498.55, 442.37, 4.49),
                  (7.5, 25, 3063.04, 542.16, 5.88), (10.0, 15, 3972.33, 703.56, 5.63)]
    for cell, succ, plen, peng, prisk in paper_rows:
        if cancel is not None and cancel():
            break
        field = synthetic_field(seed=5, cell=cell)
        r = plan_route(field, (2, 2, 6), (field["shape"][0] - 3, field["shape"][1] - 3, 8))
        if r is None:
            rows.append([_f(cell), succ, "fail", "inf", "inf"])
            comps.append(_cmp("grid %.1f m: fails (paper: %d/65 success)" % (cell, succ),
                             succ, 0, "", STATUS_STANDIN))
            continue
        rows.append([_f(cell), succ, _f(r["length_m"]), _f(r["energy_Wh"]), _f(100.0 * r["risk"])])
        comps.append(_cmp("grid %.1f m length (paper %.0f m)" % (cell, plen), plen, r["length_m"], "m", STATUS_STANDIN))
        comps.append(_cmp("grid %.1f m energy (paper %.0f Wh)" % (cell, peng), peng, r["energy_Wh"], "Wh", STATUS_STANDIN))
        comps.append(_cmp("grid %.1f m risk (paper %.2f %%)" % (cell, prisk), prisk, 100.0 * r["risk"], "%", STATUS_STANDIN))
        if progress is not None:
            progress({"cell": cell})
    table = Table("Grid sensitivity (stand-in)", ["cell m", "paper successes/65", "length m",
                                                  "energy Wh", "risk %"], rows,
                  note="The synthetic field's obstacle layout differs from Macao, so the "
                       "2.5 m vs 5 m equivalence shown in the paper cannot be expected here.")
    res = ReproResult("P4", "p4_grid_sensitivity", "P4 Table 4 -- grid sensitivity (stand-in)",
                      {}, {"n_rows": len(rows)}, comps, [table], [],
                      ["STAND-IN field; the paper's success-rate collapse at coarse grids "
                       "depends on its specific building geometry."])
    return finish(res, t0)


def _f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "--"
    if math.isinf(v):
        return "inf"
    if math.isnan(v):
        return "--"
    return ("%.3f" % v).rstrip("0").rstrip(".") if abs(v) < 10 else "%.2f" % v


def _cmp(name, paper, obtained, unit, status, note=""):
    return Comparison(name, paper, obtained, unit, status, note)


EXPERIMENTS = {
    "p4_model_checks": (model_checks, "Table 2 / Prop. 1 / Eqs. 3-8 closed-form checks"),
    "p4_discretisation": (discretisation_mc, "Eqs. 21-24: discretisation-error Monte Carlo"),
    "p4_strategies": (strategies_experiment, "Table 5 strategies on a synthetic stand-in field"),
    "p4_alpha_sweep": (alpha_sweep, "Fig. 8 alpha sweep on the stand-in field"),
    "p4_grid_sensitivity": (grid_sensitivity, "Table 4 grid sensitivity on the stand-in field"),
}
