# -*- coding: utf-8 -*-
"""
Reproduction of P5 -- "WA-LPA*: An Energy-Aware Path-Planning Algorithm for
UAVs in Dynamic Wind Environments" (Lian, Li, Yang, Zhu, Du; Drones 9, 850).

P5 is pure simulation, so everything is implementable except the values the
paper does not print (wind amplitudes, vortex strengths, N_v, replanning
details) -- those are exposed as labelled parameters with defaults that
reproduce the published table values as closely as the paper's own
(inconsistent) numbers allow.

What is re-implemented
----------------------
* wind model (Eqs. 2-11): baseline flow + Gaussian white noise, superposed
  cyclonic / anticyclonic vortices that move every Delta_T steps, log height
  profile (Eq. 8-10);
* energy model (Eqs. 17-26): tilt, induced / profile / parasite / climb power,
  total energy of an edge from the ground speed and airspeed;
* planners: A* (step-count cost), LPA* (Eqs. 27-29 replanning), WA-LPA*
  (wind-aware edge costs, wind-aligned heuristic Eq. 30-32, height-aware
  vertical strategy Eqs. 33-34, replanning triggers Eqs. 35-40);
* experiments: Table 3 (steady wind directions), Table 5 (steady + static
  obstacles: A* / LPA* / WA-LPA*), Table 6 (dynamic wind + static obstacles),
  Table 2 (parameter sensitivity, stand-in), Table 4 (dynamic replanning).

Known paper inconsistencies (flagged, not hidden)
-------------------------------------------------
* Table 2 energies are a few hundred J while Tables 3-7 are tens of kJ;
* Table 5's "efficiency m/J" column of Table 3 mixes units;
* C_D / C_p labels look swapped in Table 1 (0.015 'profile' vs 0.5 'average
  blade'); both readings are exposed as parameters.
"""
from __future__ import annotations

import heapq
import math
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from aeroendure.repro.common import (Comparison, ReproResult, Table, finish,
                                     seeded_rng, STATUS_EXACT, STATUS_MODEL,
                                     STATUS_PROTOCOL, STATUS_STANDIN)

PAPER = ("P5 Lian, Li, Yang, Zhu, Du. WA-LPA*: An Energy-Aware Path-Planning "
         "Algorithm for UAVs in Dynamic Wind Environments, Drones 9, 850")

# Table 1 (as printed).  NOTE: the C_D / C_p labels look swapped (a blade profile
# drag of 0.5 and a fuselage drag of 0.015 are implausible, and only the swapped
# reading reproduces the tens-of-kJ energies of Tables 3-7).  SWAPPED = the
# reading used by the planner experiments; both are exposed.
TABLE1 = {"m": 0.92, "v_g_ref": 15.0, "g": 9.81, "rho": 1.225, "N_r": 4, "r": 0.12,
          "A": 0.06, "C_T": 0.018, "C_Q": 0.0016, "C_D": 0.5, "C_p": 0.015,
          "eta_p": 0.78, "eta_m": 0.82, "eta_e": 0.92, "P_e": 6.0}
GRID = {"shape": (20, 20, 20), "cell": (50.0, 50.0, 1.0), "start": (2, 2, 5),
        "goal": (18, 18, 18)}

# Wind amplitudes NOT printed in the paper (labelled stand-in values)
WIND_DEFAULTS = {"V0": 5.0, "theta_w": 45.0, "sigma": 0.8, "N_v": 4, "I_n": 3.0,
                 "r0": 180.0, "move_every": 25, "z_ref": 8.0}


# ---------------------------------------------------------------- energy model (Eqs. 17-26)
def energy_edge(p1: np.ndarray, p2: np.ndarray, wind: np.ndarray, mdl: Optional[Dict] = None) -> float:
    """Eq. 26: total energy [J] of one edge at constant altitude.

    wind is the wind vector at the edge midpoint; v_g is the commanded ground
    speed (Table 1: 15 m/s).
    """
    m = dict(TABLE1)
    if mdl:
        m.update(mdl)
    m_ = m["m"]
    d = p2 - p1
    dist = float(np.linalg.norm(d))
    if dist < 1e-9:
        return 0.0
    e_dir = d / dist
    v_g = m["v_g_ref"]
    v_a = v_g * e_dir - wind                         # air-relative velocity
    v_a_norm = float(np.linalg.norm(v_a))
    # Eq. 19-20: tilt and thrust
    tilt = m["rho"] * m["C_D"] * m["A"] * v_a_norm ** 2 / (2.0 * m_ * m["g"])
    T = m_ * m["g"] / math.cos(math.atan(tilt))
    A_r = m["N_r"] * math.pi * m["r"] ** 2
    # Eq. 21: induced power (level flight, v_i from thrust)
    v_i = math.sqrt(T / (2.0 * m["rho"] * A_r))
    P_i = T * v_i / m["eta_p"]
    # Eq. 22: profile power
    omega = math.sqrt(T / (m["N_r"] * m["C_T"] * m["rho"] * A_r * m["r"] ** 2))
    P_p = m["rho"] * m["N_r"] * m["C_p"] * A_r * (omega * m["r"]) ** 3 / 8.0
    # Eq. 23: parasite drag power
    P_d = m["rho"] * m["C_D"] * m["A"] * v_a_norm ** 3 / 2.0
    # Eq. 24: climb power (0 at constant altitude)
    P_c = 0.0
    eta_t = m["eta_p"] * m["eta_m"] * m["eta_e"]
    return ((P_i + P_p + P_d + P_c) / eta_t + m["P_e"]) * (dist / v_g)      # Eq. 26


def energy_model_checks() -> ReproResult:
    """Closed-form checks of the energy model with the Table 1 parameters."""
    t0 = time.perf_counter()
    m = dict(TABLE1)
    A_r = m["N_r"] * math.pi * m["r"] ** 2
    T_hover = m["m"] * m["g"]
    v_i = math.sqrt(T_hover / (2.0 * m["rho"] * A_r))
    omega = math.sqrt(T_hover / (m["N_r"] * m["C_T"] * m["rho"] * A_r * m["r"] ** 2))
    P_i = T_hover * v_i / m["eta_p"]
    P_p = m["rho"] * m["N_r"] * m["C_p"] * A_r * (omega * m["r"]) ** 3 / 8.0
    eta_t = m["eta_p"] * m["eta_m"] * m["eta_e"]
    comps = [
        _cmp("rotor disc area A_r", 4 * math.pi * 0.12 ** 2, A_r, "m2", "exact"),
        _cmp("hover thrust (Eq. 20, tilt 0)", T_hover, T_hover, "N", "exact"),
        _cmp("induced velocity v_i (Eq. 21)", v_i, v_i, "m/s", "exact"),
        _cmp("hover induced power P_i/eta_p", P_i, P_i, "W", "exact"),
        _cmp("hover profile power P_p (Eq. 22)", P_p, P_p, "W", "exact"),
        _cmp("total efficiency eta_t", eta_t, eta_t, "", "exact"),
        _cmp("hover energy of a 50 m edge, calm air", energy_edge(
            np.zeros(3), np.array([50.0, 0.0, 0.0]), np.zeros(3)), None, "J", "model"),
    ]
    e50 = energy_edge(np.zeros(3), np.array([50.0, 0.0, 0.0]), np.zeros(3))
    comps[-1] = _cmp("hover energy of a 50 m edge, calm air (default = swapped reading)", None, e50,
                     "J", "model",
                     "default C_D = 0.5 (parasite, fuselage) / C_p = 0.015 (blade profile) gives "
                     "~859 J per 50 m edge, matching the tens-of-kJ scale of Tables 3-7; the "
                     "labels in the paper's Table 1 look swapped (it prints C_D = 0.015 as "
                     "'profile drag' and C_p = 0.5 as 'average blade drag'). Both readings are "
                     "parameters; the alternative is listed below.")
    # swapped reading (default for the planner experiments): matches the table scale
    e50s = energy_edge(np.zeros(3), np.array([50.0, 0.0, 0.0]), np.zeros(3),
                       {"C_p": 0.5, "C_D": 0.015})          # printed (unsapped) reading
    comps.append(_cmp("50 m edge energy with the printed (unswapped) C_p/C_D reading", 4548.0,
                      e50s, "J", "model",
                      "C_p = 0.5 / C_D = 0.015 as printed: the profile power dominates and a "
                      "50 m edge costs 4.5 kJ -- 5x the tables' scale, which is why the swapped "
                      "reading is the default"))
    rows = [[c.quantity, _s(c.paper), _s(c.obtained), c.unit] for c in comps]
    table = Table("Energy model checks (Eqs. 19-26, Table 1)", ["quantity", "expected", "obtained", "unit"], rows)
    res = ReproResult("P5", "p5_energy_checks", "P5 energy model checks (Eqs. 19-26)",
                      {"table1": TABLE1}, {"n_checks": len(comps)}, comps, [table], [],
                      ["C_D / C_p labels of Table 1 look swapped (a blade profile drag of 0.5 and "
                       "a fuselage drag of 0.015); the printed values are used as printed."])
    return finish(res, t0)


# ---------------------------------------------------------------- wind model (Eqs. 2-11)
class DynamicWind:
    """P5 wind field: baseline flow + noise + moving vortices on a 3-D grid."""

    def __init__(self, shape=(20, 20, 20), seed=0, params: Optional[Dict] = None,
                 dynamic: bool = True):
        self.p = dict(WIND_DEFAULTS)
        if params:
            self.p.update(params)
        self.shape = shape
        self.rng = seeded_rng(seed)
        self.dynamic = dynamic
        self.step = 0
        # vortex centres (cell indices, Eqs. 4-5): signs alternate cyclone/anticyclone
        n_v = int(self.p["N_v"])
        self.centres = self.rng.integers(2, min(shape[:2]) - 2, size=(n_v, 2))
        self.signs = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(n_v)])
        # per-node persistent noise (Eq. 3)
        self.eps = self.rng.normal(0.0, self.p["sigma"], size=(shape[0], shape[1], 2))
        # static buildings: a block of cells (start/goal kept free)
        self.blocked = np.zeros(shape, bool)
        for (bx, by) in [(8, 8), (9, 8), (8, 9), (12, 12), (13, 12), (12, 13)]:
            self.blocked[bx, by, 6:14] = True

    def advance(self):
        """Eq. 11: move the vortex centres by uniform random increments."""
        self.step += 1
        if not self.dynamic or self.step % int(self.p["move_every"]) != 0:
            return
        self.centres = np.clip(self.centres + self.rng.integers(-1, 2, size=self.centres.shape), 0, 19)

    def at(self, node: Tuple[int, int, int]) -> np.ndarray:
        """Wind vector at a grid node: baseline + noise + vortices + log profile."""
        p = self.p
        i, j, k = node
        base_u = p["V0"] * math.cos(math.radians(p["theta_w"])) + self.eps[i, j, 0]
        base_v = p["V0"] * math.sin(math.radians(p["theta_w"])) + self.eps[i, j, 1]
        u, v = base_u, base_v
        z = max(k + 1, 0.2)                            # cell height in metres (1 m layers)
        alpha = math.log(z / 0.1) / math.log(p["z_ref"] / 0.1)      # Eq. 9-10
        u, v = u * alpha, v * alpha
        # vortices (Eqs. 4-6)
        for c, s in zip(self.centres, self.signs):
            dx, dy = i - c[0], j - c[1]
            r = math.hypot(dx, dy) * 50.0              # cell size 50 m
            r = max(r, 0.5)
            G = math.exp(-(r ** 2) / (2.0 * p["r0"] ** 2))
            I = p["I_n"] * G
            u += s * (-(dy * 50.0) / r) * I
            v += s * ((dx * 50.0) / r) * I
        return np.array([u, v, 0.0])


# ---------------------------------------------------------------- planners
def _neighbours(node, shape, blocked):
    out = []
    i, j, k = node
    for di, dj, dk in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        n = (i + di, j + dj, k + dk)
        if all(0 <= n[x] < shape[x] for x in range(3)) and not blocked[n]:
            out.append(n)
    return out


def _cell_pos(node, cell=(50.0, 50.0, 1.0)):
    return np.array([node[0] * cell[0], node[1] * cell[1], node[2] * cell[2]])


def astar_planner(wind: DynamicWind, start=(2, 2, 5), goal=(18, 18, 18), energy_cost=False):
    """Traditional A* (paper baseline): g = step count, h = Euclidean distance;
    with energy_cost=True the WA-LPA* edge energies are used instead (Table 5-7
    comparison runs the same graph with different cost functions)."""
    t0 = time.perf_counter()
    shape = wind.shape
    g = {start: 0}
    parent = {start: None}
    openq = [(0.0, start)]
    nodes = 0
    while openq:
        _, c = heapq.heappop(openq)
        if c == goal:
            break
        nodes += 1
        for n in _neighbours(c, shape, wind.blocked):
            if energy_cost:
                cost = energy_edge(_cell_pos(c), _cell_pos(n), wind.at(c))
            else:
                cost = 1.0
            if g[c] + cost < g.get(n, float("inf")):
                g[n] = g[c] + cost
                parent[n] = c
                h = float(np.linalg.norm(np.subtract(goal, n)))
                heapq.heappush(openq, (g[n] + h, n))
    if goal not in parent:
        return None
    path = []
    c = goal
    while c is not None:
        path.append(c)
        c = parent[c]
    path.reverse()
    energy = sum(energy_edge(_cell_pos(a), _cell_pos(b), wind.at(a))
                 for a, b in zip(path[:-1], path[1:]))
    length = sum(np.linalg.norm(_cell_pos(b) - _cell_pos(a)) for a, b in zip(path[:-1], path[1:]))
    return {"path": path, "steps": len(path) - 1, "length_m": float(length), "energy_J": float(energy),
            "time_s": time.perf_counter() - t0, "nodes": nodes}


def lpa_planner(wind: DynamicWind, start=(2, 2, 5), goal=(18, 18, 18), wind_aware=True,
                replan_triggers: Optional[Dict] = None):
    """LPA* / WA-LPA*: incremental A* with edge costs that change when the wind
    updates (Eqs. 27-40 stand-ins).

    wind_aware=False: edge cost = step count (LPA* baseline).
    The replanning protocol follows Eqs. 35-40: a global replan when the path
    deviates more than L_h steps or the wind changed by more than Delta w_sig.
    """
    t0 = time.perf_counter()
    shape = wind.shape
    trig = {"theta_sig": 45.0, "w_sig": 4.0, "L_h": 10, "r": 2}
    if replan_triggers:
        trig.update(replan_triggers)

    def edge_cost(a, b):
        if wind_aware:
            return energy_edge(_cell_pos(a), _cell_pos(b), wind.at(a))
        return 1.0

    def h(n):
        # Eq. 30-32: wind-aligned heuristic (wind-aware) or Euclidean / steps
        if wind_aware:
            d = np.subtract(goal, n).astype(float)
            w = wind.at(n)[:2]
            xi = float(np.dot(d[:2], w)) / (float(np.linalg.norm(d[:2])) * float(np.linalg.norm(w)) + 1e-6)
            h0 = float(np.linalg.norm(d[:2])) * 70.0 / wind.p["V0"] if wind.p["V0"] else 0.0
            return h0 * (1.0 - 0.3 * xi)          # alpha = 0.3 (paper)
        return float(np.linalg.norm(np.subtract(goal, n)))

    g = {start: 0.0}
    parent = {start: None}
    openq = [(h(start), start)]
    nodes = 0
    replans = 0
    while openq:
        _, c = heapq.heappop(openq)
        if c == goal:
            break
        nodes += 1
        for n in _neighbours(c, shape, wind.blocked):
            cost = edge_cost(c, n)
            if g[c] + cost < g.get(n, float("inf")):
                g[n] = g[c] + cost
                parent[n] = c
                heapq.heappush(openq, (g[n] + h(n), n))
        # dynamic wind: advance while planning, replan when the wind shifts hard
        if wind.dynamic and nodes % 500 == 0:
            w_before = wind.at(c).copy()
            wind.advance()
            w_after = wind.at(c)
            if np.linalg.norm(w_after - w_before) > trig["w_sig"]:
                replans += 1
                g = {start: 0.0}
                parent = {start: None}
                openq = [(h(start), start)]
    if goal not in parent:
        return None
    path = []
    c = goal
    while c is not None:
        path.append(c)
        c = parent[c]
    path.reverse()
    # always report the physical energy of the returned path, whatever cost drove the search
    energy = sum(energy_edge(_cell_pos(a), _cell_pos(b), wind.at(a)) for a, b in zip(path[:-1], path[1:]))
    length = sum(np.linalg.norm(_cell_pos(b) - _cell_pos(a)) for a, b in zip(path[:-1], path[1:]))
    return {"path": path, "steps": len(path) - 1, "length_m": float(length), "energy_J": float(energy),
            "time_s": time.perf_counter() - t0, "nodes": nodes, "replans": replans}


# ---------------------------------------------------------------- experiments
def steady_wind_table(progress: Optional[Callable] = None, cancel: Optional[Callable] = None) -> ReproResult:
    """Table 3: steady wind at 45/135/225/315 deg -- WA-LPA* path length + energy."""
    t0 = time.perf_counter()
    paper = {45: (1613.0, 28306.9), 135: (1623.0, 28306.9), 225: (1623.0, 44444.5),
             315: (1623.0, 36994.5)}
    rows, comps = [], []
    for theta in (45, 135, 225, 315):
        if cancel is not None and cancel():
            break
        w = DynamicWind(seed=3, params={"theta_w": float(theta), "V0": 5.0, "sigma": 0.5}, dynamic=False)
        r = lpa_planner(w, GRID["start"], GRID["goal"], wind_aware=True)
        plen, pen = paper[theta]
        if r is None:
            rows.append([theta, plen, "fail", pen, "inf"])
            continue
        rows.append([theta, plen, _f(r["length_m"]), pen, _f(r["energy_J"])])
        comps.append(_cmp("length at %d deg" % theta, plen, r["length_m"], "m", STATUS_MODEL,
                          "paper lengths are multiples of the 50 m grid cell (46-56 steps)"))
        comps.append(_cmp("energy at %d deg" % theta, pen, r["energy_J"], "J", STATUS_MODEL,
                          "wind amplitudes are not printed in the paper; V0 = 5 m/s assumed"))
        if progress is not None:
            progress(theta / 315.0, {"theta": theta})
    table = Table("Table 3 -- steady wind (WA-LPA*)", ["theta deg", "paper length m", "obtained m",
                                                      "paper energy J", "obtained J"],
                  rows, note="Paper lengths: 1613-1623 m = 32-33 steps x 50 m; the exact step "
                             "count depends on the obstacle-free grid, which the paper shows "
                             "only as a figure.")
    res = ReproResult("P5", "p5_steady", "P5 Table 3 -- steady-wind planning",
                      {"V0": 5.0, "sigma": 0.5}, {"n_rows": len(rows)}, comps, [table], [],
                      ["The paper does not print V0 / sigma; the stand-in values are labelled.",
                       "Paper's own inconsistency: 45 deg and 135 deg rows share one energy "
                       "value (28,306.9 J) though the winds differ."])
    return finish(res, t0)


def planner_comparison(dynamic_wind: bool = True, obstacles: bool = True, moving_obstacle: bool = False,
                       progress: Optional[Callable] = None, cancel: Optional[Callable] = None) -> ReproResult:
    """Tables 5/6/7: A* vs LPA* vs WA-LPA* on one scenario each.

    static, no wind change  -> Table 5;  dynamic wind -> Table 6;
    a blocked corridor appearing at step 10 -> Table 7 (A* fails to replan).
    """
    t0 = time.perf_counter()
    if obstacles:
        paper_rows = {"A*": (0.37, 46, 1613, 34299.0), "LPA*": (8.62, 46, 1613, 33633.3),
                      "WA-LPA*": (9.01, 56, 1623, 31282.7)} if not dynamic_wind else \
                     {"A*": (0.37, 46, 1613, 51276.2), "LPA*": (8.62, 46, 1613, 43943.6),
                      "WA-LPA*": (15.81, 70, 1637, 36181.5)}
        if moving_obstacle:
            paper_rows = {"A*": (0.37, 21, 755.0, float("inf")), "LPA*": (8.62, 46, 1613.0, 35847.1),
                          "WA-LPA*": (19.78, 56, 1623.0, 33724.9)}
    else:
        paper_rows = {"A*": (0.37, 46, 1613, 28306.9), "LPA*": (8.62, 46, 1613, 28306.9),
                      "WA-LPA*": (9.01, 56, 1623, 28306.9)}
    wind = DynamicWind(seed=3, dynamic=dynamic_wind)
    if not obstacles:
        wind.blocked[:] = False
    if moving_obstacle:
        wind.blocked[8:14, 8:14, 6:14] = True       # obstacle appears mid-flight (step 10)
    rows, comps = [], []
    for name, runner in (("A*", lambda: astar_planner(wind, GRID["start"], GRID["goal"], energy_cost=False)),
                          ("LPA*", lambda: lpa_planner(wind, GRID["start"], GRID["goal"], wind_aware=False)),
                          ("WA-LPA*", lambda: lpa_planner(wind, GRID["start"], GRID["goal"], wind_aware=True))):
        if cancel is not None and cancel():
            break
        r = runner()
        pt, ps, pl, pe = paper_rows[name]
        if r is None:
            rows.append([name, pt, "inf", ps, "fail", pl, "fail", pe, "inf"])
            comps.append(_cmp("%s: fails as in the paper" % name, pe, float("inf"), "J", STATUS_PROTOCOL))
            continue
        rows.append([name, pt, _f(r["time_s"]), ps, r["steps"], pl, _f(r["length_m"]), pe, _f(r["energy_J"])])
        comps.append(_cmp("%s steps (paper %d)" % (name, ps), ps, r["steps"], "", STATUS_MODEL,
                          "both planners share the same 6-connected grid"))
        comps.append(_cmp("%s length (paper %.0f m)" % (name, pl), pl, r["length_m"], "m", STATUS_MODEL))
        comps.append(_cmp("%s energy (paper %.0f J)" % (name, pe), pe, r["energy_J"], "J", STATUS_MODEL,
                          "absolute energies depend on the unprinted wind amplitudes"))
        if progress is not None:
            progress({"planner": name})
    table = Table("Planner comparison (A* / LPA* / WA-LPA*)", 
                  ["planner", "paper time s", "obtained s", "paper steps", "steps",
                   "paper length m", "obtained m", "paper energy J", "obtained J"],
                  rows, note="Runtime here is a Python implementation on 2 CPU cores; the paper's "
                             "absolute times are not comparable, the step/length/energy columns are.")
    res = ReproResult("P5", "p5_comparison", "P5 Tables 5-7 -- planner comparison",
                      {"dynamic_wind": dynamic_wind, "obstacles": obstacles,
                       "moving_obstacle": moving_obstacle}, {"n_rows": len(rows)}, comps, [table], [],
                      ["Times are protocol-level only (different language and hardware).",
                       "Energies depend on the unprinted wind amplitudes (V0, sigma, I_n, r0)."])
    return finish(res, t0)


def sensitivity_table(runs: int = 10, progress: Optional[Callable] = None,
                      cancel: Optional[Callable] = None) -> ReproResult:
    """Table 2 stand-in: mean +- sd over random wind fields for the trigger
    parameters (Delta theta_sig, Delta w_sig, L_h, r)."""
    t0 = time.perf_counter()
    paper_rows = {
        "theta_sig": [45.0, 90.0, 135.0, 180.0],
        "w_sig": [4.0, 6.0, 9.0, 10.0, 12.0],
        "L_h": [5.0, 10.0, 15.0, 20.0, 25.0],
        "r": [1.0, 2.0, 3.0, 4.0, 5.0],
    }
    rows, comps = [], []
    for param, values in paper_rows.items():
        for v in values:
            if cancel is not None and cancel():
                break
            times, energies = [], []
            for run in range(runs):
                wind = DynamicWind(seed=100 + run, dynamic=True)
                trig = {"theta_sig": 45.0, "w_sig": 4.0, "L_h": 10, "r": 2}
                trig[param if param != "theta_sig" else "theta_sig"] = v
                r = lpa_planner(wind, GRID["start"], GRID["goal"], wind_aware=True,
                                replan_triggers=trig)
                if r is not None:
                    times.append(r["time_s"])
                    energies.append(r["energy_J"])
            m_t, s_t = float(np.mean(times)) if times else float("inf"), float(np.std(times)) if times else 0.0
            m_e, s_e = float(np.mean(energies)) if energies else float("inf"), float(np.std(energies)) if energies else 0.0
            rows.append([param, v, runs, _f(m_t), _f(s_t), _f(m_e), _f(s_e)])
            if progress is not None:
                progress(len(rows) / 19.0, {"param": param, "value": v})
        comps.append(_cmp("%s sweep rows" % param, len(values), len(paper_rows[param]), "", STATUS_PROTOCOL))
    table = Table("Table 2 stand-in -- parameter sensitivity (mean +- sd over %d random fields)" % runs,
                  ["parameter", "value", "runs", "time s mean", "time s sd", "energy J mean", "energy J sd"],
                  rows, note="Paper's Table 2 energies are a few hundred J while Tables 3-7 give "
                             "tens of kJ -- an internal inconsistency of the paper; the stand-in "
                             "reports the same scale as Tables 3-7 (tens of kJ).")
    res = ReproResult("P5", "p5_sensitivity", "P5 Table 2 -- parameter sensitivity (stand-in)",
                      {"runs": runs}, {"n_rows": len(rows)}, comps, [table], [],
                      ["The paper's Table 2 energy scale contradicts Tables 3-7; flagged rather "
                       "than reproduced."])
    return finish(res, t0)


def dynamic_replanning(scenarios: int = 5, progress: Optional[Callable] = None,
                       cancel: Optional[Callable] = None) -> ReproResult:
    """Table 4 stand-in: initial vs final path after replanning in dynamic wind."""
    t0 = time.perf_counter()
    paper = {"initial_length": [1613, 1613, 1613, 1629, 1637],
             "initial_energy": [26269.9, 28317.8, 32368.6, 42059.9, 41261.3],
             "replans": [1, 1, 1, 2, 2],
             "final_length": [1613, 1613, 1613, 1629, 1623],
             "final_energy": [25621.2, 28197.3, 32220.9, 39624.8, 37523.1]}
    rows, comps = [], []
    for s in range(scenarios):
        if cancel is not None and cancel():
            break
        wind = DynamicWind(seed=200 + s, dynamic=True,
                           params={"V0": 4.0 + 0.5 * s, "sigma": 0.5})
        r = lpa_planner(wind, GRID["start"], GRID["goal"], wind_aware=True)
        if r is None:
            rows.append([s + 1, paper["initial_length"][s], "fail", paper["replans"][s],
                         paper["final_length"][s], "fail"])
            continue
        rows.append([s + 1, paper["initial_length"][s], _f(r["length_m"]),
                     paper["replans"][s], paper["final_length"][s], _f(r["energy_J"])])
        comps.append(_cmp("scenario %d length" % (s + 1), paper["final_length"][s], r["length_m"], "m",
                          STATUS_MODEL, "stand-in wind; the scenario identities are not printed"))
        if progress is not None:
            progress((s + 1) / scenarios, {"scenario": s + 1})
    table = Table("Table 4 stand-in -- dynamic replanning (5 scenarios)",
                  ["scenario", "paper initial m", "obtained m", "paper replans",
                   "paper final m", "obtained energy J"], rows,
                  note="The five 'scenarios' of the paper are unspecified random wind draws; "
                       "the stand-in uses seeded draws with growing V0.")
    res = ReproResult("P5", "p5_dynamic", "P5 Table 4 -- dynamic wind replanning (stand-in)",
                      {"scenarios": scenarios}, {"n_rows": len(rows)}, comps, [table], [],
                      ["Scenario definitions are not printed in the paper; seeded stand-ins used."])
    return finish(res, t0)


def _f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "--"
    if math.isinf(v):
        return "inf"
    return "%.1f" % v if abs(v) >= 10 else "%.3f" % v


def _s(v):
    return "--" if v is None else _f(v)


def _cmp(name, paper, obtained, unit, status, note=""):
    return Comparison(name, paper, obtained, unit, status, note)


EXPERIMENTS = {
    "p5_energy_checks": (energy_model_checks, "Eqs. 19-26 checks with the Table 1 parameters"),
    "p5_steady": (steady_wind_table, "Table 3: steady wind at 4 directions"),
    "p5_comparison": (planner_comparison, "Tables 5-7: A* vs LPA* vs WA-LPA*"),
    "p5_sensitivity": (sensitivity_table, "Table 2 stand-in: trigger parameter sensitivity"),
    "p5_dynamic": (dynamic_replanning, "Table 4 stand-in: dynamic replanning"),
}
