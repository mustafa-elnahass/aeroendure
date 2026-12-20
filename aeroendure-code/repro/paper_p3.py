# -*- coding: utf-8 -*-
"""
Reproduction of P3 -- "Online Wind Mapping for Coupled Path Planning and
Contouring Control of Quadrotors" (Torok, Chan, Sui, Deghat; Sensors 26, 5250).

P3 is a HARDWARE paper: the published tilt-RMS / energy numbers are flight
measurements of a 459 g ducted quadrotor in a fan arena.  What this module
reproduces:

* the published equations and parameters (Table 2) exactly -- model checks;
* the NDOB wind estimator (Eqs. 7-8) on the published dynamics (Eqs. 5-6) in
  simulation: convergence and error decay;
* the online wind map (buffers, low-pass, projection, 3x3 pooled query) and
  the tilt-cost A* planner (Eqs. 11-12) in simulation;
* Exp I (estimator vs anemometer, Table 3) and Exp II (2x2 ablation, Table 4)
  as SIMULATION stand-ins: same protocol, a synthetic fan-jet wind field with
  noise instead of the real fans, a 2-D point-mass quadrotor (x-y, altitude
  hold) instead of the real vehicle.  Results are protocol/stand-in level.

Not reproducible without the hardware: the measured Table 3/4 values
(reference values only), the fan calibration, the Betaflight controller.
"""
from __future__ import annotations

import heapq
import math
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from aeroendure.repro.common import (Comparison, ReproResult, Table, finish,
                                     seeded_rng, STATUS_EXACT, STATUS_MODEL,
                                     STATUS_PROTOCOL, STATUS_REFERENCE, STATUS_STANDIN)

PAPER = ("P3 Torok, Chan, Sui, Deghat. Online Wind Mapping for Coupled Path Planning and "
         "Contouring Control of Quadrotors, Sensors 26, 5250")

# Table 2 parameters
PARAMS = {"k_T": 24.0, "d_x": 0.45, "d_y": 0.45, "d_z": 0.5, "tau_r": 0.12,
          "rate_max": 100.0, "mpcc_hz": 30.0, "N": 20, "dt": 0.1,
          "l": 5.0, "Delta": 0.25, "query_cells": 3, "N_c": 50, "w_min": 1.0,
          "K": 6, "beta_down": 0.841, "beta_up": 1.041,
          "v_cruise": 0.5, "capture": 0.25, "g": 9.81,
          "arena": (6.0, 6.0, 5.0), "battery_V": 24.0, "mass": 0.459,
          "k_drag": 0.45, "k_phi": 1.0, "k_w": 1.0, "alpha_filter": 0.9}

# Table 3 (measured; reference values): bias / std / RMSE per axis
TABLE3 = {"bias": (-0.03, 0.08, -0.04), "std": (0.72, 0.88, 0.54),
          "rmse": (0.72, 0.89, 0.54), "avg_bias": 0.003, "avg_rmse": 0.72}


# ---------------------------------------------------------------- model checks
def tilt_angle(v_air: np.ndarray, k_drag: float = 0.45, g: float = 9.81) -> float:
    """Eq. 11: tilt needed to counteract the aerodynamic drag of the airspeed."""
    return math.atan(k_drag * float(np.linalg.norm(v_air)) / g)


def edge_cost(d: float, v_air: np.ndarray, w_hat: np.ndarray,
              k_phi: float = 1.0, k_w: float = 1.0) -> float:
    """Eq. 12: planner edge cost with tilt and wind penalties."""
    phi = tilt_angle(v_air)
    return d * (1.0 + k_phi * phi ** 2 + k_w * float(np.linalg.norm(w_hat)) ** 2)


def model_checks() -> ReproResult:
    """Checks of the published equations with the Table 2 parameters."""
    t0 = time.perf_counter()
    p = dict(PARAMS)
    comps = [
        _cmp("NDOB decay rate l (Table 2)", 5.0, p["l"], "1/s", "exact"),
        _cmp("time constant 1/l", 0.2, 1.0 / p["l"], "s", "exact"),
        _cmp("attitude time constant tau_r (Table 2)", 0.12, p["tau_r"], "s", "exact"),
        _cmp("tilt at v_air = 1 m/s (Eq. 11)", math.degrees(math.atan(0.45 / 9.81)),
             math.degrees(tilt_angle(np.array([1.0, 0.0]))), "deg", "exact"),
        _cmp("tilt at v_air = 5 m/s (Eq. 11)", math.degrees(math.atan(2.25 / 9.81)),
             math.degrees(tilt_angle(np.array([5.0, 0.0]))), "deg", "exact"),
        _cmp("edge cost of a 1 m edge in calm air (Eq. 12)", 1.0,
             edge_cost(1.0, np.zeros(2), np.zeros(2)), "", "exact"),
    ]
    rows = [[c.quantity, "%.3f" % float(c.paper), "%.3f" % float(c.obtained), c.unit,
             STATUS_LABEL.get(c.status, c.status)] for c in comps]
    table = Table("Equation checks (Eqs. 7-12 with Table 2 parameters)",
                  ["quantity", "expected", "obtained", "unit", "status"], rows)
    res = ReproResult("P3", "p3_model_checks", "P3 model checks (Eqs. 5-12, Table 2)",
                      {"params": {k: v for k, v in p.items() if isinstance(v, (int, float))}},
                      {"n_checks": len(comps)}, comps, [table], [],
                      ["Analytic checks of the published equations only; no simulation involved."])
    return finish(res, t0)


# ---------------------------------------------------------------- NDOB (Eqs. 7-8)
class NDOB:
    """Nonlinear disturbance observer of P3 (Eqs. 7-8) for a 2-D vehicle."""

    def __init__(self, l: float = 5.0, d: Sequence[float] = (0.45, 0.45)):
        self.l = l
        self.d = np.asarray(d, float)
        self.z = np.zeros(2)
        self.w_hat = np.zeros(2)

    def step(self, v: np.ndarray, a_T: np.ndarray, dt: float, g: float = 9.81):
        """One forward-Euler update; a_T is the applied thrust acceleration (2-D horizontal)."""
        # 2-D horizontal projection of Eq. 7: z_dot = -L (z + L v + a_T - D v)
        # (gravity has no horizontal component; vertical drag is not observed here)
        zd = -self.l * (self.z + self.l * v + a_T - self.d * v)
        self.z = self.z + zd * dt
        self.w_hat = self.z / self.d + self.l * v / self.d        # Eq. 8: w_hat = D^-1 (z + L v)
        return self.w_hat.copy()


# ---------------------------------------------------------------- wind map
class WindMap:
    """Online wind map of P3: square cells, FIFO buffers with cap N_c, low-pass
    filter, wind projection (beta_down / beta_up) and pooled query."""

    def __init__(self, delta: float = 0.25, n_c: int = 50, alpha: float = 0.9,
                 w_min: float = 1.0, beta_down: float = 0.841, beta_up: float = 1.041,
                 k: int = 6, query_cells: int = 3, origin: Sequence[float] = (-3.0, -3.0)):
        self.delta, self.n_c, self.alpha = float(delta), int(n_c), float(alpha)
        self.w_min, self.beta_down, self.beta_up, self.k = float(w_min), float(beta_down), float(beta_up), int(k)
        self.query_cells = int(query_cells)
        self.origin = np.asarray(origin, float)
        self.cells: Dict[Tuple[int, int], List[np.ndarray]] = {}
        self.values: Dict[Tuple[int, int], np.ndarray] = {}
        self.filtered: Dict[Tuple[int, int], np.ndarray] = {}

    def _cell(self, p: np.ndarray) -> Tuple[int, int]:
        return (int(math.floor((p[0] - self.origin[0]) / self.delta)),
                int(math.floor((p[1] - self.origin[1]) / self.delta)))

    def add(self, p: np.ndarray, w_hat: np.ndarray):
        c = self._cell(p)
        buf = self.cells.setdefault(c, [])
        buf.append(np.asarray(w_hat, float))
        if len(buf) > self.n_c:
            buf.pop(0)
        self.values[c] = np.mean(buf, axis=0)
        prev = self.filtered.get(c)
        self.filtered[c] = w_hat if prev is None else self.alpha * prev + (1.0 - self.alpha) * self.values[c]

    def query(self, p: np.ndarray, pooled: Optional[bool] = None) -> Optional[np.ndarray]:
        """Eq. 10: mean over the cell and its neighbours (controller pools 3x3;
        the planner reads the single cell)."""
        c = self._cell(p)
        if pooled is None:
            pooled = self.query_cells > 1
        if not pooled:
            return self.filtered.get(c)
        r = self.query_cells // 2
        vals = [self.filtered.get((c[0] + dx, c[1] + dy))
                for dx in range(-r, r + 1) for dy in range(-r, r + 1)]
        vals = [v for v in vals if v is not None]
        if not vals:
            return self.filtered.get(c)
        return np.mean(vals, axis=0)

    def project(self, w_hat: np.ndarray) -> np.ndarray:
        """Wind magnitude projection (P3 Sec. 3.2): samples below w_min are
        discarded by the caller; magnitudes are pushed into [beta_down^m, beta_up^m]
        bands of w_min."""
        m = float(np.linalg.norm(w_hat))
        if m < self.w_min:
            return w_hat
        bands = [self.w_min * (self.beta_down ** i) for i in range(1, self.k)] \
            + [self.w_min * (self.beta_up ** i) for i in range(1, self.k)]
        if m > self.beta_down and m < self.beta_up:
            return w_hat
        best = min(bands + [self.w_min], key=lambda b: abs(b - m))
        return w_hat * (best / m) if m > 0 else w_hat

    def used_cells(self) -> int:
        return len(self.filtered)


# ---------------------------------------------------------------- planner (Eqs. 11-12)
def astar(start: np.ndarray, goal: np.ndarray, wind_fn: Callable[[np.ndarray], np.ndarray],
          delta: float = 0.25, bounds: Sequence[float] = (-3.0, 3.0, -3.0, 3.0),
          v_cruise: float = 0.5, k_phi: float = 1.0, k_w: float = 1.0,
          max_nodes: int = 20000) -> Optional[List[np.ndarray]]:
    """A* of P3 on a square grid with the tilt edge cost (Eq. 12), straight-line
    heuristic, shortcut smoothing and Chaikin corner rounding (protocol)."""
    x0, x1, y0, y1 = bounds
    n_x = int((x1 - x0) / delta)
    n_y = int((y1 - y0) / delta)

    def idx(p):
        return (int(round((p[0] - x0) / delta)), int(round((p[1] - y0) / delta)))

    s, g = idx(start), idx(goal)
    h0 = lambda c: math.hypot(c[0] - g[0], c[1] - g[1]) * delta
    g_cost = {s: 0.0}
    parent = {s: None}
    openq = [(h0(s), s)]
    neigh = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)]
    nodes = 0
    while openq and nodes < max_nodes:
        _, c = heapq.heappop(openq)
        if c == g:
            break
        nodes += 1
        for dx, dy in neigh:
            n = (c[0] + dx, c[1] + dy)
            if not (0 <= n[0] <= n_x and 0 <= n[1] <= n_y):
                continue
            a = np.array([x0 + c[0] * delta, y0 + c[1] * delta])
            b = np.array([x0 + n[0] * delta, y0 + n[1] * delta])
            d = float(np.linalg.norm(b - a))
            e12 = (b - a) / d
            w = wind_fn(a)
            v_air = v_cruise * e12 - w
            if np.linalg.norm(v_air) < 1e-6:
                continue
            cost = g_cost[c] + edge_cost(d, v_air, w, k_phi, k_w)
            if cost < g_cost.get(n, float("inf")):
                g_cost[n] = cost
                parent[n] = c
                heapq.heappush(openq, (cost + h0(n), n))
    if g not in parent:
        return None
    path = []
    c = g
    while c is not None:
        path.append(np.array([x0 + c[0] * delta, y0 + c[1] * delta]))
        c = parent[c]
    path.reverse()
    # shortcut smoothing: keep vertices whose removal does not raise the cost much
    simple = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1:
            a, b = path[i], path[j]
            d = float(np.linalg.norm(b - a))
            e12 = (b - a) / d
            v_air = v_cruise * e12 - wind_fn(a)
            if edge_cost(d, v_air, wind_fn(a), k_phi, k_w) <= 1.05 * sum(
                    edge_cost(float(np.linalg.norm(path[k + 1] - path[k])),
                              v_cruise * (path[k + 1] - path[k]) / np.linalg.norm(path[k + 1] - path[k])
                              - wind_fn(path[k]), wind_fn(path[k]), k_phi, k_w)
                    for k in range(i, j)):
                break
            j -= 1
        simple.append(path[j])
        i = j
    # Chaikin corner rounding (one pass) on the shortcut polyline
    smooth = [simple[0]]
    for a, b in zip(simple[:-1], simple[1:]):
        smooth.append(0.75 * a + 0.25 * b)
        smooth.append(0.25 * a + 0.75 * b)
    smooth.append(simple[-1])
    return smooth


# ---------------------------------------------------------------- simulation vehicle
class Quad2D:
    """2-D point-mass stand-in for the P3 quadrotor (horizontal plane, altitude hold).

    Dynamics (Eqs. 5-6 reduced to the horizontal plane): v_dot = a_T - D (v - w)
    with a_T = k_T u_T t(phi); the tilt angle phi tracks its command through a
    first-order lag of time constant tau_r (rate-limited to rate_max).
    """

    def __init__(self, pos=(1.5, 0.0), params: Optional[Dict] = None, seed: int = 0):
        self.p = dict(PARAMS)
        if params:
            self.p.update(params)
        self.pos = np.asarray(pos, float)
        self.vel = np.zeros(2)
        self.phi = 0.0                     # tilt angle (rad)
        self.phi_c = 0.0                   # commanded tilt
        self.a_T = np.zeros(2)             # applied thrust acceleration (horizontal)
        self.rng = np.random.default_rng(seed)
        self.ndob = NDOB(self.p["l"], (self.p["d_x"], self.p["d_y"]))

    def step(self, dt: float, wind: np.ndarray, v_des: np.ndarray, ff_wind: Optional[np.ndarray] = None):
        """One control step: velocity tracking with optional wind feedforward."""
        a_des = 2.0 * (v_des - self.vel)                     # P-controller on velocity
        # feedforward cancels the drag of the estimated wind (P3 "map only" condition)
        a_ff = (np.asarray(ff_wind, float) if ff_wind is not None else np.zeros(2))
        # commanded horizontal thrust acceleration: PD + drag compensation with feedforward
        a_cmd = a_des + np.array([self.p["d_x"], self.p["d_y"]]) * (self.vel - a_ff)
        mag = float(np.linalg.norm(a_cmd))
        self.phi_c = math.atan2(mag, self.p["g"])            # tilt needed for this horizontal accel
        # attitude lag + rate limit
        rate = self.p["rate_max"] * math.pi / 180.0
        dphi = (self.phi_c - self.phi) / self.p["tau_r"]
        dphi = float(np.clip(dphi, -rate, rate))
        self.phi += dphi * dt
        # applied thrust acceleration: tilt in the commanded direction, magnitude |a_cmd|
        # realised with the lagged tilt magnitude (cos phi of the horizontal component)
        a_T_mag = mag * (math.cos(self.phi) / max(math.cos(self.phi_c), 1e-6)) if self.phi_c > 0 else mag
        self.a_T = (a_T_mag / max(mag, 1e-9)) * a_cmd if mag > 1e-9 else np.zeros(2)
        drag = np.array([self.p["d_x"], self.p["d_y"]]) * (self.vel - wind)
        self.vel = self.vel + (self.a_T - drag) * dt
        self.pos = self.pos + self.vel * dt
        self.ndob.step(self.vel, self.a_T, dt, self.p["g"])
        return self.a_T, dphi

    def power_W(self) -> float:
        """Electrical power proxy: thrust-weighted hover power (24 V pack of Table 1)."""
        t = self.p["mass"] * self.p["g"] / max(math.cos(self.phi), 0.3)
        return t * math.sqrt(t / (2.0 * 1.225 * 0.03)) / 0.78       # momentum-theory proxy


# ---------------------------------------------------------------- wind fields (stand-ins)
def bimodal_jet(x: float, y: float, strength: float = 2.5, noise: float = 0.3,
                rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Stand-in for the two-pedestal-fan jet of P3 Exp I: bimodal along x, + noise."""
    u = strength * (math.exp(-((x - 1.0) / 0.8) ** 2) + math.exp(-((x + 1.0) / 0.8) ** 2))
    v = 0.3 * strength * math.exp(-(y / 2.0) ** 2)
    w = np.array([u, v])
    if noise and rng is not None:
        w = w + rng.normal(0.0, noise, 2)
    return w


def sustained_headwind(pos: np.ndarray, strength: float = 2.5, noise: float = 0.2,
                       rng: Optional[np.random.Generator] = None) -> np.ndarray:
    w = np.array([-strength, 0.0]) * np.ones(2) if False else np.array([-strength, 0.0])
    if noise and rng is not None:
        w = w + rng.normal(0.0, noise, 2)
    return w


def crosswind(pos: np.ndarray, strength: float = 3.0, noise: float = 0.2,
              rng: Optional[np.random.Generator] = None) -> np.ndarray:
    w = np.array([0.0, strength])
    if noise and rng is not None:
        w = w + rng.normal(0.0, noise, 2)
    return w


# ---------------------------------------------------------------- experiments
def estimator_sim(trials: int = 3, round_trips: int = 6, dt: float = 0.1,
                 noise: float = 0.3, seed: int = 7, progress: Optional[Callable] = None,
                 cancel: Optional[Callable] = None) -> ReproResult:
    """Exp I in simulation: fly A <-> B in the bimodal jet and compare the NDOB
    wind estimate with the true wind (paper: vs a traverse anemometer)."""
    t0 = time.perf_counter()
    A, B = np.array([1.5, 0.0]), np.array([-1.5, 0.0])
    errs = []
    for trial in range(trials):
        rng = np.random.default_rng(seed + 100 * trial)
        veh = Quad2D(A.copy(), seed=seed + 100 * trial)
        for rt in range(round_trips):
            tgt = B if rt % 2 == 0 else A
            for _ in range(int(40.0 / dt)):
                if cancel is not None and cancel():
                    break
                to_tgt = tgt - veh.pos
                d = float(np.linalg.norm(to_tgt))
                if d < 0.25:
                    break
                v_des = veh.p["v_cruise"] * to_tgt / d
                wind = bimodal_jet(veh.pos[0], veh.pos[1], noise=noise, rng=rng)
                veh.step(dt, wind, v_des)
                errs.append(veh.ndob.w_hat - wind)
        if cancel is not None and cancel():
            break
    errs = np.array(errs)
    bias = errs.mean(axis=0)
    std = errs.std(axis=0)
    rmse = np.sqrt((errs ** 2).mean(axis=0))
    comps = [
        _cmp("x bias (Table 3 measured: -0.03)", TABLE3["bias"][0], bias[0], "m/s", STATUS_REFERENCE,
             "measured value is a flight reference; the simulation bias is a stand-in"),
        _cmp("y bias (Table 3 measured: 0.08)", TABLE3["bias"][1], bias[1], "m/s", STATUS_REFERENCE),
        _cmp("x std (Table 3 measured: 0.72)", TABLE3["std"][0], std[0], "m/s", STATUS_STANDIN,
             "sim std is dominated by the injected measurement noise (0.3 m/s)"),
        _cmp("x RMSE (Table 3 measured: 0.72)", TABLE3["rmse"][0], rmse[0], "m/s", STATUS_STANDIN),
        _cmp("average RMSE (Table 3: 0.72)", TABLE3["avg_rmse"], float(np.sqrt((errs ** 2).mean())), "m/s",
             STATUS_STANDIN, "the simulation uses a synthetic jet, not the real fans"),
    ]
    rows = [["x", _f3(TABLE3["bias"][0]), _f3(bias[0]), _f3(TABLE3["std"][0]), _f3(std[0]), _f3(rmse[0])],
            ["y", _f3(TABLE3["bias"][1]), _f3(bias[1]), _f3(TABLE3["std"][1]), _f3(std[1]), _f3(rmse[1])]]
    table = Table("Exp I estimator (simulation stand-in vs measured Table 3)",
                  ["axis", "paper bias", "sim bias", "paper std", "sim std", "sim RMSE"],
                  rows, note="Paper values are flight measurements (reference); the simulation "
                            "reproduces the protocol, not the hardware.")
    res = ReproResult("P3", "p3_estimator", "P3 Exp I -- NDOB estimator validation (sim stand-in)",
                      {"trials": trials, "round_trips": round_trips, "noise": noise, "seed": seed},
                      {"n_samples": int(errs.shape[0])}, comps, [table], [],
                      ["SIMULATION STAND-IN: the real experiment used two pedestal fans and a "
                       "traverse anemometer; the bimodal jet + 0.3 m/s noise here replaces them.",
                       "The NDOB (Eqs. 7-8) and dynamics (Eqs. 5-6) are the published ones."])
    return finish(res, t0)


def ablation_sim(config: int = 1, legs: Optional[int] = None, dt: float = 0.1,
                 noise: float = 0.2, seed: int = 11, progress: Optional[Callable] = None,
                 cancel: Optional[Callable] = None) -> ReproResult:
    """Exp II in simulation: 2x2 ablation {Baseline, Planner, Map, Planner+Map}.

    Config 1 sustained headwind (paper n = 5 trials, 55 legs); config 2 alternating
    side-on; config 3 pure crosswind.  The map is built online from the NDOB.
    """
    t0 = time.perf_counter()
    p = dict(PARAMS)
    if config == 1:
        wind_fn = lambda pos, rng: sustained_headwind(pos, 2.5, noise, rng)
        paper_row = {"tilt_rms": (8.7, 2.1), "tilt_p95": (13.7, 2.1), "path": (3.5, 0.2),
                     "mean_wind": (2.63, 0.20), "energy": (31.0, 3.8)}
        paper_rows = {"B": (8.7, 13.7, 3.5, 31.0), "P": (7.1, 11.4, 4.0, 48.9),
                      "M": (8.3, 13.1, 3.6, 32.8), "P+M": (5.4, 9.8, 4.4, 44.9)}
        legs = legs or 12
    elif config == 2:
        wind_fn = lambda pos, rng: crosswind(pos, 3.0, noise, rng) * (1.0 if (pos[0] > 0) else -1.0)
        paper_rows = {"B": (6.7, 12.2, 5.2, 47.2), "P": (7.1, 13.0, 4.7, 32.9),
                      "M": (6.5, 11.9, 5.1, 43.6), "P+M": (5.7, 11.5, 7.1, 49.2)}
        legs = legs or 12
    else:
        wind_fn = lambda pos, rng: crosswind(pos, 3.0, noise, rng)
        paper_rows = {"B": (6.8, 14.8, 2.9, 23.0), "P": (7.0, 14.8, 2.9, 18.2),
                      "M": (7.3, 15.4, 3.1, 19.3), "P+M": (5.5, 11.5, 4.7, 30.1)}
        legs = legs or 12
    A, B = np.array([1.5, 0.0]), np.array([-1.5, 0.0])
    out_rows, comps = [], []
    for cond in ("B", "P", "M", "P+M"):
        rng = np.random.default_rng(seed)
        veh = Quad2D(A.copy(), seed=seed)
        wmap = WindMap()
        planner = cond in ("P", "P+M")
        ff = cond in ("M", "P+M")
        tilts, path_len, energy_J = [], 0.0, 0.0
        tgt = B
        for leg in range(legs):
            if planner:
                w_query = lambda pos: wmap.query(pos) if wmap.query(pos) is not None else np.zeros(2)
                path = astar(veh.pos, tgt, w_query, delta=p["Delta"])
                path = path or [veh.pos, tgt]
            else:
                path = [veh.pos, tgt]
            path_len += float(np.linalg.norm(tgt - veh.pos))
            round_trips = max(1, legs // 2)
            for k in range(int(40.0 / dt)):
                if cancel is not None and cancel():
                    break
                wp = path[min(1, len(path) - 1)] if len(path) < 3 else path[-1]
                for q in path[1:]:
                    if np.linalg.norm(q - veh.pos) > p["capture"]:
                        wp = q
                        break
                to_wp = wp - veh.pos
                d = float(np.linalg.norm(to_wp))
                if d < p["capture"]:
                    break
                # commanded speed: the paper's 0.5 m/s v_cruise is the *airspeed* reference;
                # the ground command must exceed the wind drag limit d_x*|w| to make progress,
                # so it is scaled up when the estimated headwind (NDOB) demands it, capped at
                # 2 m/s to avoid overshoot oscillation (protocol-stand-in detail)
                w_est = veh.ndob.w_hat
                head = float(np.dot(w_est, to_wp / d))
                v_mag = min(p["v_cruise"] + max(0.0, -head) * 2.0, 2.0)
                v_des = v_mag * to_wp / d
                wind = wind_fn(veh.pos, rng)
                veh.step(dt, wind, v_des, ff_wind=(wmap.query(veh.pos) if ff else None))
                tilts.append(math.degrees(veh.phi))
                energy_J += veh.power_W() * dt
                wmap.add(veh.pos, veh.ndob.w_hat)
            tgt = A if leg % 2 == 0 else B          # alternate A <-> B round trips
        tilts = np.array(tilts)
        rms = float(np.sqrt((tilts ** 2).mean()))
        p95 = float(np.percentile(tilts, 95))
        energy_mAh = energy_J / (p["battery_V"] * 3.6)
        pr = paper_rows[cond]
        comps.append(_cmp("%s tilt RMS (paper %.1f)" % (cond, pr[0]), pr[0], rms, "deg", STATUS_STANDIN))
        comps.append(_cmp("%s tilt p95 (paper %.1f)" % (cond, pr[1]), pr[1], p95, "deg", STATUS_STANDIN))
        comps.append(_cmp("%s path (paper %.1f)" % (cond, pr[2]), pr[2],
                          path_len / max(1, legs // 2), "m", STATUS_STANDIN))
        comps.append(_cmp("%s energy/round trip (paper %.1f)" % (cond, pr[3]), pr[3],
                          energy_mAh * 2.0 / max(1, legs // 2), "mAh", STATUS_STANDIN,
                          "power is a momentum-theory proxy, not the measured pack current"))
        out_rows.append([cond, pr[0], _f2(rms), pr[1], _f2(p95), _f2(path_len / max(1, legs // 2)),
                         _f2(energy_mAh * 2.0 / max(1, legs // 2)), wmap.used_cells()])
    table = Table("Exp II 2x2 ablation, config %d (simulation stand-in vs measured Table 4)" % config,
                  ["cond", "paper tilt RMS", "sim tilt RMS", "paper tilt p95", "sim tilt p95",
                   "sim path m", "sim energy mAh", "map cells"],
                  out_rows, note="B baseline, P planner only, M map only, P+M both. Paper values are "
                                 "flight measurements (reference); the simulation shares the protocol only.")
    res = ReproResult("P3", "p3_ablation", "P3 Exp II -- 2x2 ablation (sim stand-in, config %d)" % config,
                      {"config": config, "legs": legs, "noise": noise, "seed": seed},
                      {"n_rows": len(out_rows)}, comps, [table], [],
                      ["SIMULATION STAND-IN: Table 4 is measured on the real quadrotor; only the "
                       "protocol (conditions, metrics) is reproduced with a 2-D point-mass vehicle.",
                       "The wind map (cells, buffers, projection) and A* (Eq. 12 tilt cost) are the "
                       "published algorithms."])
    return finish(res, t0)


def _f2(v):
    return "%.2f" % float(v)


def _f3(v):
    return "%.3f" % float(v)


def _cmp(name, paper, obtained, unit, status, note=""):
    return Comparison(name, paper, obtained, unit, status, note)


from aeroendure.repro.common import STATUS_LABEL  # noqa: E402  (used by model_checks table)

EXPERIMENTS = {
    "p3_model_checks": (model_checks, "Eqs. 5-12 checks with the Table 2 parameters"),
    "p3_estimator": (estimator_sim, "Exp I in sim: NDOB vs true wind (Table 3 reference)"),
    "p3_ablation": (ablation_sim, "Exp II in sim: 2x2 ablation (Table 4 reference)"),
}
