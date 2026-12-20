# -*- coding: utf-8 -*-
"""
Reproduction of P1 -- "Energy-Optimized Planning in Non-Uniform Wind Fields
with Fixed-Wing Aerial Vehicles" (Duan, Achermann, Lim, Siegwart, 2024;
arXiv:2404.02077).  Section VII synthetic experiments (Table II, Fig. 3)
and the realistic cases (Figs. 1, 4, 5).

What is re-implemented from the paper
--------------------------------------
* wind triangle and energy-rate model (Eqs. 4, 7, 8, 10-14), Table I vehicle;
* RRT* over Dubins-airplane states, cost by Euler-forward integration over
  fixed segments ``dl``: shortest distance (d), time (t), energy (e);
  ground-relative (g) and air-relative (a) path formulations;
* the two synthetic wind fields of Fig. 3 and the planning protocol
  (independent runs, mean +- std).

What is *not* the paper's own code
---------------------------------
OMPL's RRT* is replaced by a self-contained informed RRT* (Dubins "medium
altitude" + climbing-helix local planner).  Stochastic planner results are
therefore protocol-level matches ("protocol"), and "graph states" counts are
not comparable.  The shortest-path baseline d_g is deterministic (Dubins
words) and its time/energy follow from the published equations ("exact").

Inputs the paper does not state (and what is used here)
-------------------------------------------------------
* start/goal headings are never given: read from the rendered d_g path in
  Fig. 3a (leaves the start with a ~90 deg left turn = start heading +90 deg,
  arrives on a straight westbound leg = goal heading 180 deg);
* positions read from the vector geometry of Fig. 3: markers at x = +1548 /
  -1553 m, y = -500 m, z = 100 m; +-1515 m (2 % inside the figure's scale
  uncertainty) is adopted because it reproduces the published d_g times
  (235 / 305 / 609 s) to < 0.5 %; updraft (0, 0, 300) -> (0, 0, 1200) m with
  the updraft band at x >= 900 m;
* realistic WRF cases: the Rigi / Isle-of-Bute data are not public -> a
  labelled synthetic terrain wind, or any AeroEndure environment (Data tab);
* air-relative planning in a horizontal wind follows Eq. 15 (air-frame Dubins
  path advected by the wind, connection by the fixed-point iteration of the
  paper's ref. [14], constant altitude); in the Updraft the air-relative climb
  model (constant air-relative path angle + vertical wind) is used;
* the wind-aware planners use a goal region with a free final heading (24
  candidate headings): the optimized paths of Fig. 3a arrive with headings
  other than d_g's westbound one, which has V_G = 0 at 15 m/s;
* cost integration samples each fixed-length segment at its right end-point
  (20 m), as OMPL's discrete motion validation does (the start state is not
  re-checked, which lets the aircraft leave a start heading with V_G = 0).
"""
from __future__ import annotations

import itertools
import math
import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from aeroendure.repro import dubins as D
from aeroendure.repro.common import (Comparison, HorizontalShear, ReproResult, Table,
                                     UpdraftBand, WindField, finish, mean_std, seeded_rng,
                                     STATUS_EXACT, STATUS_MODEL, STATUS_PROTOCOL, STATUS_STANDIN)

PAPER = ("P1 Duan, Achermann, Lim, Siegwart (2024). Energy-Optimized Planning in "
         "Non-Uniform Wind Fields with Fixed-Wing Aerial Vehicles, arXiv:2404.02077")

# Table I of the paper
VEHICLE = {"m": 5.0, "kappa_max": 0.02, "c_T": 0.3, "V_A": 15.0,
           "gamma_max_G": 10.0, "gamma_max_A": 20.0, "D": 5.0, "P_c": 60.0}
G = 9.81

# synthetic scenarios (positions read from Fig. 3, headings inferred -- see docstring)
SCENARIOS = {
    "shear": {
        "start": (1515.0, -500.0, 100.0, math.pi / 2),
        "goal": (-1515.0, -500.0, 100.0, math.pi),
        "bounds": ((-1900.0, 1900.0), (-1000.0, 700.0), (100.0, 100.0)),
        # steering step / rewiring radius of the sampling-based planners (tuned on the 3 km leg)
        "planner": {"step": 600.0, "near_radius": 1200.0},
    },
    "updraft": {
        "start": (0.0, 0.0, 300.0, 0.0),
        "goal": (0.0, 0.0, 1200.0, math.pi),
        "bounds": ((-500.0, 2000.0), (-350.0, 350.0), (150.0, 1500.0)),
        "planner": {"step": 300.0, "near_radius": 600.0},
    },
}

# Table II: planner -> (time mean, time sd, energy kJ mean, energy sd); inf = no feasible path
TABLE2 = {
    ("shear", 2.0): {"dg": (235, 1, 73.9, 0.2), "ta": (234, 1, 72.6, 0.3), "tg": (235, 1, 73.0, 0.5),
                     "ea": (236, 1, 73.0, 0.5), "eg": (236, 2, 73.3, 0.5)},
    ("shear", 5.0): {"dg": (305, 1, 94.5, 0.3), "ta": (239, 2, 74.5, 1.0), "tg": (244, 3, 76.2, 1.4),
                     "ea": (243, 4, 75.2, 1.0), "eg": (247, 3, 76.5, 1.0)},
    ("shear", 10.0): {"dg": (609, 2, 188.7, 0.6), "ta": (234, 3, 72.4, 1.0), "tg": (243, 5, 75.9, 2.0),
                      "ea": (236, 4, 73.2, 1.3), "eg": (245, 5, 75.9, 1.6)},
    ("shear", 15.0): {"dg": (float("inf"), float("inf"), float("inf"), float("inf")),
                      "ta": (228, 4, 70.6, 1.3), "tg": (235, 8, 74.6, 3.2),
                      "ea": (230, 6, 71.3, 1.8), "eg": (236, 8, 73.3, 2.5)},
    ("updraft", 5.0): {"dg": (347, 1, 256, 1), "ta": (245, 15, 153, 11), "tg": (347, 1, 251, 17),
                      "ea": (572, 119, 72, 12), "eg": (683, 59, 51, 8)},
}
OBJECTIVES = {"dg": ("ground", "len"), "tg": ("ground", "time"), "eg": ("ground", "energy"),
              "ta": ("air", "time"), "ea": ("air", "energy")}
PLANNER_LABEL = {"dg": "d_g shortest distance", "tg": "t_g time, ground-relative",
                 "eg": "e_g energy, ground-relative", "ta": "t_a time, air-relative",
                 "ea": "e_a energy, air-relative"}
PLANNER_ORDER = ("dg", "ta", "tg", "ea", "eg")


# ----------------------------------------------------------------
# wind triangle and power model (Eqs. 4, 7, 8, 10, 11, 12)
# ----------------------------------------------------------------
def wind_triangle(tangent: np.ndarray, wind: np.ndarray, v_air: float, gamma_max_a: float = 20.0):
    """Vectorised wind triangle.

    ``tangent`` (N,3) unit ground-relative path tangents, ``wind`` (N,3).
    Returns dict V_G [m/s], gamma_A [rad], ok (Eq. 12: V_G > 0 and
    |gamma_A| <= gamma_max_a).  V_A vector = V_G * tangent - W (Eq. 4).
    """
    tangent = np.atleast_2d(tangent)
    wind = np.atleast_2d(wind)
    w_par = np.sum(wind * tangent, axis=1)
    w_perp2 = np.sum(wind * wind, axis=1) - w_par * w_par
    ok = w_perp2 <= v_air * v_air
    w_perp2 = np.minimum(w_perp2, v_air * v_air)
    v_par_a = np.sqrt(np.maximum(v_air * v_air - w_perp2, 0.0))      # Eq. 7 (+ root)
    v_g = v_par_a + w_par                                             # Eq. 8
    v_az = v_g * tangent[:, 2] - wind[:, 2]
    gamma_a = np.arcsin(np.clip(v_az / v_air, -1.0, 1.0))
    # V_G > 0 strictly: a floating-point residue of V_G = 0 (w_par < 0, |w_par| ~ v_air) is not a path
    ok &= (v_g > 1e-9) & (np.abs(gamma_a) <= math.radians(gamma_max_a))
    return {"V_G": v_g, "gamma_A": gamma_a, "ok": ok}


def power(gamma_a: np.ndarray, mdl: Dict[str, float]) -> np.ndarray:
    """Eq. 10-11: T = max(D + m g sin(gamma_A), 0); P = P_c + T V_A / c_T."""
    thrust = np.maximum(mdl["D"] + mdl["m"] * G * np.sin(gamma_a), 0.0)
    return mdl["P_c"] + thrust * mdl["V_A"] / mdl["c_T"]


# ----------------------------------------------------------------
# RRT* over Dubins-airplane states
# ----------------------------------------------------------------
class RRTStar:
    """Informed RRT* with Dubins-airplane steering and wind-aware edge costs.

    objective: "len" (d), "time" (t) or "energy" (e);
    path_type:  "ground"   ground-relative paths (Dubins airplane, wind triangle per sample);
                "air"      air-relative paths in a vertical wind (constant air-relative
                           path angle) -- the Updraft scenario;
                "airwind"  air-relative paths in a horizontal wind at constant altitude
                           (Eq. 15: air-frame Dubins path advected by the wind).
    """

    def __init__(self, start, goal, wind: WindField, vehicle: Optional[Dict] = None,
                 path_type: str = "ground", objective: str = "time",
                 rng: Optional[np.random.Generator] = None, bounds=None,
                 step: float = 150.0, goal_bias: float = 0.1, near_k: int = 8,
                 near_radius: float = 300.0, ds_tree: float = 20.0, eta: float = 3.0,
                 informed: Optional[bool] = None, helix_side: str = "auto",
                 shift: float = 1.0, goal_headings: Optional[Sequence[float]] = None,
                 goal_try_radius: Optional[float] = None):
        """``goal`` is (x, y, z, psi).  With ``goal_headings`` (radians) the final
        heading is free: the best feasible connection to any candidate heading is used
        (a goal region), otherwise the goal heading is fixed to ``goal[3]``."""
        self.mdl = dict(VEHICLE)
        self.mdl.update(vehicle or {})
        self.rho = 1.0 / self.mdl["kappa_max"]
        self.start = np.asarray(start, dtype=float).reshape(4)
        self.goal = np.asarray(goal, dtype=float).reshape(4)
        self.wind = wind
        self.path_type, self.objective = path_type, objective
        self.rng = rng or np.random.default_rng(0)
        self.bounds = np.array(bounds if bounds is not None else
                               [(min(self.start[i], self.goal[i]) - 500.0,
                                 max(self.start[i], self.goal[i]) + 500.0) for i in range(3)], dtype=float)
        self.step, self.goal_bias = float(step), float(goal_bias)
        self.near_k, self.near_radius = int(near_k), float(near_radius)
        self.ds_tree, self.eta = float(ds_tree), float(eta)
        # where the wind is evaluated inside a cost segment: 1 = right end-point of each
        # fixed-length segment (first sample one step after the start), 0.5 = midpoint, 0 = Euler forward
        self.shift = float(shift)
        # informed sampling is only valid for a Euclidean cost -> used for the length objective only
        self.informed = (objective == "len") if informed is None else bool(informed)
        self.helix_side = helix_side
        self.gam_g = math.radians(self.mdl["gamma_max_G"])
        self.gam_a = math.radians(self.mdl["gamma_max_A"])
        # tree
        self.Q = [self.start.copy()]            # (x, y, z, psi)
        self.P = self.start[None, :3].copy()    # positions cache
        self.C = [0.0]                          # cost-to-come (objective value)
        self.LEN = [0.0]                        # path length to come
        self.parent = [-1]
        self.children = [set()]
        self.EDGE: List[Optional[dict]] = [None]   # vertex -> edge object from its parent
        self.goal_edge: Dict[int, dict] = {}    # vertex -> feasible edge to the goal
        self.best_vertex: Optional[int] = None
        self.best_cost = float("inf")
        self.n_iter = 0
        self.n_fail = 0
        self.history: List[tuple] = []        # (vertices, iterations, best cost) at each improvement
        # final-heading freedom of the goal (see docstring)
        if goal_headings:
            self.goal_headings = [float(h) for h in goal_headings]
        else:
            self.goal_headings = [float(self.goal[3])]
        self.goal_try_radius = float(goal_try_radius) if goal_try_radius else \
            5.0 * self.step + math.pi * self.rho
        # speed upper bound used to prune parent / goal candidates (V_A + strongest wind)
        w_max = getattr(self.wind, "max_speed", None)
        if w_max is None:
            w_max = 0.0
            for p in itertools.product(*self.bounds):      # the 8 corners of the sampling box
                w_max = max(w_max, float(np.linalg.norm(self.wind.wind(0.0, p[0], p[1], p[2]))))
        self.v_max = self.mdl["V_A"] + float(w_max)
        self._try_goal(0)

    # ---------- local planner / edges
    def local(self, q1, q2):
        if self.path_type == "air":
            return D.air_path(q1, q2, self.rho, self.gam_a, self.mdl["V_A"], self._wz, ds=self.ds_tree)
        if self.path_type == "airwind":
            segs = D.dubins_path((q1[0], q1[1], q1[3]), (q2[0], q2[1], q2[3]), self.rho)
            return None if segs is None else (segs, D.path_length(segs), 0.0)
        return D.airplane_path(q1, q2, self.rho, self.gam_g, helix_side=self.helix_side)

    def _wz(self, x, y, z):
        return self.wind.wind_at(0.0, np.column_stack((x, y, z)))[:, 2]

    def _min_len(self, q1, q2):
        """Lower bound on the length of any feasible path between two states."""
        dz = abs(q2[2] - q1[2])
        if self.path_type in ("air", "airwind"):
            return dz / max(self.mdl["V_A"] * math.sin(self.gam_a), 1e-6)
        return dz / math.tan(self.gam_g)

    def _acceptable(self, e_len, q1, q2):
        d = float(np.linalg.norm(np.asarray(q1[:3]) - np.asarray(q2[:3])))
        return e_len <= self.eta * d + self._min_len(q1, q2) + math.pi * self.rho

    def edge(self, q1, q2, max_len: Optional[float] = None) -> Optional[dict]:
        """Dubins-airplane path q1 -> q2 (optionally truncated at ``max_len``).

        Returns dict(len, time, energy, cost, state, segs, angle) or None when
        no path exists or a sampled point lies outside the feasible set W+.
        """
        if self.path_type == "airwind":
            return self._edge_airwind(q1, q2, max_len)
        loc = self.local(q1, q2)
        if loc is None:
            return None
        if self.path_type == "air":
            segs, _, ga = loc
            return self._edge_air(q1, segs, ga, max_len, q2)
        segs, _, gamma = loc
        return self._edge_ground(q1, segs, gamma, max_len)

    def _cost_dict(self, length, t, e):
        out = {"len": length, "time": t, "energy": e}
        out["cost"] = out[self.objective]
        return out

    def _edge_ground(self, q1, segs, gamma, max_len):
        full = D.path_length(segs)
        total = full if max_len is None else min(full, max_len)
        segs = D.truncate(segs, total)
        # states at the right end-points of the fixed-length segments (as in OMPL's
        # discrete motion validation, the start state itself is not re-checked)
        smp = D.sample(segs, (q1[0], q1[1], q1[3]), self.ds_tree, shift=self.shift * self.ds_tree)
        if smp is None:
            return None
        x, y, th, s, step = smp
        z = q1[2] + math.tan(gamma) * s
        wind = self.wind.wind_at(0.0, np.column_stack((x, y, z)))
        cg, sg = math.cos(gamma), math.sin(gamma)
        tangent = np.column_stack((cg * np.cos(th), cg * np.sin(th), np.full(len(th), sg)))
        tri = wind_triangle(tangent, wind, self.mdl["V_A"], self.mdl["gamma_max_A"])
        if not tri["ok"].all():
            return None                          # a point outside W+ (Eq. 12-14): cost is infinite
        p = power(tri["gamma_A"], self.mdl)
        dt = step / (cg * tri["V_G"])             # 3-D arc length / speed along the path
        out = self._cost_dict(total, float(dt.sum()), float(np.sum(p * dt)))
        out["segs"], out["angle"] = segs, gamma
        out["state"] = self._end_state(q1, segs, q1[2] + math.tan(gamma) * total)
        return out

    def _edge_air(self, q1, segs, ga, max_len, q2=None):
        """Constant air-relative path angle; altitude also fed by the vertical wind."""
        full = D.path_length(segs)
        total = full if max_len is None else min(full, max_len)
        if ga is None or abs(ga) > self.gam_a + 1e-9 or total < 1e-9:
            return None
        segs = D.truncate(segs, total)
        smp = D.sample(segs, (q1[0], q1[1], q1[3]), self.ds_tree, shift=self.shift * self.ds_tree)
        if smp is None:
            return None
        x, y, th, s, step = smp
        vh = self.mdl["V_A"] * math.cos(ga)
        t = total / vh
        z = q1[2] + (self.mdl["V_A"] * math.sin(ga)) * s / vh
        wz_mean = 0.0
        for _ in range(2):
            wz_mean = float(np.sum(self._wz(x, y, z) * step) / total)
            z = q1[2] + (self.mdl["V_A"] * math.sin(ga) + wz_mean) * s / vh
        p = float(power(np.array([ga]), self.mdl)[0])
        out = self._cost_dict(total, t, p * t)
        out["segs"], out["angle"] = segs, ga
        # full edge: the angle was solved for the endpoint; truncated edge: mean vertical wind
        z_end = q2[2] if max_len is None else q1[2] + (self.mdl["V_A"] * math.sin(ga) + wz_mean) * t
        out["state"] = self._end_state(q1, segs, z_end)
        return out

    @staticmethod
    def _end_state(q1, segs, z_end):
        x, y, th = D.end_config((q1[0], q1[1], q1[3]), segs)
        return np.array([x, y, z_end, D.mod2pi(th)])

    # ---------- air-relative paths in horizontal wind (Eq. 15)
    def _airwind_ground(self, q1, segs, ds):
        """Ground trajectory of an air-frame Dubins path advected by the wind (Eq. 15).

        The drift of every sample integrates the wind at the ground positions of the
        preceding samples (fixed-point iteration, 2 passes).  None when V_G = 0 along
        the heading (outside W+).  Returns (x, y, psi, step, dt) at the right
        end-points of the fixed-length segments (the last sample is the end state).
        """
        smp = D.sample(segs, (q1[0], q1[1], q1[3]), ds, shift=ds)
        if smp is None:
            return None
        xa, ya, th, s, step = smp
        z = np.full(len(xa), q1[2])
        drift = np.zeros((len(xa), 2))
        dt = None
        for _ in range(2):
            wind = self.wind.wind_at(0.0, np.column_stack((xa + drift[:, 0], ya + drift[:, 1], z)))
            w_par = wind[:, 0] * np.cos(th) + wind[:, 1] * np.sin(th)
            v = self.mdl["V_A"] + w_par
            if not (v > 1e-9).all():
                return None
            dt = step / v
            drift = np.vstack((np.zeros((1, 2)), np.cumsum(wind[:, :2] * dt[:, None], axis=0)[:-1]))
        return xa + drift[:, 0], ya + drift[:, 1], th, step, dt

    def _max_air_span(self, q1, q2):
        """Guard against a diverging drift iteration: the air-frame goal can only be
        as far as the wind can displace the vehicle along an acceptable path."""
        d = self._dist(q1, q2)
        return self.eta * d + math.pi * self.rho + (self.v_max - self.mdl["V_A"]) * 10.0 * d / self.mdl["V_A"] + 1000.0

    def _edge_airwind(self, q1, q2, max_len):
        """Air-relative Dubins path in a horizontal wind, constant altitude.

        No closed form exists in a non-uniform wind (paper Sec. VII): the connection
        is found by the fixed-point iteration of the paper's ref. [14] -- replan the
        air-frame path towards q2 minus the wind drift until the ground trajectory
        ends on q2 (tolerance 2 m).  Upwind the plain iteration is unstable (a
        longer path drifts more), so from the second iterate on a Newton step with
        a secant estimate of the gain is used.  A truncated edge (steering) is not
        iterated.
        """
        dx = dy = 0.0
        prev = best = None
        for _ in range(6):
            segs = D.dubins_path((q1[0], q1[1], q1[3]), (q2[0] - dx, q2[1] - dy, q2[3]), self.rho)
            if segs is None:
                return None
            full = D.path_length(segs)
            total = full if max_len is None else min(full, max_len)
            segs = D.truncate(segs, total)
            g = self._airwind_ground(q1, segs, self.ds_tree)
            if g is None:
                break
            x, y, th, step, dt = g
            if max_len is not None:
                best = (0.0, segs, g, total)
                break
            ex, ey = x[-1] - q2[0], y[-1] - q2[1]
            err = math.hypot(ex, ey)
            if best is None or err < best[0]:
                best = (err, segs, g, total)
            if err < 0.5:
                break
            if prev is None:
                sx, sy = ex, ey                                   # plain fixed-point step
            else:
                px, py, pex, pey = prev
                ddx, ddy = dx - px, dy - py
                den = ddx * ddx + ddy * ddy
                gain = ((ex - pex) * ddx + (ey - pey) * ddy) / den if den > 1e-12 else 1.0
                gain = gain if abs(gain) > 0.05 else 1.0
                sx, sy = -ex / gain, -ey / gain                  # Newton step, scalar Jacobian
            prev = (dx, dy, ex, ey)
            dx, dy = dx + sx, dy + sy
            d_air = math.hypot(q2[0] - dx - q1[0], q2[1] - dy - q1[1])
            if err > 1e5 or d_air > self._max_air_span(q1, q2):
                break                                   # diverging iteration: no connection
        if best is None or best[0] > 2.0:
            return None
        err, segs, g, total = best
        x, y, th, step, dt = g
        p = float(power(np.array([0.0]), self.mdl)[0])          # level: gamma_A = 0
        t = float(dt.sum())
        out = self._cost_dict(total, t, p * t)
        out["segs"], out["angle"] = segs, 0.0
        out["state"] = np.array([x[-1], y[-1], q1[2], D.mod2pi(th[-1])])
        return out

    # ---------- sampling / queries
    def _sample(self):
        s, g = self.start[:3], self.goal[:3]
        if self.rng.random() < self.goal_bias:
            return np.array([g[0], g[1], g[2], self.rng.choice(self.goal_headings)])
        p = None
        if self.informed and self.best_vertex is not None:
            c_min = float(np.linalg.norm(g - s))
            c_best = self.LEN[self.best_vertex] + self.goal_edge[self.best_vertex]["len"]
            if c_best > max(c_min, 1e-6):
                a, c = 0.5 * c_best, 0.5 * c_min
                b = math.sqrt(max(a * a - c * c, 0.0))
                centre = 0.5 * (s + g)
                if c_min > 1e-6:
                    axis = (g - s) / c_min
                else:                                 # start and goal coincide: unit sphere
                    axis = np.array([1.0, 0.0, 0.0])
                ex = np.array([1.0, 0.0, 0.0])
                v = np.cross(ex, axis)
                cth = float(np.dot(ex, axis))
                if np.linalg.norm(v) > 1e-9:
                    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
                    rot = np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + cth))
                else:
                    rot = np.eye(3) if cth > 0 else np.diag([-1.0, -1.0, 1.0])
                lo, hi = self.bounds[:, 0], self.bounds[:, 1]
                for _ in range(10):
                    u = self.rng.normal(size=3)
                    u /= np.linalg.norm(u)
                    r = self.rng.random() ** (1.0 / 3.0)
                    p = centre + rot @ (u * r * np.array([a, b, b]))
                    p = np.minimum(np.maximum(p, lo), hi)       # keep inside the sampling box
                    break
        if p is None:
            lo, hi = self.bounds[:, 0], self.bounds[:, 1]
            p = lo + (hi - lo) * self.rng.random(3)
        return np.array([p[0], p[1], p[2], self.rng.uniform(0.0, 2.0 * math.pi)])

    def _nearest(self, pos):
        return int(np.argmin(np.sum((self.P - pos) ** 2, axis=1)))

    def _near(self, pos):
        d2 = np.sum((self.P - pos) ** 2, axis=1)
        order = np.argsort(d2)[:self.near_k]
        return [int(i) for i in order if d2[i] <= self.near_radius ** 2]

    @staticmethod
    def _dist(a, b):
        return float(np.linalg.norm(np.asarray(a[:3]) - np.asarray(b[:3])))

    # ---------- goal bookkeeping
    def _try_goal(self, v):
        q = self.Q[v]
        d = self._dist(q, self.goal)
        if d < 1e-9 or self.C[v] + d / self.v_max >= self.best_cost - 1e-9:
            return False
        # candidate final headings: all of them near the goal, the nominal one elsewhere
        heads = self.goal_headings if (d <= self.goal_try_radius or len(self.goal_headings) == 1) \
            else self.goal_headings[:1]
        best = None
        for psi in heads:
            gt = np.array([self.goal[0], self.goal[1], self.goal[2], psi])
            loc = self.local(q, gt)
            if loc is None or not self._acceptable(loc[1], q, gt):
                continue
            e = self.edge(q, gt)
            if e is not None and (best is None or e["cost"] < best["cost"]):
                best = e
        if best is None:
            return False
        self.goal_edge[v] = best
        if self.C[v] + best["cost"] < self.best_cost - 1e-9:
            self.best_cost = self.C[v] + best["cost"]
            self.best_vertex = v
            self.history.append((len(self.Q), self.n_iter, self.best_cost))
            return True
        return False

    def _refresh_best(self):
        if not self.goal_edge:
            return
        best_v, best_c = None, float("inf")
        for v, e in self.goal_edge.items():
            tot = self.C[v] + e["cost"]
            if tot < best_c:
                best_v, best_c = v, tot
        if best_v is not None and best_c < self.best_cost - 1e-9:
            self.best_vertex, self.best_cost = best_v, best_c
            self.history.append((len(self.Q), self.n_iter, self.best_cost))

    def _propagate(self, v, delta):
        stack = [v]
        while stack:
            u = stack.pop()
            self.C[u] += delta
            stack.extend(self.children[u])

    # ---------- main loop
    def run(self, budget_s: Optional[float] = None, max_iter: Optional[int] = None,
            progress: Optional[Callable[[float, dict], None]] = None,
            cancel: Optional[Callable[[], bool]] = None) -> Optional[dict]:
        t0 = time.perf_counter()
        while True:
            if budget_s is not None and time.perf_counter() - t0 >= budget_s:
                break
            if max_iter is not None and self.n_iter >= max_iter:
                break
            if cancel is not None and self.n_iter % 64 == 0 and cancel():
                raise RuntimeError("cancelled")
            self.n_iter += 1
            x_rand = self._sample()
            i_near = self._nearest(x_rand[:3])
            e = self.edge(self.Q[i_near], x_rand, max_len=self.step)
            if e is None:
                self.n_fail += 1
                continue
            q_new = e["state"]
            neigh = self._near(q_new[:3])
            best_parent, best_edge = i_near, e
            best_cost = self.C[i_near] + e["cost"]
            for v in neigh:
                if v == i_near:
                    continue
                d = self._dist(self.Q[v], q_new)
                if d > 3.0 * self.step or self.C[v] + d / self.v_max >= best_cost - 1e-9:
                    continue
                ev = self.edge(self.Q[v], q_new)
                if ev is not None and self._acceptable(ev["len"], self.Q[v], q_new) \
                        and self.C[v] + ev["cost"] < best_cost:
                    best_parent, best_edge, best_cost = v, ev, self.C[v] + ev["cost"]
            idx = len(self.Q)
            self.Q.append(q_new)
            self.P = np.vstack((self.P, q_new[None, :3]))
            self.C.append(best_cost)
            self.LEN.append(self.LEN[best_parent] + best_edge["len"])
            self.parent.append(best_parent)
            self.children.append(set())
            self.EDGE.append(best_edge)
            self.children[best_parent].add(idx)
            rewired = False
            for v in neigh:
                if v == best_parent or v == idx:
                    continue
                dv = self._dist(q_new, self.Q[v])
                if self.C[v] <= best_cost + dv / self.v_max + 1e-9:
                    continue
                ev = self.edge(q_new, self.Q[v])
                if ev is not None and self._acceptable(ev["len"], q_new, self.Q[v]) \
                        and best_cost + ev["cost"] < self.C[v] - 1e-9:
                    old = self.C[v]
                    self.children[self.parent[v]].discard(v)
                    self.parent[v] = idx
                    self.EDGE[v] = ev
                    self.children[idx].add(v)
                    self._propagate(v, best_cost + ev["cost"] - old)
                    rewired = True
            if self._try_goal(idx) or rewired:
                self._refresh_best()
            if progress is not None and self.n_iter % 100 == 0:
                frac = min(1.0, (time.perf_counter() - t0) / budget_s) if budget_s else \
                    (min(1.0, self.n_iter / float(max_iter)) if max_iter else 0.0)
                progress(frac, {"iterations": self.n_iter, "vertices": len(self.Q),
                                 "best": self.best_cost})
        return self.solution()

    # ---------- solution extraction
    def solution(self, ds: float = 5.0) -> Optional[dict]:
        """Best path: stored tree edges from the start to ``best_vertex`` + the goal edge."""
        if self.best_vertex is None:
            return None
        chain = [self.best_vertex]
        while self.parent[chain[-1]] >= 0:
            chain.append(self.parent[chain[-1]])
        chain.reverse()
        edges = [self.EDGE[i] for i in chain[1:]] + [self.goal_edge[self.best_vertex]]
        states = [self.Q[chain[0]]] + [self.Q[i] for i in chain[1:]] + [edges[-1]["state"]]
        cum_t = sum(e["time"] for e in edges)
        cum_e = sum(e["energy"] for e in edges)
        cum_s = sum(e["len"] for e in edges)
        pts, seg_info, last_p = [], [], 0.0
        for a, b, e in zip(states[:-1], states[1:], edges):
            segs, angle = e["segs"], e["angle"]
            smp = D.sample(segs, (a[0], a[1], a[3]), ds, shift=self.shift * ds)
            if smp is None:
                continue
            x, y, th, s, step = smp
            if self.path_type == "airwind":
                g = self._airwind_ground(a, segs, ds)
                if g is None:
                    continue
                x, y, th, step, dt = g
                z = np.full(len(x), a[2])
                p = np.full(len(step), float(power(np.array([0.0]), self.mdl)[0]))
            elif self.path_type == "air":
                vh = self.mdl["V_A"] * math.cos(angle)
                z = a[2] + (self.mdl["V_A"] * math.sin(angle)) * s / vh
                for _ in range(3):
                    wz_mean = float(np.sum(self._wz(x, y, z) * step) / max(step.sum(), 1e-9))
                    z = a[2] + (self.mdl["V_A"] * math.sin(angle) + wz_mean) * s / vh
                p = np.full(len(step), float(power(np.array([angle]), self.mdl)[0]))
            else:
                z = a[2] + math.tan(angle) * s
                wind = self.wind.wind_at(0.0, np.column_stack((x, y, z)))
                cg, sg = math.cos(angle), math.sin(angle)
                tangent = np.column_stack((cg * np.cos(th), cg * np.sin(th), np.full(len(th), sg)))
                tri = wind_triangle(tangent, wind, self.mdl["V_A"], self.mdl["gamma_max_A"])
                p = power(tri["gamma_A"], self.mdl)
            pts.append(np.column_stack((x, y, z, p)))
            last_p = float(p[-1])
            seg_info.append((float(a[2]), float(b[2]), float(e["len"]), math.degrees(angle)))
        if not pts:
            return None
        # close the path on the final state (the last step may be shorter than ds)
        end = states[-1]
        traj = np.vstack(pts + [[[end[0], end[1], end[2], last_p]]])
        return {"time": cum_t, "energy": cum_e, "length": cum_s, "traj": traj,
                "n_vertices": len(self.Q), "n_iter": self.n_iter, "segments": seg_info,
                "objective": self.objective, "path_type": self.path_type,
                "cost": self.best_cost, "final_heading": float(end[3])}


def _run_planner(scenario: str, wind: WindField, planner: str, seed: int, budget_s: float,
                 vehicle=None, overrides=None, progress=None, cancel=None, max_iter=None,
                 start=None, goal=None, bounds=None):
    cfg = SCENARIOS[scenario]
    path_type, objective = OBJECTIVES[planner]
    if scenario == "shear" and planner in ("ta", "ea"):
        path_type = "airwind"       # horizontal wind: air-relative paths follow Eq. 15
    kwargs = dict(vehicle=vehicle, path_type=path_type, objective=objective,
                  rng=seeded_rng(seed), bounds=bounds or cfg["bounds"])
    if planner != "dg":
        # wind-aware planners: goal region with a free final heading (Fig. 3a shows
        # the optimized paths arriving with other headings than d_g)
        kwargs["goal_headings"] = [k * math.pi / 12.0 for k in range(24)]
    kwargs.update(cfg.get("planner") or {})
    kwargs.update(overrides or {})
    plan = RRTStar(start or cfg["start"], goal or cfg["goal"], wind, **kwargs)
    if planner == "dg" or (max_iter is not None and max_iter <= 0):
        return plan.solution(), plan           # deterministic Dubins path, no sampling
    return plan.run(budget_s=None if max_iter is not None else budget_s, max_iter=max_iter,
                    progress=progress, cancel=cancel), plan


def _summary_row(results, paper):
    t_m, t_s = mean_std([r["time"] if r else float("inf") for r in results])
    e_m, e_s = mean_std([r["energy"] / 1000.0 if r else float("inf") for r in results])
    lens = [r["length"] for r in results if r]
    sts = [r["n_vertices"] for r in results if r]
    return {"paper_time": paper[0], "paper_time_sd": paper[1], "time": t_m, "time_sd": t_s,
            "paper_energy": paper[2], "paper_energy_sd": paper[3],
            "energy": e_m, "energy_sd": e_s, "ok_runs": sum(1 for r in results if r),
            "length": float(np.mean(lens)) if lens else float("nan"),
            "states": float(np.mean(sts)) if sts else float("nan")}


def _fmt(v):
    if v is None:
        return "--"
    v = float(v)
    if math.isnan(v):
        return "--"
    if math.isinf(v):
        return "inf"
    return "%.1f" % v


def _pm(m, s):
    if not math.isfinite(m):
        return "inf"
    if not math.isfinite(s):
        return "%.1f" % m
    return "%.1f ± %.1f" % (m, s)


def _comparison(name, paper_tuple, obtained, unit, status, note=""):
    return Comparison(name, paper_tuple[0], obtained, unit, status, note)


def _fig_styles():
    return {"dg": ("k", "d_g shortest"), "tg": ("tab:blue", "t_g time-opt."), "eg": ("tab:red", "e_g energy-opt."),
            "ta": ("navy", "t_a time-opt. (air)"), "ea": ("tab:purple", "e_a energy-opt. (air)")}


def _shear_figure(solutions, speed, start=None, goal=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    ax.axhspan(0, 700, color="#9be29b", alpha=0.35, label="wind %.0f m/s toward −x" % speed)
    ax.axhspan(-1000, 0, color="#f39a9a", alpha=0.35, label="wind %.0f m/s toward +x" % speed)
    styles = _fig_styles()
    for key, sol in solutions.items():
        if sol:
            ax.plot(sol["traj"][:, 0], sol["traj"][:, 1], color=styles[key][0], lw=1.6, label=styles[key][1])
    s, g = start or SCENARIOS["shear"]["start"], goal or SCENARIOS["shear"]["goal"]
    ax.plot(s[0], s[1], "o", color="0.35")
    ax.plot(g[0], g[1], "o", color="0.35")
    ax.annotate("Start (%.0f, %.0f) m" % (s[0], s[1]), s[:2], xytext=(6, -14), textcoords="offset points", fontsize=8)
    ax.annotate("Goal (%.0f, %.0f) m" % (g[0], g[1]), g[:2], xytext=(6, -14), textcoords="offset points", fontsize=8)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("P1 Fig. 3a reproduction -- Horizontal Shear %.0f m/s" % speed)
    ax.set_xlim(-1900, 1900)
    ax.set_ylim(-1000, 700)
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="upper center", ncol=3)
    fig.tight_layout()
    return fig


def _updraft_figure(solutions):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.axvspan(900, 2000, color="#9be29b", alpha=0.35, label="updraft 5 m/s")
    styles = _fig_styles()
    for key, sol in solutions.items():
        if sol:
            ax.plot(sol["traj"][:, 0], sol["traj"][:, 2], color=styles[key][0], lw=1.4, label=styles[key][1])
    s, g = SCENARIOS["updraft"]["start"], SCENARIOS["updraft"]["goal"]
    ax.plot(s[0], s[2], "o", color="0.35")
    ax.plot(g[0], g[2], "o", color="0.35")
    ax.annotate("Start (0, 300 m)", (s[0], s[2]), xytext=(10, -4), textcoords="offset points", fontsize=8)
    ax.annotate("Goal (0, 1200 m)", (g[0], g[2]), xytext=(10, -4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    ax.set_title("P1 Fig. 3b reproduction -- Updraft, x–z side view")
    ax.set_xlim(-500, 2000)
    ax.set_ylim(100, 1500)
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------
# experiments
# ----------------------------------------------------------------
def run_shear(runs: int = 2, budget_s: float = 30.0, wind_speeds: Sequence[float] = (2.0, 5.0, 10.0, 15.0),
              seed: int = 2024, include_air: bool = True, vehicle: Optional[Dict] = None,
              planners: Sequence[str] = PLANNER_ORDER, figure_speed: float = 10.0,
              overrides: Optional[Dict] = None, start: Optional[Sequence] = None,
              goal: Optional[Sequence] = None, progress: Optional[Callable] = None,
              cancel: Optional[Callable] = None, max_iter: Optional[int] = 2500) -> ReproResult:
    """Table II, Horizontal Shear block: d_g / t_a / t_g / e_a / e_g at 2/5/10/15 m/s."""
    t0 = time.perf_counter()
    st = tuple([float(v) for v in start]) if start is not None else SCENARIOS["shear"]["start"]
    gl = tuple([float(v) for v in goal]) if goal is not None else SCENARIOS["shear"]["goal"]
    keys = [k for k in planners if include_air or k not in ("ta", "ea")]
    jobs = [(w, k) for w in wind_speeds for k in keys]
    rows, comps, fig_solutions = [], [], {}
    for ji, (speed, key) in enumerate(jobs):
        results = []
        for run in range(runs):
            def prog(f, info, j=ji, w=speed, k=key, r=run):
                if progress is not None:
                    progress((j + f) / len(jobs), {"wind": w, "planner": k, "run": r, **info})
            sol, _ = _run_planner("shear", HorizontalShear(speed), key,
                                  seed + 101 * run + int(speed) * 7 + ord(key[0]),
                                  budget_s, vehicle, overrides, progress=prog, cancel=cancel,
                                  max_iter=max_iter, start=st, goal=gl)
            results.append(sol)
        if speed == figure_speed:
            fig_solutions[key] = next((r for r in results if r), None)
        paper = TABLE2[("shear", float(speed))][key]
        row = _summary_row(results, paper)
        row.update(wind=float(speed), planner=key)
        rows.append(row)
        status = STATUS_MODEL if key == "dg" else STATUS_PROTOCOL
        note = "deterministic Dubins path; Eqs. 7-12 exact, start/goal headings and x read from Fig. 3a" \
            if key == "dg" else \
            ("self-contained RRT*, %d run(s) x %s (paper: 100 runs x 30 s planning)" %
             (runs, ("%.0f s" % budget_s) if max_iter is None else ("%d iterations" % max_iter)))
        if key in ("ta", "ea"):
            note = "air-relative paths advected with the wind (Eq. 15), iterative connection (ref. [14])"
        comps.append(_comparison("%.0f m/s %s time" % (speed, key), paper[:2], row["time"], "s", status, note))
        comps.append(_comparison("%.0f m/s %s energy" % (speed, key), (paper[2], paper[3]), row["energy"], "kJ",
                                 status, note))
    budget_txt = ("%.0f s" % budget_s) if max_iter is None else ("%d iterations" % max_iter)
    table = Table("Table II - Horizontal Shear (obtained: %d runs x %s)" % (runs, budget_txt),
                  ["wind m/s", "planner", "paper time s", "obtained s", "sd", "paper energy kJ",
                   "obtained kJ", "sd", "ok runs", "path m", "graph states"],
                  [[r["wind"], r["planner"], _fmt(r["paper_time"]), _fmt(r["time"]), _fmt(r["time_sd"]),
                    _fmt(r["paper_energy"]), _fmt(r["energy"]), _fmt(r["energy_sd"]), r["ok_runs"],
                    _fmt(r["length"]), _fmt(r["states"])] for r in rows],
                  note="Paper: mean ± std over 100 runs with 30 s planning each. 'inf' = no feasible path "
                       "(V_G = 0 outside the feasible set W+).")
    notes = ["RRT* here is a self-contained informed RRT* (not OMPL): stochastic results are "
             "protocol-level matches and 'graph states' counts are not comparable.",
             "Start/goal headings are not given in the paper. d_g uses the headings read from the "
             "rendered d_g path of Fig. 3a (90 deg left turn at the start, westbound arrival): "
             "start %.0f deg, goal %.0f deg. The wind-aware planners use a goal region with a free "
             "final heading (the optimized paths in Fig. 3a arrive with other headings, and a "
             "westbound arrival has V_G = 0 at 15 m/s)."
             % (math.degrees(st[3]), math.degrees(gl[3]))]
    if include_air:
        notes.append("t_a / e_a are air-relative paths (Eq. 15): the aircraft drifts with the wind, so "
                     "crossing the shear line stays feasible when the wind equals V_A. t_g / e_g need "
                     "V_G > 0 along the ground track: with a wind of 15 m/s = V_A no continuous "
                     "ground-relative path can cross the shear line (V_G -> 0 at the crossing), so no "
                     "finite t_g / e_g solution is expected at 15 m/s -- the paper's finite values "
                     "depend on its discrete cost integration (paper Sec. VII-B: d_g is 'infeasible due "
                     "to strong winds, as evidenced in the 15 m/sec case').")
    res = ReproResult("P1", "p1_shear_table", "P1 Table II -- Horizontal Shear experiments",
                      {"runs": runs, "budget_s": budget_s, "wind_speeds": [float(w) for w in wind_speeds],
                       "seed": seed, "include_air": include_air, "max_iter": max_iter,
                       "start": [float(v) for v in st], "goal": [float(v) for v in gl]},
                      {"n_rows": len(rows)}, comps, [table], [], notes, seed=seed)
    res.figures = [_shear_figure(fig_solutions, figure_speed, st, gl)]
    return finish(res, t0)


def run_updraft(runs: int = 2, budget_s: float = 30.0, seed: int = 2024, updraft_speed: float = 5.0,
                x0: float = 900.0, vehicle: Optional[Dict] = None, planners: Sequence[str] = PLANNER_ORDER,
                overrides: Optional[Dict] = None, progress: Optional[Callable] = None,
                cancel: Optional[Callable] = None, max_iter: Optional[int] = 2500) -> ReproResult:
    """Table II, Updraft block: d_g / t_a / t_g / e_a / e_g with a 5 m/s updraft band."""
    t0 = time.perf_counter()
    wind = UpdraftBand(updraft_speed, x0)
    budget_txt2 = ("%.0f s" % budget_s) if max_iter is None else ("%d iterations" % max_iter)
    rows, comps, fig_solutions = [], [], {}
    for pi, key in enumerate(planners):
        results = []
        for run in range(runs):
            def prog(f, info, k=key, p=pi):
                if progress is not None:
                    progress((p + f) / len(planners), {"planner": k, "run": run, **info})
            sol, _ = _run_planner("updraft", wind, key, seed + 101 * run + ord(key[0]), budget_s,
                                  vehicle, overrides, progress=prog, cancel=cancel, max_iter=max_iter)
            results.append(sol)
        fig_solutions[key] = next((r for r in results if r), None)
        paper = TABLE2[("updraft", 5.0)][key]
        row = _summary_row(results, paper)
        row.update(planner=key)
        rows.append(row)
        status = STATUS_PROTOCOL
        note = ("self-contained RRT*, %d run(s) x %s (paper: 100 runs x 30 s planning)" %
                (runs, ("%.0f s" % budget_s) if max_iter is None else ("%d iterations" % max_iter)))
        if key == "dg":
            note = "deterministic shortest Dubins-airplane path with a climbing helix at gamma_max_G"
        comps.append(_comparison("%s time" % key, paper[:2], row["time"], "s", status, note))
        comps.append(_comparison("%s energy" % key, (paper[2], paper[3]), row["energy"], "kJ", status, note))
    table = Table("Table II - Updraft %.0f m/s (obtained: %d runs x %s)" % (updraft_speed, runs, budget_txt2),
                  ["planner", "paper time s", "obtained s", "sd", "paper energy kJ", "obtained kJ", "sd",
                   "ok runs", "path m", "graph states"],
                  [[r["planner"], _fmt(r["paper_time"]), _fmt(r["time"]), _fmt(r["time_sd"]),
                    _fmt(r["paper_energy"]), _fmt(r["energy"]), _fmt(r["energy_sd"]), r["ok_runs"],
                    _fmt(r["length"]), _fmt(r["states"])] for r in rows],
                  note="Paper: mean ± std over 100 runs with 30 s planning each. Published t_a / e_a / e_g "
                       "values are non-converged planner results; converged values can be better.")
    res = ReproResult("P1", "p1_updraft_table", "P1 Table II -- Updraft experiment (5 m/s)",
                      {"runs": runs, "budget_s": budget_s, "max_iter": max_iter, "seed": seed,
                       "updraft_speed": updraft_speed, "x0": x0, "start": list(SCENARIOS["updraft"]["start"]),
                       "goal": list(SCENARIOS["updraft"]["goal"])},
                      {"n_rows": len(rows)}, comps, [table], [], [
                          "Air-relative paths hold a constant air-relative path angle (|gamma_A| <= 20 deg) "
                          "and are lifted by the vertical wind along the path (paper model, Eq. 15).",
                          "Start (0, 0, 300 m) -> goal (0, 0, 1200 m) read from Fig. 3b; headings not given "
                          "(0 deg and 180 deg used).",
                          "RRT* is a self-contained implementation; stochastic results are protocol-level matches."],
                      seed=seed)
    res.figures = [_updraft_figure(fig_solutions)]
    return finish(res, t0)


def run_realistic(case: int = 1, wind: Optional[WindField] = None, runs: int = 1, budget_s: float = 30.0,
                  max_iter: Optional[int] = 3000, seed: int = 7, planners: Sequence[str] = ("dg", "tg", "eg"),
                  progress: Optional[Callable] = None, cancel: Optional[Callable] = None) -> ReproResult:
    """P1 realistic cases (Figs. 1 and 5) on a STAND-IN wind field or a user environment.

    case 1: 30 km point-to-point (paper case 1: d_g infeasible, t_g 525 kJ / 1567 s,
            e_g 421 kJ / 1934 s);  case 2: 25 km leg (e_g 468 kJ / 2780 s, t_g 522 kJ / 1535 s).
    """
    from aeroendure.repro.common import SyntheticTerrainWind
    t0 = time.perf_counter()
    if case == 1:
        start = (-14000.0, -13000.0, 400.0, math.radians(40.0))
        goal = (14000.0, 13000.0, 500.0, math.radians(40.0))
        paper = {"dg": (float("inf"), float("inf")), "tg": (1567.0, 525.0), "eg": (1934.0, 421.0)}
        # stand-in base flow from 250 deg, |wind| capped at 12 m/s (< V_A): keeps W+ feasible
        wind = wind or SyntheticTerrainWind(base_speed=8.0, base_dir_deg=250.0, cap_to_vair=12.0)
    else:
        start = (-13000.0, 11000.0, 500.0, math.radians(300.0))
        goal = (12000.0, -11000.0, 500.0, math.radians(300.0))
        paper = {"dg": (float("inf"), float("inf")), "tg": (1535.0, 522.0), "eg": (2780.0, 468.0)}
        # stand-in base flow from 90 deg (leg crosswind) so the 25 km leg stays inside W+
        wind = wind or SyntheticTerrainWind(base_speed=8.0, base_dir_deg=90.0, cap_to_vair=12.0)
    bounds = ((min(start[0], goal[0]) - 4000, max(start[0], goal[0]) + 4000),
              (min(start[1], goal[1]) - 5000, max(start[1], goal[1]) + 5000), (150.0, 900.0))
    rows, comps, trajs = [], [], {}
    for pi, key in enumerate(planners):
        path_type, objective = OBJECTIVES[key]
        results = []
        for run in range(runs):
            def prog(f, info, k=key, p=pi):
                if progress is not None:
                    progress((p + f) / max(1, len(planners)), {"planner": k, "run": run, **info})
            plan = RRTStar(start, goal, wind, path_type=path_type, objective=objective,
                           rng=seeded_rng(seed + run * 131 + ord(key[0])), bounds=bounds, step=600.0,
                           near_radius=1200.0, ds_tree=60.0)
            results.append(plan.run(budget_s=None if max_iter is not None else budget_s, max_iter=max_iter,
                                   progress=prog, cancel=cancel))
        best = next((r for r in results if r), None)
        if best is not None:
            trajs[key] = best
        pt, pe = paper[key]
        row = _summary_row(results, (pt, float("nan"), pe, float("nan")))
        row.update(planner=key)
        rows.append(row)
        note = "synthetic terrain wind replaces the unpublished WRF field (stand-in)"
        comps.append(Comparison("%s time" % key, pt, row["time"], "s", STATUS_STANDIN, note))
        comps.append(Comparison("%s energy" % key, pe, row["energy"], "kJ", STATUS_STANDIN, note))
    table = Table("Realistic case %d (STAND-IN wind, %d run(s) x %s)" % (
        case, runs, ("%.0f s" % budget_s) if max_iter is None else ("%d iterations" % max_iter)),
                  ["planner", "paper time s", "paper energy kJ", "obtained s", "sd", "obtained kJ",
                   "sd", "ok runs", "path m"],
                  [[r["planner"], _fmt(r["paper_time"]), _fmt(r["paper_energy"]), _fmt(r["time"]),
                    _fmt(r["time_sd"]), _fmt(r["energy"]), _fmt(r["energy_sd"]), r["ok_runs"], _fmt(r["length"])]
                   for r in rows],
                  note="Order of magnitude only: the paper's WRF data (Rigi / Isle of Bute) are not public.")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    xx, yy = np.meshgrid(np.linspace(-17000, 17000, 45), np.linspace(-17000, 17000, 45))
    w = wind.wind_at(0.0, np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, 400.0))))
    im = ax.pcolormesh(xx, yy, np.hypot(w[:, 0], w[:, 1]).reshape(xx.shape), cmap="viridis", shading="auto")
    fig.colorbar(im, ax=ax, label="wind speed at 400 m [m/s] (stand-in field)")
    styles = _fig_styles()
    for key, sol in trajs.items():
        ax.plot(sol["traj"][:, 0], sol["traj"][:, 1], color=styles[key][0], lw=1.8, label=styles[key][1])
    ax.plot(start[0], start[1], "o", color="orange")
    ax.plot(goal[0], goal[1], "s", color="orange")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("P1 realistic case %d on a STAND-IN 30 km terrain wind (not the paper's WRF data)" % case)
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    fig.tight_layout()
    res = ReproResult("P1", "p1_realistic", "P1 realistic cases -- stand-in wind field",
                      {"case": case, "runs": runs, "budget_s": budget_s, "max_iter": max_iter, "seed": seed,
                       "wind": wind.describe()}, {"n_rows": len(rows)}, comps, [table], [fig],
                      ["STAND-IN: the WRF fields of the paper (ethz-asl fw_planning / wrf-sim) are not public; "
                       "a synthetic terrain wind or an environment from the Data tab is used instead.",
                       "Pass any AeroEndure environment with wind=EnvironmentWind(env) in run_realistic().",
                       "Success rates of Fig. 4 cannot be reproduced without the paper's wind data.",
                       "Stand-in calibration: case %d base flow from %.0f deg, |wind| capped at 12 m/s "
                       "(below V_A = 15 m/s) so that the whole map stays inside the feasible set W+; "
                       "the paper's WRF fields are stronger and structured differently, so only the "
                       "order of magnitude of time/energy is comparable." % (case, 250.0 if case == 1 else 90.0)],
                      seed=seed)
    return finish(res, t0)


def model_checks() -> ReproResult:
    """Deterministic checks of the wind-triangle / energy equations (Eqs. 7-12)."""
    t0 = time.perf_counter()
    p_level = float(power(np.array([0.0]), VEHICLE)[0])
    p_climb = float(power(np.array([math.radians(10.0)]), VEHICLE)[0])
    tri = wind_triangle([[1.0, 0.0, 0.0]], [[-15.0, 0.0, 0.0]], 15.0)      # head wind = V_A
    tri_half = wind_triangle([[1.0, 0.0, 0.0]], [[-5.0, 0.0, 0.0]], 15.0)   # 5 m/s head wind
    ang = math.radians(10.0)
    tri_up = wind_triangle([[math.cos(ang), 0.0, math.sin(ang)]], [[0.0, 0.0, 5.0]], 15.0)
    comps = [
        Comparison("level-flight power P_c + D V_A / c_T (Eq. 11)", 310.0, p_level, "W", STATUS_EXACT,
                  "60 + 5*15/0.3; Table II shear energies are this power times the flight time"),
        Comparison("ground speed in a 5 m/s head wind (Eq. 7-8)", 10.0, float(tri_half["V_G"][0]), "m/s",
                  STATUS_EXACT, "V_G = V_A + W.t along the track"),
        Comparison("ground speed with head wind = V_A (Eq. 7-8)", 0.0, float(tri["V_G"][0]), "m/s",
                  STATUS_EXACT, "no feasible straight path -> d_g time/energy are inf at 15 m/s"),
        Comparison("W+ membership with head wind = V_A (Eq. 12)", 0, int(tri["ok"][0]), "", STATUS_EXACT,
                  "0 = outside the feasible set (V_G must be > 0)"),
        Comparison("power in a 10 deg still-air climb (Eq. 10-11)", 736.0, p_climb, "W", STATUS_EXACT,
                   "60 + (5 + 5*9.81*sin 10 deg)*15/0.3 = 735.9 W; a 900 m climb at 10 deg takes 345.6 s "
                   "-> 254.5 kJ (Table II updraft d_g: 347 +- 1 s, 256 +- 1 kJ)"),
        Comparison("air-relative path angle of a 10 deg climb inside the 5 m/s updraft", -9.2,
                   round(math.degrees(float(tri_up["gamma_A"][0])), 1), "deg", STATUS_EXACT,
                   "asin((15 sin 10 - 5)/15) = -9.2 deg; negative -> thrust clamped to zero"),
        Comparison("power of that climb = P_c", 60.0, float(power(tri_up["gamma_A"], VEHICLE)[0]), "W",
                   STATUS_EXACT, "explains e_g 51 kJ over 683 s (~75 W average)"),
    ]
    table = Table("Model checks (P1 Eqs. 7-12)", ["quantity", "expected", "obtained", "unit"],
                  [[c.quantity, c.paper, round(float(c.obtained), 3), c.unit] for c in comps])
    res = ReproResult("P1", "p1_model_checks", "P1 wind-triangle and power model checks", {}, {}, comps,
                      [table], [],
                      ["Only published equations and Table I values are used; the checks show that the "
                       "published Table II energies equal (P_c + D V_A/c_T) x time in horizontal wind."],
                      seed=0)
    return finish(res, t0)


EXPERIMENTS = {
    "p1_shear_table": (run_shear, "P1 Table II: Horizontal Shear (2/5/10/15 m/s) -- d_g, t and e planners"),
    "p1_updraft_table": (run_updraft, "P1 Table II: Updraft 5 m/s -- d_g, t_g, e_g, t_a, e_a"),
    "p1_realistic": (run_realistic, "P1 realistic cases on a stand-in 30 km terrain wind (not WRF data)"),
    "p1_model_checks": (model_checks, "P1 Eq. 7-12 model checks (deterministic, exact)"),
}
