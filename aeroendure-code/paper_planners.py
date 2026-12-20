# -*- coding: utf-8 -*-
"""Paper path planners as first-class AeroEndure missions (v2.5.0).

The planners of the papers, re-exposed as :class:`MissionPlan`-producing
missions so they run inside the normal pipeline (Environment -> Mission ->
Vehicle -> Battery -> Optimizers) and are selectable in the GUI's Module 2
"Mission" dropdown:

* :class:`RRTStarMission`   — P1: RRT* with Dubins-airplane local steering and
  the paper's time / energy objectives (t_g / e_g / t_a / e_a / d_g);
* :class:`GridAStarMission` — P4: 26-neighbour 3-D A* with energy+risk edge
  costs on a :class:`~aeroendure.paper_environments.UncertainGaussianFieldEnvironment`;
* :class:`WALPAMission`     — P5: WA-LPA* (energy-aware LPA* with the
  wind-aligned heuristic) on the P5 grid/vortex wind.

Each mission plans once in :meth:`build` and returns the sampled path as a
``MissionPlan`` exactly like LoiterMission / DeliveryMission do, so the
framework, the optimizers, the plots, the animator and the reports all work
on paper-planned routes unchanged.  The plan's ``meta`` carries the planner
statistics (nodes, iterations, energy estimate, planner name) and the
reproduction package reads the same objects — one source of truth.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from aeroendure.mission import BaseMission, MissionPlan
from aeroendure.repro.common import WindField, seeded_rng

# ---------------------------------------------------------------- P1 adapter
class EnvironmentWindField(WindField):
    """Adapt any AeroEndure BaseEnvironment to the repro WindField protocol,
    so the RRT* planner can fly the framework's own wind models."""

    time_dependent = False

    def __init__(self, environment, limit: float = 60.0):
        self.env = environment
        self.name = ("environment wind: %s"
                     % getattr(environment, "name", type(environment).__name__))
        self.max_speed = getattr(environment, "base_speed", None) or limit

    def wind_at(self, t, pts):
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        out = np.empty((len(pts), 3))
        for i, p in enumerate(pts):
            st = self.env.update_state(float(t), p)
            out[i] = st["wind_vec"]
        return out

    def describe(self):
        return self.name


class RRTStarMission(BaseMission):
    """P1 RRT* energy/time-optimal route between two poses (x, y, z, heading).

    Parameters mirror the paper's experiment setup (Table I vehicle, 30 s
    budget, 100 runs) with a single seeded run by default:

    start/goal : (x, y, z, heading_rad)
    objective  : one of dg | tg | eg | ta | ea (paper baselines)
    step, near_radius, ds_tree : RRT* geometry knobs (defaults: paper-scale)
    """

    name = "RRTStarMission (P1)"

    def __init__(self, start: Sequence[float], goal: Sequence[float],
                 objective: str = "eg", budget_s: float = 30.0, max_iter: int = 3000,
                 step: float = 100.0, near_radius: float = 250.0, ds_tree: float = 40.0,
                 bounds: Optional[Sequence[Sequence[float]]] = None,
                 v_nominal: float = 15.0, seed: int = 2024):
        super().__init__(v_nominal, 0.0)
        from aeroendure.repro.paper_p1 import OBJECTIVES
        if objective not in OBJECTIVES:
            raise ValueError("objective must be one of %s" % sorted(OBJECTIVES))
        self.start = tuple(float(v) for v in start)
        self.goal = tuple(float(v) for v in goal)
        self.objective = objective
        self.budget_s = float(budget_s)
        self.max_iter = int(max_iter)
        self.step = float(step)
        self.near_radius = float(near_radius)
        self.ds_tree = float(ds_tree)
        self.bounds = bounds
        self.seed = int(seed)

    def build(self, N: int = 200) -> MissionPlan:
        from aeroendure.repro.paper_p1 import RRTStar, OBJECTIVES
        # the wind is resolved at build() time by the framework integration
        # (framework calls build_for_environment); plain build() needs one:
        if self._wind is None:
            from aeroendure.paper_environments import HorizontalShearEnvironment
            self._wind = EnvironmentWindField(HorizontalShearEnvironment(5.0))
        path_type, objective = OBJECTIVES[self.objective]
        plan = RRTStar(self.start, self.goal, self._wind, path_type=path_type,
                       objective=objective, rng=seeded_rng(self.seed),
                       bounds=self.bounds or self._default_bounds(),
                       step=self.step, near_radius=self.near_radius, ds_tree=self.ds_tree)
        sol = plan.run(budget_s=None if self.max_iter else self.budget_s,
                       max_iter=self.max_iter or None)
        if sol is None:
            raise RuntimeError("RRT* found no feasible route (wind may exceed V_A or "
                               "the goal is unreachable); try a smaller wind or more iterations")
        traj = sol["traj"]
        positions = np.asarray(traj[:, :3], dtype=float)
        distance = np.concatenate([[0.0], np.cumsum(
            np.linalg.norm(np.diff(positions, axis=0), axis=1))])
        meta = {"planner": "rrt_star_%s" % self.objective,
                "paper": "P1 Duan et al. 2024",
                "time_s": float(sol["time"]), "energy_J": float(sol["energy"]),
                "length_m": float(sol["length"]), "nodes": int(sol.get("n_nodes", 0)),
                "iterations": int(sol.get("iterations", plan.n_iter)),
                "objective": self.objective}
        return MissionPlan(name=self.name, distance_m=distance, positions=positions,
                           payload_kg=np.zeros(len(distance)),
                           v_nominal=self.v_nominal, meta=meta)

    def _default_bounds(self):
        xs = (self.start[0], self.goal[0])
        ys = (self.start[1], self.goal[1])
        zs = (self.start[2], self.goal[2])
        return ((min(xs) - 500.0, max(xs) + 500.0), (min(ys) - 500.0, max(ys) + 500.0),
                (min(zs) - 200.0, max(zs) + 200.0))

    _wind: Optional[WindField] = None

    def build_for_environment(self, env, N: int = 200) -> MissionPlan:
        """Plan inside a given framework environment (called by the GUI/pipeline).

        The planned polyline is resampled to N points so the framework's
        distance/velocity arrays line up (MissionPlan contract)."""
        from aeroendure.mission import _resample_polyline, _arclength
        self._wind = EnvironmentWindField(env)
        plan = self.build(400)
        positions = _resample_polyline(plan.positions, N)
        distance = _arclength(positions)
        meta = dict(plan.meta)
        meta["resampled_to_N"] = int(N)
        return MissionPlan(name=plan.name, distance_m=distance, positions=positions,
                           payload_kg=np.zeros(N), v_nominal=plan.v_nominal, meta=meta)


# ---------------------------------------------------------------- P4 A* mission
class GridAStarMission(BaseMission):
    """P4 grid A* route: 26-neighbour 3-D A* with energy(+risk) edge costs.

    Flies over an :class:`UncertainGaussianFieldEnvironment` (the Macao
    FNO-uncertainty stand-in) or any wind object exposing the same helpers.
    start/goal are grid indices of the P4 field (default paper-like corners).

    objective: "energy" (Eq. 8 only) or "risk" (energy x (1 + alpha sigma_risk),
    the paper's E_uq), or "geometric" (pure distance baseline).
    """

    name = "GridAStarMission (P4)"

    def __init__(self, start=(2, 2, 6), goal=(37, 37, 8), objective: str = "risk",
                 alpha: float = 0.5, k: float = 0.5, p_ref_W: float = 7654.11,
                 v_air: float = 12.0, v_nominal: float = 12.0, seed: int = 5,
                 field: Optional[object] = None):
        super().__init__(v_nominal, 0.0)
        self.start = tuple(int(v) for v in start)
        self.goal = tuple(int(v) for v in goal)
        if objective not in ("energy", "risk", "geometric"):
            raise ValueError("objective must be energy | risk | geometric")
        self.objective = objective
        self.alpha = float(alpha)
        self.k = float(k)
        self.p_ref = float(p_ref_W)
        self.v_air = float(v_air)
        self.seed = int(seed)
        self._field = field

    def build(self, N: int = 200) -> MissionPlan:
        import heapq
        from aeroendure.paper_environments import UncertainGaussianFieldEnvironment
        fld = self._field
        if fld is None:
            fld = UncertainGaussianFieldEnvironment(seed=self.seed)
        shape = (40, 40, 12) if fld._u.shape == fld._sigma.shape else fld._u.shape
        # grid positions in metres (5 m cells, extent 200 m)
        cell = fld.extent / fld.n_cells
        zcell = 1.0

        def pos(node):
            return np.array([(node[0] - fld.n_cells / 2.0) * cell,
                             (node[1] - fld.n_cells / 2.0) * cell,
                             node[2] * zcell])

        def edge(a, b):
            pa, pb = pos(a), pos(b)
            d = float(np.linalg.norm(pb - pa))
            w = 0.5 * (fld.wind(pa) + fld.wind(pb))
            vg = max(self.v_air - float(np.linalg.norm(w)), 0.316)
            e = self.p_ref * d / (3600.0 * vg)                       # Eq. 8 [Wh]
            if self.objective == "geometric":
                return d, e, 0.0
            sm = 0.5 * (fld.sigma_at(pa) + fld.sigma_at(pb))
            sr = math.log(1.0 + sm ** 2)                             # Eq. 3
            if self.objective == "energy":
                return e, e, sr
            return e * (1.0 + self.alpha * sr), e, sr                 # E_uq

        neigh = [(dx, dy, dz) for dz in (-1, 0, 1) for dy in (-1, 0, 1)
                 for dx in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]
        s, g = self.start, self.goal

        def h(n):
            return float(np.linalg.norm(np.subtract(g, n))) * cell

        g_cost = {s: 0.0}
        parent = {s: None}
        energy = {s: 0.0}
        risks = {s: []}
        openq = [(h(s), s)]
        nodes = 0
        while openq and nodes < 200000:
            _, c = heapq.heappop(openq)
            if c == g:
                break
            nodes += 1
            for dxyz in neigh:
                n = (c[0] + dxyz[0], c[1] + dxyz[1], c[2] + dxyz[2])
                if not all(0 <= n[i] < shape[i] for i in range(3)):
                    continue
                if fld.blocked_at(pos(n)):
                    continue
                cost, e_wh, sr = edge(c, n)
                if g_cost[c] + cost < g_cost.get(n, float("inf")):
                    g_cost[n] = g_cost[c] + cost
                    energy[n] = energy[c] + e_wh
                    risks[n] = risks[c] + [sr]
                    parent[n] = c
                    heapq.heappush(openq, (g_cost[n] + h(n), n))
        if g not in parent:
            raise RuntimeError("P4 A* found no route (goal cell blocked?)")
        nodes_path = []
        c = g
        while c is not None:
            nodes_path.append(c)
            c = parent[c]
        nodes_path.reverse()
        positions = np.array([pos(n) for n in nodes_path])
        distance = np.concatenate([[0.0], np.cumsum(
            np.linalg.norm(np.diff(positions, axis=0), axis=1))])
        srs = np.array(risks[g])
        meta = {"planner": "astar26_%s" % self.objective, "paper": "P4 Li et al. 2026",
                "energy_Wh": float(energy[g]),
                "risk": float(srs.mean() + self.k * srs.std()),
                "nodes": int(nodes), "objective": self.objective}
        return MissionPlan(name=self.name, distance_m=distance, positions=positions,
                           payload_kg=np.zeros(len(distance)),
                           v_nominal=self.v_nominal, meta=meta)

    def build_for_environment(self, env, N: int = 200) -> MissionPlan:
        from aeroendure.mission import _resample_polyline, _arclength
        if hasattr(env, "sigma_at"):
            self._field = env
        plan = self.build(400)
        positions = _resample_polyline(plan.positions, N)
        distance = _arclength(positions)
        return MissionPlan(name=plan.name, distance_m=distance, positions=positions,
                           payload_kg=np.zeros(N), v_nominal=plan.v_nominal,
                           meta=dict(plan.meta))


# ---------------------------------------------------------------- P5 WA-LPA* mission
class WALPAMission(BaseMission):
    """P5 WA-LPA* route: energy-aware LPA* with the wind-aligned heuristic
    (Eqs. 27-34) over the P5 20x20x20 grid (50 m cells, 1 m layers).

    objective: "wa_lpa" (wind-aware, default) or "lpa" (plain step-count LPA*
    baseline) or "astar" (traditional A* baseline).
    """

    name = "WALPAMission (P5)"

    def __init__(self, start=(2, 2, 5), goal=(18, 18, 18), objective: str = "wa_lpa",
                 v_nominal: float = 15.0, seed: int = 3,
                 wind: Optional[object] = None):
        super().__init__(v_nominal, 0.0)
        self.start = tuple(int(v) for v in start)
        self.goal = tuple(int(v) for v in goal)
        if objective not in ("wa_lpa", "lpa", "astar"):
            raise ValueError("objective must be wa_lpa | lpa | astar")
        self.objective = objective
        self.seed = int(seed)
        self._wind = wind

    def build(self, N: int = 200) -> MissionPlan:
        import heapq
        from aeroendure.paper_environments import DynamicVortexWindEnvironment
        wind = self._wind or DynamicVortexWindEnvironment(seed=self.seed)
        shape = (20, 20, 20)
        blocked = np.zeros(shape, bool)
        for (bx, by) in [(8, 8), (9, 8), (8, 9), (12, 12), (13, 12), (12, 13)]:
            blocked[bx, by, 6:14] = True

        from aeroendure.repro.paper_p5 import energy_edge
        cell = (50.0, 50.0, 1.0)

        def pos(n):
            return np.array([n[0] * cell[0], n[1] * cell[1], n[2] * cell[2]])

        def edge(a, b):
            if self.objective == "wa_lpa":
                return energy_edge(pos(a), pos(b), wind.wind(pos(a)))
            return 1.0

        def h(n):
            d = np.subtract(self.goal, n).astype(float)
            if self.objective == "wa_lpa":
                w = wind.wind(pos(n))[:2]
                xi = float(np.dot(d[:2], w)) / (
                    float(np.linalg.norm(d[:2])) * float(np.linalg.norm(w)) + 1e-6)
                h0 = float(np.linalg.norm(d[:2])) * 70.0 / 5.0
                return h0 * (1.0 - 0.3 * xi)               # Eqs. 30-32, alpha = 0.3
            return float(np.linalg.norm(d))

        s, g = self.start, self.goal
        g_cost = {s: 0.0}
        parent = {s: None}
        openq = [(h(s), s)]
        nodes = 0
        neigh = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
        while openq and nodes < 200000:
            _, c = heapq.heappop(openq)
            if c == g:
                break
            nodes += 1
            for dxyz in neigh:
                n = (c[0] + dxyz[0], c[1] + dxyz[1], c[2] + dxyz[2])
                if not all(0 <= n[i] < shape[i] for i in range(3)) or blocked[n]:
                    continue
                cost = edge(c, n)
                if g_cost[c] + cost < g_cost.get(n, float("inf")):
                    g_cost[n] = g_cost[c] + cost
                    parent[n] = c
                    heapq.heappush(openq, (g_cost[n] + h(n), n))
        if g not in parent:
            raise RuntimeError("WA-LPA* found no route")
        nodes_path = []
        c = g
        while c is not None:
            nodes_path.append(c)
            c = parent[c]
        nodes_path.reverse()
        positions = np.array([pos(n) for n in nodes_path])
        distance = np.concatenate([[0.0], np.cumsum(
            np.linalg.norm(np.diff(positions, axis=0), axis=1))])
        energy = sum(energy_edge(pos(a), pos(b), wind.wind(pos(a)))
                     for a, b in zip(nodes_path[:-1], nodes_path[1:]))
        meta = {"planner": self.objective, "paper": "P5 Lian et al. 2025",
                "energy_J": float(energy), "nodes": int(nodes),
                "steps": len(nodes_path) - 1}
        return MissionPlan(name=self.name, distance_m=distance, positions=positions,
                           payload_kg=np.zeros(len(distance)),
                           v_nominal=self.v_nominal, meta=meta)

    def build_for_environment(self, env, N: int = 200) -> MissionPlan:
        from aeroendure.mission import _resample_polyline, _arclength
        if hasattr(env, "advance"):
            self._wind = env
        plan = self.build(400)
        positions = _resample_polyline(plan.positions, N)
        distance = _arclength(positions)
        return MissionPlan(name=plan.name, distance_m=distance, positions=positions,
                           payload_kg=np.zeros(N), v_nominal=plan.v_nominal,
                           meta=dict(plan.meta))


#: registry consumed by the GUI's Module 2 dropdown and by scripts
PAPER_MISSIONS = {
    "PathPlannerMission: RRTStar (P1)": RRTStarMission,
    "PathPlannerMission: Grid A* (P4)": GridAStarMission,
    "PathPlannerMission: WA-LPA* (P5)": WALPAMission,
}

__all__ = ["RRTStarMission", "GridAStarMission", "WALPAMission",
           "EnvironmentWindField", "PAPER_MISSIONS"]
