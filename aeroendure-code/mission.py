# -*- coding: utf-8 -*-
"""
AeroEndure Module 2: Mission Definition (v1)
============================================
Implements the mission classes promised in the AeroEndure Architecture
Blueprint (Module 2: Mission Definition):

  - LoiterMission        : circular/racetrack surveillance patterns
  - ClimbCruiseMission   : multi-phase mission (takeoff, climb, cruise, descent)
  - DeliveryMission      : waypoint-based multi-stop logistics missions
  - MappingMission       : grid (lawnmower) scan coverage for imaging/surveying
  - SearchRescueMission  : randomized constrained search patterns
  - CustomMission        : fully user-defined trajectory and payload schedule

Every mission produces a `MissionPlan`:
  - distance_m   : (N,) cumulative along-path distance (m)
  - positions    : (N,3) x,y,z waypoints (m) -- consumed by environment_v1
  - payload_kg   : (N,) payload mass carried at each path point (kg)
  - v_nominal    : nominal cruise speed (m/s) used to pre-sample the wind field

Design notes
------------
* Missions are geometry + payload + nominal speed. The energy/optimum
  scheduling happens in optimizer_v1 / framework_v1.
* `with_altitude_offset(dz)` clones a mission with the whole altitude
  profile shifted -- used by the altitude path optimizer (Module 5).
* Payload is a per-point schedule (step function along the path) so that
  DeliveryMission-style payload drops influence the vehicle mass.
"""

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple
import numpy as np

EPS = 1e-8


# ============================================================
# MissionPlan: the data contract produced by every mission
# ============================================================
@dataclass
class MissionPlan:
    """Sampled mission along a discretized path of N points."""
    name: str
    distance_m: np.ndarray        # (N,) cumulative along-path distance
    positions: np.ndarray         # (N,3) x, y, z waypoints (m)
    payload_kg: np.ndarray        # (N,) payload carried at each point
    v_nominal: float              # nominal ground speed (m/s)
    meta: dict = field(default_factory=dict)

    @property
    def total_distance(self) -> float:
        return float(self.distance_m[-1])

    @property
    def altitude_m(self) -> np.ndarray:
        return self.positions[:, 2].copy()


# ============================================================
# Generic helpers
# ============================================================
def _resample_polyline(points: np.ndarray, N: int) -> np.ndarray:
    """Resample an (M,3) polyline to N points uniformly by arclength."""
    pts = np.asarray(points, dtype=float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    s_target = np.linspace(s[0], s[-1], N)
    out = np.empty((N, 3))
    for k in range(3):
        out[:, k] = np.interp(s_target, s, pts[:, k])
    return out


def _arclength(points: np.ndarray) -> np.ndarray:
    """Cumulative arclength of an (M,3) polyline (starts at 0)."""
    pts = np.asarray(points, dtype=float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def _resample_step(values: np.ndarray, s_dense: np.ndarray, s_target: np.ndarray) -> np.ndarray:
    """Resample a per-leg step quantity (hold previous value) onto s_target."""
    idx = np.searchsorted(s_dense, s_target, side='right') - 1
    idx = np.clip(idx, 0, len(values) - 1)
    return np.asarray(values, dtype=float)[idx]


# ============================================================
# Base class
# ============================================================
class BaseMission:
    """Common interface for all AeroEndure missions."""
    name = "BaseMission"

    def __init__(self, v_nominal: float = 15.0, payload_kg: float = 0.0):
        self.v_nominal = float(v_nominal)
        self.default_payload_kg = float(payload_kg)

    def build(self, N: int = 100) -> MissionPlan:
        """Sample the mission onto N path points. Subclasses override."""
        raise NotImplementedError

    def with_altitude_offset(self, dz: float):
        """Clone of the mission with the whole altitude profile shifted by dz."""
        return _AltitudeOffsetMission(self, dz)

    def _plan_from_dense(self, dense_points: np.ndarray, payload_dense: np.ndarray,
                         N: int, meta: dict) -> MissionPlan:
        """Resample a dense polyline + per-leg payload onto N points."""
        dense_points = np.asarray(dense_points, dtype=float)
        N = int(max(N, 2))
        positions = _resample_polyline(dense_points, N)
        s_dense = _arclength(dense_points)
        s_target = np.linspace(0.0, s_dense[-1], N)
        payload = _resample_step(payload_dense, s_dense, s_target)
        return MissionPlan(
            name=self.name,
            distance_m=s_target,
            positions=positions,
            payload_kg=payload,
            v_nominal=self.v_nominal,
            meta=meta,
        )


class _AltitudeOffsetMission(BaseMission):
    """Wrapper that shifts the altitude profile of another mission."""

    def __init__(self, base: BaseMission, dz: float):
        super().__init__(v_nominal=base.v_nominal, payload_kg=base.default_payload_kg)
        self.base = base
        self.dz = float(dz)
        self.name = f"{base.name}{dz:+.0f}m"

    def build(self, N: int = 100) -> MissionPlan:
        plan = self.base.build(N)
        plan.positions = plan.positions.copy()
        plan.positions[:, 2] += self.dz
        plan.meta["altitude_offset_m"] = self.dz
        return plan


# ============================================================
# 1. LoiterMission -- circular / racetrack surveillance
# ============================================================
class LoiterMission(BaseMission):
    """
    Circular loiter pattern (racetrack available via `racetrack=True`).
    center : (x, y, z) of the loiter center (m)
    radius : loiter radius (m)
    n_loops: number of complete loops
    """
    name = "LoiterMission"

    def __init__(self, center: Sequence[float] = (0.0, 0.0, 500.0), radius: float = 250.0,
                 n_loops: float = 2.0, racetrack: bool = False,
                 v_nominal: float = 15.0, payload_kg: float = 0.0):
        super().__init__(v_nominal, payload_kg)
        self.center = np.asarray(center, dtype=float)
        self.radius = float(radius)
        self.n_loops = float(n_loops)
        if self.radius <= 0 or self.n_loops <= 0:
            raise ValueError("radius and n_loops must be positive")
        self.racetrack = bool(racetrack)
        if self.racetrack and not np.isclose(self.n_loops, round(self.n_loops)):
            raise ValueError("racetrack n_loops must be a positive integer")

    def build(self, N: int = 100) -> MissionPlan:
        # dense polyline (resolution independent of the N energy grid)
        if self.racetrack:
            # v2.4 (audit AE-101): a stadium loop - two straights of 2R
            # joined by two half-circles - parameterised as a closed curve.
            # The v2.3 generator stitched segment lists with sign errors in
            # the second straight / left half-circle, which produced ~560 m
            # jumps at the joins, a 51% wrong declared length and a path
            # that left the y in [0, 2R] plane.  This rewrite walks the
            # stadium by arc length and closes exactly.
            R = self.radius
            straight = 2.0 * R                    # straight length 2R
            arc = np.pi * R                      # half-circle length
            per = 2.0 * straight + 2.0 * arc       # stadium perimeter
            # resolution: at least 2400 points per loop so the polyline
            # (chords) matches the analytic perimeter to <0.01% (the
            # half-circles need ~2*pi/2400 per radian; 2400 gives 0.003%)
            M = 2400
            s = np.linspace(0.0, per, M, endpoint=False)
            pts = np.empty((M, 3))
            for i, si in enumerate(s):
                m = si
                if m < straight:                                  # bottom straight (+x)
                    pts[i] = [m - R, 0.0, 0.0]
                elif m < straight + arc:                          # right half-circle
                    # circle of radius R about (R, R): from (R, 0) up to (R, 2R);
                    # x sweeps R -> 2R -> R
                    a = (m - straight) / R
                    pts[i] = [R + R * np.sin(a), R - R * np.cos(a), 0.0]
                elif m < 2.0 * straight + arc:                   # top straight (-x)
                    pts[i] = [R - (m - straight - arc), 2.0 * R, 0.0]
                else:                                             # left half-circle
                    # circle of radius R about (-R, R): from (-R, 2R) down
                    # to (-R, 0); x sweeps -R -> -2R -> -R
                    a = (m - 2.0 * straight - arc) / R
                    pts[i] = [-R - R * np.sin(a), R + R * np.cos(a), 0.0]
            # repeat the closed pattern; append the start point at the end
            # of each copy so consecutive copies join seamlessly and the
            # final point coincides with the first (closed loop)
            reps = int(round(self.n_loops))
            one = np.vstack([pts, pts[0]])
            pts = np.vstack([one for _ in range(reps)])
            per_total = per * self.n_loops
        else:
            M = 1200
            theta = np.linspace(0.0, 2.0 * np.pi * self.n_loops, M)
            pts = np.stack([self.radius * np.cos(theta),
                            self.radius * np.sin(theta),
                            np.zeros(M)], axis=1)
            per_total = 2.0 * np.pi * self.radius * self.n_loops
        pts[:, 0] += self.center[0]
        pts[:, 1] += self.center[1]
        pts[:, 2] += self.center[2]
        payload = np.full(len(pts), self.default_payload_kg)
        meta = {"pattern": "racetrack" if self.racetrack else "circle",
                "radius_m": self.radius, "n_loops": self.n_loops,
                "pattern_length_m": per_total}
        return self._plan_from_dense(pts, payload, N, meta)


# ============================================================
# 2. ClimbCruiseMission -- takeoff / climb / cruise / descent
# ============================================================
class ClimbCruiseMission(BaseMission):
    """
    Multi-phase mission: ground distance covered at `total_distance`,
    altitude profile = smooth climb to `cruise_alt`, cruise, smooth descent.
    climb_frac / descent_frac are fractions of the total distance.
    """
    name = "ClimbCruiseMission"

    def __init__(self, total_distance: float = 10000.0, cruise_alt: float = 500.0,
                 climb_frac: float = 0.15, descent_frac: float = 0.15,
                 start: Sequence[float] = (0.0, 0.0, 0.0), heading_deg: float = 0.0,
                 v_nominal: float = 15.0, payload_kg: float = 0.0):
        super().__init__(v_nominal, payload_kg)
        self.total_distance = float(total_distance)
        self.cruise_alt = float(cruise_alt)
        self.climb_frac = float(climb_frac)
        self.descent_frac = float(descent_frac)
        self.start = np.asarray(start, dtype=float)
        self.heading_deg = float(heading_deg)

    def build(self, N: int = 100) -> MissionPlan:
        M = max(int(N * 4), 800)
        s = np.linspace(0.0, self.total_distance, M)
        # smoothstep altitude profile (C1-continuous at phase transitions)
        z = np.zeros(M)
        s_climb_end = self.climb_frac * self.total_distance
        s_desc_start = (1.0 - self.descent_frac) * self.total_distance
        climb = np.clip(s / max(s_climb_end, EPS), 0.0, 1.0)
        z += self.cruise_alt * (climb ** 2 * (3.0 - 2.0 * climb))
        desc = np.clip((s - s_desc_start) / max(self.total_distance - s_desc_start, EPS), 0.0, 1.0)
        z -= self.cruise_alt * (desc ** 2 * (3.0 - 2.0 * desc))
        h = np.deg2rad(self.heading_deg)
        pts = np.stack([self.start[0] + s * np.cos(h),
                        self.start[1] + s * np.sin(h),
                        self.start[2] + z], axis=1)
        payload = np.full(M, self.default_payload_kg)
        meta = {"total_distance_m": self.total_distance, "cruise_alt_m": self.cruise_alt,
                "climb_frac": self.climb_frac, "descent_frac": self.descent_frac,
                "heading_deg": self.heading_deg}
        return self._plan_from_dense(pts, payload, N, meta)


# ============================================================
# 3. DeliveryMission -- waypoint-based multi-stop logistics
# ============================================================
class DeliveryMission(BaseMission):
    """
    Multi-stop delivery: fly legs between consecutive `waypoints`;
    `payload_on_leg[k]` is the mass (kg) carried while flying leg k
    (leg k connects waypoint k -> k+1), so payload drops at each stop.
    Example: waypoints A->B->C with payload_on_leg=[2.0, 1.0] means
    2 kg carried A->B, 1 kg carried B->C (one parcel dropped at B).
    """
    name = "DeliveryMission"

    def __init__(self, waypoints: Sequence[Sequence[float]],
                 payload_on_leg: Optional[Sequence[float]] = None,
                 v_nominal: float = 15.0):
        super().__init__(v_nominal, 0.0)
        self.waypoints = np.asarray(waypoints, dtype=float)
        if self.waypoints.ndim != 2 or self.waypoints.shape[1] != 3 or len(self.waypoints) < 2:
            raise ValueError("waypoints must be an (M,3) array with M >= 2")
        n_legs = len(self.waypoints) - 1
        if payload_on_leg is None:
            payload_on_leg = [0.0] * n_legs
        if len(payload_on_leg) != n_legs:
            raise ValueError(f"payload_on_leg must have {n_legs} entries (one per leg)")
        self.payload_on_leg = [float(p) for p in payload_on_leg]

    def build(self, N: int = 100) -> MissionPlan:
        # dense polyline: sample each leg proportional to its length
        legs = np.diff(self.waypoints, axis=0)
        leg_len = np.linalg.norm(legs, axis=1)
        M_total = 2000
        per_leg = np.maximum(np.round(M_total * leg_len / max(leg_len.sum(), EPS)), 2).astype(int)
        pts = [self.waypoints[0]]
        pl = []
        for k, n_k in enumerate(per_leg):
            frac = np.linspace(0.0, 1.0, n_k)[:, None]
            pts.append(self.waypoints[k] + frac * legs[k])
            pl.append(np.full(n_k, self.payload_on_leg[k]))
        pts = np.vstack(pts[1:])  # drop duplicated first point
        payload = np.concatenate(pl)
        meta = {"n_stops": len(self.waypoints) - 2,
                "payload_on_leg_kg": self.payload_on_leg,
                "leg_lengths_m": leg_len.tolist()}
        return self._plan_from_dense(pts, payload, N, meta)


# ============================================================
# 4. MappingMission -- grid (lawnmower) scan coverage
# ============================================================
class MappingMission(BaseMission):
    """
    Lawnmower grid scan over a `width x length` rectangle at fixed altitude.
    `spacing` is the distance between adjacent scan lines (m).
    """
    name = "MappingMission"

    def __init__(self, width: float = 1000.0, length: float = 1500.0,
                 spacing: float = 200.0, altitude: float = 300.0,
                 v_nominal: float = 15.0, payload_kg: float = 0.8):
        super().__init__(v_nominal, payload_kg)
        self.width = float(width)
        self.length = float(length)
        self.spacing = max(float(spacing), 1.0)
        self.altitude = float(altitude)

    def build(self, N: int = 100) -> MissionPlan:
        n_lines = max(int(np.floor(self.width / self.spacing)) + 1, 2)
        pts = []
        y0 = -(n_lines - 1) * self.spacing / 2.0
        for k in range(n_lines):
            y = y0 + k * self.spacing
            if k % 2 == 0:
                pts.append([[-self.length / 2.0, y], [self.length / 2.0, y]])
            else:
                pts.append([[self.length / 2.0, y], [-self.length / 2.0, y]])
        dense = []
        for k, pair in enumerate(pts):
            if k > 0:  # transit between line ends
                dense.append(pair[0])
            seg = np.linspace(pair[0], pair[1], 200)
            dense.extend(seg[1:].tolist())
        dense = np.array(dense, dtype=float)
        if dense.shape[1] == 2:  # (x, y) lines -> add constant altitude column
            dense = np.column_stack([dense, np.full(len(dense), self.altitude)])
        else:
            dense[:, 2] = self.altitude
        payload = np.full(len(dense), self.default_payload_kg)
        meta = {"n_lines": n_lines, "spacing_m": self.spacing,
                "coverage_m2": self.width * self.length,
                "altitude_m": self.altitude}
        return self._plan_from_dense(dense, payload, N, meta)


# ============================================================
# 5. SearchRescueMission -- randomized constrained search pattern
# ============================================================
class SearchRescueMission(BaseMission):
    """
    Randomized serpentine search over an area: random start corner,
    random sweep direction, jittered line spacing (constrained to the
    area bounds). Deterministic for a given `seed`.
    """
    name = "SearchRescueMission"

    def __init__(self, area_x: float = 1000.0, area_y: float = 1000.0,
                 n_sweeps: int = 6, altitude: float = 200.0, seed: int = 7,
                 jitter_frac: float = 0.25, v_nominal: float = 15.0,
                 payload_kg: float = 0.5):
        super().__init__(v_nominal, payload_kg)
        self.area_x = float(area_x)
        self.area_y = float(area_y)
        self.n_sweeps = max(int(n_sweeps), 2)
        self.altitude = float(altitude)
        self.seed = int(seed)
        self.jitter_frac = float(jitter_frac)

    def build(self, N: int = 100) -> MissionPlan:
        rng = np.random.default_rng(self.seed)
        ax, ay = self.area_x / 2.0, self.area_y / 2.0
        # random sweep axis and start corner
        sweep_along_x = rng.random() < 0.5
        corner = rng.integers(0, 4)  # 0:LL 1:LR 2:UR 3:UL (in sweep frame)
        n_lines = self.n_sweeps
        cross = (self.area_x if sweep_along_x else self.area_y)
        along = (self.area_y if sweep_along_x else self.area_x)
        spacing = cross / (n_lines - 1)
        offsets = np.linspace(-cross / 2.0, cross / 2.0, n_lines)
        offsets += rng.uniform(-self.jitter_frac, self.jitter_frac, n_lines) * spacing
        offsets = np.clip(offsets, -cross / 2.0, cross / 2.0)
        if corner in (1, 2):
            offsets = offsets[::-1]
        pts = []
        for k, off in enumerate(offsets):
            a = np.linspace(-along / 2.0, along / 2.0, 200)
            if k % 2:
                a = a[::-1]
            if sweep_along_x:
                line = np.stack([a, np.full_like(a, off),
                                 np.full_like(a, self.altitude)], axis=1)
            else:
                line = np.stack([np.full_like(a, off), a,
                                 np.full_like(a, self.altitude)], axis=1)
            if k > 0:
                pts.append(line[0])
            pts.extend(line[1:])
        pts = np.array(pts, dtype=float)
        payload = np.full(len(pts), self.default_payload_kg)
        meta = {"seed": self.seed, "n_sweeps": n_lines,
                "sweep_along_x": bool(sweep_along_x),
                "area_m2": self.area_x * self.area_y,
                "altitude_m": self.altitude}
        return self._plan_from_dense(pts, payload, N, meta)


# ============================================================
# 6. CustomMission -- fully user-defined
# ============================================================
class CustomMission(BaseMission):
    """
    User-defined trajectory: pass either an (M,3) polyline (`positions`)
    or explicit distance grid. Payload can be a scalar or per-point array.
    """
    name = "CustomMission"

    def __init__(self, positions: np.ndarray, payload_kg: Optional[Sequence[float]] = None,
                 v_nominal: float = 15.0, name: str = "CustomMission"):
        super().__init__(v_nominal, 0.0)
        self.name = name
        self.positions = np.asarray(positions, dtype=float)
        if self.positions.ndim != 2 or self.positions.shape[1] != 3:
            raise ValueError("positions must be an (M,3) array")
        if payload_kg is None:
            self.payload_dense = np.zeros(len(self.positions))
        elif np.isscalar(payload_kg):
            self.payload_dense = np.full(len(self.positions), float(payload_kg))
        else:
            self.payload_dense = np.asarray(payload_kg, dtype=float)
            if len(self.payload_dense) != len(self.positions):
                raise ValueError("payload_kg must match positions length")

    @classmethod
    def from_gpx(cls, path, altitude_offset: float = 0.0,
                 v_nominal: float = 15.0, name: str = "GPX route"):
        """
        Build a mission from a GPX file (track points) exported by
        Mission Planner / QGroundControl / any GPS logger.

        Ground elevations become z (plus `altitude_offset` AGL); x/y are
        local metres relative to the first point. Requires no third-party
        dependency (see aeroendure.gpx).
        """
        from aeroendure.gpx import load_route
        route = load_route(path)
        pos = route["positions"].copy()
        pos[:, 2] += float(altitude_offset)
        return cls(pos, v_nominal=v_nominal,
                   name=f"{name} [{len(pos)} pts, {route['origin']}]")

    @classmethod
    def from_kml(cls, path, altitude_offset: float = 0.0,
                 v_nominal: float = 15.0, name: str = "KML route"):
        """Build a mission from a KML LineString (Google Earth export)."""
        from aeroendure.gpx import load_route
        route = load_route(path)
        pos = route["positions"].copy()
        pos[:, 2] += float(altitude_offset)
        return cls(pos, v_nominal=v_nominal,
                   name=f"{name} [{len(pos)} pts, {route['origin']}]")

    def build(self, N: int = 100) -> MissionPlan:
        meta = {"user_defined": True, "n_dense_points": len(self.positions)}
        return self._plan_from_dense(self.positions, self.payload_dense, N, meta)


# ============================================================
# EXAMPLE USAGE (quick self-test)
# ============================================================
if __name__ == "__main__":
    print("--- Testing Mission Module (v1) ---")
    loiter = LoiterMission(center=(0, 0, 500), radius=250, n_loops=2, v_nominal=15)
    p = loiter.build(100)
    print(f"Loiter:     {p.total_distance:9.1f} m, alt {p.altitude_m.mean():.0f} m, "
          f"payload {p.payload_kg.mean():.1f} kg")
    cc = ClimbCruiseMission(total_distance=10000, cruise_alt=500, v_nominal=15)
    p = cc.build(100)
    print(f"ClimbCruise:{p.total_distance:9.1f} m, alt {p.altitude_m.min():.0f}..{p.altitude_m.max():.0f} m")
    dm = DeliveryMission([(0, 0, 100), (2000, 0, 100), (4000, 1500, 150)],
                         payload_on_leg=[2.0, 1.0], v_nominal=15)
    p = dm.build(100)
    print(f"Delivery:   {p.total_distance:9.1f} m, payload {p.payload_kg.min():.1f}..{p.payload_kg.max():.1f} kg")
    mm = MappingMission(width=1000, length=1500, spacing=200, altitude=300)
    p = mm.build(100)
    print(f"Mapping:    {p.total_distance:9.1f} m, {p.meta['n_lines']} lines")
    sr = SearchRescueMission(seed=7)
    p = sr.build(100)
    print(f"SearchResc: {p.total_distance:9.1f} m, sweeps {p.meta['n_sweeps']}")
    p2 = loiter.with_altitude_offset(150).build(100)
    print(f"Loiter+150: {p2.total_distance:9.1f} m, alt {p2.altitude_m.mean():.0f} m (offset ok)")
    print("OK")
