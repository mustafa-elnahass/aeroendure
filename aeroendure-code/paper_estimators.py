# -*- coding: utf-8 -*-
"""P3's online wind estimation as a reusable framework component (v2.5.0).

The NDOB wind estimator (Eqs. 7-8) and the online wind map (buffers, low-pass
filter, magnitude projection, 3x3 pooled query) of paper P3, usable on *any*
AeroEndure simulation: attach to a flown trajectory, or drive it live from a
vehicle model.

Headless API::

    from aeroendure.paper_estimators import NDOBEstimator, OnlineWindMap

    est = NDOBEstimator()
    wmap = OnlineWindMap()
    for k, (vel, acc) in enumerate(trajectory):
        w_hat = est.update(vel, acc, dt)
        wmap.add_sample(position[k], w_hat)
    wmap.query(pos)          # pooled estimate
"""
from __future__ import annotations

import math
from collections import deque
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


class NDOBEstimator:
    """Nonlinear disturbance observer of P3 (Eqs. 7-8), 2-D horizontal.

    z_dot = -L (z + L v + a_T - D v);  w_hat = D^-1 (z + L v),
    forward-Euler at the controller rate; error decays at rate L = l.
    """

    def __init__(self, l: float = 5.0, d: Sequence[float] = (0.45, 0.45)):
        self.l = float(l)
        self.d = np.asarray(d, dtype=float)
        self.z = np.zeros(2)
        self.w_hat = np.zeros(2)

    def update(self, v: np.ndarray, a_T: np.ndarray, dt: float):
        """One forward-Euler update with the measured velocity and the applied
        thrust acceleration (2-D horizontal)."""
        v = np.asarray(v, dtype=float)[:2]
        a_T = np.asarray(a_T, dtype=float)[:2]
        zd = -self.l * (self.z + self.l * v + a_T - self.d * v)
        self.z = self.z + zd * dt
        self.w_hat = (self.z + self.l * v) / self.d          # Eq. 8
        return self.w_hat.copy()

    def reset(self):
        self.z = np.zeros(2)
        self.w_hat = np.zeros(2)


class OnlineWindMap:
    """P3's online wind map (Sec. 3.2): square cells of side ``delta``,
    per-cell FIFO buffers capped at ``n_c`` samples, low-pass filter
    (coefficient ``alpha``), magnitude projection into the paper's
    beta_down/beta_up bands and the pooled 3x3 query (Eq. 10)."""

    def __init__(self, delta: float = 0.25, n_c: int = 50, alpha: float = 0.9,
                 w_min: float = 1.0, beta_down: float = 0.841,
                 beta_up: float = 1.041, k: int = 6, pooled: bool = True,
                 origin: Sequence[float] = (-1000.0, -1000.0)):
        self.delta, self.n_c, self.alpha = float(delta), int(n_c), float(alpha)
        self.w_min, self.beta_down, self.beta_up, self.k = float(w_min), float(beta_down), float(beta_up), int(k)
        self.pooled = bool(pooled)
        self.origin = np.asarray(origin, dtype=float)
        self._cells: Dict[Tuple[int, int], deque] = {}
        self._values: Dict[Tuple[int, int], np.ndarray] = {}
        self._filtered: Dict[Tuple[int, int], np.ndarray] = {}

    def cell_of(self, position: Sequence[float]) -> Tuple[int, int]:
        p = np.asarray(position, dtype=float)
        return (int(math.floor((p[0] - self.origin[0]) / self.delta)),
                int(math.floor((p[1] - self.origin[1]) / self.delta)))

    def add_sample(self, position: Sequence[float], w_hat: Sequence[float]):
        """Record one NDOB estimate at a position (low-pass filtered per cell)."""
        c = self.cell_of(position)
        buf = self._cells.setdefault(c, deque(maxlen=self.n_c))
        buf.append(np.asarray(w_hat, dtype=float)[:2])
        self._values[c] = np.mean(buf, axis=0)
        prev = self._filtered.get(c)
        self._filtered[c] = (np.asarray(w_hat)[:2] if prev is None
                             else self.alpha * prev + (1.0 - self.alpha) * self._values[c])

    def project(self, w_hat: Sequence[float]) -> np.ndarray:
        """The paper's magnitude projection into [beta_down^m, beta_up^m]
        bands of w_min (samples below w_min are discarded by the caller)."""
        w = np.asarray(w_hat, dtype=float)[:2]
        m = float(np.linalg.norm(w))
        if m < self.w_min or (self.beta_down <= m <= self.beta_up):
            return w
        bands = [self.w_min * self.beta_down ** i for i in range(1, self.k)] \
            + [self.w_min * self.beta_up ** i for i in range(1, self.k)]
        best = min(bands + [self.w_min], key=lambda b: abs(b - m))
        return w * (best / m) if m > 0 else w

    def query(self, position: Sequence[float]) -> Optional[np.ndarray]:
        """Eq. 10: pooled 3x3 mean (controller mode) or single cell (planner
        mode when pooled=False)."""
        c = self.cell_of(position)
        if not self.pooled:
            return self._filtered.get(c)
        r = 1
        vals = [self._filtered.get((c[0] + dx, c[1] + dy))
                for dx in range(-r, r + 1) for dy in range(-r, r + 1)]
        vals = [v for v in vals if v is not None]
        if not vals:
            return self._filtered.get(c)
        return np.mean(vals, axis=0)

    def coverage(self) -> int:
        """Number of cells with at least one sample."""
        return len(self._filtered)


class WindEstimationRun:
    """Attach NDOB + wind map to a completed framework run (or any recorded
    trajectory) and report the estimation error against the true wind.

    The trajectory must provide per-step ground velocity, thrust acceleration
    (or any commanded horizontal acceleration), position and true wind.
    """

    def __init__(self, estimator: Optional[NDOBEstimator] = None,
                 wind_map: Optional[OnlineWindMap] = None):
        self.est = estimator or NDOBEstimator()
        self.wmap = wind_map or OnlineWindMap()
        self.errors: list = []

    def step(self, position, velocity, accel, true_wind, dt: float):
        w_hat = self.est.update(velocity, accel, dt)
        self.wmap.add_sample(position, w_hat)
        self.errors.append(w_hat - np.asarray(true_wind)[:2])
        return w_hat

    def report(self) -> Dict[str, float]:
        if not self.errors:
            return {}
        e = np.asarray(self.errors)
        return {"bias_x": float(e[:, 0].mean()), "bias_y": float(e[:, 1].mean()),
                "rmse_x": float(np.sqrt((e[:, 0] ** 2).mean())),
                "rmse_y": float(np.sqrt((e[:, 1] ** 2).mean())),
                "cells": self.wmap.coverage()}


__all__ = ["NDOBEstimator", "OnlineWindMap", "WindEstimationRun"]
