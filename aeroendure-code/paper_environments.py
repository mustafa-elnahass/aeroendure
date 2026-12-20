# -*- coding: utf-8 -*-
"""Paper wind fields as first-class AeroEndure environments (v2.5.0).

The wind models used by the reproduction package (papers P1, P4, P5) as
`BaseEnvironment` subclasses, so they are selectable in the GUI's Module 1
"Environment" dropdown and usable by the whole pipeline (framework, missions,
vehicles, optimizers, plots, animator, reports) exactly like the built-in
calm / windy / turbulent / urban environments.

Every class implements the paper's wind model and labels its origin:

* :class:`HorizontalShearEnvironment`   — P1 synthetic "Horizontal Shear" (Fig. 3a)
* :class:`UpdraftBandEnvironment`       — P1 synthetic "Updraft" (Fig. 3b)
* :class:`SyntheticTerrainWindEnvironment` — P1 realistic-case stand-in (WRF-like)
* :class:`UncertainGaussianFieldEnvironment` — P4 FNO-uncertainty stand-in
* :class:`DynamicVortexWindEnvironment` — P5 baseline + vortices + log profile

All are deterministic in time for fixed seed (the P4/P5 stochastic parts are
seeded once at construction), so framework runs are reproducible.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from aeroendure.environment import BaseEnvironment


class _PaperEnvironment(BaseEnvironment):
    """Shared plumbing for the paper wind fields."""

    #: short description shown in GUI lists / reports
    paper_label = "paper wind field"
    #: the paper's own symbol for the wind amplitude
    amplitude_param = "speed"

    def __init__(self, speed: float = 5.0, seed: int = 42, **kwargs):
        super().__init__(seed=seed, **kwargs)
        self.speed = float(speed)

    def describe(self) -> dict:
        return {"environment": type(self).__name__, "paper": self.paper_label,
                self.amplitude_param: self.speed}

    def wind(self, position) -> np.ndarray:
        """Wind vector at a position (x, y, z); overridden by each field."""
        raise NotImplementedError

    def update_state(self, t, position):
        st = super().update_state(t, position)
        st["wind_vec"] = self.wind(np.asarray(position, dtype=float))
        return st


class HorizontalShearEnvironment(_PaperEnvironment):
    """P1 "Horizontal Shear" scenario (Fig. 3a): two horizontal bands blowing
    in opposite +x / -x directions separated at y = 0, magnitude ``speed``."""

    paper_label = "P1 horizontal shear (Fig. 3a)"

    def __init__(self, speed: float = 5.0, seed: int = 42, **kwargs):
        super().__init__(speed, seed, **kwargs)
        if not (0.0 <= self.speed <= 20.0):
            raise ValueError("shear speed should stay within 0-20 m/s (paper Table II)")
        self.name = "P1 Horizontal Shear %.0f m/s" % self.speed

    def wind(self, position):
        # +x below the shear line, -x above (same sense as the repro module,
        # read from P1 Fig. 3a: westbound legs in the lower half face a headwind)
        u = self.speed if position[1] < 0.0 else -self.speed
        return np.array([u, 0.0, 0.0])


class UpdraftBandEnvironment(_PaperEnvironment):
    """P1 "Updraft" scenario (Fig. 3b): vertical updraft of ``speed`` m/s for
    x >= x0 and no wind elsewhere (used with altitude gain start/goal)."""

    paper_label = "P1 updraft band (Fig. 3b)"

    def __init__(self, speed: float = 5.0, x0: float = 900.0, seed: int = 42, **kwargs):
        super().__init__(speed, seed, **kwargs)
        self.x0 = float(x0)
        self.name = "P1 Updraft %.0f m/s (x >= %.0f m)" % (self.speed, self.x0)

    def wind(self, position):
        w = self.speed if position[0] >= self.x0 else 0.0
        return np.array([0.0, 0.0, w])


class SyntheticTerrainWindEnvironment(_PaperEnvironment):
    """P1 realistic-case STAND-IN: geostrophic-like base flow with log profile,
    orographic speed-up over two Gaussian ridges and a sinusoidal shear layer.
    The paper's WRF fields (Rigi / Isle of Bute) are not public; this field
    exercises the pipeline at the same scale (30 km x 30 km)."""

    paper_label = "P1 realistic stand-in (WRF-like terrain wind)"

    def __init__(self, base_speed: float = 8.0, base_dir_deg: float = 250.0,
                 ridge_gain: float = 0.35, shear_amp: float = 2.0,
                 cap_to_vair: float = 12.0, seed: int = 42, **kwargs):
        super().__init__(base_speed, seed, **kwargs)
        self.base_dir_deg = float(base_dir_deg)
        self.ridge_gain = float(ridge_gain)
        self.shear_amp = float(shear_amp)
        self.cap_to_vair = float(cap_to_vair)
        self.name = ("P1 terrain-wind stand-in %.0f m/s from %.0f deg"
                     % (base_speed, base_dir_deg))

    def wind(self, position):
        x, y, z = float(position[0]), float(position[1]), max(float(position[2]), 0.2)
        prof = math.log(z / 0.1) / math.log(10.0 / 0.1)
        r1 = math.exp(-((y - 7000.0) / 2500.0) ** 2)
        r2 = math.exp(-((y + 6000.0) / 1800.0) ** 2)
        spd = self.speed * prof * (1.0 + self.ridge_gain * (r1 + 0.8 * r2))
        yaw = math.radians(self.base_dir_deg) + 0.35 * math.sin(
            2.0 * math.pi * x / 15000.0) * (y / 15000.0)
        u = -spd * math.cos(yaw) + self.shear_amp * math.tanh(-y / 3000.0)
        v = -spd * math.sin(yaw)
        w = 0.25 * self.speed * r1 * max(-1.5, min(1.5, u / 6.0))
        out = np.array([u, v, w])
        if self.cap_to_vair:
            mag = math.hypot(u, v)
            if mag > self.cap_to_vair:
                out[:2] *= self.cap_to_vair / mag
        return out


class UncertainGaussianFieldEnvironment(_PaperEnvironment):
    """P4 STAND-IN for the Macao CFD+FNO field: smooth mean flow plus
    heteroscedastic Gaussian uncertainty hotspots and a building grid.

    ``sigma`` is the wind uncertainty (m/s) the P4 risk term consumes; the
    field itself is deterministic (one seeded noise draw per cell)."""

    paper_label = "P4 FNO-uncertainty stand-in (Macao-scale)"

    def __init__(self, v_mean: float = 6.0, sigma_base: float = 0.25,
                 extent_m: float = 200.0, n_cells: int = 40, seed: int = 5, **kwargs):
        super().__init__(v_mean, seed, **kwargs)
        self.sigma_base = float(sigma_base)
        self.extent = float(extent_m)
        self.n_cells = int(n_cells)
        rng = np.random.RandomState(seed)
        y, x = np.meshgrid(np.arange(n_cells), np.arange(n_cells))
        self._u = self.speed * np.ones((n_cells, n_cells)) + 1.5 * np.sin(2.0 * math.pi * x / 12.0)
        self._v = np.cos(2.0 * math.pi * y / 12.0)
        self._sigma = self.sigma_base * np.ones((n_cells, n_cells))
        for hx, hy in zip(rng.randint(2, n_cells - 4, size=5), rng.randint(2, n_cells - 4, size=5)):
            self._sigma[hx:hx + 4, hy:hy + 4] *= 3.0
        self._blocked = ((x % 6 == 0) & (y % 5 == 0))
        self.name = "P4 uncertain-field stand-in (%.0f m mean flow)" % self.speed

    def _cell(self, position):
        ix = int(np.clip((position[0] + self.extent / 2.0) / self.extent * (self.n_cells - 1), 0, self.n_cells - 1))
        iy = int(np.clip((position[1] + self.extent / 2.0) / self.extent * (self.n_cells - 1), 0, self.n_cells - 1))
        return ix, iy

    def wind(self, position):
        ix, iy = self._cell(position)
        return np.array([self._u[ix, iy], self._v[ix, iy], 0.0])

    def sigma_at(self, position) -> float:
        """Wind uncertainty (m/s) at a position — the P4 risk input."""
        ix, iy = self._cell(position)
        return float(self._sigma[ix, iy])

    def blocked_at(self, position) -> bool:
        ix, iy = self._cell(position)
        return bool(self._blocked[ix, iy]) and position[2] < 20.0


class DynamicVortexWindEnvironment(_PaperEnvironment):
    """P5 wind model (Eqs. 2-11): baseline flow + Gaussian white noise,
    superposed cyclones/anticyclones that move every ``move_every`` advances,
    and a logarithmic height profile (Eqs. 8-10).

    ``advance()`` is called by the user (or the LPA* replanning loop) to step
    the dynamic wind; between advances the field is frozen so framework
    evaluations are reproducible."""

    paper_label = "P5 dynamic vortex wind (Eqs. 2-11)"

    def __init__(self, V0: float = 5.0, theta_w_deg: float = 45.0, sigma: float = 0.5,
                 n_vortices: int = 4, vortex_intensity: float = 3.0, r0: float = 180.0,
                 move_every: int = 25, z_ref: float = 8.0, seed: int = 3, **kwargs):
        super().__init__(V0, seed, **kwargs)
        self.theta_w = math.radians(float(theta_w_deg))
        self.sigma = float(sigma)
        self.n_vortices = int(n_vortices)
        self.I_n = float(vortex_intensity)
        self.r0 = float(r0)
        self.move_every = int(move_every)
        self.z_ref = float(z_ref)
        self.rng = np.random.RandomState(seed)
        self.eps = self.rng.normal(0.0, self.sigma, size=(20, 20))
        self.centres = self.rng.randint(2, 18, size=(self.n_vortices, 2))
        self.signs = np.array([1.0 if i % 2 == 0 else -1.0
                               for i in range(self.n_vortices)])
        self._advances = 0
        self.name = "P5 vortex wind V0=%.0f m/s, %d vortices" % (V0, n_vortices)

    def advance(self):
        """Eq. 11: move the vortex centres by uniform random increments."""
        self._advances += 1
        if self._advances % self.move_every == 0:
            self.centres = np.clip(self.centres + self.rng.randint(-1, 2, self.centres.shape), 0, 19)

    def wind(self, position):
        i = int(np.clip(position[0] / 50.0, 0, 19))
        j = int(np.clip(position[1] / 50.0, 0, 19))
        z = max(position[2], 0.2)
        alpha = math.log(z / 0.1) / math.log(self.z_ref / 0.1)      # Eqs. 9-10
        u = self.speed * math.cos(self.theta_w) + self.eps[i, j]
        v = self.speed * math.sin(self.theta_w) + self.eps[i, j]
        u, v = u * alpha, v * alpha
        for c, s in zip(self.centres, self.signs):                   # Eqs. 4-6
            dx, dy = position[0] - c[0] * 50.0, position[1] - c[1] * 50.0
            r = max(math.hypot(dx, dy), 0.5)
            G = self.I_n * math.exp(-(r ** 2) / (2.0 * self.r0 ** 2))
            u += s * (-(dy) / r) * G
            v += s * ((dx) / r) * G
        return np.array([u, v, 0.0])


#: registry consumed by the GUI's Module 1 dropdown and by scripts
PAPER_ENVIRONMENTS = {
    "P1 HorizontalShearEnvironment": HorizontalShearEnvironment,
    "P1 UpdraftBandEnvironment": UpdraftBandEnvironment,
    "P1 SyntheticTerrainWindEnvironment (WRF stand-in)": SyntheticTerrainWindEnvironment,
    "P4 UncertainGaussianFieldEnvironment": UncertainGaussianFieldEnvironment,
    "P5 DynamicVortexWindEnvironment": DynamicVortexWindEnvironment,
}

__all__ = ["HorizontalShearEnvironment", "UpdraftBandEnvironment",
           "SyntheticTerrainWindEnvironment", "UncertainGaussianFieldEnvironment",
           "DynamicVortexWindEnvironment", "PAPER_ENVIRONMENTS"]
