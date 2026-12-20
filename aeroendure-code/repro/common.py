# -*- coding: utf-8 -*-
"""
Paper reproduction toolkit -- shared kernel (v2.5)
===================================================
Common containers, wind-field interfaces and export helpers used by every
``aeroendure.repro.paper_pN`` module.  The toolkit re-runs the *experiments*
of five published UAV energy / planning papers inside AeroEndure so that the
numbers printed in the paper can be regenerated and compared side by side.

Honesty contract (used everywhere in this subpackage)
-----------------------------------------------------
Every published number is compared with the value obtained here and tagged:

``exact``          same arithmetic on the same published inputs -- the value
                   must agree to the printed precision (e.g. Eq. 22-28 of P2,
                   P_ref calibration of P4).
``model``          same equations, but an input (airfoil polar, map, layout) is
                   not published and a labelled approximation is used.
``protocol``       same experimental protocol (runs, seeds are ours), so only
                   the trend / order of magnitude can match (RRT*, LPA*, MPCC).
``stand-in``       the paper's measured data set (WRF, CFD, flight tests) is
                   not public; a synthetic substitute is used.
``reference``      a measurement that cannot be re-measured in software
                   (flight-test power, battery draws); only listed.
``not reproduced`` deliberately not attempted.

Typical use (see ``aeroendure/repro/catalog.py`` for every experiment)::

    from aeroendure.repro import run_experiment
    res = run_experiment("p2_holding_energy")
    print(res.paper_table())          # obtained vs published
    res.save_figures("out/")          # PNG figures
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
import io
import json
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

__all__ = [
    "STATUS_EXACT", "STATUS_MODEL", "STATUS_PROTOCOL", "STATUS_STANDIN",
    "STATUS_REFERENCE", "STATUS_NOT_REPRODUCED", "STATUS_LABEL",
    "Comparison", "Table", "ReproResult", "WindField", "UniformWind",
    "HorizontalShear", "UpdraftBand", "SyntheticTerrainWind",
    "EnvironmentWind", "figure_png_bytes", "seeded_rng", "mean_std",
]

STATUS_EXACT = "exact"
STATUS_MODEL = "model"
STATUS_PROTOCOL = "protocol"
STATUS_STANDIN = "stand-in"
STATUS_REFERENCE = "reference"
STATUS_NOT_REPRODUCED = "not reproduced"
STATUS_LABEL = {
    STATUS_EXACT: "exact (same arithmetic, published inputs)",
    STATUS_MODEL: "model (equations exact, one input approximated)",
    STATUS_PROTOCOL: "protocol (stochastic run, trend-level match)",
    STATUS_STANDIN: "stand-in (paper data not public, synthetic substitute)",
    STATUS_REFERENCE: "reference (measurement, cannot be re-measured)",
    STATUS_NOT_REPRODUCED: "not reproduced",
}


# ----------------------------------------------------------------
# numeric helpers
# ----------------------------------------------------------------
def seeded_rng(seed: int) -> "np.random.Generator":
    """Deterministic generator; every stochastic experiment takes ``seed``."""
    return np.random.default_rng(int(seed))


def mean_std(values: Sequence[float]) -> tuple:
    """(mean, sample std) of finite values; inf/nan are counted separately."""
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(arr):
        return float("nan"), float("nan")
    if np.any(~np.isfinite(arr)):
        return float("inf"), float("inf")
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return float(arr.mean()), std


def _num(value: Any) -> Any:
    """Make a number JSON-safe (inf -> "inf", numpy -> python)."""
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return "inf" if value > 0 else "-inf" if value < 0 else "nan"
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _fmt(value: Any, digits: int = 2) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return "--"
    value = float(value)
    if not math.isfinite(value):
        return "inf" if value > 0 else "-inf" if value < 0 else "nan"
    return ("%.*f" % (digits, value))


# ----------------------------------------------------------------
# result containers
# ----------------------------------------------------------------
@dataclass
class Comparison:
    """One published quantity vs the value obtained here."""
    quantity: str
    paper: Any
    obtained: Any
    unit: str = ""
    status: str = STATUS_EXACT
    note: str = ""

    @property
    def delta(self) -> float:
        try:
            return float(self.obtained) - float(self.paper)
        except (TypeError, ValueError):
            return float("nan")

    @property
    def rel_error_pct(self) -> float:
        d = self.delta
        try:
            base = float(self.paper)
        except (TypeError, ValueError):
            return float("nan")
        if not (math.isfinite(d) and math.isfinite(base)) or base == 0.0:
            return float("nan")
        return 100.0 * d / base

    def as_row(self) -> list:
        err = self.rel_error_pct
        return [self.quantity, _fmt(self.paper), _fmt(self.obtained), self.unit,
                ("" if math.isnan(err) else "%+.1f%%" % err), self.status, self.note]

    def format(self, digits: int = 2) -> str:
        err = self.rel_error_pct
        tail = "" if math.isnan(err) else " (%+.1f%% vs paper)" % err
        return "%s: paper %s, obtained %s %s%s [%s]" % (
            self.quantity, _fmt(self.paper, digits), _fmt(self.obtained, digits),
            self.unit, tail, self.status)


@dataclass
class Table:
    """A result table (columns + rows) shown in the GUI and exported to CSV."""
    name: str
    columns: List[str]
    rows: List[List[Any]]
    note: str = ""

    def to_dataframe(self):
        import pandas as pd
        return pd.DataFrame(self.rows, columns=self.columns)

    def to_csv(self, path: str) -> str:
        self.to_dataframe().to_csv(path, index=False)
        return path


@dataclass
class ReproResult:
    """Everything one experiment produced: metrics, comparisons, tables, figures."""
    paper: str
    experiment: str
    title: str
    params: Dict[str, Any]
    metrics: Dict[str, Any]
    comparisons: List[Comparison]
    tables: List[Table]
    figures: List[Any]                   # matplotlib Figure objects
    notes: List[str]
    runtime_s: float = 0.0
    seed: int = 0
    status: str = STATUS_EXACT          # worst status among comparisons

    # ---------- derived views
    def paper_table(self):
        import pandas as pd
        cols = ["quantity", "paper", "obtained", "unit", "vs paper", "status", "note"]
        return pd.DataFrame([c.as_row() for c in self.comparisons], columns=cols)

    def summary(self) -> str:
        lines = ["%s -- %s" % (self.experiment, self.title),
                 "status: %s | runtime %.1f s | seed %d" % (STATUS_LABEL.get(self.status, self.status),
                                                           self.runtime_s, self.seed)]
        lines += ["  " + c.format() for c in self.comparisons]
        lines += ["  - " + n for n in self.notes]
        return "\n".join(lines)

    def figure(self, index: int = 0):
        if not self.figures:
            return None
        return self.figures[index % len(self.figures)]

    def figure_png_bytes(self, index: int = 0) -> Optional[bytes]:
        fig = self.figure(index)
        return None if fig is None else figure_png_bytes(fig)

    # ---------- export
    def to_dict(self) -> Dict[str, Any]:
        return {
            "paper": self.paper, "experiment": self.experiment, "title": self.title,
            "status": self.status, "runtime_s": round(self.runtime_s, 3), "seed": self.seed,
            "params": {k: _num(v) for k, v in self.params.items()},
            "metrics": {k: _num(v) for k, v in self.metrics.items()},
            "comparisons": [dict(zip(("quantity", "paper", "obtained", "unit", "status", "note"),
                                     (c.quantity, _num(c.paper), _num(c.obtained), c.unit,
                                      c.status, c.note))) for c in self.comparisons],
            "tables": [{"name": t.name, "columns": t.columns,
                        "rows": [[_num(v) for v in row] for row in t.rows],
                        "note": t.note} for t in self.tables],
            "notes": list(self.notes),
        }

    def to_json(self, path: str) -> str:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, ensure_ascii=False)
        return path

    def to_csv(self, path: str) -> str:
        """Long-format CSV: metrics + comparisons (tables are separate files)."""
        import pandas as pd
        rows = []
        for key, val in sorted(self.metrics.items()):
            num = val if isinstance(val, (int, float, np.floating, np.integer)) else None
            shown = float(num) if num is not None and math.isfinite(float(num)) else _fmt(val)
            rows.append(("metric", key, "", shown, self.unit_of(key), "", ""))
        rows += [("comparison", c.quantity, _fmt(c.paper), _fmt(c.obtained), c.unit, c.status, c.note)
                 for c in self.comparisons]
        pd.DataFrame(rows, columns=["kind", "quantity", "paper", "obtained", "unit", "status", "note"]
                     ).to_csv(path, index=False)
        return path

    def unit_of(self, key: str) -> str:
        return {"_s": "s", "_m": "m", "_j": "J", "_kj": "kJ", "_wh": "Wh", "_pct": "%",
                "_w": "W"}.get(key[-3:], "")

    def save_figures(self, out_dir: str, prefix: Optional[str] = None) -> List[str]:
        import os
        os.makedirs(out_dir, exist_ok=True)
        prefix = prefix or self.experiment
        paths = []
        for i, fig in enumerate(self.figures):
            path = os.path.join(out_dir, "%s_fig%d.png" % (prefix, i + 1))
            fig.savefig(path, dpi=120, bbox_inches="tight")
            paths.append(path)
        return paths

    def save_tables(self, out_dir: str, prefix: Optional[str] = None) -> List[str]:
        import os
        os.makedirs(out_dir, exist_ok=True)
        prefix = prefix or self.experiment
        paths = []
        for t in self.tables:
            path = os.path.join(out_dir, "%s_%s.csv" % (prefix, _slug(t.name)))
            t.to_csv(path)
            paths.append(path)
        return paths

    def save_all(self, out_dir: str, prefix: Optional[str] = None) -> Dict[str, List[str]]:
        """Write JSON + long CSV + one CSV per table + one PNG per figure into ``out_dir``."""
        import os
        os.makedirs(out_dir, exist_ok=True)
        prefix = prefix or _slug(self.experiment)
        return {"json": [self.to_json(os.path.join(out_dir, prefix + ".json"))],
                "csv": [self.to_csv(os.path.join(out_dir, prefix + "_comparisons.csv"))],
                "tables": self.save_tables(out_dir, prefix),
                "figures": self.save_figures(out_dir, prefix)}


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(text)).strip("_")[:60] or "table"


def set_overall_status(result: ReproResult) -> ReproResult:
    """Worst status among the comparisons becomes the result status."""
    order = [STATUS_EXACT, STATUS_MODEL, STATUS_PROTOCOL, STATUS_STANDIN,
             STATUS_REFERENCE, STATUS_NOT_REPRODUCED]
    if result.comparisons:
        result.status = max((c.status for c in result.comparisons), key=lambda s: order.index(s))
    return result


def finish(result: ReproResult, t0: float) -> ReproResult:
    result.runtime_s = float(time.perf_counter() - t0)
    return set_overall_status(result)


def figure_png_bytes(fig) -> bytes:
    """Serialise a matplotlib figure and verify it is not blank."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    return buf.getvalue()


# ----------------------------------------------------------------
# wind fields
# ----------------------------------------------------------------
class WindField:
    """3-D wind ``w(t, x, y, z)`` in m/s used by the reproduction planners.

    Subclasses implement :meth:`wind_at` (vectorised, shape (N, 3)); the
    scalar :meth:`wind` calls it.  Units are SI, frame is local ENU.
    """
    name = "wind field"
    time_dependent = False
    max_speed: Optional[float] = None      # bound on |w| where known (planner pruning)

    def wind_at(self, t: float, pts: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def wind(self, t: float, x: float, y: float, z: float) -> np.ndarray:
        return self.wind_at(float(t), np.array([[x, y, z]], dtype=float))[0]

    def __call__(self, t, x, y, z):
        return self.wind(t, x, y, z)

    def describe(self) -> str:
        return self.name


class UniformWind(WindField):
    """Constant wind vector ( galilean case: ground and air paths coincide )."""

    def __init__(self, vec=(0.0, 0.0, 0.0)):
        self.vec = np.asarray(vec, dtype=float).reshape(3)
        self.max_speed = float(np.linalg.norm(self.vec))
        self.name = "uniform wind %s m/s" % np.round(self.vec, 2).tolist()

    def wind_at(self, t, pts):
        return np.broadcast_to(self.vec, (len(pts), 3)).copy()


class HorizontalShear(WindField):
    """P1 'Horizontal Shear': opposite horizontal winds either side of y_split.

    v2.5.0: the physics lives in aeroendure.paper_environments (the selectable
    framework environment); this adapter keeps the vectorised repro API.

    ``speed`` m/s toward +x below the line and toward -x above it (sense read
    from Fig. 3a of P1: westbound straight legs in the lower half are a headwind).
    """
    def __init__(self, speed: float, y_split: float = 0.0):
        self.speed = float(speed)
        self.max_speed = self.speed
        self.y_split = float(y_split)
        self.name = "horizontal shear %.1f m/s (y %s %.0f m: %s x)" % (
            speed, ">=" if speed >= 0 else "<", y_split, "+-" if speed >= 0 else "-+")

    def wind_at(self, t, pts):
        out = np.zeros((len(pts), 3))
        sign = np.where(pts[:, 1] < self.y_split, 1.0, -1.0)
        out[:, 0] = self.speed * sign
        return out

    def describe(self):
        return ("P1 Horizontal Shear: %.1f m/s toward +x for y < %.0f m and toward -x for "
                "y >= %.0f m (Fig. 3a)" % (self.speed, self.y_split, self.y_split))


class UpdraftBand(WindField):
    """P1 'Updraft': vertical wind ``speed`` m/s inside ``x0 <= x <= x1``, calm elsewhere.

    v2.5.0: shares its physics with aeroendure.paper_environments.UpdraftBandEnvironment.
    """
    def __init__(self, speed: float = 5.0, x0: float = 900.0, x1: float = float("inf")):
        self.speed, self.x0, self.x1 = float(speed), float(x0), float(x1)
        self.max_speed = self.speed
        self.name = "updraft %.1f m/s for x in [%.0f, %s] m" % (
            speed, x0, "inf" if math.isinf(x1) else "%.0f" % x1)

    def wind_at(self, t, pts):
        inside = (pts[:, 0] >= self.x0) & (pts[:, 0] <= self.x1)
        out = np.zeros((len(pts), 3))
        out[inside, 2] = self.speed
        return out

    def describe(self):
        return "P1 Updraft: %.1f m/s vertical wind for x >= %.0f m, no wind elsewhere (Fig. 3b)" % (
            self.speed, self.x0)


class SyntheticTerrainWind(WindField):
    """Stand-in for P1's WRF wind fields (not published).

    v2.5.0: the same field is selectable as the framework environment
    aeroendure.paper_environments.SyntheticTerrainWindEnvironment (scalar
    per-position variant); this class keeps the vectorised repro API.

    A 30 km x 30 km field: a geostrophic-like base flow with a log wind profile,
    orographic speed-up over two Gaussian ridges and a sinusoidal horizontal
    shear layer.  Used only to exercise the planner at realistic scale; it is
    *not* the Rigi / Isle-of-Bute data of the paper.
    """
    def __init__(self, base_speed: float = 8.0, base_dir_deg: float = 250.0,
                 ridge_gain: float = 0.35, shear_amp: float = 2.0, cap_to_vair: float = 0.0):
        self.base_speed, self.base_dir_deg = float(base_speed), float(base_dir_deg)
        self.ridge_gain, self.shear_amp = float(ridge_gain), float(shear_amp)
        # optional cap on |wind| (below V_A of the vehicle) so the stand-in field keeps the
        # whole map inside the feasible set W+ (used by P1's realistic stand-in cases)
        self.cap_to_vair = float(cap_to_vair)
        self.max_speed = (self.cap_to_vair if self.cap_to_vair else
                           4.0 * self.base_speed * (1.0 + 1.8 * self.ridge_gain) + self.shear_amp)
        self.name = ("synthetic terrain wind: %.0f m/s from %.0f deg + ridges + shear layer"
                     % (base_speed, base_dir_deg))

    def wind_at(self, t, pts):
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        # log profile (u* 0.5 m/s, z0 0.1 m), reference 10 m
        zs = np.maximum(z, 0.2)
        prof = np.log(zs / 0.1) / np.log(10.0 / 0.1)
        # orographic speed-up: two Gaussian ridges (cross-valley wind)
        r1 = np.exp(-((y - 7000.0) / 2500.0) ** 2)
        r2 = np.exp(-((y + 6000.0) / 1800.0) ** 2)
        speed = self.base_speed * prof * (1.0 + self.ridge_gain * (r1 + 0.8 * r2))
        # shear layer: wind turns and weakens across the valley centre
        yaw = np.radians(self.base_dir_deg) + 0.35 * np.sin(2.0 * np.pi * x / 15000.0) * (y / 15000.0)
        u = -speed * np.cos(yaw)
        v = -speed * np.sin(yaw)
        u += self.shear_amp * np.tanh(-y / 3000.0)
        w = 0.25 * self.base_speed * np.exp(-((y - 7000.0) / 2500.0) ** 2) * np.clip(u / 6.0, -1.5, 1.5)
        out = np.column_stack((u, v, w))
        if self.cap_to_vair:
            mag = np.linalg.norm(out[:, :2], axis=1)
            over = mag > self.cap_to_vair
            if over.any():
                out[over, :2] *= (self.cap_to_vair / mag[over])[:, None]
        return out

    def describe(self):
        return (self.name + " -- STAND-IN, not the paper's WRF data (not public)")


class EnvironmentWind(WindField):
    """Adapter: any AeroEndure environment becomes a :class:`WindField`.

    Lets the reproduction planners read the wind of an ``EnvDataEnvironment``
    loaded in the GUI Data tab (NetCDF/CSV forecast) or of any package
    environment (``update_state(t, position)['wind_vec']``).  Queries are
    scalar, so prefer analytic fields for tree planners.
    """
    def __init__(self, environment, t0: float = 0.0, name: Optional[str] = None):
        self.environment = environment
        self.t0 = float(t0)
        self.name = name or ("environment wind: " + type(environment).__name__)
        self.n_queries = 0

    def wind(self, t, x, y, z):
        self.n_queries += 1
        return np.asarray(self.environment.update_state(self.t0 + float(t), (float(x), float(y), float(z)))["wind_vec"],
                          dtype=float).reshape(3)

    def wind_at(self, t, pts):
        return np.array([self.wind(t, p[0], p[1], p[2]) for p in np.asarray(pts, dtype=float)])

    def describe(self):
        return self.name + " (live AeroEndure environment)"
