# -*- coding: utf-8 -*-
"""
Dubins car / Dubins-airplane local planner used by the paper reproductions
==========================================================================
Pure-Python/numpy implementation (no OMPL dependency) of

* the six 2-D Dubins words (LSL, RSR, LSR, RSL, LRL, RLR) between two planar
  configurations (x, y, psi) with minimum turning radius ``rho``;
* the "medium-altitude" 3-D extension (altitude distributed linearly along
  the 2-D path) and a "short-case" climbing helix when the altitude change
  cannot be flown within the 2-D path length (the helix has an integer number
  of loops whose radius is chosen so the total length equals |dz|/tan(gamma_max));
* an air-relative variant (altitude change produced by a constant
  air-relative flight-path angle plus the vertical wind along the path).

A path segment is a tuple ``(kind, length, radius)`` with kind "L" / "S" / "R".
Lengths in metres, angles in radians.  Used by ``paper_p1``.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

TWO_PI = 2.0 * math.pi
Seg = Tuple[str, float, float]


def mod2pi(theta: float) -> float:
    """Map an angle to [0, 2*pi)."""
    return float(theta - TWO_PI * math.floor(theta / TWO_PI))


# ----------------------------------------------------------------
# the six words (radius-normalised units)
# ----------------------------------------------------------------
def _word_lsl(a, b, d):
    tmp0 = d + math.sin(a) - math.sin(b)
    p_sq = 2.0 + d * d - 2.0 * math.cos(a - b) + 2.0 * d * (math.sin(a) - math.sin(b))
    if p_sq < 0.0:
        return None
    tmp1 = math.atan2(math.cos(b) - math.cos(a), tmp0)
    return [((mod2pi(-a + tmp1), math.sqrt(p_sq), mod2pi(b - tmp1)), ("L", "S", "L"))]


def _word_rsr(a, b, d):
    tmp0 = d - math.sin(a) + math.sin(b)
    p_sq = 2.0 + d * d - 2.0 * math.cos(a - b) + 2.0 * d * (math.sin(b) - math.sin(a))
    if p_sq < 0.0:
        return None
    tmp1 = math.atan2(math.cos(a) - math.cos(b), tmp0)
    return [((mod2pi(a - tmp1), math.sqrt(p_sq), mod2pi(-b + tmp1)), ("R", "S", "R"))]


def _word_lsr(a, b, d):
    # internal tangent between the start LEFT circle and the goal RIGHT circle
    vx, vy = d + math.sin(a) + math.sin(b), -(math.cos(a) + math.cos(b))
    p_sq = vx * vx + vy * vy - 4.0
    if p_sq < 0.0:
        return None
    p = math.sqrt(p_sq)
    u = math.atan2(vy, vx) + math.atan2(2.0, p)
    return [((mod2pi(u - a), p, mod2pi(u - b)), ("L", "S", "R"))]


def _word_rsl(a, b, d):
    # internal tangent between the start RIGHT circle and the goal LEFT circle
    vx, vy = d - math.sin(a) - math.sin(b), math.cos(a) + math.cos(b)
    p_sq = vx * vx + vy * vy - 4.0
    if p_sq < 0.0:
        return None
    p = math.sqrt(p_sq)
    u = math.atan2(vy, vx) - math.atan2(2.0, p)
    return [((mod2pi(a - u), p, mod2pi(b - u)), ("R", "S", "L"))]


def _ccc_centres(a, b, d, left):
    """(psi, gamma) of the two end turning circles; None if > 4 radii apart."""
    if left:
        vx, vy = d - math.sin(b) + math.sin(a), math.cos(b) - math.cos(a)
    else:
        vx, vy = d + math.sin(b) - math.sin(a), math.cos(a) - math.cos(b)
    lc = math.hypot(vx, vy)
    if lc > 4.0 - 1e-12:
        return None
    h = math.sqrt(max(4.0 - lc * lc / 4.0, 0.0))
    return math.atan2(vy, vx), math.atan2(h, lc / 2.0)


def _word_lrl(a, b, d):
    geo = _ccc_centres(a, b, d, left=True)
    if geo is None:
        return None
    psi, gamma = geo
    out = []
    for sgn in (1.0, -1.0):                       # middle circle on either side
        u1 = psi + sgn * gamma
        u2 = psi + math.pi - sgn * gamma
        out.append(((mod2pi(u1 + math.pi / 2 - a), mod2pi(u1 - u2), mod2pi(b - u2 - math.pi / 2)),
                    ("L", "R", "L")))
    return out


def _word_rlr(a, b, d):
    geo = _ccc_centres(a, b, d, left=False)
    if geo is None:
        return None
    psi, gamma = geo
    out = []
    for sgn in (1.0, -1.0):
        u1 = psi + sgn * gamma
        u2 = psi + math.pi - sgn * gamma
        out.append(((mod2pi(a - u1 + math.pi / 2), mod2pi(u2 - u1), mod2pi(u2 - math.pi / 2 - b)),
                    ("R", "L", "R")))
    return out


_WORDS = (_word_lsl, _word_rsr, _word_lsr, _word_rsl, _word_lrl, _word_rlr)


def dubins_words(q1: Sequence[float], q2: Sequence[float], rho: float) -> List[Tuple[List[Seg], float]]:
    """All valid Dubins words from q1=(x,y,psi) to q2, shortest first."""
    dx, dy = q2[0] - q1[0], q2[1] - q1[1]
    d = math.hypot(dx, dy) / rho
    theta = math.atan2(dy, dx)
    alpha = mod2pi(q1[2] - theta)
    beta = mod2pi(q2[2] - theta)
    out = []
    for word in _WORDS:
        res = word(alpha, beta, d)
        if res is None:
            continue
        for (t, p, q), kinds in res:
            segs = [(kinds[0], t * rho, rho), (kinds[1], p * rho, rho), (kinds[2], q * rho, rho)]
            segs = [s for s in segs if s[1] > 1e-9]
            out.append((segs, (t + p + q) * rho))
    out.sort(key=lambda s: s[1])
    return out


def dubins_path(q1, q2, rho: float) -> Optional[List[Seg]]:
    """Shortest 2-D Dubins path as [(kind, length_m, radius)] or None."""
    words = dubins_words(q1, q2, rho)
    return words[0][0] if words else None


def _first_turn(segs) -> str:
    """Turn direction of the first arc of a path ("L" when there is none)."""
    return segs[0][0] if segs and segs[0][0] in ("L", "R") else "L"


def path_length(segs) -> float:
    return float(sum(s[1] for s in segs))


def end_config(q0, segs) -> Tuple[float, float, float]:
    """Configuration (x, y, psi) reached after walking ``segs``."""
    x, y, th = q0
    for kind, length, radius in segs:
        if kind == "S":
            x += length * math.cos(th)
            y += length * math.sin(th)
        else:
            sgn = 1.0 if kind == "L" else -1.0
            dth = sgn * length / radius
            cx, cy = x - sgn * radius * math.sin(th), y + sgn * radius * math.cos(th)
            x = cx + sgn * radius * math.sin(th + dth)
            y = cy - sgn * radius * math.cos(th + dth)
            th += dth
    return x, y, th


def truncate(segs, total: float) -> List[Seg]:
    """First ``total`` metres of a path."""
    out = []
    for seg in segs:
        if total <= 1e-9:
            break
        take = min(seg[1], total)
        out.append((seg[0], take, seg[2]))
        total -= take
    return out


def sample(segs, q0, ds: float, max_len: Optional[float] = None, shift: float = 0.0):
    """Sample a Dubins path at arc-length spacing ``ds``.

    Returns (x, y, psi, s, step): the state at s = min(shift + k*ds, L) and the
    length ``step[k]`` of the path interval that ends at sample k, so
    ``sum(step)`` equals the path length L.  shift = 0 is the Euler-forward grid
    (left end-points, first sample at the start state); shift = ds gives the
    right end-points of the fixed-length segments (first sample one step after
    the start, last sample at the end state); shift = ds/2 is the midpoint rule.
    ``max_len`` truncates the path.  None if empty.
    """
    total = path_length(segs)
    if max_len is not None:
        total = min(total, max_len)
    n = int(math.ceil(total / ds - 1e-9))
    if n <= 0 or n > 200000:
        return None
    s = np.minimum(shift + np.arange(n) * ds, total)
    step = np.diff(np.concatenate(([0.0], s)))
    x = np.empty(n)
    y = np.empty(n)
    th = np.empty(n)
    cx, cy, cth = q0
    s0 = 0.0
    for kind, length, radius in segs:
        if s0 >= total - 1e-9:
            break
        mask = (s >= s0 - 1e-9) & (s < s0 + length - 1e-9)
        if s0 + length >= total - 1e-9:
            mask |= s >= total - 1e-9                # the end-state sample
        if mask.any():
            loc = s[mask] - s0
            if kind == "S":
                x[mask] = cx + loc * math.cos(cth)
                y[mask] = cy + loc * math.sin(cth)
                th[mask] = cth
            else:
                sgn = 1.0 if kind == "L" else -1.0
                x[mask] = cx - sgn * radius * math.sin(cth) + sgn * radius * np.sin(cth + sgn * loc / radius)
                y[mask] = cy + sgn * radius * math.cos(cth) - sgn * radius * np.cos(cth + sgn * loc / radius)
                th[mask] = cth + sgn * loc / radius
        cx, cy, cth = end_config((cx, cy, cth), [(kind, length, radius)], )
        s0 += length
    return x, y, th, s, step


# ----------------------------------------------------------------
# 3-D extensions
# ----------------------------------------------------------------
def airplane_path(q1, q2, rho: float, gamma_max: float, helix_side: str = "auto"):
    """Ground-relative 3-D path from q1=(x,y,z,psi) to q2.

    Returns ``(segs, length, gamma)``: the 2-D Dubins path, its ground length
    and the constant path angle (altitude linear in arc length).  When the
    2-D path is too short for the altitude change (short case) a helix with
    an integer number of loops is prepended; its radius is chosen so that the
    total ground length equals |dz| / tan(gamma_max) (steepest allowed slope).
    None when the 2-D Dubins problem has no solution.
    """
    segs = dubins_path((q1[0], q1[1], q1[3]), (q2[0], q2[1], q2[3]), rho)
    if segs is None:
        return None
    l2 = path_length(segs)
    dz = q2[2] - q1[2]
    need = abs(dz) / math.tan(gamma_max)
    if need <= l2 + 1e-9 or abs(dz) < 1e-9:
        return segs, l2, math.atan2(dz, l2)
    extra = need - l2
    n_loops = max(1, int(extra // (TWO_PI * rho)))
    radius = extra / (TWO_PI * n_loops)
    side = helix_side if helix_side in ("L", "R") else _first_turn(segs)
    helix = [(side, extra, radius)]
    return helix + segs, need, math.atan2(dz, need)


def air_path(q1, q2, rho: float, gamma_max_air: float, v_air: float,
             wz_fn=None, ds: float = 25.0):
    """Air-relative 3-D path (no horizontal wind assumed).

    The aircraft flies the 2-D Dubins path in the air mass with a constant
    air-relative path angle ``gamma_a``; the altitude change over the path is
    ``(v_air sin(gamma_a) + mean vertical wind) * t``.  ``wz_fn(x, y, z)`` gives
    the vertical wind (vectorised).  If no angle satisfies the endpoint, loops
    are prepended (as in :func:`airplane_path`) until the limiting angle
    (+-gamma_max_air) can be held.  Returns ``(segs, length, gamma_a)`` or None.
    """
    segs = dubins_path((q1[0], q1[1], q1[3]), (q2[0], q2[1], q2[3]), rho)
    if segs is None:
        return None
    dz = q2[2] - q1[2]

    def mean_wz(path, length):
        if wz_fn is None:
            return 0.0
        smp = sample(path, (q1[0], q1[1], q1[3]), ds)
        if smp is None:
            return 0.0
        x, y, _, s, step = smp
        z = q1[2] + dz * s / length
        return float(np.sum(wz_fn(x, y, z) * step) / max(length, 1e-9))

    def solve(length, wz):
        """Air-relative path angle with sin(ga) = (dz/L) cos(ga) - wz / v_air."""
        c, w = dz / length, wz / v_air
        big_r = math.hypot(1.0, c)
        phi = math.atan2(c, 1.0)                     # sin(ga) - c cos(ga) = R sin(ga - phi)
        arg = -w / big_r
        if abs(arg) > 1.0:
            return None
        base = math.asin(arg)
        cands = sorted((math.atan2(math.sin(phi + base), math.cos(phi + base)),
                       math.atan2(math.sin(phi + math.pi - base), math.cos(phi + math.pi - base))),
                       key=abs)
        ga = cands[0]
        return ga if abs(ga) <= gamma_max_air + 1e-9 else None

    l2 = path_length(segs)
    if l2 > 1e-9:
        ga = solve(l2, mean_wz(segs, l2))
    else:
        ga = 0.0 if abs(dz) < 1e-9 else None
    if ga is not None:
        return segs, l2, ga
    wz_start = 0.0 if wz_fn is None else float(wz_fn(np.array([q1[0]]), np.array([q1[1]]), np.array([q1[2]]))[0])
    # horizontal length needed when the limiting air-relative angle is held
    sign = 1.0 if (dz - mean_wz(segs, l2) * l2 / v_air) >= 0.0 else -1.0
    g_star = sign * gamma_max_air
    denom = v_air * math.sin(g_star) + wz_start
    if abs(denom) < 1e-6:
        return None
    length = dz * v_air * math.cos(g_star) / denom
    extra = length - l2
    if extra <= 1e-6:
        return None
    n_loops = max(1, int(extra // (TWO_PI * rho)))
    radius = extra / (TWO_PI * n_loops)
    path = [(_first_turn(segs), extra, radius)] + segs
    ga = solve(length, mean_wz(path, length))
    if ga is None:
        return None
    return path, length, ga
