# -*- coding: utf-8 -*-
"""
Reproduction of P2 -- "Evaluation of Light Electric Flying-Wing Unmanned Aerial
System Energy Consumption During Holding Maneuver" (Kierzkowski, Dziewonski,
Kaliszuk, Kucharski; Energies 2025, 18, 1300; doi 10.3390/en18051300).

What is re-implemented from the paper
-------------------------------------
* holding geometry and times (Eqs. 22-25), energies (Eqs. 26-28) and Table 4;
* flight-test reference values (Tables 7/9 mean powers) and Eqs. 29-31 /
  Table 10 (theory vs measured energy for a 300 s hold);
* battery sizing arithmetic (Eqs. 32-34 with the paper's own numbers);
* the drag-based analytical model of Section 3 (Eqs. 1-21): level flight and
  steady coordinated level turn, quadratic drag with a user-supplied airfoil
  polar (CSV) or the paper's calibrated Table 3 drag forces;
* numerical flags for every inconsistency found in the paper (see
  ``consistency_checks``).

What is *not* reproducible
--------------------------
The flight-test measurements themselves (Tables 5-9 raw data, wind conditions)
are measurements of specific flights; they are listed as reference values only.
The airfoil polars of MH45 / S1045 at the flight Reynolds numbers are shown
only graphically in the paper (Figs. 12-13), so the spanwise drag model runs in
a "calibrated" mode (paper Table 3 drag forces) by default; a polar CSV can be
supplied to run the full model.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from aeroendure.repro.common import (Comparison, ReproResult, Table, finish,
                                     STATUS_EXACT, STATUS_MODEL, STATUS_REFERENCE, STATUS_STANDIN)

PAPER = ("P2 Kierzkowski, Dziewonski, Kaliszuk, Kucharski (2025). Evaluation of Light Electric "
         "Flying-Wing Unmanned Aerial System Energy Consumption During Holding Maneuver, "
         "Energies 18(5), 1300")

# Section 3 model parameters (Tables 2-3)
VEHICLE = {"m": 0.454, "S": 0.079, "V_turn": 13.0, "V_straight": 16.0,
           "alpha_cruise": 4.50, "alpha_turn": 7.50, "bank": 24.71,
           "rho": 1.225, "g": 9.81}

# Table 3 (theoretical): steady turn / levelled cruise
TABLE3 = {"turn": {"TAS": 13.0, "n": 1.5, "drag": 2.07, "thrust_gf": 210.68},
          "cruise": {"TAS": 16.0, "n": 1.0, "drag": 1.33, "thrust_gf": 135.92}}

# holding geometry (Eqs. 22-25) and the paper's own power rates (Table 4)
HOLDING = {"r": 30.0, "span": 250.0, "t_hold": 300.0,
           "P_circle": 28.46, "P_figure8": 16.30}

# flight-test reference values (Tables 7 / 9): measured powers [W]
FLIGHT = {"circle_sets": [29.84, 42.21, 39.99], "figure8_sets": [19.99, 21.05, 22.35],
          "battery_Wh": 11.1, "battery_Ws": 39960.0, "battery_mass_g": 70.0,
          "specific_energy_Wh_kg": 175.0}

# Table 10 as printed
TABLE10 = {"circle": {"theory_Ws": 8538.0, "measured_Ws": 11205.0, "rate_theory": 28.46, "rate_measured": 37.35},
           "figure8": {"theory_Ws": 4890.0, "measured_Ws": 6339.0, "rate_theory": 16.30, "rate_measured": 21.13}}


# ---------------------------------------------------------------- geometry
def circular_path_length(r: float) -> float:
    """Eq. 22: one round of the circular holding pattern."""
    return 2.0 * math.pi * r


def figure8_path_length(r: float, span: float) -> float:
    """Eq. 23: one round of the figure-eight holding pattern."""
    return circular_path_length(r) + 2.0 * math.sqrt(span ** 2 + 2.0 * r ** 2)


def holding_times(r: float, span: float, v_turn: float, v_straight: float) -> Dict[str, float]:
    """Eqs. 24-25: time per round of each pattern.

    The paper divides the circular part by the turning TAS (13 m/s) and the
    straight crossings by the cruise TAS (16 m/s).
    """
    t_circle = circular_path_length(r) / v_turn
    t_fig8 = t_circle + 2.0 * math.sqrt(span ** 2 + 2.0 * r ** 2) / v_straight
    return {"circle_round_s": t_circle, "figure8_round_s": t_fig8}


# ---------------------------------------------------------------- analytical model
def turn_metrics(v: float, n: float, g: float = 9.81):
    """Eqs. 12-14: bank angle, turn radius and heading rate of a steady level turn."""
    phi = math.acos(1.0 / n)
    r = v ** 2 / (g * math.sqrt(n ** 2 - 1.0))
    psi_rate = g * math.sqrt(n ** 2 - 1.0) / v
    return {"bank_deg": math.degrees(phi), "radius_m": r, "psi_rate_rad_s": psi_rate}


def steady_turn_thrust(m: float, v: float, drag: float, n: float, g: float = 9.81):
    """Eqs. 9-11: thrust of a steady coordinated level turn from the drag force."""
    w = m * g
    lift = n * w
    return {"drag_N": drag, "thrust_N": drag, "lift_N": lift, "load_n": n}


def power_from_thrust(thrust_N: float, v: float):
    """P = T * V (mechanical power of the thrust)."""
    return thrust_N * v


def load_airfoil_polar(path: str) -> Dict[str, np.ndarray]:
    """Load a user airfoil polar CSV with columns alpha_deg, CL, CD."""
    data = np.genfromtxt(path, delimiter=",", names=True)
    return {"alpha": np.asarray(data["alpha_deg"], float),
            "CL": np.asarray(data["CL"], float), "CD": np.asarray(data["CD"], float)}


def spanwise_drag(m: float, S: float, b: float, polar: Dict[str, np.ndarray],
                  alpha_cruise: float, v: float, rho: float = 1.225, e_osp: float = 0.85):
    """Eqs. 5-6, 18-21 with a linear-taper wing and a tabulated section polar.

    Returns CL, CD, drag force and thrust for a wing-only estimate.  The paper's
    spanwise integral needs the actual PADA planform (not published); this runs the
    same equations on a representative tapered planform and is labelled MODEL.
    """
    k_sec = np.polyfit(polar["alpha"], polar["CL"], 1)          # CL(alpha) linear fit
    cd_of_cl = np.polyfit(polar["CL"] ** 2, polar["CD"], 1)      # CD = CD0 + k_sec CL^2
    root, tip = 0.20, 0.06                                      # representative chord [m]
    ys = np.linspace(0.0, b / 2.0, 60)
    chord = root + (tip - root) * ys / (b / 2.0)
    cl_y = k_sec[0] * alpha_cruise + k_sec[1]
    ar = b ** 2 / S
    k_ind = 1.0 / (math.pi * ar * e_osp)
    cl = (2.0 / S) * np.trapezoid(cl_y * chord, ys) if hasattr(np, "trapezoid") else \
        (2.0 / S) * np.trapz(cl_y * chord, ys)
    cd = cd_of_cl[1] + cd_of_cl[0] * cl ** 2 + k_ind * cl ** 2
    q = 0.5 * rho * v ** 2
    drag = q * S * cd
    lift = q * S * cl
    return {"CL": float(cl), "CD": float(cd), "drag_N": float(drag), "lift_N": float(lift),
            "thrust_N": float(drag), "power_W": float(drag * v)}


# ---------------------------------------------------------------- experiments
def holding_table(v_turn: Optional[float] = None, v_straight: Optional[float] = None,
                   r: Optional[float] = None, span: Optional[float] = None,
                   t_hold: Optional[float] = None, p_circle: Optional[float] = None,
                   p_figure8: Optional[float] = None,
                   progress: Optional[Callable] = None, cancel: Optional[Callable] = None) -> ReproResult:
    """Eqs. 22-28 and Table 4: geometry, times, energies of the two holding patterns."""
    t0 = time.perf_counter()
    h = dict(HOLDING)
    if r is not None:
        h["r"] = float(r)
    if span is not None:
        h["span"] = float(span)
    if t_hold is not None:
        h["t_hold"] = float(t_hold)
    v_turn = VEHICLE["V_turn"] if v_turn is None else float(v_turn)
    v_straight = VEHICLE["V_straight"] if v_straight is None else float(v_straight)
    p_circle = h["P_circle"] if p_circle is None else float(p_circle)
    p_figure8 = h["P_figure8"] if p_figure8 is None else float(p_figure8)

    l_circle, l_fig8 = circular_path_length(h["r"]), figure8_path_length(h["r"], h["span"])
    times = holding_times(h["r"], h["span"], v_turn, v_straight)
    e_circle = p_circle * times["circle_round_s"]                     # Eq. 27
    e_fig8 = p_figure8 * times["figure8_round_s"]                    # Eq. 28
    n_rounds_circle = h["t_hold"] / times["circle_round_s"]
    n_rounds_fig8 = h["t_hold"] / times["figure8_round_s"]
    e_hold_circle = p_circle * h["t_hold"]
    e_hold_fig8 = p_figure8 * h["t_hold"]

    paper = {"l_circle": 188.40, "l_fig8": 702.60, "t_circle": 14.49, "t_fig8": 46.63,
             "e_circle": 412.39, "e_fig8": 760.07, "e_hold_circle": 8538.0, "e_hold_fig8": 4890.0}
    comps = [
        _cmp("circular path length (Eq. 22)", paper["l_circle"], l_circle, "m", STATUS_EXACT),
        _cmp("figure-eight path length (Eq. 23)", paper["l_fig8"], l_fig8, "m", STATUS_EXACT,
             "paper prints 702.60 m; Eq. 23 with r = 30 m, s = 250 m gives 695.55 m "
             "(702.60 would need s = 252.5 m) -- flagged in consistency_checks"),
        _cmp("circular round time (Eq. 24)", paper["t_circle"], times["circle_round_s"], "s", STATUS_EXACT),
        _cmp("figure-eight round time (Eq. 25)", paper["t_fig8"], times["figure8_round_s"], "s", STATUS_EXACT),
        _cmp("circular round energy (Eq. 27)", paper["e_circle"], e_circle, "Ws", STATUS_EXACT),
        _cmp("figure-eight round energy (Eq. 28)", paper["e_fig8"], e_fig8, "Ws", STATUS_EXACT),
        _cmp("circular holding energy, 300 s", paper["e_hold_circle"], e_hold_circle, "Ws", STATUS_EXACT),
        _cmp("figure-eight holding energy, 300 s", paper["e_hold_fig8"], e_hold_fig8, "Ws", STATUS_EXACT),
    ]
    rows = [
        ["circular", _fmt(l_circle), _fmt(times["circle_round_s"]), _fmt(e_circle),
         _fmt(n_rounds_circle), _fmt(e_hold_circle), _fmt(p_circle)],
        ["figure-eight", _fmt(l_fig8), _fmt(times["figure8_round_s"]), _fmt(e_fig8),
         _fmt(n_rounds_fig8), _fmt(e_hold_fig8), _fmt(p_figure8)],
    ]
    table = Table("Table 4 -- holding patterns (obtained)", 
                  ["pattern", "path m / round", "time s / round", "energy Ws / round",
                   "rounds in 300 s", "energy Ws / 300 s", "rate W"],
                  rows, note="Eqs. 22-28 with the paper's own power rates; the rate column "
                             "reproduces Table 4's 28.46 W / 16.30 W by construction.")
    res = ReproResult("P2", "p2_holding_table", "P2 Table 4 -- holding geometry, times and energies",
                      {"r": h["r"], "span": h["span"], "v_turn": v_turn, "v_straight": v_straight,
                       "t_hold": h["t_hold"], "p_circle": p_circle, "p_figure8": p_figure8},
                      {"n_rows": len(rows)}, comps, [table], [],
                      ["Flight-test data (Tables 5-9) are measurements of specific flights and are "
                       "not generated here; they enter only as reference values.",
                       "The paper divides the circular part of Eq. 25 by 13 m/s and the straight "
                       "crossings by 16 m/s (mixed speeds in one equation)."])
    return finish(res, t0)


def flight_reference(progress: Optional[Callable] = None, cancel: Optional[Callable] = None) -> ReproResult:
    """Eqs. 29-31 + Table 10: measured energies for a 300 s hold and theory-vs-flight ratios.

    The measured mean powers are reference values (means of the three flight sets
    of Tables 7/9); everything else is arithmetic on them.
    """
    t0 = time.perf_counter()
    f = dict(FLIGHT)
    p_circle = float(np.mean(f["circle_sets"]))                    # 37.35 W
    p_fig8 = float(np.mean(f["figure8_sets"]))                     # 21.13 W
    e_circle = p_circle * HOLDING["t_hold"]                        # Eq. 30
    e_fig8 = p_fig8 * HOLDING["t_hold"]                            # Eq. 31
    pct_circle = 100.0 * e_circle / TABLE10["circle"]["theory_Ws"]
    pct_fig8 = 100.0 * e_fig8 / TABLE10["figure8"]["theory_Ws"]
    less = 100.0 * (1.0 - e_fig8 / e_circle)

    comps = [
        _cmp("mean measured power, circular (Table 7)", 37.35, p_circle, "W", STATUS_REFERENCE,
             "mean of the three measured sets 29.84 / 42.21 / 39.99 W"),
        _cmp("mean measured power, figure-eight (Table 9)", 21.13, p_fig8, "W", STATUS_REFERENCE,
             "mean of the three measured sets 19.99 / 21.05 / 22.35 W"),
        _cmp("measured energy of a 300 s circular hold (Eq. 30)", 11205.0, e_circle, "Ws", STATUS_EXACT),
        _cmp("measured energy of a 300 s figure-eight hold (Eq. 31)", 6339.0, e_fig8, "Ws", STATUS_EXACT),
        _cmp("measured / theoretical energy, circular (Table 10)", 131.24, pct_circle, "%", STATUS_EXACT),
        _cmp("measured / theoretical energy, figure-eight (Table 10)", 129.63, pct_fig8, "%", STATUS_EXACT),
        _cmp("figure-eight energy saving vs circular (text: 'approx. 24 %')", 24.0, less, "%", STATUS_EXACT,
             "6339 / 11205 = 43.4 % less; the text's '24 %' does not follow from the tables -- "
             "flagged in consistency_checks"),
    ]
    rows = [["circular", _fmt(p_circle), _fmt(e_circle), "8538.0", _fmt(pct_circle),
             _fmt(TABLE10["circle"]["theory_Ws"])],
            ["figure-eight", _fmt(p_fig8), _fmt(e_fig8), "4890.0", _fmt(pct_fig8),
             _fmt(TABLE10["figure8"]["theory_Ws"])]]
    table = Table("Table 10 -- theory vs flight test (300 s hold)",
                  ["pattern", "measured rate W", "measured energy Ws", "theory energy Ws",
                   "measured/theory %", "theory Ws (Table 4)"],
                  rows, note="Measured rates are reference values; the energies, ratios and "
                             "percentages are arithmetic on them (Eqs. 29-31).")
    res = ReproResult("P2", "p2_flight_reference", "P2 Table 10 -- theory vs flight-test energy",
                      {"circle_sets": f["circle_sets"], "figure8_sets": f["figure8_sets"],
                       "t_hold": HOLDING["t_hold"]},
                      {"n_rows": len(rows)}, comps, [table], [],
                      ["Flight-test powers are REFERENCE values (measurements), not generated."])
    return finish(res, t0)


def battery_sizing(progress: Optional[Callable] = None, cancel: Optional[Callable] = None) -> ReproResult:
    """Eqs. 32-34 with the paper's own numbers: excess capacity and battery mass."""
    t0 = time.perf_counter()
    f = dict(FLIGHT)
    t_hold = HOLDING["t_hold"]
    e_circle_meas = TABLE10["circle"]["rate_measured"] * t_hold            # 11205 Ws
    e_fig8_meas = TABLE10["figure8"]["rate_measured"] * t_hold            # 6339 Ws
    excess_circle = 100.0 * f["battery_Ws"] / e_circle_meas
    excess_fig8 = 100.0 * f["battery_Ws"] / e_fig8_meas
    m_batt_circle = e_circle_meas / 3600.0 / f["specific_energy_Wh_kg"] * 1000.0
    m_batt_fig8 = e_fig8_meas / 3600.0 / f["specific_energy_Wh_kg"] * 1000.0

    comps = [
        _cmp("excess capacity, circular (Table 10 text: 256 %)", 256.0, excess_circle, "%", STATUS_EXACT,
             "39960 / 11205 = 356.6 %; the printed 256 % is not derivable from the paper's own "
             "numbers -- flagged in consistency_checks"),
        _cmp("excess capacity, figure-eight (text: 501 %)", 501.0, excess_fig8, "%", STATUS_EXACT,
             "39960 / 6339 = 630.6 %; printed 501 % -- flagged"),
        _cmp("battery mass for the 300 s circular hold (text: 10.06 g)", 10.06, m_batt_circle, "g",
             STATUS_EXACT, "E/3600/175 Wh/kg = %.2f g; the printed 10.06 g needs a specific energy "
             "of ~316 Wh/kg -- flagged" % m_batt_circle),
        _cmp("battery mass for the 300 s figure-eight hold (text: 11.79 g)", 11.79, m_batt_fig8, "g",
             STATUS_EXACT, "E/3600/175 Wh/kg = %.2f g; printed 11.79 g needs ~150 Wh/kg -- flagged"
             % m_batt_fig8),
    ]
    rows = [["circular", _fmt(e_circle_meas), _fmt(excess_circle), _fmt(m_batt_circle),
             _fmt(100.0 * m_batt_circle / f["battery_mass_g"])],
            ["figure-eight", _fmt(e_fig8_meas), _fmt(excess_fig8), _fmt(m_batt_fig8),
             _fmt(100.0 * m_batt_fig8 / f["battery_mass_g"])]]
    table = Table("Battery sizing (Eqs. 32-34 with the paper's measured rates)",
                  ["pattern", "energy for 300 s Ws", "pack excess %", "battery mass g (175 Wh/kg)",
                   "% of the 70 g pack"],
                  rows, note="Eq. 32's factor F_D/V_H and the specific thrust S_T of Eq. 33-34 are not "
                             "tabulated; the masses here are E / (175 Wh/kg) as the text states.")
    res = ReproResult("P2", "p2_battery", "P2 Eqs. 32-34 -- battery sizing arithmetic",
                      {"battery_Ws": f["battery_Ws"], "battery_mass_g": f["battery_mass_g"],
                       "specific_energy_Wh_kg": f["specific_energy_Wh_kg"]},
                      {"n_rows": len(rows)}, comps, [table], [],
                      ["Eq. 33's alpha (thrust-to-mass ratio) and Eq. 34's specific thrust are not "
                       "tabulated in the paper; only the mass arithmetic is reproduced."])
    return finish(res, t0)


def turn_model(polar: Optional[Dict[str, np.ndarray]] = None, n_load: float = 1.5,
                v_turn: Optional[float] = None, v_straight: Optional[float] = None,
                calibrated: bool = True, progress: Optional[Callable] = None,
                cancel: Optional[Callable] = None) -> ReproResult:
    """Eqs. 9-21: steady-turn metrics and required thrust/power of the PADA.

    ``calibrated`` (default) uses the paper's Table 3 drag forces; a user polar
    CSV switches to the spanwise-drag MODEL mode.
    """
    t0 = time.perf_counter()
    mdl = dict(VEHICLE)
    v_turn = mdl["V_turn"] if v_turn is None else float(v_turn)
    v_straight = mdl["V_straight"] if v_straight is None else float(v_straight)
    tm = turn_metrics(v_turn, n_load, mdl["g"])
    comps, rows = [], []
    note_flag = ("Table 2's bank 24.71 deg and the printed r = 30 m are inconsistent with "
                 "n = 1.5: Eq. 12 gives %.1f deg and Eq. 14 gives r = %.1f m -- flagged"
                 % (tm["bank_deg"], tm["radius_m"]))
    comps.append(_cmp("bank angle at n = 1.5 (Eq. 12; Table 2: 24.71 deg)", 24.71, tm["bank_deg"],
                      "deg", STATUS_MODEL, note_flag))
    comps.append(_cmp("turn radius at 13 m/s, n = 1.5 (Eq. 14; printed: 30 m)", 30.0, tm["radius_m"],
                      "m", STATUS_MODEL, note_flag))
    if calibrated:
        d_turn, d_cruise = TABLE3["turn"]["drag"], TABLE3["cruise"]["drag"]
        p_turn = power_from_thrust(d_turn, v_turn)
        p_cruise = power_from_thrust(d_cruise, v_straight)
        status, note = STATUS_MODEL, "drag forces are the paper's Table 3 values (calibrated mode)"
    else:
        # spanwise model with the user polar (MODEL of the paper's Eqs. 5-21)
        if polar is None:
            raise ValueError("turn_model(calibrated=False) needs a polar CSV via load_airfoil_polar()")
        b = 1.1                                    # PADA span estimated from S and AR
        st = spanwise_drag(mdl["m"], mdl["S"], b, polar, mdl["alpha_turn"], v_turn)
        sc = spanwise_drag(mdl["m"], mdl["S"], b, polar, mdl["alpha_cruise"], v_straight)
        d_turn, d_cruise = st["drag_N"], sc["drag_N"]
        p_turn, p_cruise = st["power_W"], sc["power_W"]
        status, note = STATUS_MODEL, "spanwise drag model on a representative planform with a user polar"
    comps.append(_cmp("turn drag force (Table 3: 2.07 N)", 2.07, d_turn, "N", status, note))
    comps.append(_cmp("cruise drag force (Table 3: 1.33 N)", 1.33, d_cruise, "N", status, note))
    comps.append(_cmp("turn thrust (Table 3: 210.68 gf)", 210.68, d_turn * 1000.0 / mdl["g"], "gf",
                     status, note + "; 2.07 N = 211.2 gf by Eq. 9 (thrust = drag)"))
    comps.append(_cmp("cruise thrust (Table 3: 135.92 gf)", 135.92, d_cruise * 1000.0 / mdl["g"], "gf",
                     status, note + "; 1.33 N = 135.7 gf by Eq. 9"))
    comps.append(_cmp("turn power P = T*V (Table 4 uses 28.46 W)", 28.46, p_turn, "W", status,
                     "T*V = 2.07 N x 13 m/s = 26.9 W; the paper's 28.46 W is not T*V of Table 3 -- flagged"))
    comps.append(_cmp("cruise power P = T*V (Table 4 uses 16.30 W)", 16.30, p_cruise, "W", status,
                     "T*V = 1.33 N x 16 m/s = 21.3 W; a loop average of 26.9/21.3 W cannot give "
                     "16.30 W -- flagged"))
    rows = [["steady turn (n = 1.5)", _fmt(v_turn), _fmt(tm["bank_deg"]), _fmt(tm["radius_m"]),
             _fmt(d_turn), _fmt(p_turn)],
            ["levelled cruise (n = 1.0)", _fmt(v_straight), "0.0", "--", _fmt(d_cruise), _fmt(p_cruise)]]
    table = Table("Steady turn / cruise model (Eqs. 9-21, %s mode)" % ("calibrated" if calibrated else "polar"),
                  ["case", "TAS m/s", "bank deg", "radius m", "drag N", "power W"],
                  rows, note="Calibrated mode: drag forces from the paper's Table 3. The paper's own "
                             "Tables 2-4 are internally inconsistent (bank/radius vs load factor, "
                             "T*V vs the power rates); see consistency_checks.")
    res = ReproResult("P2", "p2_turn_model", "P2 Section 3 -- steady turn and cruise model",
                      {"n_load": n_load, "v_turn": v_turn, "v_straight": v_straight,
                       "calibrated": calibrated, "polar": "user CSV" if polar else None},
                      {"n_rows": len(rows)}, comps, [table], [],
                      ["Airfoil polars (MH45 / S1045) are graphical in the paper (Figs. 12-13); "
                       "the calibrated mode uses the paper's Table 3 drag forces instead.",
                       "Engine-pod drag is 'added to the overall drag' in the paper with no value "
                       "given; it is inside the calibrated drag forces."])
    return finish(res, t0)


def consistency_checks(progress: Optional[Callable] = None, cancel: Optional[Callable] = None) -> ReproResult:
    """Numerical flags for the internal inconsistencies of P2 (all recomputed here)."""
    t0 = time.perf_counter()
    tm = turn_metrics(13.0, 1.5)
    l_fig8 = figure8_path_length(30.0, 250.0)
    p_turn = power_from_thrust(TABLE3["turn"]["drag"], 13.0)
    p_cruise = power_from_thrust(TABLE3["cruise"]["drag"], 16.0)
    p_circle_meas = float(np.mean(FLIGHT["circle_sets"]))
    p_fig8_meas = float(np.mean(FLIGHT["figure8_sets"]))
    e_circle_meas, e_fig8_meas = p_circle_meas * 300.0, p_fig8_meas * 300.0
    checks = [
        ("bank 24.71 deg (Table 2) vs Eq. 12 with n = 1.5 -> 48.19 deg",
         24.71, tm["bank_deg"], "deg", "Table 2's bank matches n = 1.095, not n = 1.5"),
        ("turn radius printed 30 m vs Eq. 14 (13 m/s, n = 1.5) -> 15.4 m",
         30.0, tm["radius_m"], "m", "r = 30 m at 13 m/s needs n = 1.095"),
        ("Eq. 23 path length printed 702.60 m vs r = 30, s = 250 -> 695.55 m",
         702.60, l_fig8, "m", "702.60 m needs s = 252.5 m"),
        ("circular power: Table 4 rate 28.46 W vs T*V = 2.07 N x 13 m/s -> 26.9 W",
         28.46, p_turn, "W", "the 28.46 W rate is ~5.8 % above T*V of Table 3"),
        ("figure-eight power: Table 4 rate 16.30 W vs loop average of T*V -> %.1f W" % _loop_average(),
         16.30, _loop_average(), "W",
         "T*V loop-average estimate = %.1f W (26.9 W on the arcs, 21.3 W on the crossings); "
         "16.30 W is ~32 %% below it" % _loop_average()),
        ("figure-eight saving: text 'approx. 24 %' vs 6339/11205 -> 43.4 % less",
         24.0, 100.0 * (1.0 - e_fig8_meas / e_circle_meas), "%", "the tables imply 43.4 % less"),
        ("excess capacity circular: printed 256 % vs 39960/11205 -> 356.6 %",
         256.0, 100.0 * 39960.0 / e_circle_meas, "%", "printed value not derivable"),
        ("excess capacity figure-eight: printed 501 % vs 39960/6339 -> 630.6 %",
         501.0, 100.0 * 39960.0 / e_fig8_meas, "%", "printed value not derivable"),
        ("battery mass circular: printed 10.06 g vs E/175 Wh/kg -> 17.79 g",
         10.06, e_circle_meas / 3600.0 / 175.0 * 1000.0, "g", "10.06 g needs ~316 Wh/kg"),
        ("battery mass figure-eight: printed 11.79 g vs E/175 Wh/kg -> 10.06 g",
         11.79, e_fig8_meas / 3600.0 / 175.0 * 1000.0, "g",
         "the two printed masses are also swapped relative to the pattern energies"),
        ("airfoil name: Figure 11 caption 'S1046' vs text 'S1045'",
         0.0, 0.0, "", "name inconsistency only; S1045 used in the code parameters"),
    ]
    comps = [Comparison(name, paper, obt, unit, STATUS_EXACT, note)
             for (name, paper, obt, unit, note) in checks[:10]]
    rows = [[c[0], _fmt(c[1]), _fmt(c[2]), c[3], c[4]] for c in checks]
    table = Table("Internal inconsistencies of P2 (recomputed)",
                  ["check", "paper value", "recomputed", "unit", "comment"],
                  rows, note="Every value above is recomputed from the paper's own equations and "
                             "tables; differences are flagged, not smoothed over.")
    res = ReproResult("P2", "p2_consistency", "P2 internal consistency checks",
                      {}, {"n_checks": len(checks)}, comps, [table], [],
                      ["These flags are the honest record of what does not add up in the paper's "
                       "own numbers (Tables 2-4, 10 and the battery-sizing text)."])
    return finish(res, t0)


def _loop_average() -> float:
    times = holding_times(30.0, 250.0, 13.0, 16.0)
    p_turn = power_from_thrust(TABLE3["turn"]["drag"], 13.0)
    p_cruise = power_from_thrust(TABLE3["cruise"]["drag"], 16.0)
    return (p_turn * times["circle_round_s"] + p_cruise * 2.0 * math.sqrt(250.0 ** 2 + 2.0 * 30.0 ** 2) / 16.0) \
        / times["figure8_round_s"]


def _fmt(v):
    if v is None:
        return "--"
    v = float(v)
    if math.isnan(v):
        return "--"
    if math.isinf(v):
        return "inf"
    return "%.1f" % v


def _cmp(name, paper, obtained, unit, status, note=""):
    return Comparison(name, paper, obtained, unit, status, note)


EXPERIMENTS = {
    "p2_holding_table": (holding_table, "Table 4 / Eqs. 22-28: holding geometry, times, energies"),
    "p2_flight_reference": (flight_reference, "Eqs. 29-31 / Table 10: measured energies (reference powers)"),
    "p2_battery": (battery_sizing, "Eqs. 32-34: battery sizing arithmetic"),
    "p2_turn_model": (turn_model, "Eqs. 9-21: steady turn / cruise model (calibrated)"),
    "p2_consistency": (consistency_checks, "Internal consistency flags of the paper's own numbers"),
}
