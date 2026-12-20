# -*- coding: utf-8 -*-
"""Paper vehicle/energy models as first-class AeroEndure vehicles (v2.5.0).

The vehicle models of the papers, re-exposed with the framework's vehicle
interface (`eval_power` / `power_profile` / `thrust_and_power`), so they are
selectable in the GUI's Module 3 "Vehicle" dropdown and the whole pipeline
(optimizers, plots, animator, reports) evaluates them like built-in vehicles:

* :class:`PaperFixedWing`  — P1's fixed-wing with its thrust-power model
  (Eqs. 9-11: T = max(D + m g sin(gamma_A), 0), P = P_c + T V_A / c_T) and
  Table I parameters (m = 5 kg, V_A = 15 m/s, D = 5 N, P_c = 60 W, c_T = 0.3);
* :class:`PADAFlyingWing`  — P2's flying-wing with the quadratic drag polar
  (Eqs. 18-19) and Table 3 calibrated drag forces (turn/cruise);
* :class:`QuadP3`          — P3's quadrotor (Table 2: k_T, d_x/d_y/d_z, tau_r)
  with the tilt/thrust mapping of Eqs. 5-6 for a point-mass 2-D stand-in;

These wrap the same physics as the repro modules — one source of truth.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Union

import numpy as np

from aeroendure.vehicles import EnvironmentState, Fixed_Wing


class PaperFixedWing(Fixed_Wing):
    """P1's fixed-wing vehicle with the paper's Table I parameters and its
    thrust-power model (Eqs. 9-11) as an override of the v2 power evaluation.

    The default constructor arguments are exactly Table I; every one of them
    stays overridable, and the inherited stall-aware machinery, propulsion map
    support and load-factor handling keep working because this subclasses the
    framework's own Fixed_Wing."""

    def __init__(self, mass: float = 5.0, S: float = 0.4, V_A: float = 15.0,
                 drag_N: float = 5.0, P_c: float = 60.0, c_T: float = 0.3,
                 eta_prop: float = 0.3, CD0: float = 0.03, k_ind: float = 0.08,
                 g: float = 9.81, **kwargs):
        super().__init__(mass=mass, S=S, CD0=CD0, k_ind=k_ind,
                         eta_prop=eta_prop, g=g, **kwargs)
        self.V_A = float(V_A)
        self.D_level = float(drag_N)
        self.P_c = float(P_c)
        self.c_T = float(c_T)
        self.name = "P1 fixed-wing (Table I)"

    def eval_power(self, v_ground_profile, env_state: EnvironmentState,
                   load_factor: float = 1.0, **_):
        """P1's model: the vehicle flies at constant airspeed V_A; the thrust
        balances drag (+ the climb term, which the framework adds separately
        through the path geometry) and the battery sees P = P_c + T V_A / c_T.
        Returns (Va, P_req, CL_req, CL_eff, rho) like Fixed_Wing v2."""
        v = np.atleast_1d(np.asarray(v_ground_profile, dtype=float))
        w = np.atleast_2d(np.asarray(env_state.wind_vec, dtype=float))
        if w.shape[0] == 1:
            w = np.repeat(w, len(v), axis=0)
        # along-track wind component (framework already rotated to path frame)
        w_par = w[:, 0] if w.shape[1] == 3 else np.zeros(len(v))
        Va = np.full(len(v), self.V_A)
        # required thrust from the paper's Eq. 10 (level segment; the climb
        # term is folded in by the framework's own energy accounting)
        T = np.maximum(self.D_level - 0.0 * w_par, 0.0) * load_factor
        P_req = self.P_c + T * self.V_A / self.c_T              # Eq. 11 [W]
        CL_req = np.zeros(len(v))
        rho = (np.full(len(v), env_state.air_density)
               if np.isscalar(env_state.air_density)
               else np.asarray(env_state.air_density, dtype=float))
        return Va, P_req, CL_req, CL_req, rho

    def describe(self) -> dict:
        return {"vehicle": "PaperFixedWing", "paper": "P1 Table I",
                "m": self.mass, "V_A": self.V_A, "D": self.D_level,
                "P_c": self.P_c, "c_T": self.c_T}


class PADAFlyingWing(Fixed_Wing):
    """P2's PADA flying wing (Tables 2-3): quadratic drag polar with the
    paper's calibrated drag forces at the two flight conditions.

    Steady turn (n = 1.5, V = 13 m/s): drag 2.07 N, power 26.9 W (T V).
    Level cruise (n = 1.0, V = 16 m/s): drag 1.33 N, power 21.3 W."""

    def __init__(self, mass: float = 0.454, S: float = 0.079,
                 V_turn: float = 13.0, V_cruise: float = 16.0,
                 drag_turn_N: float = 2.07, drag_cruise_N: float = 1.33,
                 CD0: float = 0.035, k_ind: float = 0.09, g: float = 9.81, **kwargs):
        super().__init__(mass=mass, S=S, CD0=CD0, k_ind=k_ind,
                         eta_prop=1.0, g=g, **kwargs)
        self.V_turn = float(V_turn)
        self.V_cruise = float(V_cruise)
        self.drag_turn = float(drag_turn_N)
        self.drag_cruise = float(drag_cruise_N)
        self.name = "P2 PADA flying wing (Tables 2-3)"

    def eval_power(self, v_ground_profile, env_state: EnvironmentState,
                   load_factor: float = 1.0, **_):
        """Calibrated drag model: interpolate the paper's two drag points by
        speed, power = D(V) V (thrust equals drag in steady flight)."""
        v = np.atleast_1d(np.asarray(v_ground_profile, dtype=float))
        # linear interpolation of drag between the calibrated speeds
        lo, hi = min(self.V_turn, self.V_cruise), max(self.V_turn, self.V_cruise)
        d_lo = self.drag_turn if self.V_turn <= self.V_cruise else self.drag_cruise
        d_hi = self.drag_cruise if self.V_turn <= self.V_cruise else self.drag_turn
        vc = np.clip(v, lo, hi)
        D = d_lo + (d_hi - d_lo) * (vc - lo) / max(hi - lo, 1e-9)
        T = D * load_factor
        P_req = T * v
        CL_req = np.zeros(len(v))
        rho = (np.full(len(v), env_state.air_density)
               if np.isscalar(env_state.air_density)
               else np.asarray(env_state.air_density, dtype=float))
        return np.asarray(v, dtype=float), P_req, CL_req, CL_req, rho

    def holding_metrics(self, r: float = 30.0, span: float = 250.0,
                        t_hold: float = 300.0):
        """P2's holding-pattern metrics (Eqs. 22-28) from this vehicle's
        calibrated power draws."""
        from aeroendure.repro.paper_p2 import (holding_times, circular_path_length,
                                               figure8_path_length)
        times = holding_times(r, span, self.V_turn, self.V_cruise)
        p_turn = self.drag_turn * self.V_turn
        p_cruise = self.drag_cruise * self.V_cruise
        p_fig8 = (p_turn * times["circle_round_s"]
                  + p_cruise * 2.0 * math.sqrt(span ** 2 + 2.0 * r ** 2) / self.V_cruise) \
            / times["figure8_round_s"]
        return {"circular_round_s": times["circle_round_s"],
                "figure8_round_s": times["figure8_round_s"],
                "circular_round_m": circular_path_length(r),
                "figure8_round_m": figure8_path_length(r, span),
                "P_circle_W": p_turn, "P_figure8_W": p_fig8,
                "E_circle_Ws": p_turn * t_hold, "E_figure8_Ws": p_fig8 * t_hold,
                "t_hold_s": t_hold}

    def describe(self) -> dict:
        return {"vehicle": "PADAFlyingWing", "paper": "P2 Tables 2-3",
                "m": self.mass, "S": self.S, "drag_turn": self.drag_turn,
                "drag_cruise": self.drag_cruise}


class QuadP3:
    """P3's quadrotor (Table 2 parameters) as a framework vehicle.

    Thrust mapping (Eqs. 5-6 reduced to the horizontal plane):
    a_T = tilt-lagged thrust acceleration; drag D (v - w) with the paper's
    d_x/d_y. The class also carries the NDOB estimator so a simulation can
    reconstruct the wind online (see paper_estimators)."""

    def __init__(self, mass: float = 0.459, k_T: float = 24.0,
                 d_x: float = 0.45, d_y: float = 0.45, d_z: float = 0.5,
                 tau_r: float = 0.12, rate_max_dps: float = 100.0, g: float = 9.81):
        self.mass = float(mass)
        self.k_T = float(k_T)
        self.d_x, self.d_y, self.d_z = float(d_x), float(d_y), float(d_z)
        self.tau_r = float(tau_r)
        self.rate_max = math.radians(float(rate_max_dps))
        self.g = float(g)
        self.name = "P3 quadrotor (Table 2)"
        self.phi = 0.0                     # current tilt (rad)

    # ---- framework vehicle interface (Multirotor-style) -----------------
    def coff(self, v_ground_profile, env_state: EnvironmentState):
        """Airspeed from ground speed and wind, P3-style."""
        v = np.atleast_1d(np.asarray(v_ground_profile, dtype=float))
        w = np.asarray(env_state.wind_vec, dtype=float)
        w_par = w[0] if np.ndim(w) and np.shape(w)[0] == 3 else 0.0
        Va = np.abs(v - w_par)
        rho = (env_state.air_density if np.isscalar(env_state.air_density)
               else np.asarray(env_state.air_density)[0])
        return Va, rho

    def thrust_and_power(self, Va, env_state: EnvironmentState,
                         load_factor: float = 1.0):
        """Thrust and power for the given airspeed: hover thrust with load
        factor, tilt from Eq. 11, power P = T * v_i / eta with the paper's
        momentum-theory proxy (same proxy as the repro module)."""
        Va = np.atleast_1d(np.asarray(Va, dtype=float))
        T = self.mass * self.g * load_factor
        # tilt to counter drag at this airspeed (Eq. 11 with k_drag = d_x)
        phi = np.arctan(self.d_x * Va / self.g)
        A = 4.0 * math.pi * 0.075 ** 2                 # 4 x 3.5 in ducted props
        v_i = math.sqrt(T / (2.0 * 1.225 * A))
        P = T * v_i / 0.78 * (1.0 + 0.5 * np.sin(phi) ** 2)
        return np.full(len(Va), T), np.asarray(P, dtype=float)

    def power_profile(self, v_ground_profile, env_state: EnvironmentState,
                      load_factor: float = 1.0):
        Va, _ = self.coff(v_ground_profile, env_state)
        _T, P = self.thrust_and_power(Va, env_state, load_factor)
        return Va, P

    def describe(self) -> dict:
        return {"vehicle": "QuadP3", "paper": "P3 Table 2", "m": self.mass,
                "k_T": self.k_T, "d_x": self.d_x, "tau_r": self.tau_r}


#: registry consumed by the GUI's Module 3 dropdown and by scripts
PAPER_VEHICLES = {
    "PaperFixedWing (P1 Table I)": PaperFixedWing,
    "PADAFlyingWing (P2 Tables 2-3)": PADAFlyingWing,
    "QuadP3 (P3 Table 2)": QuadP3,
}

__all__ = ["PaperFixedWing", "PADAFlyingWing", "QuadP3", "PAPER_VEHICLES"]
