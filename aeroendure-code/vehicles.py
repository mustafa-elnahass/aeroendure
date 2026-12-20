"""
Refactored structural / aerodynamics module that consumes EnvironmentState snapshots
from the Environment module. Vectorized + safe + documented.

Classes:
 - Fixed_Wing
 - Multirotor
 - Hybrid_VTOL
 - Flapping_Wing
 - Glider

Utilities:
 - EnvironmentState dataclass
 - compute_dt_from_distance
 - dynamic_pressure
 - relative_airspeed
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Union
import os as _os
import numpy as np

EPS = 1e-8

# ---------------------------
# EnvironmentState (contract)
# ---------------------------
@dataclass
class EnvironmentState:
    """
    Single contract object passed from Environment -> Structure.

    Fields accept either scalars or numpy arrays (vectorized support).
    - wind_vec: shape (3,) or (N,3) -- wind velocity vector (m/s) expressed
      in the same frame used by the vehicle ground-velocity vector. Direct
      vehicle-model calls use +x as the ground-track direction; the framework
      rotates inertial wind into a local path frame (+x tangent, remaining
      axes cross-track) before evaluating the mission.
    - air_density: scalar or array (kg/m^3)
    - temperature: scalar or array (K) [optional]
    - pressure: scalar or array (Pa) [optional]
    - altitude: scalar or array (m) [optional]
    - irradiance: scalar or array (W/m^2) [optional]. When consumed by
      SolarHybridSystem this is plane-of-array (POA) irradiance, not raw GHI;
      transpose horizontal irradiance using panel geometry before supplying it.
    """
    wind_vec: Union[np.ndarray, Sequence[float], float] = (0.0, 0.0, 0.0)
    air_density: Union[float, np.ndarray] = 1.225
    temperature: Optional[Union[float, np.ndarray]] = None
    pressure: Optional[Union[float, np.ndarray]] = None
    altitude: Optional[Union[float, np.ndarray]] = None
    irradiance: Optional[Union[float, np.ndarray]] = None

# ---------------------------
# Utility helpers
# ---------------------------
def ensure_array(x, length: int, ndim: int = 1):
    """Broadcast scalars/vectors to arrays of required length."""
    if isinstance(x, (list, tuple)):
        x = np.asarray(x, dtype=float)
    if isinstance(x, np.ndarray):
        # basic sanity: if x has matching time dimension, return as-is
        if x.ndim == ndim and x.shape[0] == length:
            return x
        # if x is (3,) and ndim==2, broadcast to (N,3)
        if x.ndim == 1 and ndim == 2 and x.shape[0] == 3:
            return np.tile(x.reshape(1, 3), (length, 1))
        # try broadcasting
        return np.broadcast_to(x, (length,) + x.shape[1:]) if x.size else np.full((length,), x)
    else:
        # scalar or sequence
        if ndim == 1:
            return np.full(length, float(x))
        else:
            # expect a 3-vector for ndim==2
            arr = np.asarray(x, dtype=float).reshape(-1)
            if arr.size == 3:
                return np.tile(arr.reshape(1, 3), (length, 1))
            else:
                # fallback: broadcast scalar into vector
                return np.tile(np.array([float(x), float(x), float(x)]), (length, 1))

def compute_dt_from_distance(distance_array: np.ndarray, v_ground_profile: np.ndarray) -> np.ndarray:
    """
    Compute dt between points given distance array and ground speed profile.
    distance_array: shape (N,)
    v_ground_profile: shape (N,) (m/s)
    returns: dt array shape (N,) with dt[0] = 0
    """
    dx = np.diff(distance_array, prepend=distance_array[0])
    v = np.maximum(np.asarray(v_ground_profile), EPS)
    dt = dx / v
    return dt

def dynamic_pressure(rho: np.ndarray, Va: np.ndarray) -> np.ndarray:
    """q = 0.5 * rho * Va^2 (vectorized)"""
    return 0.5 * np.asarray(rho) * (np.asarray(Va) ** 2)

def relative_airspeed(v_ground: Union[float, np.ndarray],
                      wind_vec: Union[np.ndarray, float]) -> np.ndarray:
    """
    Compute airspeed magnitude Va = |v_ground_vector - wind_vector|.
    v_ground: scalar or array of ground speed along path (assumes heading aligned with +x)
              If you have a ground velocity vector, pass its x-component only here or modify.
    wind_vec: shape (N,3) or (3,), expressed in a frame where +x is the
              ground-velocity direction. The framework supplies a local
              path-aligned frame, retaining cross-track components.
    Returns Va array of shape (N,)
    """
    v_ground_arr = np.asarray(v_ground).reshape(-1)
    N = v_ground_arr.shape[0]
    wind = ensure_array(wind_vec, length=N, ndim=2)  # (N,3)
    # assume vehicle ground velocity vector = (v_ground, 0, 0)
    vg_vec = np.stack([v_ground_arr, np.zeros(N), np.zeros(N)], axis=1)
    Va_vec = vg_vec - wind
    Va = np.linalg.norm(Va_vec, axis=1)
    Va = np.maximum(Va, EPS)
    return Va

# ---------------------------
# Propulsion efficiency map (Tier B: measured eta(J) replaces constant eta)
# ---------------------------
class PropulsionMap:
    """
    Motor + propeller efficiency map, typically measured on a bench
    thrust stand (throttle sweep) and stored as a 2-column CSV:

        J,eta
        0.10,0.31
        0.20,0.52
        ...

    J = advance ratio = Va / (n_shaft * D)  with n_shaft in rev/s.
    Linear interpolation between points, edge-clamped outside the
    measured range (documented extrapolation = flat).
    """
    def __init__(self, J, eta, source: str = "map"):
        J = np.asarray(J, dtype=float).reshape(-1)
        eta = np.asarray(eta, dtype=float).reshape(-1)
        if len(J) != len(eta) or len(J) < 2:
            raise ValueError("PropulsionMap needs >=2 matched (J, eta) rows")
        if np.any(~np.isfinite(J)) or np.any(~np.isfinite(eta)):
            raise ValueError("PropulsionMap values must be finite")
        if np.any(J < 0.0):
            raise ValueError("advance ratio J must be non-negative")
        if np.any((eta < 0.0) | (eta > 1.0)):
            raise ValueError("propulsive efficiency eta must be within [0, 1]")
        order = np.argsort(J)
        J, eta = J[order], eta[order]
        if np.any(np.diff(J) <= 0.0):
            raise ValueError("PropulsionMap J coordinates must be unique")
        self.J, self.eta = J, eta
        self.source = str(source)

    @classmethod
    def from_arrays(cls, J, eta, source="arrays"):
        """Build directly from matched J / eta sequences."""
        return cls(J, eta, source=source)

    @classmethod
    def from_csv(cls, path, sep=None):
        import csv as _csv
        with open(path, "r", encoding="utf-8") as fh:
            rows = list(_csv.reader(fh, delimiter=sep or ","))
        header = [h.strip().lower() for h in rows[0]]
        try:
            j_col, e_col = header.index("j"), header.index("eta")
        except ValueError:
            raise ValueError("CSV must have 'J' and 'eta' columns "
                             f"(found header {header})")
        J, eta = [], []
        for line_no, r in enumerate(rows[1:], start=2):
            if not r or all(not cell.strip() for cell in r):
                continue
            if r[0].lstrip().startswith("#"):
                continue
            if len(r) <= max(j_col, e_col):
                raise ValueError(f"CSV row {line_no} does not contain J and eta columns")
            try:
                J.append(float(r[j_col]))
                eta.append(float(r[e_col]))
            except ValueError as exc:
                raise ValueError(f"CSV row {line_no} contains non-numeric J/eta values") from exc
        return cls(J, eta, source=_os.path.basename(path))

    def eta_at(self, J):
        """Efficiency at advance ratio J (array or scalar), edge-clamped."""
        return np.interp(J, self.J, self.eta)

    def __repr__(self):
        return (f"PropulsionMap({self.source}: {len(self.J)} pts, "
                f"J {self.J[0]:.2f}-{self.J[-1]:.2f}, "
                f"eta_max {self.eta.max():.2f})")


# ---------------------------
# Fixed Wing Class
# ---------------------------
class Fixed_Wing:
    """
    Fixed-Wing simplified model.

    Primary interface:
      - power_profile(v_ground_profile, env_state, distance=None) -> (Va_array, P_req_array)

    Methods:
      - coff(v_ground_profile, env_state, CL_max=np.inf) -> Va_array, CD_array, CL_array
      - lift(rho, CL, Va) -> L
      - drag(rho, CD, Va) -> D
      - power(D, Va) -> P_req
      - d_andrea_power(masses, Va, r=None, pavio=None, eta_transfer=None) -> P (vector)
    """
    def __init__(self, mass: float, S: float, CD0: float, k_ind: float, eta_prop: float,
                 L_over_D: Optional[float] = None, pavio: float = 0.0, g: float = 9.81,
                 CL_max: Optional[float] = None,
                 prop_map: Optional["PropulsionMap"] = None,
                 prop_diameter: float = 0.30, prop_rpm: float = 6000.0):
        self.mass = float(mass)
        self.S = float(S)
        self.CD0 = float(CD0)
        self.k_ind = float(k_ind)
        self.eta = float(eta_prop)
        self.g = float(g)
        self.L_over_D = None if L_over_D is None else float(L_over_D)
        self.pavio = float(pavio)
        # v2: stall-aware aerodynamics (CL_max=None keeps v1 behaviour)
        self.CL_max = None if CL_max is None else float(CL_max)
        # v2: measured propulsion map overrides the constant eta when set
        self.prop_map = prop_map
        self.prop_diameter = float(prop_diameter)
        self.prop_rpm = float(prop_rpm)

    def stall_speed(self, rho: float = 1.225) -> Optional[float]:
        """Level-flight stall speed sqrt(2 m g / (rho S CL_max)) [m/s].
        None when no CL_max is configured."""
        if self.CL_max is None or self.CL_max <= 0.0:
            return None
        return float(np.sqrt(2.0 * self.mass * self.g /
                             (float(rho) * self.S * self.CL_max)))

    def coff(self, v_ground_profile: Union[Sequence[float], np.ndarray],
             env_state: EnvironmentState,
             CL_max: Optional[float] = None,
             load_factor: float = 1.0):
        """
        Compute Va, CD, CL arrays for the provided ground speed profile and environment.
        v_ground_profile: shape (N,)
        env_state.wind_vec: scalar vector or (N,3)
        env_state.air_density: scalar or (N,)
        CL_max: per-call override of the constructor CL_max (None -> self.CL_max)
        load_factor: n = L/W (1.0 level; >1 in banked turns) scales CL_req
        Returns (Va, CD, CL) where CL is the *effective* (stall-clamped) value.
        """
        v_ground = np.asarray(v_ground_profile).reshape(-1)
        N = v_ground.shape[0]
        wind_arr = ensure_array(env_state.wind_vec, length=N, ndim=2)  # (N,3)
        rho_arr = ensure_array(env_state.air_density, length=N, ndim=1)  # (N,)

        # Va per point
        Va = relative_airspeed(v_ground, wind_arr)  # shape (N,)
        # required CL to support the load factor in steady level flight
        CL_req = load_factor * 2.0 * self.mass * self.g / (rho_arr * Va**2 * self.S + EPS)
        cl_cap = CL_max if CL_max is not None else self.CL_max
        CL = np.minimum(CL_req, cl_cap if cl_cap is not None else np.inf)
        CD = self.CD0 + self.k_ind * CL**2
        return Va, CD, CL

    def coff_full(self, v_ground_profile, env_state: EnvironmentState,
                  CL_max: Optional[float] = None, load_factor: float = 1.0):
        """
        Like coff() but also returns the unclamped requirement and rho, so the
        framework can detect stall and build constraints:
        returns (Va, CD, CL_req, CL_eff, rho) arrays.
        """
        v_ground = np.asarray(v_ground_profile).reshape(-1)
        N = v_ground.shape[0]
        wind_arr = ensure_array(env_state.wind_vec, length=N, ndim=2)
        rho_arr = ensure_array(env_state.air_density, length=N, ndim=1)
        Va = relative_airspeed(v_ground, wind_arr)
        CL_req = load_factor * 2.0 * self.mass * self.g / (rho_arr * Va**2 * self.S + EPS)
        cl_cap = CL_max if CL_max is not None else self.CL_max
        CL_eff = np.minimum(CL_req, cl_cap if cl_cap is not None else np.inf)
        # v2.1: drag uses the UNCLAMPED polar requirement. The clamp is kept
        # in CL_eff for diagnostics only -- clamping the drag let infeasible,
        # stalled schedules (the constant-speed baseline in strong tailwind
        # gusts included) fly artificially cheap, which biased the stall-safe
        # savings metric. Stall feasibility is enforced by the optimizer
        # (wind-aware bounds + CL constraint), never by the power model.
        CD = self.CD0 + self.k_ind * CL_req**2
        return Va, CD, CL_req, CL_eff, rho_arr

    def lift(self, rho: Union[float, np.ndarray], CL: Union[float, np.ndarray], Va: Union[float, np.ndarray]):
        return 0.5 * np.asarray(rho) * np.asarray(Va) ** 2 * self.S * np.asarray(CL)

    def drag(self, rho: Union[float, np.ndarray], CD: Union[float, np.ndarray], Va: Union[float, np.ndarray]):
        return 0.5 * np.asarray(rho) * np.asarray(Va) ** 2 * self.S * np.asarray(CD)

    def power(self, D: Union[float, np.ndarray], Va: Union[float, np.ndarray]):
        # P = T * Va / eta , T ~= D for steady cruise
        return (np.asarray(D) * np.asarray(Va)) / max(EPS, self.eta)

    def d_andrea_power(self, masses: Sequence[float], Va: Union[float, np.ndarray],
                       r: Optional[float] = None, pavio: Optional[float] = None, eta_transfer: Optional[float] = None):
        """
        D'Andrea style steady-flight energy model (vectorized).
        P = (sum m_k * Va) / (370 * eta * r) + pavio
        masses: list-like of masses (kg) [vehicle, battery, payload...]
        Va: scalar or array (m/s)
        """
        if r is None:
            r = self.L_over_D
        if r is None:
            raise ValueError("Provide L/D ratio (r) for D'Andrea model or set Fixed_Wing.L_over_D")
        if pavio is None:
            pavio = self.pavio
        if eta_transfer is None:
            eta_transfer = self.eta

        total_mass = float(np.sum(masses))
        Va_arr = np.asarray(Va)
        P = (total_mass * Va_arr) / (370.0 * max(EPS, eta_transfer) * r) + pavio
        return P

    def eval_power(self, v_ground_profile, env_state: EnvironmentState,
                   load_factor: float = 1.0):
        """
        One-call evaluator used by the framework (v2):
        returns (Va, P_req, CL_req, CL_eff, rho) arrays — the raw CL
        requirement lets the pipeline enforce stall constraints.
        """
        Va, CD, CL_req, CL_eff, rho = self.coff_full(
            v_ground_profile, env_state, load_factor=load_factor)
        D = self.drag(rho, CD, Va)
        P_req = self._prop_power(D, Va)
        return Va, P_req, CL_req, CL_eff, rho

    def _prop_power(self, D: Union[float, np.ndarray], Va: Union[float, np.ndarray]):
        """
        Propulsive power D*Va/eta. Uses the measured PropulsionMap when one
        was provided (eta from the advance ratio), else the constant eta_prop.
        """
        if self.prop_map is None:
            return self.power(D, Va)
        n_rps = max(self.prop_rpm / 60.0, EPS)            # shaft rev/s
        J = np.asarray(Va, dtype=float) / (n_rps * max(self.prop_diameter, EPS))
        eta_map = np.clip(self.prop_map.eta_at(J), 0.05, 0.95)
        return np.asarray(D) * np.asarray(Va) / eta_map

    def power_profile(self, v_ground_profile: Union[Sequence[float], np.ndarray],
                      env_state: EnvironmentState, load_factor: float = 1.0):
        """
        Convenience wrapper: computes Va, required power profile for a
        ground-speed profile (stall-clamped CL, banked-turn load factor,
        measured propulsion map when configured).
        Returns (Va_array, P_req_array)
        """
        Va, P_req, _CL_req, _CL_eff, _rho = self.eval_power(
            v_ground_profile, env_state, load_factor=load_factor)
        return Va, P_req

# ---------------------------
# Multirotor Class
# ---------------------------
class Multirotor:
    """
    Multirotor (rotorcraft) energy / thrust model.
    Models supported:
      - 'momentum' (default): induced + profile + parasitic
      - 'dorling'   : hover-centric analytic
      - 'stolaroff' : T*(Va*sin(alpha)+vi)/eta
      - 'kirchstein'/'tseng' : simplified regressions/component forms

    Primary interface:
      - thrust_and_power(Va, env_state, D_par=None, mass_components=None, alpha=0)
        returns (T_total (N,), P_req (N,))
    """
    def __init__(self, mass: float, n_rotors: int, rotor_radius: float,
                 A_parasitic: float, Cd_parasitic: float, eta: float,
                 profile_factor: float = 0.1, g: float = 9.81, model: str = 'momentum'):
        self.mass = float(mass)
        self.n = int(n_rotors)
        self.r = float(rotor_radius)
        self.A_disk = self.n * np.pi * self.r ** 2
        self.A_parasitic = float(A_parasitic)
        self.Cd_parasitic = float(Cd_parasitic)
        self.eta = float(eta)
        self.profile_factor = float(profile_factor)
        self.g = float(g)
        self.model = model.lower()

    def coff(self, v_ground_profile: Union[Sequence[float], np.ndarray], env_state: EnvironmentState):
        """
        Return Va and rho for multirotor convenience.
        """
        v_ground = np.asarray(v_ground_profile).reshape(-1)
        N = v_ground.shape[0]
        wind_arr = ensure_array(env_state.wind_vec, length=N, ndim=2)
        rho_arr = ensure_array(env_state.air_density, length=N, ndim=1)
        Va = relative_airspeed(v_ground, wind_arr)
        return Va, rho_arr

    def drag(self, rho: Union[float, np.ndarray], Va: Union[float, np.ndarray]):
        D_par = 0.5 * np.asarray(rho) * (np.asarray(Va) ** 2) * self.A_parasitic * self.Cd_parasitic
        return D_par

    def thrust_and_power(self, Va: Union[float, np.ndarray], env_state: EnvironmentState,
                         D_par: Optional[Union[float, np.ndarray]] = None,
                         mass_components: Optional[Sequence[float]] = None,
                         alpha: float = 0.0, load_factor: float = 1.0, **kwargs):
        """
        Compute total thrust and required power for multirotor given Va and environment.
        Va: scalar or array (m/s)
        env_state: EnvironmentState (for rho)
        D_par: optional parasitic drag (N), if not provided it will be computed
        mass_components: list of masses (kg), default uses vehicle mass only
        alpha: flight angle-of-attack approx (rad) for Stolaroff
        load_factor: n = T/(m g); >1 in banked turns (v2). 1.0 = v1 behaviour.
        Returns: T_total (array), P_req (array)
        """
        Va_arr = np.asarray(Va).reshape(-1)
        N = Va_arr.shape[0]
        rho_arr = ensure_array(env_state.air_density, length=N, ndim=1)
        mass_components = np.asarray(mass_components) if mass_components is not None else np.array([self.mass])

        T_hover = self.mass * self.g * load_factor   # scalar or (N,) array (v2)
        if D_par is None:
            D_par = self.drag(rho_arr, Va_arr)

        # default model: momentum (physics-based)
        if self.model == 'momentum':
            T_total = T_hover + D_par
            # induced velocity
            vi = np.sqrt(np.maximum(T_total, EPS) / (2.0 * rho_arr * self.A_disk))
            P_ind = T_total * vi
            P_profile = self.profile_factor * P_ind
            P_par = D_par * Va_arr
            P_req = (P_ind + P_profile + P_par) / np.maximum(self.eta, EPS)
            return T_total, P_req

        elif self.model == 'dorling':
            # Dorling hover-ish formula (approx)
            zeta = kwargs.get('zeta', np.pi * self.r ** 2)  # per rotor disc area fallback
            denom = np.sqrt(2.0 * self.n * rho_arr * zeta)
            P = (self.g * np.sum(mass_components)) ** 1.5 / np.maximum(denom, EPS)
            T_total = T_hover + D_par
            return T_total, P

        elif self.model == 'stolaroff':
            T = T_hover + D_par
            vi = np.sqrt(np.maximum(T, EPS) / (2.0 * rho_arr * self.A_disk))
            P = T * (Va_arr * np.sin(alpha) + vi) / np.maximum(self.eta, EPS)
            return T, P

        elif self.model == 'tseng':
            payload = kwargs.get('payload_kg', mass_components[-1] if len(mass_components) > 1 else 0.0)
            # regression-based approximate (keep units consistent)
            P = -2.595 * Va_arr + 0.197 * (payload * 1000.0) + 251.7
            T_total = T_hover + D_par
            return T_total, P

        else:
            # fallback to momentum
            T_total = T_hover + D_par
            vi = np.sqrt(np.maximum(T_total, EPS) / (2.0 * rho_arr * self.A_disk))
            P_ind = T_total * vi
            P_profile = self.profile_factor * P_ind
            P_par = D_par * Va_arr
            P_req = (P_ind + P_profile + P_par) / np.maximum(self.eta, EPS)
            return T_total, P_req

# ---------------------------
# Hybrid VTOL (simplified)
# ---------------------------
class Hybrid_VTOL:
    """
    Hybrid VTOL simplified model that blends rotor support and wing lift.
    Primary method: power(Va, D_wing, env_state, tilt_rad=0)
    """
    def __init__(self, mass: float, S: float, CD0: float, k_ind: float, eta_prop: float,
                 n_rotors: int = 4, rotor_radius: float = 0.15,
                 A_parasitic: float = 0.2, Cd_parasitic: float = 0.03,
                 profile_factor: float = 0.1, CL_max: float = 1.5, Vblend: float = 15.0, g: float = 9.81):
        self.mass = float(mass)
        self.S = float(S)
        self.CD0 = float(CD0)
        self.k_ind = float(k_ind)
        self.g = float(g)
        self.eta = float(eta_prop)
        self.n_rotors = int(n_rotors)
        self.rotor_radius = float(rotor_radius)
        self.A_disk = self.n_rotors * np.pi * rotor_radius ** 2
        self.A_parasitic = float(A_parasitic)
        self.Cd_parasitic = float(Cd_parasitic)
        self.profile_factor = float(profile_factor)
        self.CL_max = float(CL_max)
        self.Vblend = float(Vblend)

    def coff(self, v_ground_profile: Union[Sequence[float], np.ndarray], env_state: EnvironmentState):
        rho_arr = ensure_array(env_state.air_density, length=len(np.asarray(v_ground_profile).reshape(-1)), ndim=1)
        wind_arr = ensure_array(env_state.wind_vec, length=len(np.asarray(v_ground_profile).reshape(-1)), ndim=2)
        Va = relative_airspeed(v_ground_profile, wind_arr)
        CL_req = 2.0 * self.mass * self.g / (rho_arr * Va**2 * self.S + EPS)
        CL = np.minimum(CL_req, self.CL_max)
        CD = self.CD0 + self.k_ind * CL**2
        return Va, CD, CL, rho_arr

    def lift(self, rho, CL, Va):
        return 0.5 * rho * Va**2 * self.S * CL

    def drag(self, rho, CD, Va):
        return 0.5 * rho * Va**2 * self.S * CD

    def power(self, Va: float, D_wing: Union[float, np.ndarray], env_state: EnvironmentState, tilt_rad: float = 0.0, rotor_model: str = 'momentum'):
        """
        Hybrid power estimate: blends wing lift and rotor thrust.
        Va: scalar or array
        D_wing: parasitic drag on wing (N)
        env_state: for rho
        """
        Va_arr = np.asarray(Va).reshape(-1)
        rho_arr = ensure_array(env_state.air_density, length=Va_arr.shape[0], ndim=1)
        D_par_wing = np.asarray(D_wing).reshape(Va_arr.shape)
        # blending factor
        f_wing = 1.0 / (1.0 + np.exp(-0.4 * (Va_arr - self.Vblend)))
        L_est = f_wing * (self.mass * self.g)
        T_needed = np.maximum(0.0, self.mass * self.g - L_est) + D_par_wing
        # induced velocity for rotor set
        vi = np.sqrt(np.maximum(T_needed, EPS) / (2.0 * rho_arr * self.A_disk))
        P_ind = T_needed * vi
        P_profile = self.profile_factor * P_ind
        D_parasitic = 0.5 * rho_arr * Va_arr ** 2 * self.A_parasitic * self.Cd_parasitic
        P_par = D_parasitic * Va_arr
        P_mech = P_ind + P_profile + P_par
        P_req = P_mech / np.maximum(self.eta, EPS)
        return P_req

# ---------------------------
# Flapping Wing (simple)
# ---------------------------
class Flapping_Wing:
    """
    Simple flapping-wing model with T*V/eta proxy for power.
    """
    def __init__(self, mass: float, S: float, CD0: float, k_ind: float, eta_prop: float, g: float = 9.81):
        self.mass = mass
        self.S = S
        self.CD0 = CD0
        self.k_ind = k_ind
        self.eta = eta_prop
        self.g = g

    def coff(self, v_ground_profile, env_state: EnvironmentState):
        rho_arr = ensure_array(env_state.air_density, length=len(np.asarray(v_ground_profile).reshape(-1)), ndim=1)
        wind_arr = ensure_array(env_state.wind_vec, length=len(np.asarray(v_ground_profile).reshape(-1)), ndim=2)
        Va = relative_airspeed(v_ground_profile, wind_arr)
        CL_req = 2.0 * self.mass * self.g / (rho_arr * Va**2 * self.S + EPS)
        CD = self.CD0 + self.k_ind * CL_req**2
        return Va, CD, CL_req, rho_arr

    def lift(self, rho, CL, Va):
        return 0.5 * rho * Va ** 2 * self.S * CL

    def drag(self, rho, CD, Va):
        return 0.5 * rho * Va ** 2 * self.S * CD

    def power(self, Va, D):
        T = D
        return (T * Va) / max(EPS, self.eta)

# ---------------------------
# Glider (minimal proxy)
# ---------------------------
class Glider:
    """
    Minimal glider model: power() returns small sink/trim compensation proxy.
    """
    def __init__(self, mass: float, S: float, CD0: float, k_ind: float, eta_prop: float, g: float = 9.81):
        self.mass = mass
        self.S = S
        self.CD0 = CD0
        self.k_ind = k_ind
        self.eta = eta_prop
        self.g = g

    def coff(self, v_ground_profile, env_state: EnvironmentState):
        rho_arr = ensure_array(env_state.air_density, length=len(np.asarray(v_ground_profile).reshape(-1)), ndim=1)
        wind_arr = ensure_array(env_state.wind_vec, length=len(np.asarray(v_ground_profile).reshape(-1)), ndim=2)
        Va = relative_airspeed(v_ground_profile, wind_arr)
        CL_req = 2.0 * self.mass * self.g / (rho_arr * Va ** 2 * self.S + EPS)
        CD = self.CD0 + self.k_ind * CL_req ** 2
        return Va, CD, CL_req, rho_arr

    def lift(self, rho, CL, Va):
        return 0.5 * rho * Va ** 2 * self.S * CL

    def drag(self, rho, CD, Va):
        return 0.5 * rho * Va ** 2 * self.S * CD

    def power(self, Va, D):
        T = D
        return (T * Va) / max(EPS, self.eta)

# ---------------------------
# Example usage (quick test)
# ---------------------------
if __name__ == "__main__":
    # Example path / distance
    N = 100
    distance = np.linspace(0, 10000.0, N)
    baseline_speed = 15.0  # m/s
    v_profile = np.full(N, baseline_speed)

    # Create an example environment state (stationary wind)
    wind_vec = np.tile(np.array([2.0, 0.0, 0.0]), (N, 1))  # 2 m/s headwind
    env_state = EnvironmentState(wind_vec=wind_vec, air_density=1.2)

    # Fixed wing example
    fw = Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08, eta_prop=0.7, L_over_D=10.0)
    Va, P_req = fw.power_profile(v_profile, env_state)
    print(f"FixedWing mean Va = {np.mean(Va):.2f} m/s, mean power = {np.mean(P_req):.1f} W")

    # Multirotor example
    mr = Multirotor(mass=3.0, n_rotors=4, rotor_radius=0.15, A_parasitic=0.12, Cd_parasitic=1.0, eta=0.7)
    Va_mr, rho_mr = mr.coff(v_profile, env_state)
    T_total, P_req_mr = mr.thrust_and_power(Va_mr, env_state)
    print(f"Multirotor mean Va = {np.mean(Va_mr):.2f} m/s, mean power = {np.mean(P_req_mr):.1f} W")
