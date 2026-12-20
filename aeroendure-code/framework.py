# -*- coding: utf-8 -*-
"""
AeroEndure Pipeline Integration: Framework Manager (v1)
=======================================================
Implements the "Pipeline Integration: Framework Manager" promised in the
AeroEndure Architecture Blueprint section 1.7:

    env      = TurbulentEnvironment(...)      # environment_v1
    mission  = LoiterMission(...)             # mission_v1
    uav      = Fixed_Wing(...)                # vehicles_v1
    battery  = LithiumBattery(...)            # energy_v1
    optimizer= MPCRecedingHorizonOptimizer() # optimizer_v1
    result   = framework.optimize([optimizer])
    ReportManager.generate(result)           # CSV + PNG figures

What the framework does
-----------------------
1. Samples the mission (Module 2) onto N path points.
2. Pre-samples the environment (Module 1) at every waypoint, at the
   nominal-time schedule, and projects the 3-D wind onto the local path
   tangent (`w_along = wind . tangent`). The vehicle models assume flight
   along +x, so the path-frame wind (w_along, 0, 0) feeds the existing
   EnvironmentState contract (vehicles_v1) unchanged.
   Assumption: the wind field is *frozen* along the mission path
   ("sampled along the mission path", as in the demo mini-paper).
3. Evaluates a ground-speed schedule through the vehicle (Module 3),
   adding a climb-power term  dP = m*g*climb_rate/eta  for altitude gain
   (potential-energy correction; no regen on descent).
4. Integrates SOC through the power system (Module 4).
5. Runs the optimization strategies (Module 5) and reports results
   (ReportManager: CSV summary + PNG comparison figures).
"""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple, Union
import os
import time
import numpy as np
import pandas as pd

from aeroendure.vehicles import EnvironmentState, Fixed_Wing, Multirotor, Hybrid_VTOL, \
    Flapping_Wing, Glider, compute_dt_from_distance
from aeroendure.mission import BaseMission, MissionPlan
from aeroendure.optimizer import (
    FullHorizonEnergyOptimizer,
    SmoothedTimeConstrainedOptimizer,
    MPCRecedingHorizonOptimizer,
    AltitudePathOptimizer,
)

EPS = 1e-8


# ============================================================
# Evaluation result
# ============================================================
@dataclass
class EvalResult:
    """Full pipeline evaluation of one ground-speed schedule."""
    label: str                       # 'Baseline' or optimizer strategy name
    v: np.ndarray                    # (N,) ground speed (m/s)
    Va: np.ndarray                   # (N,) airspeed (m/s)
    P_aero: np.ndarray               # (N,) aerodynamic/electrical power (W)
    P_climb: np.ndarray              # (N,) climb correction power (W)
    P_total: np.ndarray              # (N,) P_aero + P_climb (W)
    dt: np.ndarray                   # (N,) segment durations (s)
    time_s: float                    # total flight time (s)
    SOC: np.ndarray                  # (N,) state of charge / fuel fraction
    E_total_Wh: float                # net energy drawn from primary storage (Wh)
    payload_kg: np.ndarray           # (N,) payload schedule
    w_along: Optional[np.ndarray] = None   # (N,) wind along path (+ tailwind, - headwind)
    saved_pct: float = 0.0           # energy saved vs baseline (%)
    info: dict = field(default_factory=dict)

    @property
    def soc_end(self) -> float:
        return float(self.SOC[-1])


@dataclass
class FrameworkResult:
    """Baseline + all optimization strategies for one vehicle/mission/env.

    v2.4 (audit AE-126): carries the stall-aware constant-speed reference
    (the naive baseline projected onto the stall-safe speed box), its own
    feasibility facts, and the row_flags/all_rows audit trail with the
    three saving metrics and their validity flags.
    """
    scenario: str
    uav_label: str
    battery_name: str
    plan: MissionPlan
    baseline: EvalResult
    strategies: List[EvalResult]
    stallaware_reference: Optional[EvalResult] = None
    stallaware_reference_energy_feasible: bool = True
    baseline_energy_feasible: bool = True
    baseline_stall_feasible: bool = True
    stallaware_box: Optional[np.ndarray] = None
    infeasibility_summary: List[str] = field(default_factory=list)
    stall_bound_diagnostics: dict = field(default_factory=dict)
    environment_diagnostics: dict = field(default_factory=dict)

    @property
    def best(self) -> EvalResult:
        successful = [r for r in self.strategies
                      if bool(r.info.get("optimizer_success", True))]
        # A failed solver result is retained for auditability, but must not
        # silently become the headline result merely because its energy is low.
        if not successful and self.strategies:
            raise RuntimeError(
                "refusing to return a 'best' result: every strategy failed "
                "(%s; see infeasibility_reasons); use .strategies for the "
                "audit trail" % "; ".join(self.infeasibility_summary or
                                          ["unknown cause"]))
        return min(successful or self.strategies, key=lambda r: r.E_total_Wh)

    @property
    def all_strategies_succeeded(self) -> bool:
        return bool(self.strategies) and all(
            bool(r.info.get("optimizer_success", True)) for r in self.strategies)

    # ---------------- feasibility bookkeeping (v2.4) ----------------
    def _unmet_energy(self, er: EvalResult) -> float:
        if "unmet_energy_Wh" in er.info:
            return float(er.info["unmet_energy_Wh"])
        d = er.info.get("energy_diagnostics", {})
        if "unmet_energy_Wh" in d:
            return float(d["unmet_energy_Wh"])
        up = np.asarray(d.get("unmet_power_W", np.zeros(1)), dtype=float)
        dt = np.asarray(er.dt, dtype=float)
        if len(up) != len(dt):
            return 0.0
        return float(np.sum(np.nan_to_num(up) * dt / 3600.0))

    def _stall_feasible(self, er: EvalResult) -> bool:
        return bool(er.info.get("stall_feasible", True))

    def row_flags(self, er: EvalResult) -> dict:
        """Honest per-row flags for CSV output (audit AE-126).

        valid                  - optimizer converged AND the baseline
                                 delivered its energy (naive saved_pct is a
                                 number).
        valid_vs_stallaware    - additionally the stall-aware reference is
                                 energy-feasible.
        valid_vs_stallaware_tm - like-for-like: the strategy beats its
                                 DURATION-MATCHED admissible constant-speed
                                 rule; False when no such rule exists.
        status                 - machine-readable reasons, 'ok' when clean.
        """
        is_base = er is self.baseline
        base_e_ok = self.baseline_energy_feasible
        sa_e_ok = self.stallaware_reference_energy_feasible
        tm_found = bool(er.info.get("stallaware_tm_found", True)) \
            if not is_base else True
        tm_e_ok = (bool(er.info.get("stallaware_tm_energy_feasible", base_e_ok))
                   if not is_base else base_e_ok)
        num_ok = True if is_base else bool(er.info.get("numerical_success", True))
        phys_ok = True if is_base else bool(er.info.get("physical_feasible", True))
        opt_ok = True if is_base else bool(er.info.get("optimizer_success", True))
        unmet = self._unmet_energy(er)
        envelope_empty = (bool(er.info.get("stall_envelope_empty", False))
                          if not is_base else False)
        valid = (base_e_ok) if is_base else (opt_ok and base_e_ok)
        sa_val = er.info.get("saved_vs_stallaware_pct", None)
        valid_sa = (base_e_ok and self._stall_feasible(er)) if is_base \
            else (valid and sa_e_ok and sa_val is not None and np.isfinite(sa_val))
        tm_val = er.info.get("saved_vs_stallaware_tm_pct", None)
        tm_ok = tm_e_ok
        if not is_base and not tm_found:
            tm_ok = False          # no rule reproduces this duration
        valid_tm = (base_e_ok if is_base else
                    (opt_ok and tm_ok and tm_val is not None
                     and np.isfinite(tm_val)))
        reasons = []
        if is_base:
            if not base_e_ok:
                reasons.append("baseline_unmet_energy")
            if not self._stall_feasible(er):
                reasons.append("baseline_stall_infeasible")
        else:
            if not num_ok:
                reasons.append("optimizer_not_converged")
            if envelope_empty:
                reasons.append("stall_envelope_empty")
            elif not self._stall_feasible(er):
                reasons.append("stall_margin_violated")
            if unmet > 1e-9:
                reasons.append("unmet_energy")
            if not base_e_ok:
                reasons.append("baseline_unmet_energy")
            if not tm_found:
                reasons.append("no_duration_matched_rule")
            elif tm_val is not None and not np.isfinite(tm_val):
                reasons.append("duration_matched_metric_undefined")
            if not opt_ok and not reasons:
                reasons.append("optimizer_failed")
        return {
            "valid": bool(valid),
            "valid_vs_stallaware": bool(valid_sa),
            "valid_vs_stallaware_tm": bool(valid_tm),
            "baseline_energy_feasible": bool(base_e_ok),
            "baseline_stall_feasible": bool(self._stall_feasible(self.baseline)),
            "stallaware_reference_energy_feasible": bool(sa_e_ok),
            "stallaware_tm_energy_feasible": bool(tm_e_ok),
            "numerical_success": bool(num_ok),
            "physical_feasible": bool(phys_ok),
            "optimizer_success": bool(opt_ok),
            "stall_envelope_empty": bool(envelope_empty),
            "unmet_energy_Wh": round(float(unmet), 6),
            "stall_feasible": bool(self._stall_feasible(er)),
            "stall_shortfall_mps": float(er.info.get("stall_shortfall_mps", 0.0)),
            "stall_empty_points": int(er.info.get("stall_empty_points", 0)),
            "saved_pct": float(er.saved_pct),
            "saved_vs_stallaware_pct": (float(sa_val) if sa_val is not None
                                        and np.isfinite(sa_val) else float("nan")),
            "saved_vs_stallaware_tm_pct": (float(tm_val) if tm_val is not None
                                           and np.isfinite(tm_val) else float("nan")),
            "stallaware_tm_alpha": float(er.info.get("stallaware_tm_alpha",
                                                     float("nan"))),
            "status": ";".join(reasons) if reasons else "ok",
        }

    def all_rows(self) -> List[dict]:
        rows = []
        for er in [self.baseline, *self.strategies]:
            row = {
                "scenario": self.scenario,
                "vehicle": self.uav_label,
                "battery": self.battery_name,
                "strategy": er.label,
                "energy_Wh": round(er.E_total_Wh, 3),
                "time_s": round(er.time_s, 2),
                "soc_end": round(er.soc_end, 4),
                "saved_vs_baseline_pct": round(er.saved_pct, 2),
                "distance_m": round(float(self.plan.total_distance), 1),
                "stallaware_reference_Wh": round(
                    (self.stallaware_reference.E_total_Wh
                     if self.stallaware_reference is not None else float("nan")), 3),
                "T_saref_s": round((self.stallaware_reference.time_s
                                    if self.stallaware_reference is not None
                                    else float("nan")), 2),
            }
            row.update(self.row_flags(er))
            env_diag = self.environment_diagnostics or {}
            row.update({
                "environment_method": str(env_diag.get("method", "n/a")),
                "environment_method_reason": str(env_diag.get("method_reason", "n/a")),
                "environment_queries": int(env_diag.get("queries", 0)),
                "environment_extrapolated_queries": int(env_diag.get("extrapolated_queries", 0)),
                "environment_extrapolation_fraction": float(env_diag.get("extrapolation_fraction", 0.0)),
                "environment_coverage_status": str(env_diag.get("coverage_status", "not_reported")),
            })
            row.update({
                "solver_completed": bool(er.info.get("solver_completed", True)),
                "solver_converged": bool(er.info.get("solver_converged", er.info.get("numerical_success", True))),
                "optimizer_runtime_s": float(er.info.get("optimizer_runtime_s", 0.0)),
                "optimizer_nfev": int(er.info.get("nfev", 0) or 0),
                "optimizer_nit": int(er.info.get("nit", 0) or 0),
                "optimizer_method": str(er.info.get("method", "baseline" if er is self.baseline else "unknown")),
                "acceleration_model": er.info.get("acceleration_model"),
                "acceleration_limit_mps2": er.info.get("acceleration_limit_mps2"),
                "max_abs_longitudinal_accel_mps2": er.info.get("max_abs_longitudinal_accel_mps2"),
                "acceleration_feasible": er.info.get("acceleration_feasible"),
            })
            rows.append(row)
        return rows


# ============================================================
# Framework Manager
# ============================================================
class AeroEndureFramework:
    """
    Central pipeline manager wiring env -> mission -> uav -> battery ->
    optimizer, exactly as in the blueprint integration skeleton.
    """

    def __init__(self, env, mission: Union[BaseMission, MissionPlan], uav,
                 battery, v_baseline: float = 15.0, v_bounds: Tuple[float, float] = (8.0, 28.0),
                 N: int = 100, include_climb_power: bool = True, label: str = "",
                 wind_mode: str = "frozen", include_turn_power: bool = False,
                 stall_margin: float = 1.05, truth_seed: Optional[int] = 42,
                 ref_cl_max: Optional[float] = None):
        """
        v2 additions (all default to v1 behaviour for reproducibility):
          wind_mode: 'frozen'   -- wind field pre-sampled once at the nominal
                        schedule (v1; fast, but optimizers "see" a fixed wind)
                     'dynamic'  -- wind re-sampled at each candidate schedule's
                        actual times (honest MPC; forecast-error studies)
          include_turn_power: banked-turn load factor from the path curvature
                        (loiter circles in wind cost extra induced power)
          stall_margin: lower-bound margin on the stall speed when the vehicle
                        defines CL_max (1.05 = fly at least 5% above v_stall)
          truth_seed:   re-seeds the environment's stochastic parts (gusts,
                        Dryden noise) before every dynamic re-sampling, so
                        the 'truth' wind is a *deterministic* function of the
                        candidate schedule. None = leave the RNG advancing
                        (non-deterministic; not recommended for studies).
          ref_cl_max:  v2.4 (audit AE-126): diagnostic stall limit for the
                        stall-aware reference when the vehicle itself defines
                        no CL_max (naive protocol).  None = use the vehicle's
                        CL_max when present, else no reference bound.
        """
        self.env = env
        self.mission_obj = mission
        self.uav = uav
        self.battery = battery
        self.v_baseline = float(v_baseline)
        self.v_bounds = (float(v_bounds[0]), float(v_bounds[1]))
        self.N = int(N)
        self.include_climb_power = bool(include_climb_power)
        self.label = label or type(uav).__name__
        if wind_mode not in ("frozen", "dynamic"):
            raise ValueError("wind_mode must be 'frozen' or 'dynamic'")
        self.wind_mode = str(wind_mode)
        self.include_turn_power = bool(include_turn_power)
        self.stall_margin = float(stall_margin)
        self.truth_seed = None if truth_seed is None else int(truth_seed)
        self.ref_cl_max = (None if ref_cl_max is None else float(ref_cl_max))
        self._last_CL_req = None
        self._env_states_cur = None
        self.stall_bound_diagnostics = {}

        self.base_mass = float(getattr(uav, "mass", 0.0))
        self.eta_vehicle = float(getattr(uav, "eta", 0.7))

        # Module 2: mission plan
        if isinstance(mission, MissionPlan):
            self.plan = mission
            self._mission_is_object = False
        elif hasattr(mission, "build_for_environment"):
            # paper planner missions (RRT*/A*/WA-LPA*) plan inside the
            # selected environment, then fly as a normal MissionPlan
            self.plan = mission.build_for_environment(env, N)
            self._mission_is_object = True
        else:
            self.plan = mission.build(N)
            self._mission_is_object = True

        # Module 1: frozen wind field sampled along the mission path
        self.env_states = self._sample_environment()
        self._combined_env = self._build_combined_env()

    # --------------------------------------------------------
    # Environment sampling (Module 1 -> path frame)
    # --------------------------------------------------------
    def _sample_environment(self) -> List[EnvironmentState]:
        pos = self.plan.positions
        N = len(pos)
        dist = self.plan.distance_m
        v_nom = max(self.plan.v_nominal, EPS)

        # nominal-time schedule for wind sampling (frozen-field assumption)
        dx = np.diff(dist, prepend=dist[0])
        dt_nom = dx / v_nom
        times = np.cumsum(dt_nom)

        # unit tangent vectors along the path (stored for dynamic re-sampling)
        tangents = np.zeros((N, 3))
        last_t = np.array([1.0, 0.0, 0.0])
        for i in range(N - 1):
            seg = pos[i + 1] - pos[i]
            n = np.linalg.norm(seg)
            last_t = seg / n if n > EPS else last_t
            tangents[i] = last_t
        tangents[N - 1] = last_t
        self._tangents = tangents

        states = []
        for i in range(N):
            st = self.env.update_state(float(times[i]), pos[i])
            states.append(self._point_env_state(st, pos[i], tangents[i]))
        return states

    @staticmethod
    def _path_frame_basis(tangent: np.ndarray) -> np.ndarray:
        """Return an orthonormal path frame whose first axis is the tangent.

        The second and third axes span the cross-track plane.  A reference
        vector is selected away from the tangent to avoid a near-zero cross
        product for nearly vertical paths.  The returned matrix stores basis
        vectors as columns, so ``basis.T @ wind`` gives path-frame components.
        """
        t = np.asarray(tangent, dtype=float).reshape(3)
        norm = float(np.linalg.norm(t))
        if not np.isfinite(norm) or norm <= EPS:
            raise ValueError("path tangent must be finite and non-zero")
        t = t / norm
        reference = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(reference, t))) > 0.95:
            reference = np.array([0.0, 1.0, 0.0])
        n = np.cross(reference, t)
        n_norm = float(np.linalg.norm(n))
        if n_norm <= EPS:
            raise ValueError("could not construct a stable path-frame normal")
        n /= n_norm
        b = np.cross(t, n)
        b /= max(float(np.linalg.norm(b)), EPS)
        return np.column_stack((t, n, b))

    def _point_env_state(self, st: dict, pos_i: np.ndarray,
                         tangent: np.ndarray) -> EnvironmentState:
        """Convert an inertial environment sample into local path coordinates.

        The fixed-wing reduced-order model represents ground velocity along
        local +x.  Rotate the *entire* wind vector into the path frame so its
        along-track, cross-track and remaining normal components all
        contribute to relative-airspeed magnitude.  The stall lower bound
        separately uses the along-track and perpendicular components.
        """
        wind = np.asarray(st["wind_vec"], dtype=float).reshape(3)
        basis = self._path_frame_basis(tangent)
        wind_path = basis.T @ wind
        return EnvironmentState(
            wind_vec=wind_path,
            air_density=float(st.get("air_density", 1.225)),
            temperature=st.get("temperature"),
            pressure=st.get("pressure"),
            altitude=float(pos_i[2]),
            irradiance=st.get("irradiance"),
        )

    def _sample_env_dynamic(self, v: np.ndarray):
        """
        v2: re-sample the wind field at the *actual* time schedule of a
        candidate speed profile (unfreezes the frozen-field assumption so
        MPC vs full-horizon comparisons and forecast-error studies are
        physically meaningful). Returns (env_states, combined_env).
        """
        # deterministic 'truth' realization: reset the stochastic parts so
        # every evaluation of the same schedule sees the same gusts
        if self.truth_seed is not None:
            if hasattr(self.env, "reset_stochastic_state"):
                self.env.reset_stochastic_state(self.truth_seed)
            elif hasattr(self.env, "rng"):
                self.env.rng = np.random.RandomState(self.truth_seed)
        pos = self.plan.positions
        dt = compute_dt_from_distance(self.plan.distance_m, v)
        times = np.cumsum(dt)
        states = []
        for i in range(len(pos)):
            st = self.env.update_state(float(times[i]), pos[i])
            states.append(self._point_env_state(st, pos[i], self._tangents[i]))
        combined = self._build_combined_env_from(states)
        return states, combined

    def _build_combined_env_from(self, states: List[EnvironmentState]) -> EnvironmentState:
        N = len(states)
        W = np.stack([es.wind_vec for es in states])          # (N,3)
        rho = np.array([es.air_density for es in states])     # (N,)
        alt = np.array([es.altitude if es.altitude is not None else 0.0
                        for es in states])
        temps = [es.temperature for es in states]
        press = [es.pressure for es in states]
        irr = np.array([es.irradiance if es.irradiance is not None else np.nan for es in states])
        return EnvironmentState(
            wind_vec=W, air_density=rho,
            temperature=np.array([t if t is not None else 288.15 for t in temps]),
            pressure=np.array([p if p is not None else 101325.0 for p in press]),
            altitude=alt, irradiance=irr,
        )

    def _build_combined_env(self) -> EnvironmentState:
        """One EnvironmentState holding per-point arrays (vectorized eval)."""
        return self._build_combined_env_from(self.env_states)

    # --------------------------------------------------------
    # Vehicle power adapter (Module 3, all vehicle classes)
    # --------------------------------------------------------
    def vehicle_power(self, v, env_state, load_factor=None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return (Va, P_req) for any vehicles_v1/v2 vehicle class.
        v2: `load_factor` (scalar or (N,) array, L/W) is forwarded to stall-
        aware vehicle models; the Fixed_Wing CL requirement is captured in
        self._last_CL_req for stall constraints.
        """
        if hasattr(self.uav, "eval_power"):                    # Fixed_Wing (v2)
            Va, P, CL_req, _CL_eff, _rho = self.uav.eval_power(
                v, env_state, load_factor=1.0 if load_factor is None else load_factor)
            self._last_CL_req = np.asarray(CL_req, dtype=float).reshape(-1)
            return Va, P
        self._last_CL_req = None
        if hasattr(self.uav, "power_profile"):                 # Fixed_Wing (v1-style)
            return self.uav.power_profile(v, env_state)
        if hasattr(self.uav, "thrust_and_power"):                 # Multirotor
            Va, _rho = self.uav.coff(v, env_state)
            if load_factor is None:
                _T, P = self.uav.thrust_and_power(Va, env_state)
            else:
                _T, P = self.uav.thrust_and_power(Va, env_state,
                                                  load_factor=load_factor)
            return Va, P
        if hasattr(self.uav, "coff") and hasattr(self.uav, "power"):
            Va, CD, CL, rho = self.uav.coff(v, env_state)[:4]     # Hybrid/Flapping/Glider
            D = self.uav.drag(rho, CD, Va)
            if isinstance(self.uav, Hybrid_VTOL):
                P = self.uav.power(Va, D, env_state)
            else:
                P = self.uav.power(Va, D)
            return Va, P
        raise TypeError(f"Unsupported vehicle class {type(self.uav).__name__}")

    # --------------------------------------------------------
    # Core evaluation (Modules 3 + climb correction)
    # --------------------------------------------------------
    def _aero_power(self, v_profile: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Evaluator for optimizers: v_profile -> (Va, P_total, dt).
        Payload-aware (mission payload schedule), climb-corrected, and v2-
        aware: re-samples the wind for the candidate schedule when
        wind_mode='dynamic' and adds banked-turn load factors when
        include_turn_power=True.
        """
        v = np.maximum(np.asarray(v_profile, dtype=float), EPS)
        payload = self.plan.payload_kg
        N = len(v)

        if self.wind_mode == "dynamic":
            env_states, combined = self._sample_env_dynamic(v)
            self._env_states_cur = env_states
        else:
            self._env_states_cur = None
            env_states, combined = self.env_states, self._combined_env

        if self.include_turn_power:
            n_load = self._load_factors(v)
        else:
            n_load = None

        if np.ptp(payload) < 1e-12:
            # fast path: constant payload -> single vectorized call
            self.uav.mass = self.base_mass + float(payload[0])
            try:
                Va, P_aero = self.vehicle_power(v, combined, load_factor=n_load)
            finally:
                self.uav.mass = self.base_mass
        else:
            # varying payload (e.g. delivery drops) -> per-point evaluation
            Va = np.empty(N)
            P_aero = np.empty(N)
            cl_req = np.empty(N)
            for i in range(N):
                self.uav.mass = self.base_mass + float(payload[i])
                try:
                    lf = None if n_load is None else float(n_load[i])
                    Va_i, P_i = self.vehicle_power(v[i:i + 1], env_states[i],
                                                   load_factor=lf)
                finally:
                    self.uav.mass = self.base_mass
                Va[i] = float(np.asarray(Va_i).reshape(-1)[0])
                P_aero[i] = float(np.asarray(P_i).reshape(-1)[0])
                cl_req[i] = float(np.asarray(self._last_CL_req).reshape(-1)[0]) \
                    if self._last_CL_req is not None else np.nan
            self._last_CL_req = cl_req

        dt = compute_dt_from_distance(self.plan.distance_m, v)
        P_climb = self._climb_power(dt, payload) if self.include_climb_power \
            else np.zeros(N)
        P_total = P_aero + P_climb
        return Va, P_total, dt

    def _optimizer_evaluator(self, v_profile):
        """Return the same primary-storage energy representation used in evaluate().

        Optimizers receive an equivalent per-segment power so their integral is
        exactly the final energy-system metric, including PV, source limits,
        storage losses, curtailment, and unmet demand penalties.
        """
        Va, P_total, dt = self._aero_power(v_profile)
        env_states = self._env_states_cur if self._env_states_cur is not None else self.env_states
        _soc, E_seg, _cum = self.battery.soc_trajectory_from_power(P_total, dt, env_states)
        P_equiv = np.divide(np.asarray(E_seg) * 3600.0, np.maximum(dt, EPS))
        diag = getattr(self.battery, "last_diagnostics", {})
        unmet = np.asarray(diag.get("unmet_power_W", np.zeros(len(P_total))))
        # Penalize unmet demand in the optimization objective instead of hiding it.
        P_equiv = P_equiv + unmet * 1e3
        return Va, P_equiv, dt

    def _load_factors(self, v: np.ndarray) -> np.ndarray:
        """
        v2: coordinated-bank load factor n = sqrt(1 + (v^2 kappa / g)^2)
        from the path curvature kappa (1/m). Level straight segments give
        n = 1 (no change vs v1).
        """
        kappa = self.path_curvature()
        a_c = (np.asarray(v, dtype=float) ** 2) * kappa
        return np.sqrt(1.0 + (a_c / 9.81) ** 2)

    def path_curvature(self) -> np.ndarray:
        """Smoothed discrete (Menger) curvature of the mission path [1/m]."""
        if getattr(self, "_kappa", None) is not None:
            return self._kappa
        pos = np.asarray(self.plan.positions, dtype=float)
        N = len(pos)
        kappa = np.zeros(N)
        if N >= 3:
            p1, p2, p3 = pos[:-2], pos[1:-1], pos[2:]
            a = p2 - p1
            b = p3 - p2
            c = p3 - p1
            na = np.linalg.norm(a, axis=1)
            nb = np.linalg.norm(b, axis=1)
            nc = np.linalg.norm(c, axis=1)
            cross = np.linalg.norm(np.cross(a, b), axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                k_mid = 2.0 * cross / np.maximum(na * nb * nc, EPS)
            kappa[1:-1] = np.nan_to_num(k_mid)
            kappa[0], kappa[-1] = kappa[1], kappa[-2]
            # light smoothing (window 5) to kill discretization noise
            if N >= 5:
                kernel = np.ones(5) / 5.0
                kappa = np.convolve(kappa, kernel, mode="same")
                kappa[0], kappa[-1] = kappa[1], kappa[-2]
        self._kappa = kappa
        return kappa

    def _stall_cl_max(self, cl_max_override: Optional[float] = None):
        """(cl_max, source) used for stall bookkeeping.

        Order: an explicit override (the diagnostic reference limit of the
        naive protocol), then the vehicle's own CL_max, then None (no stall
        bookkeeping is possible - stated honestly in the row flags)."""
        if cl_max_override is not None:
            return float(cl_max_override), "override"
        cl = getattr(self.uav, "CL_max", None)
        return (None if cl is None else float(cl)), "vehicle"

    def _stall_box(self, cl_max_override: Optional[float] = None) -> np.ndarray:
        """Per-point (v_min, v_max) stall-safe speed box.

        The lower bound enforces the required relative-airspeed magnitude.
        In the local path frame, Va^2 = (v - w_parallel)^2 + |w_perp|^2.
        On the forward-flight branch this gives
        v >= w_parallel + sqrt(max(0, (stall_margin*v_stall)^2-|w_perp|^2)).
        The perpendicular wind therefore contributes to the airspeed and
        stall bound, while lateral control authority/crab-angle feasibility
        remains outside this reduced-order model.
        v2.4 (audit AE-123): points where stall-safe airspeed exceeds v_max
        leave an EMPTY envelope; the diagnostics record them, a RuntimeWarning
        is emitted once per framework, and the returned box stays valid
        (lo <= hi) with the best-effort schedule pinned at v_max.
        """
        v_lo, v_hi = self.v_bounds
        lo = np.full(self.N, v_lo)
        cl_max, _src = self._stall_cl_max(cl_max_override)
        stall_fn = getattr(self.uav, "stall_speed", None)
        if cl_max is not None and callable(stall_fn):
            rho = np.array([float(np.asarray(es.air_density).reshape(-1)[0])
                            for es in self.env_states], dtype=float)
            # Stall speed depends on the instantaneous aircraft mass.  A
            # delivery mission therefore needs a pointwise payload-aware
            # bound, not the empty-airframe bound used in v2.1.
            payload = np.asarray(self.plan.payload_kg, dtype=float)
            masses = self.base_mass + payload
            n_load = self._load_factors(np.full(self.N, self.v_baseline)) \
                if self.include_turn_power else np.ones(self.N)
            v_stall = np.array([
                float(np.sqrt(2.0 * masses[i] * self.uav.g * n_load[i] /
                              (rho[i] * self.uav.S * cl_max)))
                for i in range(self.N)
            ])
            wind_path = np.array([
                np.asarray(es.wind_vec, dtype=float).reshape(3)
                for es in self.env_states
            ], dtype=float)
            w_along = wind_path[:, 0]
            w_perp_sq = np.sum(wind_path[:, 1:] ** 2, axis=1)
            required_airspeed = v_stall * self.stall_margin
            along_component_required = np.sqrt(
                np.maximum(required_airspeed ** 2 - w_perp_sq, 0.0)
            )
            lo = np.maximum(lo, w_along + along_component_required)
        raw_lo = lo.copy()
        empty = raw_lo > v_hi + 1e-12
        self.stall_bound_diagnostics = {
            "cl_max": cl_max,
            "cl_max_source": _src,
            "n_empty": int(np.sum(empty)),
            "empty_points": np.where(empty)[0].tolist(),
            "v_stall_max": float(np.max(raw_lo)) if len(raw_lo) else 0.0,
            "v_max": float(v_hi),
        }
        if np.any(empty):
            import warnings as _w
            _w.warn("stall-envelope EMPTY at %d of %d points: the stall-safe "
                    "airspeed exceeds v_max there, no admissible speed exists "
                    "(audit AE-123); best-effort schedules pin those points at "
                    "v_max and are flagged infeasible" % (int(np.sum(empty)), self.N),
                    RuntimeWarning, stacklevel=2)
        lo = np.minimum(lo, v_hi)                      # keep the box valid
        return np.column_stack([lo, np.full(self.N, v_hi)])

    def auto_bounds(self) -> np.ndarray:
        """Stall-safe speed box for the vehicle's own CL_max (public API)."""
        cl_max = getattr(self.uav, "CL_max", None)
        if cl_max is None:
            self.stall_bound_diagnostics = {"cl_max": None,
                                            "cl_max_source": "none",
                                            "n_empty": 0, "empty_points": [],
                                            "v_stall_max": 0.0,
                                            "v_max": float(self.v_bounds[1])}
            return np.column_stack([np.full(self.N, self.v_bounds[0]),
                                    np.full(self.N, self.v_bounds[1])])
        return self._stall_box(None)

    # --------------------------------------------------------
    # Stall-aware constant-speed references (audit AE-126)
    # --------------------------------------------------------
    def stallaware_reference(self, box: Optional[np.ndarray] = None,
                             baseline: Optional[EvalResult] = None) -> EvalResult:
        """The naive constant-speed schedule projected onto the stall box.

        This is the *admissible* constant-speed comparison rule: exactly the
        v2.3 baseline, except points that violate the stall-safe airspeed
        bound are clipped into the box.  When the vehicle defines no CL_max
        (and no diagnostic ref_cl_max is set) the rule degenerates to the
        naive baseline itself."""
        if box is None:
            box = self.auto_bounds()
        if baseline is None:
            baseline = self.evaluate(np.full(self.N, self.v_baseline),
                                     label="Baseline")
        if box is None:
            return baseline
        v_rule = np.clip(np.full(self.N, self.v_baseline), box[:, 0], box[:, 1])
        er = self.evaluate(v_rule, label="StallAware reference")
        er.info["stall_feasible"] = True
        return er

    def stallaware_rule(self, alpha: float, box: Optional[np.ndarray] = None,
                        baseline: Optional[EvalResult] = None) -> EvalResult:
        """Scaled constant-speed rule ``clip(alpha * v_baseline, lo_i, hi_i)``.

        alpha = 1 reproduces :meth:`stallaware_reference`; larger alpha flies
        faster (shorter duration), smaller slower.  The returned EvalResult
        carries info['time_matched_target_s'] = None (no target) and its own
        unmet/stall bookkeeping."""
        if box is None:
            box = self.auto_bounds()
        if baseline is None:
            baseline = self.evaluate(np.full(self.N, self.v_baseline),
                                     label="Baseline")
        v_rule = np.clip(alpha * np.full(self.N, self.v_baseline),
                         box[:, 0], box[:, 1])
        er = self.evaluate(v_rule, label="StallAware rule(alpha=%.4f)" % float(alpha))
        d = er.info.get("energy_diagnostics", {})
        up = np.asarray(d.get("unmet_power_W", np.zeros(self.N)), dtype=float)
        unmet_wh = float(np.sum(np.nan_to_num(up) * er.dt / 3600.0))
        er.info["unmet_energy_Wh"] = unmet_wh
        er.info["stall_feasible"] = True
        er.info["time_matched_target_s"] = None
        return er

    def stallaware_rule_for_time(self, time_s: float,
                                 box: Optional[np.ndarray] = None,
                                 baseline: Optional[EvalResult] = None,
                                 iters: int = 30) -> Optional[EvalResult]:
        """Bisect alpha so the rule's duration matches ``time_s``.

        The rule family is monotone decreasing in alpha; alpha=0 gives the
        slowest schedule T(0) (all points at the box lower bound, but at
        least the box floor), alpha = v_hi / v_baseline the fastest
        (all points at v_hi).  Returns None when ``time_s`` lies outside
        [T(a_hi), T(0)] - then NO admissible constant-speed rule of this
        family reproduces the strategy's duration and the duration-matched
        metric is undefined (NaN) rather than faked."""
        if box is None:
            box = self.auto_bounds()
        if baseline is None:
            baseline = self.evaluate(np.full(self.N, self.v_baseline),
                                     label="Baseline")
        a_hi = float(self.v_bounds[1]) / max(self.v_baseline, EPS)
        slow = self.stallaware_rule(0.0, box, baseline)
        fast = self.stallaware_rule(a_hi, box, baseline)
        t_slow, t_fast = float(slow.time_s), float(fast.time_s)
        if not (t_fast <= time_s <= t_slow) or time_s <= 0.0:
            return None
        lo_a, hi_a = 0.0, a_hi
        best = slow if abs(slow.time_s - time_s) < abs(fast.time_s - time_s) else fast
        for _ in range(int(iters)):
            mid = 0.5 * (lo_a + hi_a)
            er = self.stallaware_rule(mid, box, baseline)
            best = er
            if abs(er.time_s - time_s) < 1e-6:
                break
            if er.time_s > time_s:          # too slow -> fly faster
                lo_a = mid
            else:
                hi_a = mid
        er = self.stallaware_rule(0.5 * (lo_a + hi_a), box, baseline)
        er.info["time_matched_target_s"] = float(time_s)
        er.info["stallaware_tm_alpha"] = float(0.5 * (lo_a + hi_a))
        return er

    def forecast_gap(self, v_profile: np.ndarray) -> dict:
        """
        v2: evaluate the same schedule against the frozen 'forecast' wind and
        the time-resampled 'truth' wind -- the forecast-error quantity behind
        the MPC-vs-full-horizon robustness study (T2).
        """
        mode = self.wind_mode
        self.wind_mode = "frozen"
        er_f = self.evaluate(np.asarray(v_profile, dtype=float), label="forecast")
        self.wind_mode = "dynamic"
        er_d = self.evaluate(np.asarray(v_profile, dtype=float), label="truth")
        self.wind_mode = mode
        return {"E_frozen_Wh": er_f.E_total_Wh, "E_dynamic_Wh": er_d.E_total_Wh,
                "gap_Wh": er_d.E_total_Wh - er_f.E_total_Wh,
                "gap_pct": 100.0 * (er_d.E_total_Wh - er_f.E_total_Wh)
                / max(er_f.E_total_Wh, EPS)}

    def _climb_power(self, dt: np.ndarray, payload: np.ndarray) -> np.ndarray:
        """P_climb = m*g*climb_rate/eta for altitude-gaining segments."""
        z = self.plan.positions[:, 2]
        dh = np.diff(z, prepend=z[0])
        safe_dt = np.maximum(dt, EPS)
        climb_rate = np.where(dt > EPS, dh / safe_dt, 0.0)
        m_eff = self.base_mass + np.asarray(payload, dtype=float)
        return np.where(climb_rate > 0.0, m_eff * 9.81 * climb_rate / max(self.eta_vehicle, EPS), 0.0)

    def evaluate(self, v_profile: np.ndarray, label: str = "Baseline") -> EvalResult:
        """Full evaluation: vehicle power -> battery SOC trajectory."""
        Va, P_total, dt = self._aero_power(v_profile)
        P_aero_only = P_total - self._climb_power(dt, self.plan.payload_kg) \
            if self.include_climb_power else P_total
        env_states = self._env_states_cur if self._env_states_cur is not None \
            else self.env_states
        SOC, _E_seg, _E_cum = self.battery.soc_trajectory_from_power(
            P_total, dt, env_states)
        # net energy bookkeeping (handles solar surplus / fuel separately)
        E_net = np.asarray(_E_cum)[-1] if len(_E_cum) else 0.0
        cl_max_value = getattr(self.uav, "CL_max", None)
        stall_ok = (self._last_CL_req is None or cl_max_value is None or
                    float(np.nanmax(self._last_CL_req)) <= float(cl_max_value))
        # unmet-energy bookkeeping (v2.4, audits AE-124/AE-125): what the
        # battery could not deliver, in Wh, integrated from its own
        # diagnostics; zero-length segments never count as unmet.
        d = getattr(self.battery, "last_diagnostics", {})
        up = np.asarray(d.get("unmet_power_W", np.zeros(len(dt))), dtype=float)
        if len(up) != len(dt):
            up = np.zeros(len(dt))
        unmet_wh = float(np.sum(np.nan_to_num(up) * dt / 3600.0))
        return EvalResult(
            label=label, v=np.asarray(v_profile, dtype=float).copy(),
            Va=Va, P_aero=P_aero_only, P_climb=P_total - P_aero_only,
            P_total=P_total, dt=dt, time_s=float(np.sum(dt)),
            SOC=SOC, E_total_Wh=float(E_net),
            payload_kg=self.plan.payload_kg.copy(),
            w_along=np.array([float(es.wind_vec[0]) for es in env_states]),
            info={"energy_diagnostics": d,
                  "cl_max": cl_max_value, "stall_feasible": stall_ok,
                  "unmet_energy_Wh": unmet_wh},
        )

    # --------------------------------------------------------
    # Optimization entry point (Module 5)
    # --------------------------------------------------------
    def optimize(self, optimizers: Optional[Sequence] = None,
                 enforce_stall: bool = True) -> FrameworkResult:
        """
        Run baseline + optimization strategies.
        `optimizers` defaults to the three demo strategies
        (Primary / Secondary / MPC). Any optimizer_v1 speed optimizer
        with `.optimize(evaluator, distance, v_baseline, v_bounds)` works.

        v2: when the vehicle defines CL_max and `enforce_stall` is True the
        speed bounds are per-point stall-safe (v_min = 1.05 x v_stall at the
        local density) and SLSQP additionally receives a CL_req <= CL_max
        constraint. Vehicles without CL_max behave exactly like v1.
        """
        if optimizers is None:
            optimizers = [FullHorizonEnergyOptimizer(),
                          SmoothedTimeConstrainedOptimizer(),
                          MPCRecedingHorizonOptimizer()]

        v0 = np.full(self.N, self.v_baseline)
        baseline = self.evaluate(v0, label="Baseline")

        bounds = self.auto_bounds() if enforce_stall else self.v_bounds
        stale_diag = self.stall_bound_diagnostics      # may be from an older call
        extra = None
        cl_max = getattr(self.uav, "CL_max", None)
        if enforce_stall and cl_max is not None:
            def _stall_cons(v):
                self._aero_power(v)              # refreshes _last_CL_req
                if self._last_CL_req is None:
                    return 1.0
                return float(cl_max - np.max(self._last_CL_req))
            extra = [{'type': 'ineq', 'fun': _stall_cons}]

        # ------- stall-aware reference + feasibility facts (v2.4, AE-126) --
        import warnings as _warnings
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            sa_box = self._stall_box(self.ref_cl_max)
        sa_ref = self.stallaware_reference(sa_box, baseline)
        sa_diag = self.stall_bound_diagnostics
        sa_ref.info["stallaware_box_empty"] = bool(sa_diag.get("n_empty", 0))
        sa_empty = int(sa_diag.get("n_empty", 0))
        sa_unmet = float(sa_ref.info.get("unmet_energy_Wh", 0.0))
        sa_feasible = sa_unmet <= 1e-9
        base_unmet = float(baseline.info.get("unmet_energy_Wh", 0.0))
        base_e_ok = base_unmet <= 1e-9
        # the naive protocol (no vehicle CL_max): diagnostic reference only
        if cl_max is None and self.ref_cl_max is not None:
            sa_ref = sa_ref      # diagnostic rule, never enforced on strategies
        # restore the enforce_stall diagnostics for the optimizer box
        if enforce_stall and cl_max is not None:
            self.stall_bound_diagnostics = sa_diag
        elif stale_diag:
            self.stall_bound_diagnostics = stale_diag

        strategies: List[EvalResult] = []
        infeasibility: List[str] = []
        for opt in optimizers:
            optimizer_started = time.perf_counter()
            try:
                try:
                    res = opt.optimize(self._optimizer_evaluator, self.plan.distance_m,
                                       self.v_baseline, bounds,
                                       extra_constraints=extra)
                except TypeError:
                    # user-defined optimizers with the v1 4-argument signature
                    res = opt.optimize(self._optimizer_evaluator, self.plan.distance_m,
                                       self.v_baseline, bounds)
            finally:
                optimizer_runtime_s = max(0.0, time.perf_counter() - optimizer_started)
            er = self.evaluate(res.v, label=opt.name)
            er.saved_pct = 100.0 * (1.0 - er.E_total_Wh / max(baseline.E_total_Wh, EPS))
            er.info.update(res.info)
            solver_completed = bool(getattr(res, "completed", np.all(np.isfinite(res.v))))
            solver_converged = bool(getattr(res, "converged", res.success))
            er.info.update({
                "solver_completed": solver_completed,
                "solver_converged": solver_converged,
                "optimizer_runtime_s": float(optimizer_runtime_s),
                "optimizer_class": type(opt).__name__,
                "nfev": int(er.info.get("nfev", 0) or 0),
                "nit": int(er.info.get("nit", 0) or 0),
            })
            numerical_ok = solver_converged
            er_unmet = float(er.info.get("unmet_energy_Wh", 0.0))
            stall_ok_now = bool(er.info.get("stall_feasible", True))
            # AE-125: the feasibility gate is *energy*, not a spurious
            # unmet_power flag on a zero-length segment.
            physical_ok = stall_ok_now and er_unmet <= 1e-9
            # AE-123: an empty stall envelope is a property of the mission
            # (not of the solver); it is reported per-strategy only when the
            # stall box was actually enforced for this run.
            er_empty = sa_empty if enforce_stall else 0
            er.info["numerical_success"] = numerical_ok
            er.info["solver_completed"] = solver_completed
            er.info["solver_converged"] = solver_converged
            er.info["physical_feasible"] = physical_ok
            er.info["optimizer_success"] = numerical_ok and physical_ok \
                and not er_empty
            er.info["stall_envelope_empty"] = bool(er_empty)
            er.info["stall_empty_points"] = int(er_empty)
            if er_empty:
                er.info["infeasibility_reasons"] = ["stall_envelope_empty"]
            else:
                reasons = []
                if not numerical_ok:
                    reasons.append("optimizer_not_converged")
                if not stall_ok_now:
                    reasons.append("stall_margin_violated")
                if er_unmet > 1e-9:
                    reasons.append("unmet_energy")
                er.info["infeasibility_reasons"] = reasons
            # best-effort schedule: pin empty-envelope points at v_max
            if er_empty and len(sa_diag.get("empty_points", [])):
                idx = np.asarray(sa_diag["empty_points"], dtype=int)
                er.v[idx] = self.v_bounds[1]

            # ---- stall shortfall bookkeeping (driver column) -----------------
            va = np.asarray(er.Va, dtype=float)
            wv = np.asarray(er.w_along, dtype=float)
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                box_i = sa_box
            if box_i is not None:
                need = np.asarray(box_i[:, 0], dtype=float) - wv  # airspeed need
                shortfall = float(np.nanmax(np.maximum(need - va, 0.0))) \
                    if len(va) else 0.0
            else:
                shortfall = 0.0
            er.info["stall_shortfall_mps"] = shortfall

            # ---- the three saving metrics (AE-126) -------------------------
            if sa_ref is not None:
                er.info["stallaware_reference_Wh"] = float(sa_ref.E_total_Wh)
                er.info["stallaware_reference_energy_feasible"] = sa_feasible
                if sa_feasible and sa_ref.E_total_Wh > EPS:
                    er.info["saved_vs_stallaware_pct"] = 100.0 * (
                        1.0 - er.E_total_Wh / sa_ref.E_total_Wh)
                else:
                    er.info["saved_vs_stallaware_pct"] = float("nan")
            # duration-matched rule: only when a matched rule exists
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                tm = self.stallaware_rule_for_time(er.time_s, sa_box, baseline)
            if tm is not None:
                tm_unmet = float(tm.info.get("unmet_energy_Wh", 0.0))
                er.info["stallaware_tm_found"] = True
                er.info["stallaware_tm_alpha"] = float(
                    tm.info.get("stallaware_tm_alpha", float("nan")))
                er.info["stallaware_tm_energy_Wh"] = float(tm.E_total_Wh)
                er.info["stallaware_tm_energy_feasible"] = tm_unmet <= 1e-9
                if tm.E_total_Wh > EPS and er.E_total_Wh >= 0.0:
                    er.info["saved_vs_stallaware_tm_pct"] = 100.0 * (
                        1.0 - er.E_total_Wh / tm.E_total_Wh)
                else:
                    er.info["saved_vs_stallaware_tm_pct"] = float("nan")
            else:
                er.info["stallaware_tm_found"] = False
                er.info["stallaware_tm_alpha"] = float("nan")
                er.info["stallaware_tm_energy_Wh"] = float("nan")
                er.info["stallaware_tm_energy_feasible"] = False
                er.info["saved_vs_stallaware_tm_pct"] = float("nan")
            if not er.info.get("optimizer_success", True):
                infeasibility.append(
                    "stall_envelope_empty" if er_empty else
                    "%s: %s" % (opt.name,
                                ";".join(er.info.get("infeasibility_reasons", []))))
            strategies.append(er)

        env_diag = self._environment_diagnostics()
        return FrameworkResult(
            scenario=self.label, uav_label=type(self.uav).__name__,
            battery_name=getattr(self.battery, "name", type(self.battery).__name__),
            plan=self.plan, baseline=baseline, strategies=strategies,
            stallaware_reference=sa_ref,
            stallaware_reference_energy_feasible=sa_feasible,
            baseline_energy_feasible=base_e_ok,
            baseline_stall_feasible=bool(baseline.info.get("stall_feasible", True)),
            stallaware_box=sa_box,
            infeasibility_summary=infeasibility,
            stall_bound_diagnostics=sa_diag,
            environment_diagnostics=env_diag,
        )

    def _environment_diagnostics(self) -> dict:
        """Return data-coverage facts for imported environmental sources."""
        if not hasattr(self.env, "n_queries"):
            return {"coverage_status": "not_applicable"}
        n = int(getattr(self.env, "n_queries", 0))
        extra = int(getattr(self.env, "n_extrapolated", 0))
        fraction = float(extra / n) if n else 0.0
        if extra == 0:
            status = "within_sampled_domain"
        elif fraction <= 0.05:
            status = "minor_extrapolation"
        elif fraction <= 0.20:
            status = "moderate_extrapolation"
        else:
            status = "high_extrapolation"
        return {
            "method": str(getattr(self.env, "method", "unknown")),
            "method_reason": str(getattr(self.env, "method_reason", "")),
            "requested_method": str(getattr(self.env, "requested_method", "unknown")),
            "queries": n,
            "extrapolated_queries": extra,
            "extrapolation_fraction": fraction,
            "coverage_status": status,
            "note": ("extrapolated values use the configured policy and are not "
                     "observations at the query coordinates"),
        }

    # --------------------------------------------------------
    # Path optimization: altitude layer selection (Module 5)
    # --------------------------------------------------------
    def optimize_altitude(self, altitude_offsets: Sequence[float] = (-150, -75, 0, 75, 150)):
        """
        Evaluate the baseline mission at candidate altitude offsets and
        return the AltitudePathOptimizer result (energy-optimal layer).
        Requires the mission passed as a BaseMission object (not a plan).
        """
        if not self._mission_is_object:
            raise TypeError("optimize_altitude needs a BaseMission object, "
                            "not a pre-built MissionPlan")
        apo = AltitudePathOptimizer(altitude_offsets)

        def altitude_energy_fn(dz: float) -> Tuple[float, float]:
            fw = AeroEndureFramework(
                self.env, self.mission_obj.with_altitude_offset(dz), self.uav,
                self.battery, v_baseline=self.v_baseline, v_bounds=self.v_bounds,
                N=self.N, include_climb_power=self.include_climb_power,
                wind_mode=self.wind_mode,
                include_turn_power=self.include_turn_power,
                label=f"{self.label}@dz{dz:+.0f}")
            er = fw.evaluate(np.full(self.N, self.v_baseline))
            return er.E_total_Wh, er.time_s

        return apo.optimize(altitude_energy_fn)


# ============================================================
# ReportManager (blueprint section 1.7: ReportManager.generate(result))
# ============================================================
class ReportManager:
    """
    Generates the report assets for one or more FrameworkResults:
      * summary CSV (one row per scenario x vehicle x strategy)
      * 2x2 comparison figure per vehicle (speed / airspeed / power / SOC)
      * savings bar chart per vehicle
    and prints the best vehicle-optimizer combination (fills the results
    placeholder of the demo mini-paper).
    """

    @staticmethod
    def generate(scenarios, out_dir: str = "report_assets", make_figures: bool = True,
                 html: bool = False):
        """
        Generate report assets for one or more FrameworkResults.
        v2: html=True also writes a self-contained mission_report.html
        (summary table + embedded figures) next to the CSV.
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # normalize input: single result | dict | list of (name, result)
        if isinstance(scenarios, FrameworkResult):
            items = [(scenarios.scenario, scenarios)]
        elif isinstance(scenarios, dict):
            items = list(scenarios.items())
        else:
            items = [(name, fr) for name, fr in scenarios]

        os.makedirs(out_dir, exist_ok=True)
        rows, figure_paths = [], []
        for scen_name, fr in items:
            fr.scenario = scen_name
            rows.extend(fr.all_rows())

            if make_figures:
                fig_paths = ReportManager._scenario_figures(
                    plt, scen_name, fr, out_dir)
                figure_paths.extend(fig_paths)

        csv_path = os.path.join(out_dir, "summary_results.csv")
        pd.DataFrame(rows).to_csv(csv_path, index=False)

        print("\n================ AeroEndure summary ================")
        for scen_name, fr in items:
            env_diag = fr.environment_diagnostics or {}
            if env_diag.get("extrapolated_queries", 0):
                print("Environment coverage [%s]: %d/%d queries extrapolated "
                      "(%.1f%%; %s)" % (
                          scen_name,
                          env_diag.get("extrapolated_queries", 0),
                          env_diag.get("queries", 0),
                          100.0 * env_diag.get("extrapolation_fraction", 0.0),
                          env_diag.get("coverage_status", "unknown")))
            successful = [r for r in fr.strategies
                          if bool(r.info.get("optimizer_success", True))]
            if successful:
                b = min(successful, key=lambda r: r.E_total_Wh)
                note = ""
                if b.saved_pct > 100.0:
                    note = ("  (net energy < 0: PV surplus recharges the battery; "
                            "SOC ends higher than it started)")
                print(f"Best [{scen_name}] {fr.uav_label}: {b.label} -> "
                      f"{b.E_total_Wh:.2f} Wh ({b.saved_pct:.1f}% saved){note}")
            elif fr.strategies:
                statuses = sorted({str(r.info.get("status", "optimizer_failed"))
                                   for r in fr.strategies})
                print(f"No valid optimizer result [{scen_name}] {fr.uav_label}: "
                      f"{'; '.join(statuses)}. Baseline and failed solver "
                      "diagnostics have been retained in the CSV.")
            else:
                print(f"No optimizer strategies were run [{scen_name}] "
                      f"{fr.uav_label}; baseline retained.")
        best = ReportManager._best_overall(items)
        if best["strategy"] == "n/a":
            print("OVERALL Best UAV = n/a; Best optimizer = n/a; "
                  "no optimizer produced a valid converged result")
        else:
            print(f"OVERALL Best UAV = {best['vehicle']}; Best optimizer = "
                  f"{best['strategy']}; Total energy = {best['saved']:.1f} % saved")
        print(f"Summary CSV   : {csv_path}")
        for p in figure_paths:
            print(f"Figure        : {p}")
        result = {"csv": csv_path, "figures": figure_paths, "best": best}
        if html:
            from aeroendure.reporting import generate_html
            html_path = os.path.join(out_dir, "mission_report.html")
            generate_html(items, html_path, figure_paths=figure_paths,
                          csv_path=csv_path)
            print(f"HTML report   : {html_path}")
            result["html"] = html_path
        print("====================================================")
        return result

    # ---------------- internals ----------------
    @staticmethod
    def _best_overall(items):
        """Return the best converged strategy, or an explicit no-result state.

        Report generation must preserve diagnostics even when every solver
        fails or reaches its iteration limit.  ``FrameworkResult.best`` stays
        strict and continues to raise in that situation; this reporting layer
        must not turn a useful failed-run audit trail into a GUI pipeline error.
        """
        best = {"vehicle": "n/a", "strategy": "n/a", "saved": float("nan"),
                "valid_result": False}
        for _name, fr in items:
            successful = [r for r in fr.strategies
                          if bool(r.info.get("optimizer_success", True))]
            if not successful:
                continue
            b = min(successful, key=lambda r: r.E_total_Wh)
            if not best["valid_result"] or b.saved_pct > best["saved"]:
                best = {"vehicle": fr.uav_label, "strategy": b.label,
                        "saved": float(b.saved_pct), "valid_result": True}
        return best

    @staticmethod
    def _scenario_figures(plt, scen_name, fr, out_dir):
        paths = []
        dist = fr.plan.distance_m
        series = [("Baseline", fr.baseline, "-")] + \
                 [(er.label, er, "--") for er in fr.strategies]

        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        fig.suptitle(f"{scen_name} — {fr.uav_label} ({fr.battery_name})")
        panels = [("Ground Speed (m/s)", "v_g", "v"),
                  ("Airspeed (m/s)", "V_a", "Va"),
                  ("Total Power (W)", "P", "P_total"),
                  ("SOC (fraction)", "SOC", "SOC")]
        for ax, (title, ylabel, attr) in zip(axes.flat, panels):
            for lbl, er, style in series:
                short = lbl.split("(")[0].strip()
                ax.plot(dist, getattr(er, attr), style, label=short,
                        marker="" if style == "-" else ".")
            ax.set_title(title)
            ax.set_xlabel("Distance (m)")
            ax.set_ylabel(ylabel)
            ax.grid(True)
            ax.legend(fontsize=8)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        p = os.path.join(out_dir, f"{scen_name}_{fr.uav_label}_profiles.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths.append(p)

        # savings bar chart
        fig, ax = plt.subplots(figsize=(9, 4.5))
        labels = [er.label.split("(")[0].strip() for er in fr.strategies]
        saved = [er.saved_pct for er in fr.strategies]
        ax.barh(labels, saved, color="#2a7fb8")
        ax.set_xlabel("Energy saved vs baseline (%)")
        ax.set_title(f"{scen_name} — {fr.uav_label}: strategy comparison")
        ax.grid(True, axis="x", alpha=0.3)
        for i, s in enumerate(saved):
            ax.text(s + 0.1, i, f"{s:.1f}%", va="center", fontsize=9)
        fig.tight_layout()
        p = os.path.join(out_dir, f"{scen_name}_{fr.uav_label}_savings.png")
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths.append(p)
        return paths


# ============================================================
# EXAMPLE USAGE (quick self-test, blueprint skeleton 1:1)
# ============================================================
if __name__ == "__main__":
    from aeroendure.environment import TurbulentEnvironment
    from aeroendure.mission import LoiterMission
    from aeroendure.vehicles import Fixed_Wing
    from aeroendure.energy import LithiumBattery
    from aeroendure.optimizer import MPCRecedingHorizonOptimizer

    print("--- Testing Framework Manager (v1) ---")
    env = TurbulentEnvironment(turbulence_model='VonKarman', base_speed=6.0, seed=42)
    mission = LoiterMission(center=(0, 0, 500), radius=250, n_loops=2, v_nominal=15)
    uav = Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08, eta_prop=0.7)
    battery = LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0)

    framework = AeroEndureFramework(env, mission, uav, battery,
                                    v_baseline=15.0, v_bounds=(8.0, 28.0))
    optimizer = MPCRecedingHorizonOptimizer(horizon=12)
    result = framework.optimize([optimizer])
    ReportManager.generate([("skeleton_test", result)], out_dir="report_assets_test")

    er = result.best
    print(f"Loiter distance {result.plan.total_distance:.0f} m, "
          f"mean tailwind {np.mean([es.wind_vec[0] for es in framework.env_states]):+.2f} m/s")
    print(f"Baseline {result.baseline.E_total_Wh:.2f} Wh -> best {er.E_total_Wh:.2f} Wh "
          f"({er.saved_pct:.1f}% saved), SOC end {er.soc_end:.3f}")
