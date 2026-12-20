# -*- coding: utf-8 -*-
"""
AeroEndure Module 4: Power and Battery System Modeling (v1)
===========================================================
Implements the energy-system classes promised in the AeroEndure
Architecture Blueprint (Module 4: Power and Battery System Modeling):

  - LithiumBattery         : Li-Ion / Li-Po discharge model with load- and
                             temperature-dependent efficiency (upgrade of the
                             simple LiIonBattery used in the demo notebook)
  - HydrogenFuelCell       : high-density continuous-output system
  - SolarHybridSystem      : battery + photovoltaic energy harvesting
  - HybridCombustionSystem : battery supported by an onboard generator
  - CustomPowerSystem      : user-defined power flow equations

Common interface
----------------
Every class implements::

    soc_trajectory_from_power(P_demand_W, dt_s, env_states=None)
        -> (SOC, E_seg_Wh, E_cum_Wh)

  P_demand_W : (N,) electrical power demanded by the vehicle (W)
  dt_s       : (N,) segment durations (s)
  env_states : optional environment information. Either
               - None                     -> nominal conditions
               - a single EnvironmentState (vehicles_v1)
               - a list of N EnvironmentState snapshots (per path point)
  Returns
    SOC     : (N,) state of charge / remaining fuel fraction in [0, 1]
    E_seg   : (N,) net energy drawn from the primary storage per segment (Wh)
    E_cum   : (N,) cumulative energy drawn from primary storage (Wh)

The models are *stateless* (function of inputs only), so they can be
called repeatedly inside optimizers without carrying hidden state.
"""

from typing import Optional, Sequence
import numpy as np

EPS = 1e-8

def _power_time_inputs(P_demand_W, dt_s):
    """Validate and normalize a segment-wise load and time-step pair.

    Negative electrical demand is rejected: regenerative operation is not part
    of this discharge-only interface and silently clipping it to zero hides a
    sign/convention error. Scalar pairs are accepted as one-segment inputs.
    """
    P = np.asarray(P_demand_W, dtype=float)
    dt = np.asarray(dt_s, dtype=float)
    if P.ndim == 0:
        P = P.reshape(1)
    if dt.ndim == 0:
        dt = dt.reshape(1)
    if P.ndim != 1 or dt.ndim != 1:
        raise ValueError("P_demand_W and dt_s must be one-dimensional arrays")
    if P.shape != dt.shape:
        raise ValueError("P_demand_W and dt_s must have identical shapes")
    if np.any(~np.isfinite(P)) or np.any(~np.isfinite(dt)):
        raise ValueError("power demand and time steps must contain only finite values")
    if np.any(P < 0.0):
        raise ValueError("negative power demand is not supported; regenerative power requires a separate charging model")
    if np.any(dt < 0.0):
        raise ValueError("time steps must be non-negative")
    return P, dt

def _power_inputs(P_demand_W):
    """Validate a segment-wise non-negative finite power vector."""
    P = np.asarray(P_demand_W, dtype=float)
    if P.ndim == 0:
        P = P.reshape(1)
    if P.ndim != 1 or np.any(~np.isfinite(P)) or np.any(P < 0.0):
        raise ValueError("power demand must be a finite, non-negative 1-D array")
    return P

def _bounded_parameter(name, value, lower=None, upper=None, lower_open=False, upper_open=False):
    """Validate a finite scalar parameter against an optional interval."""
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if lower is not None and (value <= lower if lower_open else value < lower):
        op = ">" if lower_open else ">="
        raise ValueError(f"{name} must be {op} {lower}")
    if upper is not None and (value >= upper if upper_open else value > upper):
        op = "<" if upper_open else "<="
        raise ValueError(f"{name} must be {op} {upper}")
    return value

# Physics constants
H2_LHV_KWH_PER_KG = 33.33   # hydrogen lower heating value (kWh/kg)
GASOLINE_KWH_PER_KG = 12.5  # gasoline specific energy (kWh/kg)
F_FARADAY = 96485.0         # Faraday constant (C/mol)
M_H2_KG_PER_MOL = 2.016e-3  # molar mass of H2 (kg/mol)


def _env_arrays(env_states, N: int, *, require_irradiance: bool = False):
    """Normalize environmental irradiance (W/m²) and temperature (°C).

    EnvironmentState.temperature is Kelvin by contract. Irradiance supplied
    to SolarHybridSystem must be plane-of-array (POA) irradiance in W/m²;
    raw GHI must first be transposed using panel geometry. Custom snapshots may
    declare ``temperature_unit='C'`` explicitly. Missing temperature uses the
    nominal 25 °C assumption. With no environment, the legacy reference case
    is 800 W/m² and 25 °C. SolarHybridSystem requires an irradiance value in
    every supplied snapshot; an explicit zero remains a valid night-time value.
    """
    N = int(N)
    if N < 0:
        raise ValueError("N must be non-negative")
    if env_states is None:
        return np.full(N, 800.0), np.full(N, 25.0)
    snaps = list(env_states) if isinstance(env_states, (list, tuple)) else [env_states] * N
    if len(snaps) != N:
        raise ValueError(f"env_states list must have length {N}, got {len(snaps)}")
    irr = np.full(N, np.nan, dtype=float)
    tmp = np.full(N, 25.0, dtype=float)
    for i, st in enumerate(snaps):
        if isinstance(st, dict):
            ir, te = st.get("irradiance"), st.get("temperature")
            unit = st.get("temperature_unit", "K")
        else:
            ir, te = getattr(st, "irradiance", None), getattr(st, "temperature", None)
            unit = getattr(st, "temperature_unit", "K")
        if ir is not None:
            ir = float(ir)
            if not np.isfinite(ir) or ir < 0.0:
                raise ValueError(f"irradiance at environment index {i} must be finite and non-negative")
            irr[i] = ir
        if te is not None:
            te = float(te)
            if not np.isfinite(te):
                raise ValueError(f"temperature at environment index {i} must be finite")
            unit = str(unit).strip().lower()
            if unit in ("k", "kelvin"):
                if te <= 0.0:
                    raise ValueError(f"temperature at index {i} must be above 0 K")
                tmp[i] = te - 273.15
            elif unit in ("c", "degc", "celsius", "°c"):
                if te <= -273.15:
                    raise ValueError(f"temperature at index {i} must be above absolute zero")
                tmp[i] = te
            else:
                raise ValueError(f"unsupported temperature_unit {unit!r}; use K or C")
    missing = np.isnan(irr)
    if require_irradiance and np.any(missing):
        indexes = np.flatnonzero(missing).tolist()
        raise ValueError(f"solar environment missing irradiance at indexes {indexes[:10]}")
    # Non-solar consumers retain a nominal irradiance fallback for compatibility.
    irr[missing] = 800.0
    return irr, tmp


# ============================================================
# 1. LithiumBattery
# ============================================================
class LithiumBattery:
    """
    Li-Ion / Li-Po pack model (upgrade of the demo's LiIonBattery).

    Additions over the demo model:
      * internal-resistance terminal-voltage sag -> load-dependent
        discharge efficiency (C-rate curve)
      * temperature-dependent usable-capacity derating
      * charge efficiency for regen/charging in SolarHybridSystem
    """
    def __init__(self, V_nom: float = 22.2, Q_nom_Ah: float = 10.0,
                 R_int_ohm: float = 0.03, eta_charge: float = 0.95,
                 T_ref_C: float = 25.0, temp_derate_per_C: float = 0.006,
                 min_derate: float = 0.7, initial_soc: float = 1.0,
                 name: str = "LithiumBattery"):
        self.name = name
        self.initial_soc = _bounded_parameter("initial_soc", initial_soc, 0.0, 1.0)
        self.V_nom = _bounded_parameter("V_nom", V_nom, 0.0, lower_open=True)
        self.Q_nom = _bounded_parameter("Q_nom_Ah", Q_nom_Ah, 0.0, lower_open=True)
        self.R_int = _bounded_parameter("R_int_ohm", R_int_ohm, 0.0)
        self.eta_charge = _bounded_parameter("eta_charge", eta_charge, 0.0, 1.0, lower_open=True)
        self.T_ref = _bounded_parameter("T_ref_C", T_ref_C)
        self.temp_derate = _bounded_parameter("temp_derate_per_C", temp_derate_per_C, 0.0)
        self.min_derate = _bounded_parameter("min_derate", min_derate, 0.0, 1.0, lower_open=True)
        self.Ecap_Wh = self.V_nom * self.Q_nom

    # --- efficiency curves (blueprint: "efficiency curves vs load and temperature")
    def max_discharge_power_W(self):
        """Maximum bus power of the constant-OCV/series-resistance model.

        For R>0, P=I(V_oc-I R) has a maximum V_oc^2/(4R). This is a property
        of the reduced Thevenin model, not a manufacturer/BMS rating.
        """
        if self.R_int <= 0.0:
            return float("inf")
        return self.V_nom ** 2 / (4.0 * self.R_int)

    def discharge_efficiency(self, P_W):
        """Exact resistive voltage-efficiency for the lower-current root.

        The previous implementation approximated current as P/V_nom. The
        quadratic load relation is solved instead, with requests above the
        model's maximum-power point evaluated at that limit.
        """
        P = _power_inputs(P_W)
        P_use = np.minimum(P, self.max_discharge_power_W())
        if self.R_int <= 0.0:
            return np.ones_like(P_use, dtype=float)
        disc = np.maximum(self.V_nom ** 2 - 4.0 * self.R_int * P_use, 0.0)
        # Numerically stable form of the smaller quadratic root.
        I = np.divide(2.0 * P_use, self.V_nom + np.sqrt(disc),
                      out=np.zeros_like(P_use), where=(self.V_nom + np.sqrt(disc)) > 0.0)
        V_term = np.maximum(self.V_nom - I * self.R_int, 0.0)
        return V_term / self.V_nom

    def capacity_temperature_factor(self, T_C):
        """Usable-capacity derating for cold cells (linear below T_ref)."""
        T = np.asarray(T_C, dtype=float)
        f = 1.0 - self.temp_derate * np.maximum(self.T_ref - T, 0.0)
        return np.clip(f, self.min_derate, 1.0)

    def soc_trajectory_from_power(self, P_demand_W, dt_s, env_states=None):
        P, dt = _power_time_inputs(P_demand_W, dt_s)
        N = len(P)
        _, T_C = _env_arrays(env_states, N)

        p_supported = np.minimum(P, self.max_discharge_power_W())
        eta_dis = self.discharge_efficiency(p_supported)       # (N,)
        cap_factor = self.capacity_temperature_factor(T_C)     # (N,)
        Ecap_usable = self.Ecap_Wh * cap_factor

        # v2.4 (audit AE-102): sequential depletion accounting.  Energy
        # actually left in the pack is spent segment by segment; when the
        # pack empties mid-segment that segment sees the remaining energy
        # averaged over it (partial delivery), and exhausted packs deliver
        # nothing afterwards (v2.3 delivered full power with SOC clipped
        # at 0).  Zero-length segments deliver nothing and count no unmet.
        # Constant usable capacity per run; temperature derating is based on
        # the first sample to keep the state definition unambiguous.
        cap0 = float(Ecap_usable[0]) if N else float(self.Ecap_Wh)
        stored_Wh = self.initial_soc * cap0
        SOC = np.empty(N)
        E_seg = np.empty(N)
        E_cum = np.empty(N)
        delivered = np.empty(N)
        unmet = np.zeros(N)
        draw = np.zeros(N)
        loss = np.zeros(N)
        cum = 0.0
        for i in range(N):
            eta_d = float(eta_dis[i])
            request_Wh = p_supported[i] * dt[i] / 3600.0
            # energy the pack can still give through this segment's
            # discharge path (draw accounts for the conversion loss)
            available_Wh = stored_Wh
            if request_Wh <= 0.0 or dt[i] <= 0.0:
                delivered[i] = 0.0
                unmet[i] = 0.0
                draw[i] = 0.0
                E_seg[i] = 0.0
                loss[i] = 0.0
            elif available_Wh >= request_Wh / max(eta_d, EPS):
                # Full service is possible only when the *cell-side* energy
                # required after conversion losses is available. Comparing
                # against bus energy alone can overdraw a nearly depleted
                # pack while still reporting zero unmet demand.
                delivered[i] = p_supported[i]
                draw[i] = request_Wh / max(eta_d, EPS)
                unmet[i] = max(P[i] - delivered[i], 0.0)
                loss[i] = draw[i] - request_Wh
            else:
                # partial or empty: deliver what the remaining cells' energy
                # converts to at this eta, averaged over the segment
                served_Wh = max(stored_Wh * eta_d, 0.0)
                delivered[i] = served_Wh * 3600.0 / max(dt[i], EPS)
                delivered[i] = min(delivered[i], P[i])
                draw[i] = stored_Wh
                unmet[i] = max(P[i] - delivered[i], 0.0)
                loss[i] = max(stored_Wh - served_Wh, 0.0)
            stored_Wh = max(stored_Wh - draw[i], 0.0)
            E_seg[i] = draw[i]
            cum += E_seg[i]
            E_cum[i] = cum
            SOC[i] = stored_Wh / max(cap0, EPS)
        self.last_diagnostics = {
            "requested_power_W": P.copy(), "delivered_power_W": delivered,
            "unmet_power_W": unmet, "curtailed_power_W": np.zeros(N),
            "storage_draw_Wh": draw, "storage_charge_Wh": np.zeros(N),
            "conversion_loss_Wh": loss,
            "exhausted": bool(stored_Wh <= 1e-12),
            "unmet_energy_Wh": float(np.sum(unmet * dt / 3600.0)),
        }
        return np.clip(SOC, 0.0, 1.0), E_seg, E_cum


# ============================================================
# 2. HydrogenFuelCell
# ============================================================
class HydrogenFuelCell:
    """
    Hydrogen fuel-cell system: constant-efficiency stack feeding a bus.
    "SOC" is the remaining hydrogen fraction (tank level).
    No recharging: endurance is limited by the stored H2 mass.
    """
    def __init__(self, P_max_W: float = 800.0, eta_fc: float = 0.5,
                 m_H2_kg: float = 0.5, name: str = "HydrogenFuelCell"):
        self.name = name
        self.P_max = _bounded_parameter("P_max_W", P_max_W, 0.0)
        self.eta_fc = _bounded_parameter("eta_fc", eta_fc, 0.0, 1.0, lower_open=True)
        self.m_H2 = _bounded_parameter("m_H2_kg", m_H2_kg, 0.0)
        self.E_avail_Wh = self.m_H2 * H2_LHV_KWH_PER_KG * 1000.0 * self.eta_fc

    def soc_trajectory_from_power(self, P_demand_W, dt_s, env_states=None):
        P, dt = _power_time_inputs(P_demand_W, dt_s)
        N = len(P)
        P_bus = np.minimum(P, self.P_max)               # stack power limit
        # v2.4 (audit AE-103): sequential fuel accounting.  The tank is
        # spent segment by segment; when it empties mid-segment the
        # delivered power is the remaining fuel converted and averaged over
        # that segment (partial delivery), and nothing is delivered after
        # exhaustion.  Chemical->electrical conversion honours eta_fc in
        # both directions (E_avail_Wh is the electrical energy).
        # Do not replace a genuinely empty tank with an EPS-sized phantom
        # energy reserve. Numerical floors belong in denominators, not in
        # physical inventories.
        e_avail_Wh = float(self.E_avail_Wh)
        fuel_left_Wh = e_avail_Wh
        E_seg = np.empty(N)
        E_cum = np.empty(N)
        delivered = np.empty(N)
        cum = 0.0
        for i in range(N):
            request_Wh = P_bus[i] * dt[i] / 3600.0
            if request_Wh <= 0.0:
                delivered[i] = 0.0
            elif fuel_left_Wh >= request_Wh:
                delivered[i] = P_bus[i]
                fuel_left_Wh -= request_Wh
            else:
                delivered[i] = fuel_left_Wh * 3600.0 / max(dt[i], EPS)
                delivered[i] = min(delivered[i], P_bus[i])
                fuel_left_Wh = 0.0
            E_seg[i] = delivered[i] * dt[i] / 3600.0
            cum += E_seg[i]
            E_cum[i] = cum
        SOC = (np.zeros(N, dtype=float) if self.m_H2 <= 0.0 else
               np.clip(1.0 - E_cum / self.E_avail_Wh, 0.0, 1.0))
        self.last_diagnostics = {
            "requested_power_W": P.copy(), "delivered_power_W": delivered,
            "unmet_power_W": np.maximum(P - delivered, 0.0),
            "curtailed_power_W": np.zeros(N),
            "storage_draw_Wh": E_seg.copy(), "storage_charge_Wh": np.zeros(N),
            "conversion_loss_Wh": (np.asarray(E_seg) * (1.0 / max(self.eta_fc, EPS) - 1.0)),
            "fuel_used_kg": np.cumsum(np.asarray(E_seg)
                                       / max(self.eta_fc, EPS)
                                       / max(H2_LHV_KWH_PER_KG * 1000.0, EPS)),
            "exhausted": bool(fuel_left_Wh <= 1e-12 or self.m_H2 <= 0.0),
            "unmet_energy_Wh": float(np.sum(np.maximum(P - delivered, 0.0) * dt / 3600.0)),
        }
        return SOC, E_seg, E_cum


# ============================================================
# 3. SolarHybridSystem
# ============================================================
class SolarHybridSystem:
    """
    Battery + photovoltaic harvesting. Photovoltaic input per point:
        P_pv = eta_pv * A_pv * G_POA   (capped at P_pv_max)
    ``env_states[i].irradiance`` is required to be POA irradiance (W/m²),
    not raw global horizontal irradiance (GHI). The simple module-efficiency
    conversion is not a single-diode PV electrical model.
    Surplus PV recharges the battery (eta_charge); deficit drains it.
    Requires per-point `env_states` (uses EnvironmentState.irradiance).
    """
    def __init__(self, V_nom: float = 22.2, Q_nom_Ah: float = 10.0,
                 eta_pv: float = 0.22, A_pv_m2: float = 0.6,
                 P_pv_max_W: float = 150.0, eta_charge: float = 0.95,
                 name: str = "SolarHybridSystem"):
        self.name = name
        self.bat = LithiumBattery(V_nom=V_nom, Q_nom_Ah=Q_nom_Ah,
                                  eta_charge=eta_charge, name=name + ".bat")
        self.eta_pv = _bounded_parameter("eta_pv", eta_pv, 0.0, 1.0, lower_open=True)
        self.A_pv = _bounded_parameter("A_pv_m2", A_pv_m2, 0.0)
        self.P_pv_max = _bounded_parameter("P_pv_max_W", P_pv_max_W, 0.0)

    def pv_power(self, irradiance):
        G = np.maximum(np.asarray(irradiance, dtype=float), 0.0)
        return np.minimum(self.eta_pv * self.A_pv * G, self.P_pv_max)

    def soc_trajectory_from_power(self, P_demand_W, dt_s, env_states=None):
        P, dt = _power_time_inputs(P_demand_W, dt_s)
        N = len(P)
        G, _ = _env_arrays(env_states, N, require_irradiance=True)
        P_pv = self.pv_power(G)

        # Sequential storage accounting makes capacity and curtailment explicit.
        cap = max(self.bat.Ecap_Wh, EPS)
        stored = self.bat.initial_soc * cap
        SOC = np.empty(N); E_seg = np.empty(N); E_cum = np.empty(N)
        delivered = np.empty(N); unmet = np.empty(N); curtailed = np.zeros(N)
        draw = np.zeros(N); charge = np.zeros(N)
        pv_energy = P_pv * dt / 3600.0
        pv_to_load = np.zeros(N)
        pv_to_charge_input = np.zeros(N)
        pv_curtailed = np.zeros(N)
        battery_served = np.zeros(N)
        discharge_loss = np.zeros(N)
        charge_loss = np.zeros(N)
        conversion_loss = np.zeros(N)
        cum = 0.0
        for i in range(N):
            demand_energy = P[i] * dt[i] / 3600.0
            pv_to_load[i] = min(demand_energy, pv_energy[i])
            deficit_Wh = max(demand_energy - pv_to_load[i], 0.0)
            surplus_Wh = max(pv_energy[i] - pv_to_load[i], 0.0)
            eta_d = float(np.asarray(self.bat.discharge_efficiency(
                max(P[i] - P_pv[i], 0.0))).reshape(-1)[0])
            available_bus_Wh = stored * eta_d
            battery_power_cap_Wh = self.bat.max_discharge_power_W() * dt[i] / 3600.0
            battery_served[i] = min(deficit_Wh, available_bus_Wh, battery_power_cap_Wh)
            draw[i] = battery_served[i] / max(eta_d, EPS)
            discharge_loss[i] = max(draw[i] - battery_served[i], 0.0)
            unmet_energy = max(deficit_Wh - battery_served[i], 0.0)
            unmet[i] = (unmet_energy * 3600.0 / dt[i]) if dt[i] > 0 else 0.0
            delivered[i] = (pv_to_load[i] + battery_served[i]) * 3600.0 / dt[i]                 if dt[i] > 0 else 0.0
            stored = max(stored - draw[i], 0.0)

            room = max(cap - stored, 0.0)
            # Charge efficiency maps PV-side energy to energy retained in the
            # battery.  Curtailment is measured at the PV electrical boundary;
            # charging loss is kept separate instead of disappearing.
            if dt[i] > 0 and self.bat.eta_charge > 0:
                pv_to_charge_input[i] = min(surplus_Wh, room / self.bat.eta_charge)
            charge[i] = pv_to_charge_input[i] * self.bat.eta_charge
            charge_loss[i] = max(pv_to_charge_input[i] - charge[i], 0.0)
            pv_curtailed[i] = max(surplus_Wh - pv_to_charge_input[i], 0.0)
            curtailed[i] = pv_curtailed[i] * 3600.0 / dt[i] if dt[i] > 0 else 0.0
            stored = min(max(stored + charge[i], 0.0), cap)

            conversion_loss[i] = discharge_loss[i] + charge_loss[i]
            E_seg[i] = draw[i] - charge[i]
            cum += E_seg[i]; E_cum[i] = cum; SOC[i] = stored / cap
        demand_Wh = P * dt / 3600.0
        delivered_Wh = delivered * dt / 3600.0
        unmet_Wh = unmet * dt / 3600.0
        pv_balance_residual = pv_energy - pv_to_load - pv_to_charge_input - pv_curtailed
        discharge_balance_residual = draw - battery_served - discharge_loss
        charge_balance_residual = pv_to_charge_input - charge - charge_loss
        bus_balance_residual = demand_Wh - delivered_Wh - unmet_Wh
        incident_solar_Wh = G * self.A_pv * dt / 3600.0
        uncapped_pv_Wh = self.eta_pv * incident_solar_Wh
        pv_conversion_loss_Wh = (1.0 - self.eta_pv) * incident_solar_Wh
        pv_cap_curtailment_Wh = np.maximum(uncapped_pv_Wh - pv_energy, 0.0)
        solar_source_balance_residual = (incident_solar_Wh - pv_conversion_loss_Wh -
                                         pv_cap_curtailment_Wh - pv_energy)
        self.last_diagnostics = {
            "requested_power_W": P.copy(), "delivered_power_W": delivered,
            "unmet_power_W": unmet, "curtailed_power_W": curtailed,
            "pv_power_W": P_pv, "pv_energy_Wh": pv_energy,
            "incident_solar_energy_Wh": incident_solar_Wh,
            "pv_conversion_loss_Wh": pv_conversion_loss_Wh,
            "pv_cap_curtailment_Wh": pv_cap_curtailment_Wh,
            "solar_source_balance_residual_Wh": solar_source_balance_residual,
            "pv_to_load_Wh": pv_to_load,
            "pv_to_charge_input_Wh": pv_to_charge_input,
            "pv_curtailed_Wh": pv_curtailed,
            "battery_served_Wh": battery_served,
            "storage_draw_Wh": draw, "storage_charge_Wh": charge,
            "discharge_loss_Wh": discharge_loss,
            "charge_loss_Wh": charge_loss,
            "conversion_loss_Wh": conversion_loss,
            "pv_balance_residual_Wh": pv_balance_residual,
            "discharge_balance_residual_Wh": discharge_balance_residual,
            "charge_balance_residual_Wh": charge_balance_residual,
            "bus_balance_residual_Wh": bus_balance_residual,
            "energy_balance_residual_Wh": (solar_source_balance_residual + pv_balance_residual +
                discharge_balance_residual + charge_balance_residual + bus_balance_residual),
            "exhausted": bool(stored <= 1e-12),
            "unmet_energy_Wh": float(np.sum(unmet_Wh)),
        }
        return SOC, E_seg, E_cum


# ============================================================
# 4. HybridCombustionSystem
# ============================================================
class HybridCombustionSystem:
    """
    Battery pack supported by an onboard fuel-powered generator.
    Demand above the battery C-rate limit `I_bat_max * V_nom` is covered
    by the generator (efficiency eta_gen) which burns fuel.
    Returns the *battery* SOC; track `fuel_remaining_kg()` separately.
    """
    def __init__(self, V_nom: float = 22.2, Q_nom_Ah: float = 10.0,
                 I_bat_max_A: float = 20.0, P_gen_max_W: float = 800.0,
                 eta_gen: float = 0.25, m_fuel_kg: float = 1.0,
                 name: str = "HybridCombustionSystem"):
        self.name = name
        self.bat = LithiumBattery(V_nom=V_nom, Q_nom_Ah=Q_nom_Ah, name=name + ".bat")
        self.I_bat_max = _bounded_parameter("I_bat_max_A", I_bat_max_A, 0.0)
        self.P_gen_max = _bounded_parameter("P_gen_max_W", P_gen_max_W, 0.0)
        self.eta_gen = _bounded_parameter("eta_gen", eta_gen, 0.0, 1.0, lower_open=True)
        self.m_fuel = _bounded_parameter("m_fuel_kg", m_fuel_kg, 0.0)

    def split_power(self, P_demand_W):
        """-> (P_from_battery, P_from_generator, fuel_power_W)"""
        P = _power_inputs(P_demand_W)
        P_bat_limit = min(self.I_bat_max * self.bat.V_nom,
                          self.bat.max_discharge_power_W())
        P_bat = np.minimum(P, P_bat_limit)
        P_gen = np.minimum(np.maximum(P - P_bat, 0.0), self.P_gen_max)
        delivered = P_bat + P_gen
        self.last_split_diagnostics = {"requested_power_W": P.copy(),
                                       "delivered_power_W": delivered,
                                       "unmet_power_W": P - delivered}
        P_fuel = P_gen / max(self.eta_gen, EPS)
        return P_bat, P_gen, P_fuel

    def fuel_remaining_kg(self, P_demand_W, dt_s):
        """Return fuel remaining from the same sequential dispatch ledger.

        This deliberately delegates to the unified battery/generator model;
        a separate static split used to overstate generator use after source
        dispatch changed because of battery depletion or finite fuel.
        """
        self.soc_trajectory_from_power(P_demand_W, dt_s)
        return self.last_diagnostics["fuel_remaining_kg"].copy()

    def soc_trajectory_from_power(self, P_demand_W, dt_s, env_states=None):
        """Unified sequential accounting over BOTH sources (audit AE-107).

        The battery is spent segment by segment (partial delivery in the
        depletion segment, none after exhaustion); the generator covers
        demand beyond the battery C-rate limit until ITS fuel is gone, then
        delivers nothing either.  ``last_diagnostics`` carries the unified
        ledger: storage_draw_Wh + generator_energy_Wh == E_cum exactly,
        with fuel_used_kg / fuel_remaining_kg / generator_power_W per
        segment and unmet_power_W once both sources are exhausted."""
        P, dt = _power_time_inputs(P_demand_W, dt_s)
        N = len(P)
        P_bat_limit = min(self.I_bat_max * self.bat.V_nom,
                          self.bat.max_discharge_power_W())
        fuel_energy_Wh = self.m_fuel * GASOLINE_KWH_PER_KG * 1000.0 \
            * self.eta_gen          # electrical Wh the fuel can produce
        stored_Wh = self.bat.initial_soc * self.bat.Ecap_Wh
        cap = max(self.bat.Ecap_Wh, EPS)
        SOC = np.empty(N)
        E_seg = np.empty(N)
        E_cum = np.empty(N)
        gen_power = np.zeros(N)
        bat_power = np.zeros(N)
        delivered = np.zeros(N)
        fuel_used = np.zeros(N)
        bat_draw_Wh = np.zeros(N)
        bat_loss_Wh = np.zeros(N)
        gen_loss_Wh = np.zeros(N)
        cum = 0.0
        for i in range(N):
            if dt[i] <= 0.0:
                SOC[i], E_seg[i], E_cum[i] = stored_Wh / cap, 0.0, cum
                continue
            p_req = P[i]
            eta_bat = float(np.asarray(self.bat.discharge_efficiency(min(p_req, P_bat_limit))).reshape(-1)[0])
            available_bat_bus_Wh = stored_Wh * eta_bat
            p_from_bat = min(p_req, P_bat_limit,
                             max(available_bat_bus_Wh * 3600.0 / dt[i], 0.0))
            p_rest = max(p_req - p_from_bat, 0.0)
            p_from_gen = min(p_rest, self.P_gen_max,
                             fuel_energy_Wh * 3600.0 / dt[i])
            delivered[i] = p_from_bat + p_from_gen
            e_bat_bus = p_from_bat * dt[i] / 3600.0
            e_bat = e_bat_bus / max(eta_bat, EPS)
            e_gen = p_from_gen * dt[i] / 3600.0
            stored_Wh = max(stored_Wh - e_bat, 0.0)
            fuel_energy_Wh = max(fuel_energy_Wh - e_gen, 0.0)
            gen_power[i] = p_from_gen
            bat_power[i] = p_from_bat
            fuel_used[i] = self.m_fuel * (1.0 - fuel_energy_Wh
                                          / max(self.m_fuel * GASOLINE_KWH_PER_KG
                                                * 1000.0 * self.eta_gen, EPS))
            bat_draw_Wh[i] = e_bat
            bat_loss_Wh[i] = max(e_bat - e_bat_bus, 0.0)
            chemical_fuel_Wh = e_gen / max(self.eta_gen, EPS)
            gen_loss_Wh[i] = max(chemical_fuel_Wh - e_gen, 0.0)
            E_seg[i] = e_bat + e_gen
            cum += E_seg[i]
            E_cum[i] = cum
            SOC[i] = stored_Wh / cap
        unmet = np.maximum(P - delivered, 0.0)
        unmet = np.where(dt > 0.0, unmet, 0.0)
        self.last_diagnostics = {
            "requested_power_W": P.copy(), "delivered_power_W": delivered,
            "unmet_power_W": unmet, "curtailed_power_W": np.zeros(N),
            "generator_power_W": gen_power,
            "generator_energy_Wh": gen_power * dt / 3600.0,
            "generator_chemical_fuel_input_Wh": (gen_power * dt / 3600.0) / max(self.eta_gen, EPS),
            "source_primary_energy_input_Wh": (bat_draw_Wh +
                (gen_power * dt / 3600.0) / max(self.eta_gen, EPS)),
            "bus_delivered_energy_Wh": delivered * dt / 3600.0,
            "source_energy_balance_residual_Wh": (bat_draw_Wh +
                (gen_power * dt / 3600.0) / max(self.eta_gen, EPS) -
                delivered * dt / 3600.0 - bat_loss_Wh - gen_loss_Wh),
            "storage_draw_Wh": bat_draw_Wh,
            "storage_charge_Wh": np.zeros(N),
            "battery_conversion_loss_Wh": bat_loss_Wh,
            "generator_conversion_loss_Wh": gen_loss_Wh,
            "conversion_loss_Wh": bat_loss_Wh + gen_loss_Wh,
            "fuel_used_kg": fuel_used,
            "fuel_remaining_kg": np.maximum(self.m_fuel - fuel_used, 0.0),
            "exhausted": bool(stored_Wh <= 1e-9 and fuel_energy_Wh <= 1e-9),
            "unmet_energy_Wh": float(np.sum(unmet * dt / 3600.0)),
        }
        return np.clip(SOC, 0.0, 1.0), E_seg, E_cum


# ============================================================
# 4b. BatteryOCV1RC -- OCV(SOC) curve + first-order RC branch
# ============================================================
class BatteryOCV1RC:
    """
    Li-ion equivalent-circuit battery: open-circuit voltage as a function
    of SOC plus a first-order RC transient and an ohmic resistance
    (Chen & Rincon-Mora style, cf. references/REFERENCES.md).

    Upgrade over LithiumBattery:
      * terminal voltage responds to load *history* (RC relaxation), so
        bursty power profiles cost more energy than smooth ones
      * cell energy draw I*V_ocv*dt replaces the flat C-rate efficiency
      * optional current limit (I_max) models BMS cuts

    Stateless interface (restarts at configured initial SOC); exact zero-order-
    hold state transition for the first-order RC branch.
    """
    _CELL_OCV_SOC = np.array([0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50,
                              0.60, 0.70, 0.80, 0.90, 1.00])
    _CELL_OCV_V = np.array([3.00, 3.45, 3.53, 3.60, 3.64, 3.68, 3.72,
                            3.77, 3.83, 3.90, 4.00, 4.20])

    def __init__(self, V_nom: float = 22.2, Q_nom_Ah: float = 10.0,
                 n_series: int = 6, R0_ohm: float = 0.030,
                 R1_ohm: float = 0.015, C1_farad: float = 2000.0,
                 ocv_soc=None, ocv_v=None,
                 T_ref_C: float = 25.0, temp_derate_per_C: float = 0.006,
                 min_derate: float = 0.7, I_max_A: Optional[float] = None,
                 initial_soc: float = 1.0, name: str = "BatteryOCV1RC"):
        self.name = name
        self.initial_soc = _bounded_parameter("initial_soc", initial_soc, 0.0, 1.0)
        self.V_nom = _bounded_parameter("V_nom", V_nom, 0.0, lower_open=True)
        self.Q_nom = _bounded_parameter("Q_nom_Ah", Q_nom_Ah, 0.0, lower_open=True)
        self.n_series = int(n_series)
        if self.n_series <= 0:
            raise ValueError("n_series must be a positive integer")
        self.R0 = _bounded_parameter("R0_ohm", R0_ohm, 0.0, lower_open=True)
        self.R1 = _bounded_parameter("R1_ohm", R1_ohm, 0.0, lower_open=True)
        self.C1 = _bounded_parameter("C1_farad", C1_farad, 0.0, lower_open=True)
        if ocv_soc is None and ocv_v is None:
            self.ocv_soc = self._CELL_OCV_SOC.copy()
            self.ocv_v = self._CELL_OCV_V * self.n_series
        elif ocv_soc is None or ocv_v is None:
            raise ValueError("ocv_soc and ocv_v must be supplied together")
        else:
            self.ocv_soc = np.asarray(ocv_soc, dtype=float)
            self.ocv_v = np.asarray(ocv_v, dtype=float)
        if (self.ocv_soc.ndim != 1 or self.ocv_v.ndim != 1 or
                self.ocv_soc.size < 2 or self.ocv_soc.shape != self.ocv_v.shape or
                np.any(~np.isfinite(self.ocv_soc)) or np.any(~np.isfinite(self.ocv_v)) or
                np.any(np.diff(self.ocv_soc) <= 0.0) or
                self.ocv_soc[0] < 0.0 or self.ocv_soc[-1] > 1.0 or
                np.any(self.ocv_v <= 0.0)):
            raise ValueError("OCV table must be finite 1-D arrays of equal length, with strictly increasing SOC in [0,1] and positive voltage")
        self.T_ref = _bounded_parameter("T_ref_C", T_ref_C)
        self.temp_derate = _bounded_parameter("temp_derate_per_C", temp_derate_per_C, 0.0)
        self.min_derate = _bounded_parameter("min_derate", min_derate, 0.0, 1.0, lower_open=True)
        self.I_max = None if I_max_A is None else _bounded_parameter("I_max_A", I_max_A, 0.0, lower_open=True)
        self.Ecap_Wh = self.V_nom * self.Q_nom

    def ocv(self, soc):
        """Pack open-circuit voltage at state of charge (V)."""
        return np.interp(soc, self.ocv_soc, self.ocv_v)

    def capacity_temperature_factor(self, T_C):
        T = np.asarray(T_C, dtype=float)
        f = 1.0 - self.temp_derate * np.maximum(self.T_ref - T, 0.0)
        return np.clip(f, self.min_derate, 1.0)

    def soc_trajectory_from_power(self, P_demand_W, dt_s, env_states=None):
        P, dt = _power_time_inputs(P_demand_W, dt_s)
        N = len(P)
        _, T_C = _env_arrays(env_states, N)
        cap_factor = self.capacity_temperature_factor(T_C)
        Q_usable = np.maximum(self.Q_nom * cap_factor, EPS)      # Ah

        R0 = max(self.R0, 1e-6)
        soc = self.initial_soc
        v_rc = 0.0
        e_cum = 0.0
        SOC = np.empty(N)
        E_seg = np.empty(N)
        E_cum = np.empty(N)
        currents = np.zeros(N)
        v_terms = np.zeros(N)
        loss_wh = np.zeros(N)
        ohmic_loss_wh = np.zeros(N)
        polarization_resistor_loss_wh = np.zeros(N)
        polarization_storage_change_wh = np.zeros(N)
        model_energy_residual_wh = np.zeros(N)
        for i in range(N):
            # Zero-order-hold current over the segment.  The exact RC solution
            # gives an analytical time-average polarization voltage:
            # Vrc_avg = beta*Vrc_start + (1-beta)*I*R1, where
            # beta=(tau/dt)*(1-exp(-dt/tau)).  Solving the resulting quadratic
            # against average terminal voltage avoids the former mismatch in
            # which current was solved against segment-start voltage but
            # delivered power was evaluated against a lower segment-average
            # voltage.
            v_rc_start = v_rc
            v_ocv = float(self.ocv(max(soc, 0.0)))
            if dt[i] <= 0.0:
                v_thev = max(v_ocv - v_rc_start, 0.0)
                SOC[i], E_seg[i], E_cum[i] = soc, 0.0, e_cum
                currents[i] = 0.0
                v_terms[i] = v_thev
                continue
            tau = self.R1 * self.C1
            decay = float(np.exp(-dt[i] / tau))
            beta = (tau / dt[i]) * (1.0 - decay)
            v_effective = max(v_ocv - beta * v_rc_start, 0.0)
            r_effective = R0 + self.R1 * (1.0 - beta)
            p_supported = min(P[i], v_effective ** 2 / (4.0 * r_effective))
            discriminant = max(v_effective ** 2 - 4.0 * r_effective * p_supported, 0.0)
            current = (2.0 * p_supported /
                       max(v_effective + np.sqrt(discriminant), EPS))
            if self.I_max is not None:
                current = min(current, self.I_max)
            charge_left_As = max(soc, 0.0) * Q_usable[i] * 3600.0
            if current * dt[i] > charge_left_As + 1e-9:
                current = charge_left_As / dt[i]

            v_rc_end = current * self.R1 + (v_rc_start - current * self.R1) * decay
            v_rc_avg = beta * v_rc_start + (1.0 - beta) * current * self.R1
            v_terminal_avg = max(v_ocv - v_rc_avg - current * R0, 0.0)
            e_cell = current * v_ocv * dt[i] / 3600.0
            e_bus = current * v_terminal_avg * dt[i] / 3600.0
            # Exact first-order RC branch balance: I*Vrc equals resistor
            # dissipation plus the change in capacitor-stored polarization energy.
            ohmic_loss_wh[i] = current**2 * R0 * dt[i] / 3600.0
            amp = v_rc_start - current * self.R1
            r1_loss_j = (current**2 * self.R1 * dt[i]
                         + 2.0 * current * amp * tau * (1.0 - decay)
                         + (amp**2 / self.R1) * (tau / 2.0) * (1.0 - decay**2))
            polarization_resistor_loss_wh[i] = max(r1_loss_j, 0.0) / 3600.0
            polarization_storage_change_wh[i] = (
                0.5 * self.C1 * (v_rc_end**2 - v_rc_start**2) / 3600.0)
            model_energy_residual_wh[i] = (e_cell - e_bus - ohmic_loss_wh[i]
                - polarization_resistor_loss_wh[i] - polarization_storage_change_wh[i])
            soc -= current * dt[i] / 3600.0 / Q_usable[i]
            e_cum += e_cell
            SOC[i] = soc
            E_seg[i] = e_cell
            E_cum[i] = e_cum
            currents[i] = current
            v_terms[i] = v_terminal_avg
            loss_wh[i] = max(e_cell - e_bus, 0.0)
            v_rc = v_rc_end
        # delivered power = solved current x terminal voltage (v_thev - I R0);
        # exhausted packs deliver nothing (v2.3 used a look-ahead OCV(SOC)
        # unrelated to the loop)
        requested = P.copy()
        # A zero-length segment requests nothing over time: no delivery and
        # no unmet (test AE-124). v_terms stores the exact segment-average
        # terminal voltage under the zero-order-hold RC solution.
        delivered = np.where((currents > 0.0) & (dt > 0.0),
                             np.minimum(currents * v_terms, P), 0.0)
        delivered = np.where(dt > 0.0, delivered, 0.0)
        # conservation bookkeeping (test AE-104/105): cell draw E_seg must
        # equal the served bus energy + the ohmic loss, exactly.  The served
        # energy is delivered*dt/3600 and the loss is the rest of the draw.
        served_wh = delivered * dt / 3600.0
        loss_wh = np.asarray(E_seg) - served_wh
        unmet_w = np.maximum(requested - delivered, 0.0)
        # numerical round-off: delivered = min(I V_term, P) can leave a
        # ~1e-13 W phantom unmet; anything below 1e-6 W is zero
        unmet_w = np.where(unmet_w < 1e-6, 0.0, unmet_w)
        unmet_w = np.where(dt > 0.0, unmet_w, 0.0)     # zero-length: no unmet
        self.last_diagnostics = {"requested_power_W": requested, "delivered_power_W": delivered,
                                 "unmet_power_W": unmet_w,
                                 "curtailed_power_W": np.zeros(N), "storage_draw_Wh": E_seg,
                                 "storage_charge_Wh": np.zeros(N), "conversion_loss_Wh": loss_wh,
                                 "ohmic_dissipation_Wh": ohmic_loss_wh,
                                 "polarization_resistor_dissipation_Wh": polarization_resistor_loss_wh,
                                 "polarization_energy_change_Wh": polarization_storage_change_wh,
                                 "model_energy_balance_residual_Wh": model_energy_residual_wh,
                                 "current_A": currents.copy(),
                                 "terminal_voltage_avg_V": v_terms.copy(),
                                 "polarization_voltage_state_V": float(v_rc),
                                 "exhausted": bool(np.any(np.asarray(SOC) <= 0.0)) if N else False,
                                 "unmet_energy_Wh": float(np.sum(unmet_w * dt / 3600.0))}
        return np.clip(SOC, 0.0, 1.0), E_seg, E_cum


# ============================================================
# 4c. HydrogenFuelCellPolarized -- polarization-curve stack
# ============================================================
class HydrogenFuelCellPolarized:
    """
    PEM fuel-cell stack with a linear polarization curve
        v_cell(i) = V0 - a_act * i - R_ohm * i        (i = current density)
    compressor/blower parasitics (P_aux_frac of stack power) and
    Faraday-law hydrogen consumption (Larminie & Dicks, REFERENCES.md).

    Upgrade over HydrogenFuelCell (fixed eta_fc):
      * efficiency depends on the operating point -> low-power flight is
        penalized correctly, high power saturates at i_max
      * SOC is the remaining hydrogen fraction, as in HydrogenFuelCell
    """
    def __init__(self, m_H2_kg: float = 0.5, n_cells: int = 36,
                 A_cell_cm2: float = 50.0, V0: float = 0.875,
                 a_act: float = 0.10, R_ohm: float = 0.127,
                 i_max_A_cm2: float = 1.2, P_aux_frac: float = 0.12,
                 name: str = "HydrogenFuelCellPolarized"):
        self.name = name
        self.m_H2 = _bounded_parameter("m_H2_kg", m_H2_kg, 0.0)
        if isinstance(n_cells, (bool, np.bool_)) or int(n_cells) != n_cells or int(n_cells) <= 0:
            raise ValueError("n_cells must be a positive integer")
        self.n_cells = int(n_cells)
        self.A_cell = _bounded_parameter("A_cell_cm2", A_cell_cm2, 0.0, lower_open=True)
        self.V0 = _bounded_parameter("V0", V0, 0.0, lower_open=True)
        self.a_act = _bounded_parameter("a_act", a_act, 0.0)
        self.R_ohm = _bounded_parameter("R_ohm", R_ohm, 0.0)
        self.i_max = _bounded_parameter("i_max_A_cm2", i_max_A_cm2, 0.0, lower_open=True)
        self.P_aux_frac = _bounded_parameter("P_aux_frac", P_aux_frac, 0.0, 1.0, upper_open=True)

    def v_cell(self, i_density):
        """Per-cell voltage at current density i (A/cm^2)."""
        i = np.maximum(np.asarray(i_density, dtype=float), 0.0)
        return np.maximum(self.V0 - (self.a_act + self.R_ohm) * i, 0.1)

    def stack_limits(self):
        """Maximum current and power consistent with the linear polarization curve.

        For v(i)=V0-b*i, stack power is proportional to i*(V0-b*i)
        and reaches its maximum at i=V0/(2*b). A configured current-density
        limit beyond that point cannot be treated as additional available
        power. This is a reduced model limit, not a manufacturer stack rating.
        """
        slope = self.a_act + self.R_ohm
        i_peak = self.i_max if slope <= 0.0 else min(self.i_max, self.V0 / (2.0 * slope))
        i_a = i_peak * self.A_cell
        v = float(self.v_cell(i_peak))
        return i_a, i_a * self.n_cells * v

    def soc_trajectory_from_power(self, P_demand_W, dt_s, env_states=None):
        P, dt = _power_time_inputs(P_demand_W, dt_s)
        N = len(P)
        i_a_max, p_stack_max = self.stack_limits()
        p_bus_max = p_stack_max * (1.0 - self.P_aux_frac)
        p_bus = np.minimum(P, p_bus_max)                    # delivered to bus
        p_stack = p_bus / max(1.0 - self.P_aux_frac, EPS)   # stack must supply
        # solve P_stack = I * n * v_cell(I/A)  ->  quadratic in I
        k = (self.a_act + self.R_ohm) * self.n_cells / max(self.A_cell, EPS)
        disc = (self.V0 * self.n_cells)**2 - 4.0 * k * p_stack
        disc = np.maximum(disc, 0.0)
        i_stack = (self.V0 * self.n_cells - np.sqrt(disc)) / (2.0 * k)
        i_stack = np.minimum(i_stack, i_a_max)
        m_dot = i_stack * self.n_cells / (2.0 * F_FARADAY) * M_H2_KG_PER_MOL
        # v2.4 (audit AE-106): sequential tank accounting with partial
        # delivery in the depletion segment, no delivery afterwards, and
        # fuel_used_kg diagnostics (v2.3 let the m_dot integral run past
        # the tank mass and kept delivering power).
        m_used = np.cumsum(m_dot * dt)
        over = m_used > self.m_H2
        if np.any(over):
            first = int(np.argmax(over))
            # scale the mass of the depletion segment to exactly hit the tank
            prev = m_used[first - 1] if first > 0 else 0.0
            frac = (self.m_H2 - prev) / max(m_dot[first] * dt[first], EPS)
            frac = float(np.clip(frac, 0.0, 1.0))
            m_dot = m_dot.copy()
            m_dot[first] *= frac
            m_dot[first + 1:] = 0.0
            p_bus = p_bus.copy()
            p_bus[first] *= frac
            p_bus[first + 1:] = 0.0
            m_used = np.cumsum(m_dot * dt)
        if self.m_H2 <= 0.0:
            SOC = np.zeros(N, dtype=float)
        else:
            SOC = np.clip(1.0 - m_used / self.m_H2, 0.0, 1.0)
        E_seg = p_bus * dt / 3600.0
        E_cum = np.cumsum(E_seg)
        chemical_fuel_Wh = m_used * H2_LHV_KWH_PER_KG * 1000.0
        conversion_loss_Wh = np.maximum(chemical_fuel_Wh - E_seg, 0.0)
        self.last_diagnostics = {
            "requested_power_W": P.copy(), "delivered_power_W": p_bus.copy(),
            "unmet_power_W": np.maximum(P - p_bus, 0.0),
            "curtailed_power_W": np.zeros(N),
            "storage_draw_Wh": E_seg.copy(), "storage_charge_Wh": np.zeros(N),
            "chemical_fuel_input_Wh": chemical_fuel_Wh,
            "electrical_bus_output_Wh": E_seg.copy(),
            "conversion_loss_Wh": conversion_loss_Wh,
            "energy_balance_residual_Wh": chemical_fuel_Wh - E_seg - conversion_loss_Wh,
            "fuel_used_kg": np.maximum(m_used, 0.0),
            "fuel_remaining_kg": np.maximum(self.m_H2 - m_used, 0.0),
            "exhausted": bool(m_used[-1] >= self.m_H2 - 1e-9) if N else False,
            "unmet_energy_Wh": float(np.sum(np.maximum(P - p_bus, 0.0) * dt / 3600.0)),
        }
        return SOC, E_seg, E_cum


# ============================================================
# 5. CustomPowerSystem
# ============================================================
class CustomPowerSystem:
    """
    User-defined power flow. `soc_fn` must have the signature::

        soc_fn(P_demand_W, dt_s, env_states) -> (SOC, E_seg, E_cum)

    with all outputs shaped (N,). Use this for equivalent-circuit
    battery models, manufacturer discharge maps, etc.
    """
    def __init__(self, soc_fn, name: str = "CustomPowerSystem"):
        if not callable(soc_fn):
            raise TypeError("soc_fn must be callable")
        self.soc_fn = soc_fn
        self.name = name

    def soc_trajectory_from_power(self, P_demand_W, dt_s, env_states=None):
        SOC, E_seg, E_cum = self.soc_fn(P_demand_W, dt_s, env_states)
        SOC = np.clip(np.asarray(SOC, dtype=float), 0.0, 1.0)
        E_seg = np.asarray(E_seg, dtype=float)
        E_cum = np.asarray(E_cum, dtype=float)
        if not (len(SOC) == len(E_seg) == len(E_cum) == len(P_demand_W)):
            raise ValueError("custom soc_fn outputs must match P_demand_W length")
        return SOC, E_seg, E_cum


# ============================================================
# EXAMPLE USAGE (quick self-test)
# ============================================================
if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from aeroendure.vehicles import EnvironmentState

    print("--- Testing Energy Module (v1) ---")
    dt = np.full(100, 60.0)                      # 60 s per segment, 100 segments
    P_cruise = np.full(100, 120.0)               # 120 W cruise demand

    bat = LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0)
    soc, e_seg, e_cum = bat.soc_trajectory_from_power(P_cruise, dt)
    print(f"LithiumBattery : SOC {soc[0]:.3f} -> {soc[-1]:.3f}, "
          f"E_total {e_cum[-1]:.1f} Wh (capacity {bat.Ecap_Wh:.0f} Wh)")
    # efficiency vs load check
    for p in (50, 120, 250, 400):
        print(f"   eta_dis @ {p:3d} W = {float(bat.discharge_efficiency(p)):.3f}")

    fc = HydrogenFuelCell(P_max_W=600, eta_fc=0.5, m_H2_kg=0.5)
    soc, _, _ = fc.soc_trajectory_from_power(P_cruise, dt)
    print(f"HydrogenFuelCell: H2 remaining {soc[-1]*100:.1f}% "
          f"(endurance ~{fc.E_avail_Wh/120:.1f} h at 120 W)")

    from aeroendure.vehicles import EnvironmentState
    snaps = [EnvironmentState(irradiance=float(400 + 600 * (i % 2))) for i in range(100)]
    solar = SolarHybridSystem(eta_pv=0.22, A_pv_m2=0.6, P_pv_max_W=150.0)
    soc, _, _ = solar.soc_trajectory_from_power(P_cruise, dt, snaps)
    print(f"SolarHybrid    : SOC {soc[0]:.3f} -> {soc[-1]:.3f} (PV recharges between "
          f"{solar.pv_power(400):.0f} and {solar.pv_power(1000):.0f} W)")

    hyb = HybridCombustionSystem(I_bat_max_A=8.0, P_gen_max_W=500, m_fuel_kg=1.0)
    P_spike = np.where(np.arange(100) % 10 == 0, 600.0, 100.0)
    soc, _, _ = hyb.soc_trajectory_from_power(P_spike, dt)
    fuel = hyb.fuel_remaining_kg(P_spike, dt)
    print(f"HybridCombustion: battery SOC {soc[-1]:.3f}, fuel used "
          f"{hyb.m_fuel - fuel[-1]:.3f} kg (gen covers >{hyb.I_bat_max*hyb.bat.V_nom:.0f} W spikes)")

    cust = CustomPowerSystem(lambda P, dt, env: (
        np.clip(1 - np.cumsum(np.asarray(P) * np.asarray(dt) / 3600.0) / 300.0, 0, 1),
        np.asarray(P) * np.asarray(dt) / 3600.0,
        np.cumsum(np.asarray(P) * np.asarray(dt) / 3600.0)))
    soc, _, _ = cust.soc_trajectory_from_power(P_cruise, dt)
    print(f"CustomPower    : SOC {soc[0]:.3f} -> {soc[-1]:.3f}")
    print("OK")
