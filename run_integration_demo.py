# -*- coding: utf-8 -*-
"""
AeroEndure Integration Demo (v2)
================================
Runs the complete AeroEndure pipeline and showcases everything new in v2:

    env      = TurbulentEnvironment(...)       # aeroendure.environment
    mission  = LoiterMission(...) / CustomMission.from_gpx(...)
    uav      = Fixed_Wing(..., CL_max=...)     # stall-aware vehicles
    battery  = LithiumBattery(...) / BatteryOCV1RC / SunEnvironment-powered solar
    optimizer= MPCRecedingHorizonOptimizer()   # aeroendure.optimizer
    result   = framework.optimize(..., enforce_stall=True)
    ReportManager.generate(result, html=True)  # CSV + PNG + HTML report

Scenarios
---------
1. blueprint_skeleton  : v1-compatible case (frozen wind, no turn power) —
                         reproduces the published v1 numbers.
2. vehicle_comparison  : Fixed-Wing vs MultirotorHex, 4 strategies + GA.
3. delivery_solar      : delivery payload drops + PV harvesting under a
                         Beijing June day cycle (v2 SunEnvironment).
4. v2_ablation         : same loiter case with stall-safe bounds,
                         banked-turn power and dynamic wind re-sampling —
                         quantifies what the v2 physics changes.
5. altitude_optimization : energy-optimal altitude layer scan.
6. gpx_route           : a real route file (examples/gpx/beijing_route.gpx)
                         imported into CustomMission.
Outputs -> report_assets/ (summary CSV + figures + mission_report.html).
Run:  python run_integration_demo.py
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")

from aeroendure.environment import TurbulentEnvironment
from aeroendure.solar import SunEnvironment
from aeroendure.mission import LoiterMission, DeliveryMission, CustomMission
from aeroendure.vehicles import Fixed_Wing, Multirotor
from aeroendure.energy import LithiumBattery, SolarHybridSystem
from aeroendure.optimizer import (FullHorizonEnergyOptimizer,
                                  SmoothedTimeConstrainedOptimizer,
                                  MPCRecedingHorizonOptimizer,
                                  GeneticEnduranceOptimizer,
                                  MultiObjectiveEnergyTimeOptimizer)
from aeroendure.framework import AeroEndureFramework, ReportManager
from aeroendure.plots import plot_pareto

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    out_dir = os.path.join(HERE, "report_assets")
    collected = []          # (scenario_name, FrameworkResult)

    # ------------------------------------------------------------
    # Shared environment (Module 1)
    # ------------------------------------------------------------
    env = TurbulentEnvironment(turbulence_model='VonKarman', base_speed=6.0,
                               seed=42)

    # ============================================================
    # Scenario 1 -- Blueprint integration skeleton (v1-compatible)
    # ============================================================
    print("\n### Scenario 1: blueprint_skeleton (Loiter + Fixed-Wing + MPC) ###")
    mission = LoiterMission(center=(0.0, 0.0, 500.0), radius=250.0,
                            n_loops=2.0, v_nominal=15.0)              # Module 2
    uav = Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08,
                     eta_prop=0.7, L_over_D=10.0)                     # Module 3
    battery = LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0)               # Module 4

    framework = AeroEndureFramework(env, mission, uav, battery,
                                    v_baseline=15.0, v_bounds=(8.0, 28.0))
    optimizer = MPCRecedingHorizonOptimizer(horizon=12)               # Module 5
    result = framework.optimize([optimizer])
    collected.append(("blueprint_skeleton", result))

    # ============================================================
    # Scenario 2 -- Vehicle comparison: Fixed-Wing vs MultirotorHex
    # ============================================================
    print("\n### Scenario 2: vehicle_comparison (2 UAVs x 4 strategies) ###")
    strategies = [FullHorizonEnergyOptimizer(),
                  SmoothedTimeConstrainedOptimizer(),
                  MPCRecedingHorizonOptimizer(horizon=12),
                  GeneticEnduranceOptimizer(pop_size=40, generations=60,
                                            seed=42)]
    vehicles = [
        ("FixedWingUAV", Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08,
                                    eta_prop=0.7), (8.0, 28.0)),
        ("MultirotorHex", Multirotor(mass=4.0, n_rotors=6, rotor_radius=0.15,
                                     A_parasitic=0.15, Cd_parasitic=1.0,
                                     eta=0.7), (6.0, 22.0)),
    ]
    for label, uav_i, bounds in vehicles:
        fw = AeroEndureFramework(env, LoiterMission(center=(0, 0, 500),
                                                    radius=250, n_loops=2,
                                                    v_nominal=15.0),
                                 uav_i, LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0),
                                 v_baseline=15.0, v_bounds=bounds,
                                 label=f"vehicle_comparison/{label}")
        collected.append((f"vehicle_comparison_{label}", fw.optimize(strategies)))

    # Altitude path optimization for the fixed-wing (Module 5, PathOptimization)
    print("\n### Scenario 2b: altitude_optimization (Fixed-Wing loiter) ###")
    fw_alt = AeroEndureFramework(env, LoiterMission(center=(0, 0, 500), radius=250,
                                                    n_loops=2, v_nominal=15.0),
                                 Fixed_Wing(mass=5.0, S=0.4, CD0=0.03,
                                            k_ind=0.08, eta_prop=0.7),
                                 LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0))
    alt_res = fw_alt.optimize_altitude(altitude_offsets=(-200, -100, 0, 100, 200))
    print("Altitude layer scan (baseline speed at each offset):")
    for row in alt_res.info["altitude_scan"]:
        print(f"   dz = {row['dz_m']:+5.0f} m -> E = {row['energy_Wh']:7.3f} Wh, "
              f"T = {row['time_s']:6.1f} s")
    print(f"   --> energy-optimal altitude offset: {alt_res.info['best_dz_m']:+.0f} m")

    # ============================================================
    # Scenario 3 -- Delivery + payload drops + solar under a Beijing day cycle
    # ============================================================
    print("\n### Scenario 3: delivery_solar (payload drops + PV day cycle) ###")
    delivery = DeliveryMission(
        waypoints=[(0.0, 0.0, 120.0), (2500.0, 0.0, 200.0),
                   (5000.0, 1500.0, 250.0), (7000.0, 3500.0, 200.0)],
        payload_on_leg=[2.0, 1.5, 0.5],       # parcels dropped at each stop
        v_nominal=15.0)
    sun_env = SunEnvironment(lat=39.9069, lon=116.4375,
                             start_datetime="2026-06-21 09:00:00",
                             utc_offset_hours=8.0, base_speed=6.0, seed=42)
    solar = SolarHybridSystem(V_nom=22.2, Q_nom_Ah=10.0,
                              eta_pv=0.22, A_pv_m2=0.6, P_pv_max_W=150.0)
    fw3 = AeroEndureFramework(sun_env, delivery,
                              Fixed_Wing(mass=6.0, S=0.5, CD0=0.035,
                                         k_ind=0.08, eta_prop=0.7),
                              solar, v_baseline=15.0, v_bounds=(10.0, 26.0),
                              label="delivery_solar/FixedWingUAV")
    collected.append(("delivery_solar", fw3.optimize(
        [FullHorizonEnergyOptimizer(), SmoothedTimeConstrainedOptimizer(),
         MPCRecedingHorizonOptimizer(horizon=12)])))
    irr = np.array([st["irradiance"] for st in
                    [sun_env.update_state(float(t), np.array([0.0, 0.0, 200.0]))
                     for t in np.linspace(0, 900, 10)]])
    print(f"   (Beijing 2026-06-21 09:00+; irradiance along mission "
          f"{irr.min():.0f}..{irr.max():.0f} W/m2)")

    # ============================================================
    # Scenario 4 -- v2 physics ablation (stall + turn power + dynamic wind)
    # ============================================================
    print("\n### Scenario 4: v2_ablation (stall-safe + banked turns + dynamic wind) ###")
    fw4 = AeroEndureFramework(env, LoiterMission(center=(0, 0, 500), radius=250,
                                                 n_loops=2, v_nominal=15.0),
                              Fixed_Wing(mass=5.0, S=0.4, CD0=0.03,
                                         k_ind=0.08, eta_prop=0.7, CL_max=1.2),
                              LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0),
                              v_baseline=15.0, v_bounds=(8.0, 28.0),
                              wind_mode="dynamic", include_turn_power=True,
                              label="v2_ablation/FixedWingUAV")
    collected.append(("v2_ablation", fw4.optimize(
        [FullHorizonEnergyOptimizer(), MPCRecedingHorizonOptimizer(horizon=12)],
        enforce_stall=True)))
    gap = fw4.forecast_gap(np.full(100, 15.0))
    print(f"   forecast gap at 15 m/s baseline: {gap['gap_Wh']:+.2f} Wh "
          f"({gap['gap_pct']:+.1f}%)")

    # ============================================================
    # Scenario 5 -- GPX route import (v2)
    # ============================================================
    gpx_path = os.path.join(HERE, "examples", "gpx", "beijing_route.gpx")
    if os.path.exists(gpx_path):
        print("\n### Scenario 5: gpx_route (import a real route file) ###")
        gpx_mission = CustomMission.from_gpx(gpx_path, altitude_offset=120.0)
        fw5 = AeroEndureFramework(env, gpx_mission,
                                  Fixed_Wing(mass=5.0, S=0.4, CD0=0.03,
                                             k_ind=0.08, eta_prop=0.7),
                                  LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0),
                                  v_baseline=15.0, v_bounds=(8.0, 28.0),
                                  label="gpx_route/FixedWingUAV")
        collected.append(("gpx_route", fw5.optimize(
            [FullHorizonEnergyOptimizer(), MPCRecedingHorizonOptimizer(horizon=12)])))
        print(f"   route: {fw5.plan.total_distance:.0f} m, "
              f"{gpx_mission.positions.shape[0]} track points")

    # ============================================================
    # Report generation (pipeline manager) -- CSV + figures + HTML
    # ============================================================
    report = ReportManager.generate(collected, out_dir=out_dir, html=True)

    # Extra detail: Pareto scan + plot for the fixed wing
    print("\nEnergy vs time Pareto scan (Fixed-Wing loiter, normalized):")
    mo = MultiObjectiveEnergyTimeOptimizer()
    fw_mo = AeroEndureFramework(env, LoiterMission(center=(0, 0, 500), radius=250,
                                                   n_loops=2, v_nominal=15.0),
                                Fixed_Wing(mass=5.0, S=0.4, CD0=0.03,
                                           k_ind=0.08, eta_prop=0.7),
                                LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0))
    r = mo.optimize(fw_mo._aero_power, fw_mo.plan.distance_m, 15.0, (8.0, 28.0))
    for row in r.info["pareto_scan"]:
        print(f"   lambda={row['lambda']:4.1f}  E={row['energy_Wh']:8.3f} Wh  "
              f"T={row['time_s']:7.1f} s")
    pareto_png = os.path.join(out_dir, "pareto_energy_time.png")
    plot_pareto(r.info["pareto_scan"], pareto_png)
    print(f"   Pareto figure -> {pareto_png}")

    print("\nDone. All report assets are in:", os.path.abspath(out_dir))
    return report


if __name__ == "__main__":
    main()
