# -*- coding: utf-8 -*-
"""
AeroEndure component registry (v2)
==================================
One place that maps human-readable labels to the real classes with sensible
defaults. The GUI and any future front end enumerate options from here, so
adding a vehicle / power system / environment / optimizer never touches the
interface code -- this is what keeps third-party integrations inside the
same single package (see docs/INTEGRATIONS.md).
"""
# allow direct execution (python aeroendure/registry.py)
import os as _os
import sys as _sys
if __package__ in (None, ""):
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from aeroendure.environment import (BaseEnvironment, WindyEnvironment,
                                    TurbulentEnvironment, UrbanEnvironment,
                                    CustomEnvironment)
from aeroendure.solar import SunEnvironment
from aeroendure.mission import (LoiterMission, ClimbCruiseMission,
                                DeliveryMission, MappingMission,
                                SearchRescueMission, CustomMission)
from aeroendure.vehicles import (Fixed_Wing, Multirotor, Hybrid_VTOL,
                                 Flapping_Wing, Glider, PropulsionMap)
from aeroendure.energy import (LithiumBattery, BatteryOCV1RC,
                               HydrogenFuelCell, HydrogenFuelCellPolarized,
                               SolarHybridSystem, HybridCombustionSystem,
                               CustomPowerSystem)
from aeroendure.optimizer import (FullHorizonEnergyOptimizer,
                                  SmoothedTimeConstrainedOptimizer,
                                  MPCRecedingHorizonOptimizer,
                                  GeneticEnduranceOptimizer,
                                  MultiObjectiveEnergyTimeOptimizer,
                                  AltitudePathOptimizer)

# label -> class
VEHICLES = {
    "Fixed_Wing": Fixed_Wing,
    "Multirotor": Multirotor,
    "Hybrid_VTOL": Hybrid_VTOL,
    "Flapping_Wing": Flapping_Wing,
    "Glider": Glider,
}
ENERGY_SYSTEMS = {
    "LithiumBattery": LithiumBattery,
    "BatteryOCV1RC": BatteryOCV1RC,
    "HydrogenFuelCell": HydrogenFuelCell,
    "HydrogenFuelCellPolarized": HydrogenFuelCellPolarized,
    "SolarHybridSystem": SolarHybridSystem,
    "HybridCombustionSystem": HybridCombustionSystem,
    "CustomPowerSystem": CustomPowerSystem,
}
ENVIRONMENTS = {
    "BaseEnvironment": BaseEnvironment,
    "WindyEnvironment": WindyEnvironment,
    "TurbulentEnvironment": TurbulentEnvironment,
    "UrbanEnvironment": UrbanEnvironment,
    "SunEnvironment": SunEnvironment,
    "CustomEnvironment": CustomEnvironment,
}
MISSIONS = {
    "LoiterMission": LoiterMission,
    "ClimbCruiseMission": ClimbCruiseMission,
    "DeliveryMission": DeliveryMission,
    "MappingMission": MappingMission,
    "SearchRescueMission": SearchRescueMission,
    "CustomMission": CustomMission,
}
OPTIMIZERS = {
    "FullHorizonEnergyOptimizer": FullHorizonEnergyOptimizer,
    "SmoothedTimeConstrainedOptimizer": SmoothedTimeConstrainedOptimizer,
    "MPCRecedingHorizonOptimizer": MPCRecedingHorizonOptimizer,
    "GeneticEnduranceOptimizer": GeneticEnduranceOptimizer,
    "MultiObjectiveEnergyTimeOptimizer": MultiObjectiveEnergyTimeOptimizer,
    "AltitudePathOptimizer": AltitudePathOptimizer,
}

# sensible default kwargs per label (GUI pre-fill values)
DEFAULTS = {
    "LithiumBattery": dict(V_nom=22.2, Q_nom_Ah=10.0),
    "BatteryOCV1RC": dict(V_nom=22.2, Q_nom_Ah=10.0),
    "HydrogenFuelCell": dict(P_max_W=600.0, eta_fc=0.5, m_H2_kg=0.5),
    "HydrogenFuelCellPolarized": dict(m_H2_kg=0.5),
    "SolarHybridSystem": dict(V_nom=22.2, Q_nom_Ah=10.0, eta_pv=0.22,
                              A_pv_m2=0.6, P_pv_max_W=150.0),
    "HybridCombustionSystem": dict(V_nom=22.2, Q_nom_Ah=10.0, m_fuel_kg=1.0),
    "SunEnvironment": dict(base_speed=5.0, seed=42),
}


def make(kind: str, label: str, **overrides):
    """Instantiate a registered component: make('energy', 'BatteryOCV1RC')."""
    table = {"vehicle": VEHICLES, "energy": ENERGY_SYSTEMS,
             "environment": ENVIRONMENTS, "mission": MISSIONS,
             "optimizer": OPTIMIZERS}[kind]
    if label not in table:
        raise KeyError(f"unknown {kind} '{label}' "
                       f"(available: {sorted(table)})")
    kwargs = dict(DEFAULTS.get(label, {}))
    kwargs.update(overrides)
    return table[label](**kwargs)


def available_integrations() -> dict:
    """
    Probe optional third-party integrations WITHOUT importing them
    (importlib.util.find_spec is cheap and side-effect free). The GUI can
    call this to grey out unavailable adapters; everything AeroEndure needs
    for its core mission is always present (numpy/pandas/scipy/matplotlib).
    """
    import importlib.util
    probes = {
        "pvlib": "pvlib -- measured sun position / irradiance adapter",
        "pybamm": "PyBaMM -- electrochemical battery adapter",
        "neuralfoil": "NeuralFoil -- airfoil polar adapter",
        "streamlit": "streamlit -- browser front end (pip install aeroendure[web])",
    }
    return {name: {"installed": importlib.util.find_spec(name) is not None,
                   "role": role}
            for name, role in probes.items()}


if __name__ == "__main__":
    print("vehicles:", sorted(VEHICLES))
    print("energy  :", sorted(ENERGY_SYSTEMS))
    print("envs    :", sorted(ENVIRONMENTS))
    print("missions:", sorted(MISSIONS))
    print("optimizers:", sorted(OPTIMIZERS))
    print("optional integrations:", {k: v["installed"]
                                       for k, v in available_integrations().items()})
