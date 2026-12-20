# -*- coding: utf-8 -*-
"""
AeroEndure v2 -- a modular aerospace environmental, mission and energy-analysis framework
=======================================================================
Developed by Mustafa Elnahass (Aerospace Engineering, Beijing Institute of
Technology). MIT licensed; see LICENSE and references/REFERENCES.md.

Modules
-------
environment   calm / windy / turbulent (Von Karman, Dryden) / urban / custom
solar         NOAA sun position + Haurwitz clear sky + SunEnvironment
mission       loiter, climb-cruise, delivery, mapping, SAR, GPX/KML custom
vehicles      fixed-wing (stall-aware, prop maps), multirotor, VTOL, ...
energy        Li-ion (C-rate/temp + OCV-1RC), H2 fuel cell (fixed/polarized),
              solar hybrid, hybrid combustion, custom
optimizer     L-BFGS-B, SLSQP, MPC, GA, multi-objective, altitude layers
framework     pipeline manager, ReportManager (CSV/PNG/HTML), Monte-Carlo
animator      live mission playback (Tk-embeddable)
sensitivity   parameter-importance study (Spearman tornado)

Minimal pipeline:
    from aeroendure.environment import TurbulentEnvironment
    from aeroendure.mission import LoiterMission
    from aeroendure.vehicles import Fixed_Wing
    from aeroendure.energy import LithiumBattery
    from aeroendure.optimizer import MPCRecedingHorizonOptimizer
    from aeroendure.framework import AeroEndureFramework, ReportManager
"""
__version__ = "2.5.0"  # synced with pyproject.toml / CITATION.cff
__author__ = "Mustafa Elnahass"
__license__ = "MIT"

from aeroendure.environment import (BaseEnvironment, WindyEnvironment,      # noqa: F401
                                    TurbulentEnvironment, UrbanEnvironment,
                                    CustomEnvironment)
from aeroendure.solar import SunEnvironment, solar_position, \
    clear_sky_irradiance                                                    # noqa: F401
from aeroendure.mission import (MissionPlan, BaseMission, LoiterMission,    # noqa: F401
                                ClimbCruiseMission, DeliveryMission,
                                MappingMission, SearchRescueMission,
                                CustomMission)
from aeroendure.vehicles import (EnvironmentState, Fixed_Wing, Multirotor,  # noqa: F401
                                 Hybrid_VTOL, Flapping_Wing, Glider,
                                 PropulsionMap)
from aeroendure.energy import (LithiumBattery, BatteryOCV1RC,               # noqa: F401
                               HydrogenFuelCell, HydrogenFuelCellPolarized,
                               SolarHybridSystem, HybridCombustionSystem,
                               CustomPowerSystem)
from aeroendure.optimizer import (FullHorizonEnergyOptimizer,               # noqa: F401
                                  AccelerationConstrainedEnergyOptimizer,
                                  SmoothedTimeConstrainedOptimizer,
                                  MPCRecedingHorizonOptimizer,
                                  GeneticEnduranceOptimizer,
                                  MultiObjectiveEnergyTimeOptimizer,
                                  AltitudePathOptimizer)
from aeroendure.framework import (AeroEndureFramework, ReportManager,       # noqa: F401
                                  EvalResult, FrameworkResult)

__all__ = [
    "BaseEnvironment", "WindyEnvironment", "TurbulentEnvironment",
    "UrbanEnvironment", "CustomEnvironment", "SunEnvironment",
    "solar_position", "clear_sky_irradiance",
    "MissionPlan", "BaseMission", "LoiterMission", "ClimbCruiseMission",
    "DeliveryMission", "MappingMission", "SearchRescueMission", "CustomMission",
    "EnvironmentState", "Fixed_Wing", "Multirotor", "Hybrid_VTOL",
    "Flapping_Wing", "Glider", "PropulsionMap",
    "LithiumBattery", "BatteryOCV1RC", "HydrogenFuelCell",
    "HydrogenFuelCellPolarized", "SolarHybridSystem",
    "HybridCombustionSystem", "CustomPowerSystem",
    "FullHorizonEnergyOptimizer", "AccelerationConstrainedEnergyOptimizer",
    "SmoothedTimeConstrainedOptimizer",
    "MPCRecedingHorizonOptimizer", "GeneticEnduranceOptimizer",
    "MultiObjectiveEnergyTimeOptimizer", "AltitudePathOptimizer",
    "AeroEndureFramework", "ReportManager", "EvalResult", "FrameworkResult",
]
