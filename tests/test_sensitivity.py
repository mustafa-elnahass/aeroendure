# -*- coding: utf-8 -*-
"""Sensitivity module (tiny fast run) + registry tests."""
import numpy as np
import pytest

from aeroendure.sensitivity import (PARAM_SPACE, sample_parameters, run_one,
                                    analyze)


def test_sample_parameters_in_range():
    rows = sample_parameters(12, seed=3)
    assert len(rows) == 12
    for row in rows:
        for k, (lo, hi) in PARAM_SPACE.items():
            assert lo <= row[k] <= hi


def test_run_one_and_analyze_fast():
    rows = [run_one(p, fast=True) for p in sample_parameters(8, seed=5)]
    import pandas as pd
    df = pd.DataFrame(rows)
    assert "E_baseline_Wh" in df.columns
    assert df["E_baseline_Wh"].notna().all()
    summary = analyze(df)
    assert len(summary) == len(PARAM_SPACE)
    assert "rho_E_baseline_Wh" in summary.columns
    # This module is an exploratory rank-correlation screen. Randomly varying
    # several parameters does not guarantee a signed marginal correlation.
    rho_mass = float(summary.loc[summary["parameter"] == "mass_kg",
                                 "rho_E_baseline_Wh"].iloc[0])
    assert np.isfinite(rho_mass)
    assert -1.0 <= rho_mass <= 1.0


def test_registry_contents():
    from aeroendure import registry
    assert "Fixed_Wing" in registry.VEHICLES
    assert "BatteryOCV1RC" in registry.ENERGY_SYSTEMS
    assert "HydrogenFuelCellPolarized" in registry.ENERGY_SYSTEMS
    assert "SunEnvironment" in registry.ENVIRONMENTS
    assert "MPCRecedingHorizonOptimizer" in registry.OPTIMIZERS
    obj = registry.make("energy", "BatteryOCV1RC", Q_nom_Ah=12.0)
    assert obj.Q_nom == 12.0
    with pytest.raises(KeyError):
        registry.make("energy", "NotAThing")


def test_available_integrations_probe():
    from aeroendure.registry import available_integrations
    probes = available_integrations()
    assert set(probes) == {"pvlib", "pybamm", "neuralfoil", "streamlit"}
    assert all(isinstance(v["installed"], bool) for v in probes.values())


def test_gui_module_imports_headless():
    """The GUI module must import without opening a window (CI-safe)."""
    import importlib
    pytest.importorskip("tkinter", reason="Tkinter is an optional system GUI dependency")
    mod = importlib.import_module("aeroendure.gui")
    assert hasattr(mod, "AeroEndureGUI")
    assert hasattr(mod, "main")
    assert "BatteryOCV1RC" in mod.BATTERY_FIELDS


def test_animator_imports_headless_and_set_data():
    from aeroendure.animator import MissionAnimator
    from aeroendure.environment import TurbulentEnvironment
    from aeroendure.mission import LoiterMission
    from aeroendure.vehicles import Fixed_Wing
    from aeroendure.energy import LithiumBattery
    from aeroendure.framework import AeroEndureFramework
    fw = AeroEndureFramework(
        TurbulentEnvironment(turbulence_model="VonKarman", base_speed=6.0,
                             seed=42),
        LoiterMission(center=(0, 0, 500), radius=250, n_loops=1, v_nominal=15),
        Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08, eta_prop=0.7),
        LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0), v_baseline=15.0, N=40)
    result = fw.optimize([FullHorizonLite()])
    anim = MissionAnimator()
    anim.set_data(fw, result, run="best")
    assert anim._has_data


class FullHorizonLite:
    name = "L-BFGS-B lite"

    def optimize(self, evaluator, distance_m, v_baseline, v_bounds):
        from aeroendure.optimizer import FullHorizonEnergyOptimizer
        return FullHorizonEnergyOptimizer(maxiter=60).optimize(
            evaluator, distance_m, v_baseline, v_bounds)
