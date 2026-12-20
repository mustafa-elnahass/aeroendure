import numpy as np
import pytest
from aeroendure.environment import TurbulentEnvironment, CustomEnvironment
from aeroendure.energy import (_env_arrays, HydrogenFuelCell, SolarHybridSystem,
                               HybridCombustionSystem)
from aeroendure.mission import LoiterMission
from aeroendure.vehicles import EnvironmentState, Fixed_Wing


def test_racetrack_loop_count_changes_length():
    lengths = [LoiterMission(radius=100, n_loops=n, racetrack=True).build(300).total_distance
               for n in (1, 2, 4)]
    assert lengths[1] > lengths[0] * 1.9
    assert lengths[2] > lengths[1] * 1.9


def test_racetrack_requires_complete_integer_loops():
    with pytest.raises(ValueError, match="positive integer"):
        LoiterMission(radius=100, n_loops=1.5, racetrack=True)


def test_explicit_zero_irradiance_is_not_nominal_sun():
    states = [EnvironmentState(irradiance=0.0), EnvironmentState(irradiance=0.0)]
    assert np.all(_env_arrays(states, 2)[0] == 0.0)
    assert np.all(_env_arrays(None, 2)[0] == 800.0)


def test_fixed_wing_public_power_path_matches_evaluation():
    uav = Fixed_Wing(5.0, 0.4, 0.03, 0.08, 0.7, CL_max=1.2)
    env = EnvironmentState(wind_vec=(0, 0, 0), air_density=1.225)
    p_public = uav.power_profile([2.0], env)[1][0]
    p_eval = uav.eval_power([2.0], env)[1][0]
    assert p_public == pytest.approx(p_eval)
    assert uav.eval_power([2.0], env)[2][0] > uav.CL_max


def test_source_limits_and_unmet_power_are_visible():
    hyb = HybridCombustionSystem(V_nom=10.0, Q_nom_Ah=1.0,
                                 I_bat_max_A=1.0, P_gen_max_W=5.0)
    p_bat, p_gen, _ = hyb.split_power([20.0])
    assert p_bat[0] <= 10.0 and p_gen[0] <= 5.0
    assert hyb.last_split_diagnostics["unmet_power_W"][0] == pytest.approx(5.0)
    fc = HydrogenFuelCell(P_max_W=10.0)
    fc.soc_trajectory_from_power([30.0], [1.0])
    assert fc.last_diagnostics["unmet_power_W"][0] == pytest.approx(20.0)


def test_solar_capacity_limits_and_curtailment():
    solar = SolarHybridSystem(P_pv_max_W=150.0)
    solar.soc_trajectory_from_power([0.0], [3600.0],
                                    [EnvironmentState(irradiance=2000.0)])
    assert solar.soc_trajectory_from_power([0.0], [3600.0],
                                           [EnvironmentState(irradiance=2000.0)])[0][0] <= 1.0
    assert solar.last_diagnostics["curtailed_power_W"][0] >= 0.0


def test_shaped_turbulence_has_temporal_memory():
    env = TurbulentEnvironment(base_speed=8.0, turbulence_model="Dryden", seed=4)
    values = np.array([env.update_state(i * 0.1, np.array([0, 0, 20]))["wind_vec"][1]
                       for i in range(400)])
    assert np.corrcoef(values[:-1], values[1:])[0, 1] > 0.05


def test_custom_environment_interpolates_dataset(tmp_path):
    path = tmp_path / "wind.csv"
    path.write_text("t,x,y,z,u,v,w\n0,0,0,10,1,2,3\n10,0,0,10,5,6,7\n")
    env = CustomEnvironment(data_path=str(path), interpolation_method="nearest")
    st = env.update_state(0.0, np.array([0, 0, 10]))
    assert np.allclose(st["wind_vec"], [1, 2, 3])
