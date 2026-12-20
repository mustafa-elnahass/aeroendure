# -*- coding: utf-8 -*-
"""Analytic ground-truth tests for aeroendure.vehicles."""
import numpy as np
import pytest

from aeroendure.vehicles import (Fixed_Wing, Multirotor, EnvironmentState,
                                 PropulsionMap)


def make_env(wind=(0.0, 0.0, 0.0), rho=1.225):
    return EnvironmentState(wind_vec=np.array(wind, dtype=float),
                            air_density=rho)


def test_fixed_wing_lift_ground_truth():
    """Steady level flight: CL_req = 2 m g / (rho Va^2 S)."""
    fw = Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08, eta_prop=0.7)
    v = np.array([20.0])
    Va, CD, CL = fw.coff(v, make_env())
    cl_expected = 2.0 * 5.0 * 9.81 / (1.225 * 20.0 ** 2 * 0.4)
    assert CL[0] == pytest.approx(cl_expected, rel=1e-9)
    assert CD[0] == pytest.approx(0.03 + 0.08 * cl_expected ** 2, rel=1e-9)


def test_relative_airspeed_headwind():
    """Va = v_g - w for wind aligned with the path (+x)."""
    fw = Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08, eta_prop=0.7)
    v = np.array([15.0, 15.0])
    Va, _, _ = fw.coff(v, make_env(wind=(3.0, 0.0, 0.0)))
    assert Va[0] == pytest.approx(12.0)            # headwind
    Va2, _, _ = fw.coff(v, make_env(wind=(-3.0, 0.0, 0.0)))
    assert Va2[1] == pytest.approx(18.0)           # tailwind


def test_stall_speed_and_clamp():
    """v_stall = sqrt(2 m g / (rho S CL_max)); CL clamps to CL_max."""
    fw = Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08, eta_prop=0.7,
                    CL_max=1.2)
    v_stall = fw.stall_speed(1.225)
    assert v_stall == pytest.approx(np.sqrt(2 * 5.0 * 9.81 /
                                            (1.225 * 0.4 * 1.2)), rel=1e-9)
    # fly below stall -> CL clamps, CL_req would exceed it
    Va, CD, CL = fw.coff(np.array([v_stall * 0.8]), make_env())
    assert CL[0] == pytest.approx(1.2)
    # coff_full exposes the raw requirement
    Va, CD, cl_req, cl_eff, rho = fw.coff_full(np.array([v_stall * 0.8]),
                                               make_env())
    assert cl_req[0] > 1.2
    assert cl_eff[0] == pytest.approx(1.2)
    # no CL_max -> v1 behaviour (no clamp)
    fw_free = Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08, eta_prop=0.7)
    assert fw_free.stall_speed() is None
    _, _, cl3 = fw_free.coff(np.array([3.0]), make_env())
    assert cl3[0] > 1.2


def test_load_factor_scales_lift_requirement():
    """Banked turn: n = 1.4 -> CL_req scales by exactly n."""
    fw = Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08, eta_prop=0.7)
    v = np.array([20.0])
    _, _, cl_level = fw.coff(v, make_env(), load_factor=1.0)
    _, _, cl_turn = fw.coff(v, make_env(), load_factor=1.4)
    assert cl_turn[0] == pytest.approx(1.4 * cl_level[0], rel=1e-9)
    # turn power strictly higher
    _, p_level = fw.power_profile(v, make_env())
    _, p_turn = fw.power_profile(v, make_env(), load_factor=1.4)
    assert p_turn[0] > p_level[0]


def test_propulsion_map_replaces_constant_eta():
    """With a map, power = D*Va/eta(J); J grows with airspeed."""
    m = PropulsionMap.from_arrays([0.1, 0.3, 0.5, 0.7],
                                  [0.30, 0.55, 0.62, 0.50])
    assert m.eta_at(0.3) == pytest.approx(0.55)
    assert m.eta_at(0.0) == pytest.approx(0.30)    # edge-clamped low
    assert m.eta_at(5.0) == pytest.approx(0.50)    # edge-clamped high
    fw = Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08, eta_prop=0.7,
                    prop_map=m, prop_diameter=0.3, prop_rpm=6000.0)
    env = make_env()
    v = np.array([10.0, 20.0])
    Va, P_map = fw.power_profile(v, env)
    Va2, P_const = Fixed_Wing(mass=5.0, S=0.4, CD0=0.03, k_ind=0.08,
                              eta_prop=0.7).power_profile(v, env)
    assert P_map.shape == P_const.shape
    assert not np.allclose(P_map, P_const)         # map actually engaged


def test_multirotor_hover_thrust_and_load_factor():
    mr = Multirotor(mass=4.0, n_rotors=6, rotor_radius=0.15,
                    A_parasitic=0.15, Cd_parasitic=1.0, eta=0.7)
    Va = np.array([0.0])
    T, P = mr.thrust_and_power(Va, make_env())
    assert T[0] == pytest.approx(4.0 * 9.81, rel=1e-9)
    assert P[0] > 0
    T2, P2 = mr.thrust_and_power(Va, make_env(), load_factor=1.3)
    assert T2[0] == pytest.approx(1.3 * 4.0 * 9.81, rel=1e-9)
    assert P2[0] > P[0]
