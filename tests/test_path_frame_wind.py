"""Regression tests for path-aligned environmental wind handling."""

from types import SimpleNamespace

import numpy as np
import pytest

from aeroendure.framework import AeroEndureFramework
from aeroendure.vehicles import EnvironmentState, relative_airspeed


def test_path_frame_preserves_crosswind_for_relative_airspeed():
    framework = object.__new__(AeroEndureFramework)
    state = framework._point_env_state(
        {"wind_vec": np.array([3.0, 4.0, 0.0]), "air_density": 1.2},
        np.array([0.0, 0.0, 100.0]),
        np.array([0.0, 1.0, 0.0]),  # northbound ground track
    )

    # In the northbound path frame, +4 m/s is along-track and -3 m/s
    # is cross-track. The latter must not disappear from airspeed magnitude.
    np.testing.assert_allclose(state.wind_vec, [4.0, -3.0, 0.0], atol=1e-12)
    va = relative_airspeed([10.0], np.asarray(state.wind_vec).reshape(1, 3))
    assert va[0] == pytest.approx(np.sqrt((10.0 - 4.0) ** 2 + 3.0 ** 2))


def test_path_frame_is_orthonormal_for_vertical_tangent():
    basis = AeroEndureFramework._path_frame_basis(np.array([0.0, 0.0, 5.0]))
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(basis[:, 0], [0.0, 0.0, 1.0], atol=1e-12)


def test_stall_speed_lower_bound_accounts_for_crosswind_component():
    framework = object.__new__(AeroEndureFramework)
    framework.v_bounds = (8.0, 28.0)
    framework.N = 1
    framework._stall_cl_max = lambda _override=None: (1.35, "test")
    framework.uav = SimpleNamespace(
        CL_max=1.35, stall_speed=lambda *_args, **_kwargs: 0.0,
        g=9.81, S=0.45,
    )
    framework.env_states = [EnvironmentState(
        wind_vec=np.array([4.0, -3.0, 0.0]), air_density=1.2,
    )]
    framework.plan = SimpleNamespace(payload_kg=np.array([0.0]))
    framework.base_mass = 5.0
    framework.include_turn_power = False
    framework.v_baseline = 15.0
    framework.stall_margin = 1.05

    bounds = framework._stall_box()
    v_stall = np.sqrt(2.0 * 5.0 * 9.81 / (1.2 * 0.45 * 1.35))
    required_va = 1.05 * v_stall
    expected_lower = 4.0 + np.sqrt(max(required_va ** 2 - 3.0 ** 2, 0.0))
    assert bounds[0, 0] == pytest.approx(expected_lower)
