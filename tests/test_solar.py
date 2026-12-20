# -*- coding: utf-8 -*-
"""Solar-position ground truths (Beijing) + SunEnvironment pipeline wiring."""
from datetime import datetime

import numpy as np
import pytest

from aeroendure.solar import (solar_position, clear_sky_irradiance,
                              diurnal_temperature_C, SunEnvironment)


def test_beijing_noon_summer_vs_winter():
    """Ground truth: Beijing (~39.9N) noon elevation ~73 deg on Jun 21,
    ~26.5 deg on Dec 21; below horizon at midnight."""
    e_jun, _az, cz_jun = solar_position(39.9069, 116.4375,
                                        datetime(2026, 6, 21, 12, 0), 8.0)
    e_dec, _az, _ = solar_position(39.9069, 116.4375,
                                   datetime(2026, 12, 21, 12, 0), 8.0)
    e_night, _az, _ = solar_position(39.9069, 116.4375,
                                     datetime(2026, 6, 21, 0, 0), 8.0)
    assert 68.0 < e_jun < 78.0
    assert 22.0 < e_dec < 31.0
    assert e_night < 0.0
    assert clear_sky_irradiance(e_jun) > clear_sky_irradiance(e_dec) > 0
    assert clear_sky_irradiance(e_night) == 0.0


def test_sun_east_in_morning_west_in_evening():
    """Azimuth sanity: morning sun east-ish, evening west-ish (Beijing)."""
    _e_am, az_am, _ = solar_position(39.9069, 116.4375,
                                     datetime(2026, 6, 21, 8, 0), 8.0)
    _e_pm, az_pm, _ = solar_position(39.9069, 116.4375,
                                     datetime(2026, 6, 21, 18, 0), 8.0)
    assert 40.0 < az_am < 140.0        # east half
    assert 220.0 < az_pm < 320.0       # west half


def test_clear_sky_monotone_in_elevation():
    elevations = np.array([0.0, 5.0, 10.0, 30.0, 60.0, 90.0])
    ghi = np.array([clear_sky_irradiance(e) for e in elevations])
    assert np.all(np.diff(ghi) > 0)


def test_diurnal_temperature():
    assert diurnal_temperature_C(90.0, 30.0, 18.0) == pytest.approx(30.0)
    assert diurnal_temperature_C(-10.0, 30.0, 18.0) == pytest.approx(18.0)


def test_sun_environment_pipeline_irradiance():
    env = SunEnvironment(lat=39.9069, lon=116.4375,
                         start_datetime="2026-06-21 06:00:00",
                         utc_offset_hours=8.0, base_speed=4.0, seed=42)
    dawn = env.update_state(0.0, np.array([0.0, 0.0, 300.0]))
    noon = env.update_state(4 * 3600.0, np.array([0.0, 0.0, 300.0]))
    assert noon["irradiance"] > dawn["irradiance"] >= 0.0
    # temperature follows the day cycle in Kelvin (module contract)
    assert noon["temperature"] > dawn["temperature"] > 200.0
