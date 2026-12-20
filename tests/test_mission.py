# -*- coding: utf-8 -*-
"""Mission-module ground truths + GPX import tests."""
import numpy as np
import pytest

from aeroendure.mission import (LoiterMission, DeliveryMission, CustomMission,
                                MissionPlan)
from aeroendure.gpx import parse_gpx, to_local_m, load_route


def test_loiter_distance_ground_truth():
    """Loiter distance = 2 pi r * n_loops."""
    m = LoiterMission(center=(0, 0, 500), radius=250.0, n_loops=2.0,
                      v_nominal=15.0)
    plan = m.build(100)
    # resampled polyline (chords) slightly underestimates the true arc
    assert plan.total_distance == pytest.approx(2 * np.pi * 250.0 * 2.0,
                                                rel=1e-4)
    assert isinstance(plan, MissionPlan)
    assert np.allclose(plan.payload_kg, 0.0)


def test_delivery_payload_decreases_at_drops():
    m = DeliveryMission(waypoints=[(0, 0, 100), (2000, 0, 150), (4000, 1000, 200)],
                        payload_on_leg=[2.0, 1.0], v_nominal=15.0)
    plan = m.build(120)
    payload = plan.payload_kg
    assert payload.max() == pytest.approx(2.0)
    # per-leg semantics: leg 1 carries 2.0 kg, leg 2 carries the 1.0 kg
    # parcel to the final stop -> payload min is 1.0 along the path
    assert payload.min() == pytest.approx(1.0)
    assert np.all(np.diff(payload) <= 1e-9)       # monotone non-increasing


def test_custom_mission_altitude_offset():
    m = LoiterMission(center=(0, 0, 500), radius=250, n_loops=1)
    lifted = m.with_altitude_offset(150)
    plan = lifted.build(60)
    assert plan.altitude_m.mean() == pytest.approx(650.0, rel=1e-6)


GPX_SAMPLE = """<?xml version="1.0"?><gpx version="1.1"><trk><trkseg>
<trkpt lat="39.9000" lon="116.4000"><ele>100.0</ele></trkpt>
<trkpt lat="39.9010" lon="116.4010"><ele>120.0</ele></trkpt>
<trkpt lat="39.9020" lon="116.4020"><ele>140.0</ele></trkpt>
</trkseg></trk></gpx>"""


def test_gpx_parse_and_geodesy():
    pts = parse_gpx(GPX_SAMPLE)
    assert len(pts) == 3
    assert pts[0][0] == pytest.approx(39.9) and pts[0][1] == pytest.approx(116.4)
    local, origin = to_local_m(pts)
    assert local.shape == (3, 3)
    # 0.001 deg latitude ~ 111.19 m north; 0.001 deg lon ~ 111.19*cos(39.9)
    assert local[1, 1] == pytest.approx(111.19, abs=0.5)      # y north
    assert local[1, 0] == pytest.approx(111.19 * np.cos(np.radians(39.9)),
                                        abs=0.5)
    assert local[2, 2] == pytest.approx(40.0, abs=1e-6)       # ele relative


def test_custom_mission_from_gpx(tmp_path):
    p = tmp_path / "route.gpx"
    p.write_text(GPX_SAMPLE, encoding="utf-8")
    m = CustomMission.from_gpx(str(p), altitude_offset=80.0)
    plan = m.build(50)
    assert plan.positions.shape[1] == 3
    # elevations are AGL relative to the start point: 0..40 m + 80 m offset
    assert plan.altitude_m.max() == pytest.approx(120.0, abs=2.0)
    assert plan.total_distance > 250.0     # ~280 m for the sample


def test_load_route_rejects_unknown(tmp_path):
    p = tmp_path / "route.txt"
    p.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError):
        load_route(str(p))
