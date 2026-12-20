"""Smoke/regression tests for the coastal Open-Meteo CSV converter."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
CONVERTER_PATH = ROOT / "examples" / "coastal_delivery_pipeline" / "convert_open_meteo_csvs.py"
SPEC = importlib.util.spec_from_file_location("coastal_converter", CONVERTER_PATH)
CONVERTER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(CONVERTER)


def test_open_meteo_converter_converts_from_direction_units_and_agl_altitude(tmp_path):
    (tmp_path / "west_wind.csv").write_text(
        "time,wind_speed_100m,wind_direction_100m\n"
        "2026-01-01T00:00,36,270\n", encoding="utf-8"
    )
    (tmp_path / "south_wind.csv").write_text(
        "time,wind_speed_100m,wind_direction_100m\n"
        "2026-01-01T00:00,36,180\n", encoding="utf-8"
    )
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "file,lat,lon,terrain_elevation_m\n"
        "west_wind.csv,36.9,-76.1,3\n"
        "south_wind.csv,36.9,-76.0,4\n", encoding="utf-8"
    )
    output = tmp_path / "converted.csv"

    count = CONVERTER.convert(manifest, output, "km/h", 100.0)

    assert count == 2
    rows = pd.read_csv(output, comment="#")
    assert rows.loc[0, "u"] == pytest.approx(10.0, abs=1e-8)
    assert rows.loc[0, "v"] == pytest.approx(0.0, abs=1e-8)
    assert rows.loc[0, "alt"] == pytest.approx(103.0)
    assert rows.loc[1, "u"] == pytest.approx(0.0, abs=1e-8)
    assert rows.loc[1, "v"] == pytest.approx(10.0, abs=1e-8)
    assert rows.loc[1, "alt"] == pytest.approx(104.0)


def test_open_meteo_converter_rejects_missing_terrain_metadata(tmp_path):
    (tmp_path / "point.csv").write_text(
        "time,wind_speed_100m,wind_direction_100m\n"
        "2026-01-01T00:00,10,270\n", encoding="utf-8"
    )
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "file,lat,lon\npoint.csv,36.9,-76.1\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="terrain_elevation_m"):
        CONVERTER.convert(manifest, tmp_path / "out.csv", "m/s", 100.0)
