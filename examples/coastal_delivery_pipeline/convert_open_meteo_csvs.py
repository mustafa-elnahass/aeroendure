"""Combine Open-Meteo 100 m wind CSVs into AeroEndure's point-table format.

The input is one CSV per geographic sample plus a manifest CSV containing
file, lat, lon, and terrain_elevation_m. It intentionally does not infer a
vertical profile: all output heights equal terrain elevation plus the
specified wind height above ground level (AGL).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import pandas as pd

# Reuse the same direction convention and conversion implementation as the
# AeroEndure importer. Direct execution from a source checkout is supported.
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT))
from aeroendure.envdata import meteorological_to_vector  # noqa: E402


def convert(manifest: Path, output: Path, speed_unit: str,
            wind_height_agl_m: float) -> int:
    speed_factors = {"m/s": 1.0, "km/h": 1.0 / 3.6, "knots": 0.5144444444444445}
    if speed_unit not in speed_factors:
        raise ValueError(f"Unsupported speed unit {speed_unit!r}; choose {sorted(speed_factors)}")
    if not np.isfinite(wind_height_agl_m) or wind_height_agl_m < 0:
        raise ValueError("wind height AGL must be finite and non-negative")

    table = pd.read_csv(manifest)
    required_manifest = {"file", "lat", "lon", "terrain_elevation_m"}
    missing = required_manifest - {str(c).strip().lower() for c in table.columns}
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    table.columns = [str(c).strip().lower() for c in table.columns]
    all_rows: list[dict] = []
    for row_number, item in table.iterrows():
        source = (manifest.parent / str(item["file"])).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Manifest row {row_number + 2}: {source}")
        df = pd.read_csv(source, comment="#")
        df.columns = [str(c).strip().lower() for c in df.columns]
        required = {"time", "wind_speed_100m", "wind_direction_100m"}
        absent = required - set(df.columns)
        if absent:
            raise ValueError(f"{source.name} missing required columns: {sorted(absent)}")
        lat = float(item["lat"])
        lon = float(item["lon"])
        terrain = float(item["terrain_elevation_m"])
        if not all(np.isfinite(v) for v in (lat, lon, terrain)):
            raise ValueError(f"Manifest row {row_number + 2} has non-finite coordinates/elevation")
        alt_msl = terrain + wind_height_agl_m
        for _, record in df.iterrows():
            time_value = str(record["time"]).strip()
            speed = float(record["wind_speed_100m"]) * speed_factors[speed_unit]
            direction = float(record["wind_direction_100m"])
            if not (np.isfinite(speed) and np.isfinite(direction)):
                continue
            u, v = meteorological_to_vector(speed, direction, convention="from")
            all_rows.append({
                "time": time_value, "lat": lat, "lon": lon, "alt": alt_msl,
                "u": u, "v": v,
            })

    if not all_rows:
        raise ValueError("No valid wind rows found in the supplied files")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as fh:
        fh.write("# source_organisation: Open-Meteo (underlying selected model must be recorded separately)\n")
        fh.write("# dataset_name: User-exported historical 100 m wind point grid\n")
        fh.write("# data_kind: reanalysis\n")
        fh.write("# license: verify current source product and Open-Meteo terms before redistribution\n")
        fh.write("# coordinate_system: geographic latitude/longitude; altitude MSL metres\n")
        fh.write("# vertical_coordinate: wind height AGL converted to approximate MSL using manifest terrain_elevation_m\n")
        fh.write(f"# transformations: wind speed {speed_unit} -> m/s; meteorological direction-from -> eastward/northward u/v; alt=terrain+{wind_height_agl_m:g}m\n")
        fh.write("# units: lat=degrees; lon=degrees; alt=m; u=m/s; v=m/s\n")
        writer = csv.DictWriter(fh, fieldnames=["time", "lat", "lon", "alt", "u", "v"])
        writer.writeheader()
        writer.writerows(all_rows)
    return len(all_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="CSV with file,lat,lon,terrain_elevation_m")
    parser.add_argument("--output", type=Path, default=Path("coastal_open_meteo.csv"))
    parser.add_argument("--speed-unit", choices=["m/s", "km/h", "knots"], default="m/s")
    parser.add_argument("--wind-height-agl-m", type=float, default=100.0)
    args = parser.parse_args()
    count = convert(args.manifest.resolve(), args.output.resolve(),
                    args.speed_unit, args.wind_height_agl_m)
    print(f"Wrote {count} wind samples to {args.output.resolve()}")


if __name__ == "__main__":
    main()
