# -*- coding: utf-8 -*-
"""
AeroEndure route importer (v2): GPX / KML -> local-metre polylines
==================================================================
Feeds real routes (Mission Planner / QGroundControl / Google Earth
exports) into :class:`aeroendure.mission.CustomMission`.

Standard library only -- no third-party GPS dependencies required.

Public API
----------
parse_gpx(path_or_string)  -> list of (lat, lon, ele, time|None)
parse_kml(path_or_string)  -> list of (lon, lat, ele)
to_local_m(points, origin=None) -> (M,3) positions in metres
    x = east, y = north, z = elevation (relative to the first point).
load_route(path) -> dict(positions=(M,3) ndarray, times=list|None, source=str)

Accepted formats
----------------
* GPX ``<trkpt lat lon><ele>`` waypoints along tracks (namespace-agnostic)
* KML ``<LineString><coordinates>lon,lat,ele`` tuples (namespace-agnostic)
* CSV with columns ``lat,lon[,ele]`` (header required)
"""
from datetime import datetime
import os
import xml.etree.ElementTree as ET

import numpy as np

EARTH_R_M = 6_371_000.0


# ----------------------------------------------------------------
# Parsers
# ----------------------------------------------------------------
def _xml_root(source):
    """Accept either a file path or a raw XML string."""
    if isinstance(source, str) and ("<" in source[:200]) and \
            not os.path.exists(source):
        return ET.fromstring(source)
    if not os.path.exists(source):
        raise FileNotFoundError(f"route file not found: {source}")
    return ET.parse(source).getroot()


def _iter_tags(root, localname):
    """Yield elements whose tag's LOCAL name matches, any namespace or none
    ({*} wildcards do not match namespace-free tags on all interpreters)."""
    for el in root.iter():
        tag = el.tag
        if tag == localname or tag.endswith("}" + localname):
            yield el


def _f(txt):
    try:
        return float(txt)
    except (TypeError, ValueError):
        return None


def parse_gpx(source):
    """Parse GPX track points -> list of (lat, lon, ele, time)."""
    root = _xml_root(source)
    pts = []
    for trkpt in _iter_tags(root, "trkpt"):
        lat, lon = _f(trkpt.get("lat")), _f(trkpt.get("lon"))
        if lat is None or lon is None:
            continue
        ele = None
        for child in _iter_tags(trkpt, "ele"):
            ele = _f(child.text)
            break
        t = None
        for child in _iter_tags(trkpt, "time"):
            try:
                t = datetime.fromisoformat(child.text.strip()
                                           .replace("Z", "+00:00"))
            except ValueError:
                t = None
            break
        pts.append((lat, lon, ele if ele is not None else 0.0, t))
    if not pts:
        raise ValueError("no <trkpt> elements found in GPX")
    return pts


def parse_kml(source):
    """Parse KML LineString coordinates -> list of (lon, lat, ele)."""
    root = _xml_root(source)
    pts = []
    for coords in _iter_tags(root, "coordinates"):
        for triple in (coords.text or "").split():
            parts = triple.split(",")
            if len(parts) >= 2:
                lon, lat = _f(parts[0]), _f(parts[1])
                ele = _f(parts[2]) if len(parts) > 2 else 0.0
                if lat is not None and lon is not None:
                    pts.append((lat, lon, ele if ele is not None else 0.0))
    if not pts:
        raise ValueError("no <coordinates> found in KML")
    return pts


def parse_csv(source):
    """Parse a CSV with header ``lat,lon[,ele]``."""
    path = source
    if not os.path.exists(path):
        raise FileNotFoundError(f"route file not found: {source}")
    pts = []
    with open(path, "r", encoding="utf-8") as fh:
        header = fh.readline().lower().split(",")
        ilat, ilon = header.index("lat"), header.index("lon")
        iele = header.index("ele") if "ele" in header else None
        for line in fh:
            cols = [c.strip() for c in line.split(",")]
            if len(cols) <= max(ilat, ilon):
                continue
            lat, lon = _f(cols[ilat]), _f(cols[ilon])
            if lat is None or lon is None:
                continue
            ele = _f(cols[iele]) if iele is not None else 0.0
            pts.append((lat, lon, ele if ele is not None else 0.0))
    if not pts:
        raise ValueError("no coordinate rows found in CSV")
    return pts


# ----------------------------------------------------------------
# Geodesy (equirectangular -- accurate for routes < ~50 km across)
# ----------------------------------------------------------------
def to_local_m(points, origin=None):
    """
    Convert (lat, lon, ele) triples to local metres around ``origin``.
    Returns ((M,3) ndarray, origin_used=(lat0, lon0)).
    """
    arr = np.asarray([(p[0], p[1], p[2] if len(p) > 2 else 0.0)
                      for p in points], dtype=float)
    lat0, lon0 = (origin if origin is not None else (arr[0, 0], arr[0, 1]))
    lat0r, lon0r = np.radians(lat0), np.radians(lon0)
    lat = np.radians(arr[:, 0])
    lon = np.radians(arr[:, 1])
    x = EARTH_R_M * (lon - lon0r) * np.cos(lat0r)      # east
    y = EARTH_R_M * (lat - lat0r)                      # north
    z = arr[:, 2] - (arr[0, 2] if origin is None else 0.0)
    return np.column_stack([x, y, z]), (lat0, lon0)


def load_route(path):
    """
    Load a route file (GPX / KML / CSV) -> dict with
    ``positions`` (M,3) metres, ``times`` (list of datetime or None),
    ``origin`` (lat, lon) and ``source`` (format name).
    """
    ext = os.path.splitext(str(path))[1].lower()
    if ext == ".gpx":
        pts = parse_gpx(path)
        times = [p[3] for p in pts]
        local, origin = to_local_m([(p[0], p[1], p[2]) for p in pts])
        return {"positions": local, "times": times, "origin": origin,
                "source": "gpx"}
    if ext == ".kml":
        pts = parse_kml(path)
        local, origin = to_local_m(pts)
        return {"positions": local, "times": None, "origin": origin,
                "source": "kml"}
    if ext == ".csv":
        pts = parse_csv(path)
        local, origin = to_local_m(pts)
        return {"positions": local, "times": None, "origin": origin,
                "source": "csv"}
    raise ValueError(f"unsupported route format '{ext}' "
                     "(expected .gpx / .kml / .csv)")


# ----------------------------------------------------------------
# Self-test
# ----------------------------------------------------------------
if __name__ == "__main__":
    gpx_demo = """<?xml version="1.0"?><gpx version="1.1">
    <trk><trkseg>
      <trkpt lat="39.9000" lon="116.4000"><ele>100.0</ele></trkpt>
      <trkpt lat="39.9010" lon="116.4010"><ele>120.0</ele></trkpt>
      <trkpt lat="39.9020" lon="116.4020"><ele>140.0</ele></trkpt>
    </trkseg></trk></gpx>"""
    pts = parse_gpx(gpx_demo)
    local, origin = to_local_m(pts)
    print(f"GPX: {len(pts)} points, origin {origin}")
    print("local metres:", np.round(local, 1).tolist())
    print("OK")
