# -*- coding: utf-8 -*-
"""
AeroEndure environmental-data subsystem (v2.4)
==============================================
Import, standardise, interpolate and verify atmospheric / wind datasets for
*retrospective research and model comparison*.  This is an offline research
tool: it is not an operational data service and it does not produce
flight instructions.

What is in here
---------------
* unit registry          : :func:`convert_units` - declared factors only;
                           an unrecognised unit is an error, never a guess
* time handling          : :func:`parse_time` - CF "hours since <ISO time>"
                           -> seconds since 1970-01-01T00:00:00Z
* vertical coordinate    : :func:`pressure_to_altitude` /
                           :func:`levels_to_altitude` (ISA + hypsometric)
* data model             : :class:`EnvDataRecord` + :class:`Provenance`
* loaders                : ``from_csv`` (point tables and grids),
                           ``from_netcdf`` (NetCDF3 classic / 64-bit offset
                           through ``scipy.io.netcdf_file``), ``from_grib``
                           (explicit: not implemented without eccodes)
* interpolation          : nearest / multilinear (complete tensor grids only)
                           / inverse-distance-weighted (declared scales) /
                           one-axis time / one-axis vertical; every call
                           records what it did and flags extrapolation
* forecast verification  : :func:`verify_forecast` (bias, RMSE, correlation,
                           vector error, circular direction error, by lead)
* simulator adapter      : :class:`EnvDataEnvironment` (a ``BaseEnvironment``)
* hygiene                : :func:`scan_for_credentials`

Conventions (declared once, SI internally)
-----------------------------------------
``time``        seconds since 1970-01-01T00:00:00Z when the source has a
                calendar; otherwise the source's numeric time axis converted
                to seconds (recorded in ``Provenance.time_reference``).
``lat``/``lon``  degrees north / east (no projection is applied on import).
``alt``         geometric height above mean sea level, metres.  Pressure-level
                data are converted on import and the conversion is recorded.
``u``/``v``/``w`` eastward / northward / upward wind components, m/s.
                Meteorological "speed + direction FROM" inputs are converted
                explicitly by :func:`meteorological_to_vector`.
``temperature`` K, ``pressure`` Pa, ``density`` kg/m^3, ``humidity`` relative
                fraction 0-1.
A variable the source does not supply stays NaN.  It is never invented.
"""
from __future__ import annotations

import calendar
import datetime as _datetime
import hashlib
import json
import os
import re
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from aeroendure.environment import BaseEnvironment

R_EARTH_M = 6371008.8            # IUGG mean Earth radius (local projection)
G0 = 9.80665                     # m/s^2, standard gravity
R_DRY_AIR = 287.05287            # J/(kg K), gas constant of dry air

AXES = ("time", "lat", "lon", "alt")
VARIABLES = ("u", "v", "w", "temperature", "pressure", "density", "humidity")
UNIX_EPOCH = "seconds since 1970-01-01T00:00:00Z (unix time)"

# ----------------------------------------------------------------
# Units conventions (the single place they are declared)
# ----------------------------------------------------------------
UNIT_CONVENTIONS = {
    "time": UNIX_EPOCH + "; or source numeric axis in seconds if no calendar",
    "latitude": "degrees_north, WGS84-like sphere (no projection applied)",
    "longitude": "degrees_east",
    "altitude": "m above mean sea level (geometric; pressure levels are"
                " converted on import and the conversion is recorded)",
    "u": "eastward wind component, m/s",
    "v": "northward wind component, m/s",
    "w": "vertical wind component, m/s (positive upward); NaN if not supplied",
    "temperature": "K",
    "pressure": "Pa",
    "density": "kg/m^3 (supplied, or derived only from p and T; else NaN)",
    "humidity": "relative fraction 0-1, or NaN",
}

# Default nearest-neighbour / IDW scales: (3600 s, 1 deg lat, 1 deg lon, 100 m).
# They are a *declared choice* and are written into every note / log line that
# uses them (mandate Part III: no hidden temporal/spatial weighting).
DEFAULT_SCALES = (3600.0, 1.0, 1.0, 100.0)


def _norm_unit(u) -> str:
    u = str(u).strip().lower().replace("\u00b0", "deg").replace("**", "^")
    u = re.sub(r"\s+", " ", u)
    return u


_SPEED_UNITS = {          # -> m/s
    "m/s": 1.0, "m s-1": 1.0, "m s^-1": 1.0, "ms-1": 1.0, "ms^-1": 1.0,
    "m/s^1": 1.0, "meter/s": 1.0, "metre/s": 1.0, "meters/s": 1.0,
    "metres/s": 1.0,
    "km/h": 1.0 / 3.6, "kmh": 1.0 / 3.6, "km/hr": 1.0 / 3.6, "kph": 1.0 / 3.6,
    "kilometer/hour": 1.0 / 3.6, "km h-1": 1.0 / 3.6, "km hr-1": 1.0 / 3.6,
    "kt": 1852.0 / 3600.0, "kts": 1852.0 / 3600.0, "knot": 1852.0 / 3600.0,
    "knots": 1852.0 / 3600.0, "kn": 1852.0 / 3600.0,
    "mph": 0.44704, "mi/h": 0.44704, "mile/hour": 0.44704,
    "miles/hour": 0.44704, "mi h-1": 0.44704, "mile h-1": 0.44704,
    "ft/s": 0.3048, "ft s-1": 0.3048, "fps": 0.3048, "foot/s": 0.3048,
    "feet/s": 0.3048, "fpm": 0.3048 / 60.0,
}
_LENGTH_UNITS = {         # -> m of height
    "m": 1.0, "meter": 1.0, "meters": 1.0, "metre": 1.0, "metres": 1.0,
    "m msl": 1.0, "m above msl": 1.0, "m above mean sea level": 1.0,
    "m asl": 1.0, "m amsl": 1.0,
    "km": 1000.0, "kilometer": 1000.0, "kilometre": 1000.0,
    "ft": 0.3048, "foot": 0.3048, "feet": 0.3048,
    "dam": 10.0, "decameter": 10.0, "decametre": 10.0,
    "m^2 s^-2": "geopotential", "geopotential m^2 s^-2": "geopotential",
}
_PRESSURE_UNITS = {       # -> Pa
    "pa": 1.0, "pascal": 1.0, "pascals": 1.0, "hpa": 100.0,
    "hectopascal": 100.0, "hectopascals": 100.0, "mb": 100.0, "mbar": 100.0,
    "millibar": 100.0, "millibars": 100.0, "kpa": 1000.0, "kilopascal": 1000.0,
    "bar": 1.0e5, "atm": 101325.0,
}
_ANGLE_UNITS = {"degrees_north": 1.0, "degrees_east": 1.0, "degree": 1.0,
                "degrees": 1.0, "deg": 1.0, "degree_north": 1.0,
                "degree_east": 1.0, "degree_n": 1.0, "degree_e": 1.0,
                "radian": 180.0 / np.pi, "radians": 180.0 / np.pi}
_TEMP_UNITS = {"k": "abs", "kelvin": "abs", "degc": "offset", "c": "offset",
               "celsius": "offset", "degrees celsius": "offset",
               "degf": "fahrenheit", "f": "fahrenheit",
               "fahrenheit": "fahrenheit", "degrees fahrenheit": "fahrenheit"}

_TIME_MULTIPLIERS = {"s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0,
                     "seconds": 1.0, "min": 60.0, "mins": 60.0, "minute": 60.0,
                     "minutes": 60.0, "h": 3600.0, "hr": 3600.0, "hrs": 3600.0,
                     "hour": 3600.0, "hours": 3600.0, "d": 86400.0,
                     "day": 86400.0, "days": 86400.0}
_SINCE_RE = re.compile(r"^\s*([a-z]+)\s+since\s+(.+?)\s*$")
_ISO_RE = re.compile(r"^(\d{1,4})-(\d{1,2})-(\d{1,2})"
                     r"(?:[ tT](\d{1,2}):(\d{1,2})(?::(\d{1,2}(?:\.\d+)?))?)?"
                     r"\s*(z|utc|gmt|[+-]\d{1,2}(?::?\d{2})?)?$", re.IGNORECASE)


class UnitError(ValueError):
    """Raised for an unrecognised or undeclared unit."""


def _iso_to_epoch(s: str) -> float:
    """ISO-8601 calendar string -> seconds since 1970-01-01T00:00:00Z.

    Gregorian calendar is assumed (CF 'standard' / 'proleptic_gregorian'
    for every date after 1582-10-15)."""
    m = _ISO_RE.match(str(s).strip())
    if not m:
        raise UnitError("cannot parse ISO-8601 time %r" % (s,))
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    hh, mm = int(m.group(4) or 0), int(m.group(5) or 0)
    ss = float(m.group(6) or 0.0)
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0.0 <= ss < 60.0):
        raise UnitError("invalid time-of-day in ISO-8601 value %r" % (s,))
    try:
        base = _datetime.datetime(y, mo, d, hh, mm, 0)
    except ValueError as exc:
        raise UnitError("invalid calendar date in ISO-8601 value %r: %s" % (s, exc)) from exc
    epoch = calendar.timegm(base.timetuple()) + ss
    tz = (m.group(7) or "z").lower()
    if tz not in ("z", "utc", "gmt"):
        sign = 1 if tz[0] == "+" else -1
        offset = tz[1:].replace(":", "")
        offset_h = int(offset[:2])
        offset_m = int(offset[2:] or 0)
        if offset_h > 14 or offset_m > 59 or (offset_h == 14 and offset_m != 0):
            raise UnitError("ISO-8601 UTC offset must not exceed +/-14:00: %r" % (s,))
        epoch -= sign * (offset_h * 3600 + offset_m * 60)
    return float(epoch)


def convert_units(values, unit, quantity: str) -> Tuple[np.ndarray, str]:
    """Convert ``values`` in ``unit`` to the SI unit of ``quantity``.

    ``quantity`` in {"speed", "length", "pressure", "angle", "temperature"}.
    ``unit`` may also be a plain number: an explicit factor declared by the
    user (``10.0`` means "multiply by 10 to obtain SI").  Unknown units raise
    :class:`UnitError`; nothing is guessed.  Returns ``(array, note)`` where
    ``note`` is the transformation to be stored in the provenance record.
    """
    arr = np.asarray(values, dtype=float)
    if isinstance(unit, (int, float)) and not isinstance(unit, bool):
        f = float(unit)
        if not np.isfinite(f) or f <= 0:
            raise UnitError("declared unit factor must be positive, got %r" % (unit,))
        return arr * f, "%s: declared factor x%g -> %s" % (quantity, f, quantity)
    if unit is None or _norm_unit(unit) == "":
        raise UnitError("%s unit not declared (pass units={...} explicitly; "
                        "AeroEndure does not guess units)" % quantity)
    key = _norm_unit(unit)
    if quantity == "length" and key in ("m above ground", "m above ground level", "agl"):
        raise UnitError(
            "AGL height cannot be converted to MSL altitude without terrain elevation; "
            "supply terrain elevation and convert z_MSL = z_AGL + terrain_elevation"
        )
    if quantity == "temperature":
        kind = _TEMP_UNITS.get(key)
        if kind == "abs":
            return arr, "temperature: K (no change)"
        if kind == "offset":
            return arr + 273.15, "temperature: %s -> K (+273.15)" % unit
        if kind == "fahrenheit":
            return (arr - 32.0) * 5.0 / 9.0 + 273.15, \
                "temperature: %s -> K ((x-32)*5/9+273.15)" % unit
        raise UnitError("unrecognised temperature unit %r" % (unit,))
    tables = {"speed": _SPEED_UNITS, "length": _LENGTH_UNITS,
              "pressure": _PRESSURE_UNITS, "angle": _ANGLE_UNITS}
    if quantity not in tables:
        raise ValueError("quantity must be one of %s" % sorted((*tables, "temperature")))
    table = tables[quantity]
    f = table.get(key)
    if f is None:
        raise UnitError("unrecognised %s unit %r; supported: %s (or pass a "
                        "declared numeric factor)" % (quantity, unit, ", ".join(sorted(table))))
    if f == "geopotential":
        return arr / G0, "height: geopotential m^2 s^-2 / g0 (geopotential height, m)"
    return arr * f, "%s: %s -> SI (x%.10g)" % (quantity, unit, f)


def parse_time(values, units=None, calendar="standard") -> Tuple[np.ndarray, str]:
    """Return seconds from CF-style numeric or ISO-8601 time values.

    Calendar-aware conversion to Unix seconds is intentionally limited to
    modern Gregorian-family calendars. Non-Gregorian CF calendars (for
    example ``360_day`` and ``noleap``) have no one-to-one mapping to the
    Gregorian Unix timeline and are rejected rather than silently misdated.
    Numeric axes without a reference date retain a source-relative origin.
    """
    cal = (str(calendar or "standard").strip().lower())
    supported = {"standard", "gregorian", "proleptic_gregorian"}
    if cal not in supported:
        raise UnitError(
            "calendar %r is not supported for Unix-time conversion; supported: %s. "
            "Convert with a CF-calendar-aware tool and preserve the original calendar."
            % (calendar, sorted(supported))
        )
    arr = np.asarray(values)
    if arr.dtype.kind in "OU":
        values = arr.tolist()
        if cal in {"standard", "gregorian"}:
            for value in values:
                match = _ISO_RE.match(str(value).strip())
                if match and (int(match.group(1)), int(match.group(2)), int(match.group(3))) < (1582, 10, 15):
                    raise UnitError("CF standard/gregorian dates before 1582-10-15 require a Julian-calendar-aware converter")
        out = np.array([_iso_to_epoch(v) for v in values], dtype=float)
        return out, "time: ISO-8601 strings -> " + UNIX_EPOCH
    arr = arr.astype(float)
    if np.any(~np.isfinite(arr)):
        raise UnitError("time coordinate contains non-finite numeric values")
    if units is None or _norm_unit(units) in ("", "s", "seconds", "second"):
        return arr, "time: seconds (no calendar declared)"
    key = _norm_unit(units)
    m = _SINCE_RE.match(key)
    if m:
        mult = _TIME_MULTIPLIERS.get(m.group(1))
        if mult is None:
            raise UnitError("unsupported time unit %r" % (units,))
        origin_text = m.group(2)
        origin_match = _ISO_RE.match(origin_text.strip())
        if cal in {"standard", "gregorian"} and origin_match and \
                (int(origin_match.group(1)), int(origin_match.group(2)), int(origin_match.group(3))) < (1582, 10, 15):
            raise UnitError("CF standard/gregorian dates before 1582-10-15 require a Julian-calendar-aware converter")
        origin = _iso_to_epoch(origin_text)
        return origin + mult * arr, \
            "time: '%s' -> %s (gregorian calendar)" % (units, UNIX_EPOCH)
    if key in _TIME_MULTIPLIERS:
        mult = _TIME_MULTIPLIERS[key]
        return mult * arr, \
            "time: %s -> seconds (x%g; origin not declared by the source)" % (units, mult)
    raise UnitError("unrecognised time unit %r (use CF 'hours since "
                    "<ISO time>' or s/min/hours/days)" % (units,))


# ----------------------------------------------------------------
# Vertical coordinate: pressure -> altitude
# ----------------------------------------------------------------
# ISA 1976 layers up to 32 km [NOAA/NASA/USAF 1976]: (base geopotential height
# in m, base temperature in K, lapse rate dT/dh in K/m).
_ISA_LAYERS = ((0.0, 288.15, -0.0065), (11000.0, 216.65, 0.0),
               (20000.0, 216.65, 0.001), (32000.0, 228.65, 0.0))


def _isa_layer_p(i: int) -> float:
    """ISA pressure (Pa) at the base of layer ``i`` (computed recursively)."""
    p = 101325.0
    for k in range(i):
        hb, tb, lapse = _ISA_LAYERS[k]
        h_next = _ISA_LAYERS[k + 1][0]
        if lapse == 0.0:
            p = p * np.exp(-G0 * (h_next - hb) / (R_DRY_AIR * tb))
        else:
            p = p * ((tb + lapse * (h_next - hb)) / tb) ** (-G0 / (R_DRY_AIR * lapse))
    return p


def isa_temperature(alt_m) -> float:
    """ISA 1976 temperature (K) at height ``alt_m`` (0-32 km)."""
    h = float(np.clip(alt_m, 0.0, 32000.0))
    for i in range(4):
        hb, tb, lapse = _ISA_LAYERS[i]
        upper = _ISA_LAYERS[i + 1][0] if i < 3 else np.inf
        if h <= upper:
            return tb + lapse * (h - hb)
    return _ISA_LAYERS[3][1]


def isa_pressure(alt_m) -> float:
    """ISA 1976 pressure (Pa) at ``alt_m`` (0-32 km; three layers).

    The model identifies geopotential height with geometric height; for a
    spherical Earth (R = 6371 km) the two differ by about 0.5 % at 32 km
    (roughly 160 m) and by less than 0.05 m at 500 m (verified numerically in
    the test suite).  Values outside 0-32 km are clipped (documented limit)."""
    h = float(np.clip(alt_m, 0.0, 32000.0))
    for i in range(4):
        hb, tb, lapse = _ISA_LAYERS[i]
        upper = _ISA_LAYERS[i + 1][0] if i < 3 else np.inf
        if h <= upper:
            break
    pb = _isa_layer_p(i)
    if lapse == 0.0:
        return pb * np.exp(-G0 * (h - hb) / (R_DRY_AIR * tb))
    return pb * ((tb + lapse * (h - hb)) / tb) ** (-G0 / (R_DRY_AIR * lapse))


def pressure_to_altitude(p_pa) -> float:
    """ISA 1976 height (m) of pressure ``p_pa`` (0-32 km).

    The inverse of :func:`isa_pressure`.  Pressures above 101325 Pa (below
    sea level) or below the 32 km value are clipped to the end of the range;
    callers that care should compare ``p`` with those limits themselves."""
    p = float(p_pa)
    if p >= 101325.0:
        return 0.0
    p = max(p, isa_pressure(32000.0))
    for i in range(3, -1, -1):
        if p <= _isa_layer_p(i):
            hb, tb, lapse = _ISA_LAYERS[i]
            if lapse == 0.0:
                return hb - R_DRY_AIR * tb / G0 * np.log(p / _isa_layer_p(i))
            t = tb * (p / _isa_layer_p(i)) ** (-R_DRY_AIR * lapse / G0)
            return hb + (t - tb) / lapse
    return 0.0


def levels_to_altitude(p_levels_pa, t_levels_k=None, anchor_altitude_m=None):
    """Heights (m) of a list of pressure levels, highest pressure first.

    * ``t_levels_k=None``: ISA heights (:func:`pressure_to_altitude`).
    * with temperatures: hypsometric thicknesses between consecutive levels
      using the layer-mean temperature, anchored at the ISA height of the
      highest-pressure level (or at ``anchor_altitude_m``).  The dry-air gas
      constant is used (no moisture correction: the virtual-temperature
      correction is not applied because humidity is rarely available on the
      same levels).  Geopotential height is identified with geometric height.
    The list is sorted by decreasing pressure internally.
    """
    p = np.asarray(p_levels_pa, dtype=float)
    t = None if t_levels_k is None else np.asarray(t_levels_k, dtype=float)
    order = np.argsort(-p)
    p_s = p[order]
    t_s = None if t is None else t[order]
    z = np.empty(len(p_s))
    z[0] = pressure_to_altitude(p_s[0]) if anchor_altitude_m is None \
        else float(anchor_altitude_m)
    if t_s is None:
        for i in range(1, len(p_s)):
            z[i] = pressure_to_altitude(p_s[i])
    else:
        for i in range(1, len(p_s)):
            t_mean = 0.5 * (t_s[i - 1] + t_s[i])
            z[i] = z[i - 1] + R_DRY_AIR * t_mean / G0 * np.log(p_s[i - 1] / p_s[i])
    out = np.empty(len(p))
    out[order] = z
    return out


def meteorological_to_vector(wind_speed: float, direction_from_deg: float,
                             convention: str = "from") -> Tuple[float, float]:
    """Convert meteorological wind (speed, direction) to (u, v).

    Meteorological direction is where the wind comes FROM, clockwise from
    north.  A wind ``from 270 deg`` at 10 m/s blows TOWARD the east: u=+10.

    Parameters
    ----------
    wind_speed : m/s (>= 0)
    direction_from_deg : 0 = from north, 90 = from east, ...
    convention : 'from' (meteorological) or 'to' (vector direction)

    Returns
    -------
    (u, v) : eastward, northward components in m/s.
    """
    speed = float(np.maximum(wind_speed, 0.0))
    ang = float(direction_from_deg)
    if convention == "from":
        # vector points TOWARD direction_from + 180
        ang = ang + 180.0
    ang_rad = np.deg2rad(ang)
    return speed * np.sin(ang_rad), speed * np.cos(ang_rad)


def vector_to_meteorological(u: float, v: float) -> Tuple[float, float]:
    """Inverse of :func:`meteorological_to_vector` (for verification)."""
    speed = float(np.hypot(u, v))
    if speed < 1e-12:
        return 0.0, 0.0
    toward = np.rad2deg(np.arctan2(u, v)) % 360.0     # vector direction
    return speed, (toward + 180.0) % 360.0             # "from" direction


def direction_error_deg(dir_from_deg_a, dir_from_deg_b):
    """Signed circular difference a-b in (-180, 180] deg (meteorological)."""
    d = (np.asarray(dir_from_deg_a, dtype=float)
         - np.asarray(dir_from_deg_b, dtype=float) + 180.0) % 360.0 - 180.0
    return d


def circular_mean_resultant_length(angles_deg) -> float:
    """Mean resultant length R in [0, 1] of a sample of angles (deg).

    R close to 1: the angles are concentrated; close to 0: spread out."""
    a = np.deg2rad(np.asarray(angles_deg, dtype=float))
    return float(abs(np.mean(np.exp(1j * a))))


# ----------------------------------------------------------------
# Provenance record (Part III: provenance fields)
# ----------------------------------------------------------------
@dataclass
class Provenance:
    """Source + processing metadata retained by every imported dataset.

    Fields: filename (``file_path``), organisation, dataset name, retrieval
    date, validity period, initialisation time and lead time (forecasts
    only), units, coordinate system, vertical convention, transformation
    history, licence, citation requirement and file hash; plus the kind of
    data (``reanalysis`` / ``forecast`` / ``observation`` / ``synthetic`` /
    ``unknown``) and the time reference.
    """
    source_organisation: str = "unknown"
    dataset_name: str = "unknown"
    retrieval_date: str = "unknown"          # ISO-8601
    validity_period: Tuple[str, str] = ("unknown", "unknown")
    # forecast fields (only for forecast datasets):
    initialization_time: Optional[str] = None   # ISO-8601 (forecast only)
    lead_time_hours: Optional[float] = None     # forecast only
    units: Dict[str, str] = field(default_factory=lambda: dict(UNIT_CONVENTIONS))
    coordinate_system: str = "geographic (lat/lon) + MSL altitude"
    vertical_coordinate: str = "geometric altitude (m)"
    transformations: List[str] = field(default_factory=list)
    license: str = "unknown (user must verify)"
    citation: str = ""                      # required citation, if any
    file_path: str = ""
    file_sha256: str = ""
    data_kind: str = "unknown"   # 'reanalysis' | 'forecast' | 'observation' | 'synthetic'
    time_reference: str = UNIX_EPOCH
    calendar: str = "proleptic_gregorian"
    longitude_range: str = "as in file"
    structure: str = ""          # e.g. "tensor grid: time x alt (4 x 2)"
    variable_map: Dict[str, str] = field(default_factory=dict)
    level_to_altitude: str = ""   # how pressure levels were converted (if they were)

    def to_dict(self) -> dict:
        return dict(source_organisation=self.source_organisation,
                    dataset_name=self.dataset_name,
                    retrieval_date=self.retrieval_date,
                    validity_period=list(self.validity_period),
                    initialization_time=self.initialization_time,
                    lead_time_hours=self.lead_time_hours,
                    units=self.units,
                    coordinate_system=self.coordinate_system,
                    vertical_coordinate=self.vertical_coordinate,
                    transformations=list(self.transformations),
                    license=self.license,
                    citation=self.citation,
                    file_path=self.file_path,
                    file_sha256=self.file_sha256,
                    data_kind=self.data_kind,
                    time_reference=self.time_reference,
                    calendar=self.calendar,
                    longitude_range=self.longitude_range,
                    structure=self.structure,
                    variable_map=self.variable_map,
                    level_to_altitude=self.level_to_altitude)

    def copy(self, **changes) -> "Provenance":
        from dataclasses import replace
        new = replace(self, **changes)
        new.transformations = list(self.transformations)
        new.units = dict(self.units)
        new.variable_map = dict(self.variable_map)
        return new

    @staticmethod
    def from_file(path: str, **kwargs) -> "Provenance":
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 16), b""):
                h.update(chunk)
        allowed = {f for f in Provenance.__dataclass_fields__}
        bad = set(kwargs) - allowed
        if bad:
            raise TypeError("unknown provenance fields: %s" % sorted(bad))
        p = Provenance(file_path=os.path.abspath(path), file_sha256=h.hexdigest(),
                       **kwargs)
        return p


def _read_header_comments(path: str) -> Dict[str, str]:
    """Read leading ``# key: value`` lines of a CSV into a dict.

    A self-describing example format: the header can declare source,
    organisation, data kind, licence, initialisation time, units (line
    ``# units: speed=kt, alt=ft, time=minutes``) etc."""
    out = {}
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.startswith("#"):
                    break
                m = re.match(r"#\s*([A-Za-z_][A-Za-z0-9_ -]*)\s*:\s*(.*?)\s*$", line)
                if m:
                    out[m.group(1).strip().lower()] = m.group(2)
    except OSError:
        return {}
    units = {}
    for k, v in out.items():
        if k == "units":
            for item in v.split(";"):
                if "=" in item:
                    a, b = item.split("=", 1)
                    units[a.strip().lower()] = b.strip()
    if units:
        out["_units"] = units
    return out


# ----------------------------------------------------------------
# The standardized data record
# ----------------------------------------------------------------
_EXTRAPOLATION_POLICIES = ("flag-nearest", "nan", "allow")


class ExtrapolationWarning(UserWarning):
    """A query fell outside the sampled domain of an EnvDataRecord."""


@dataclass
class EnvDataRecord:
    """One environmental dataset in a documented, uniform representation.

    Columns (all 1-D, equal length; missing = NaN, never invented):
      time [s], lat, lon [deg], alt [m MSL], u, v, w [m/s],
      temperature [K], pressure [Pa], density [kg/m^3], humidity [0-1]
    Plus ``provenance``, the ``interpolation_log`` and the extrapolation
    counters.  Construction is via the loaders (``from_csv``,
    ``from_netcdf``) or directly from arrays.

    Interpolation methods (all record what they did; out-of-domain queries
    are counted, logged and flagged):
      nearest      nearest sample in a declared (time, lat, lon, alt) metric
      multilinear  tensor-product linear interpolation, only when the samples
                   form a complete tensor grid; otherwise it says so and
                   returns the nearest sample instead
      idw          inverse-distance weighting over k samples with declared
                   scales
      time / vertical   one-axis linear interpolation along the nearest
                   sample line
    Extrapolation policy (``extrapolation``): ``'flag-nearest'`` (default)
    returns the nearest in-domain sample and flags it; ``'nan'`` returns NaN;
    ``'allow'`` uses linear extrapolation for complete tensor grids and
    one-axis time/vertical interpolation, while IDW continues its stated
    weighted-neighbour calculation outside the bounding box. Every such
    result is flagged as extrapolated.
    """
    time: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    alt: np.ndarray
    u: np.ndarray
    v: np.ndarray
    w: np.ndarray
    temperature: np.ndarray
    pressure: np.ndarray
    density: np.ndarray = None
    humidity: np.ndarray = None
    provenance: Provenance = None
    interpolation_log: List[str] = field(default_factory=list)
    extrapolation: str = "flag-nearest"
    n_queries: int = field(default=0, init=False)
    n_extrapolated: int = field(default=0, init=False)

    _COLS = ("time", "lat", "lon", "alt", "u", "v", "w",
             "temperature", "pressure", "density", "humidity")

    def __post_init__(self):
        n = len(self.time)
        for c in self._COLS[:-2]:
            arr = np.asarray(getattr(self, c), dtype=float)
            if arr.ndim != 1 or len(arr) != n:
                raise ValueError(f"column {c} length {len(arr)} != time length {n}")
            setattr(self, c, arr)
        if self.density is None:
            self.density = np.full(n, np.nan)
        else:
            self.density = np.asarray(self.density, dtype=float)
            if self.density.ndim != 1 or len(self.density) != n:
                raise ValueError(f"column density must be 1-D with length {n}")
        if self.humidity is None:
            self.humidity = np.full(n, np.nan)
        else:
            self.humidity = np.asarray(self.humidity, dtype=float)
            if self.humidity.ndim != 1 or len(self.humidity) != n:
                raise ValueError(f"column humidity must be 1-D with length {n}")
        if n == 0:
            raise ValueError("empty dataset")
        # Coordinate/data-domain checks. AGL and MSL are deliberately not
        # interchangeable: imported altitudes are always geometric MSL metres.
        finite_lat = self.lat[np.isfinite(self.lat)]
        if np.any((finite_lat < -90.0) | (finite_lat > 90.0)):
            raise ValueError("latitude values must lie in [-90, 90] degrees")
        finite_lon = self.lon[np.isfinite(self.lon)]
        if np.any((finite_lon < -360.0) | (finite_lon > 360.0)):
            raise ValueError("longitude values must lie in [-360, 360] degrees")
        for name, lower, inclusive in (("temperature", 0.0, False),
                                       ("pressure", 0.0, False),
                                       ("density", 0.0, False),
                                       ("humidity", 0.0, True)):
            vals = getattr(self, name)
            finite = vals[np.isfinite(vals)]
            if inclusive:
                invalid = (finite < lower) | (finite > 1.0)
            else:
                invalid = finite <= lower
            if np.any(invalid):
                bound = "[0, 1]" if name == "humidity" else "strictly positive"
                raise ValueError("%s values must be %s" % (name, bound))
        # At least one row must have a complete coordinate tuple and both
        # horizontal wind components.  Merely having u and v somewhere in the
        # file is insufficient: otherwise nearest/IDW can fail later or select
        # a coordinate row with no wind data.
        active = self.active_axes()
        if not active:
            raise ValueError("dataset has no finite coordinate axis (time, latitude, longitude or altitude)")
        complete = self.rows_complete()
        if not np.any(complete):
            raise ValueError("dataset has no row with finite values on every active coordinate axis")
        complete_wind = complete & np.isfinite(self.u) & np.isfinite(self.v)
        if not np.any(complete_wind):
            raise ValueError("dataset has no complete-coordinate row with both u and v wind components")
        if self.extrapolation not in _EXTRAPOLATION_POLICIES:
            raise ValueError("extrapolation must be one of %s" % (_EXTRAPOLATION_POLICIES,))
        self._warned = False
        self._grid = _UNSET
        self._rgi = None
        if self.provenance is not None and not self.provenance.structure:
            self.provenance.structure = ("tensor grid" if self.is_tensor_grid()
                                        else "unstructured points") + f" (n={n})"

    # ---------------- bookkeeping ----------------
    def select(self, mask: np.ndarray) -> "EnvDataRecord":
        mask = np.asarray(mask, dtype=bool)
        return EnvDataRecord(
            time=self.time[mask], lat=self.lat[mask], lon=self.lon[mask],
            alt=self.alt[mask], u=self.u[mask], v=self.v[mask], w=self.w[mask],
            temperature=self.temperature[mask], pressure=self.pressure[mask],
            density=self.density[mask], humidity=self.humidity[mask],
            provenance=self.provenance, extrapolation=self.extrapolation)

    def active_axes(self) -> List[str]:
        """Axes that carry at least one finite coordinate (others are ignored)."""
        return [a for a in AXES if np.any(np.isfinite(getattr(self, a)))]

    def rows_complete(self) -> np.ndarray:
        """Rows whose active coordinates are all finite."""
        m = np.ones(len(self.time), dtype=bool)
        for a in self.active_axes():
            m &= np.isfinite(getattr(self, a))
        return m

    def bounds(self) -> Dict[str, Tuple[float, float]]:
        """Finite-data bounds per axis (for extrapolation flagging).

        Inactive axes (no finite coordinate) get ``(nan, nan)``."""
        out = {}
        for a in AXES:
            arr = getattr(self, a)[self.rows_complete()] if np.any(np.isfinite(getattr(self, a))) else np.array([])
            finite = arr[np.isfinite(arr)]
            out[a] = (float(finite.min()), float(finite.max())) if len(finite) \
                else (np.nan, np.nan)
        return out

    def missing_summary(self) -> Dict[str, int]:
        """Number of missing (NaN) entries per column - shown, never hidden."""
        return {c: int(np.sum(~np.isfinite(getattr(self, c)))) for c in self._COLS}

    def summary(self) -> dict:
        b = self.bounds()
        info = {"n_rows": int(len(self.time)), "bounds": b,
                "missing": self.missing_summary(),
                "tensor_grid": self.is_tensor_grid(),
                "inactive_axes": [a for a in AXES if np.any(~np.isfinite(getattr(self, a))) and a not in self.active_axes()],
                "n_queries": int(self.n_queries),
                "n_extrapolated": int(self.n_extrapolated)}
        if self.provenance is not None:
            info["provenance"] = self.provenance.to_dict()
        return info

    def to_dataframe(self):
        import pandas as pd
        return pd.DataFrame({c: getattr(self, c) for c in self._COLS})

    # ---------------- grid analysis ----------------
    def _grid_info(self):
        """(active_axes, unique values, shape, row indices, axis indices) when
        the complete-coordinate rows form a full tensor grid, else None."""
        if self._grid is not _UNSET:
            return self._grid
        self._grid = None
        idx = np.where(self.rows_complete())[0]
        if len(idx) == 0:
            return None
        active = self.active_axes()
        uniq, index = {}, {}
        for a in active:
            vals = np.round(getattr(self, a)[idx], 6)
            uniq[a] = np.unique(vals)
            index[a] = np.searchsorted(uniq[a], vals)
        shape = tuple(len(uniq[a]) for a in active)
        flat = np.ravel_multi_index(tuple(index[a] for a in active), shape)
        if len(np.unique(flat)) != len(idx):
            return None                       # duplicate or ragged sampling
        self._grid = (active, uniq, shape, idx, index)
        return self._grid

    def is_tensor_grid(self) -> bool:
        """True when the samples fill a complete tensor over active axes."""
        return self._grid_info() is not None

    def recommend_interpolation(self) -> Tuple[str, str]:
        """Recommend a defensible interpolation method from dataset structure.

        Full tensor grids use linear interpolation over their varying axes.
        A one-dimensional time or vertical profile uses its corresponding
        axis method.  Scattered points use IDW when enough distinct wind
        samples exist; very small datasets use nearest-neighbour.  This is a
        structural recommendation, not a claim that the source data are
        representative of every point in a mission domain.
        """
        grid = self._grid_info()
        if grid is not None:
            active, uniq, shape, _idx, _index = grid
            varying = [a for a in active if len(uniq[a]) > 1]
            if not varying:
                return "nearest", "one collocated environmental state; no interpolation axis"
            if varying == ["time"]:
                return "time", "regular time series at fixed coordinates"
            if varying == ["alt"]:
                return "vertical", "regular vertical profile at fixed time and location"
            if len(varying) >= 2:
                return "multilinear", "complete tensor grid over varying axes: %s" % ", ".join(varying)
            return "nearest", "only one spatial coordinate varies; nearest avoids assuming a missing spatial dimension"

        valid = self.rows_complete() & np.isfinite(self.u) & np.isfinite(self.v)
        n_valid = int(np.sum(valid))
        if n_valid >= 3:
            return "idw", "unstructured environmental samples; inverse-distance weighting over valid wind rows"
        return "nearest", "too few valid wind samples for a stable multi-sample interpolation"

    def grid_shape(self) -> Optional[Dict[str, int]]:
        g = self._grid_info()
        return None if g is None else {a: len(g[1][a]) for a in g[0]}

    def _build_rgi(self):
        if self._rgi is not None:
            return
        from scipy.interpolate import RegularGridInterpolator as RGI
        active, uniq, shape, idx, index = self._grid_info()
        V = np.full(shape + (len(VARIABLES),), np.nan)
        V[tuple(index[a] for a in active)] = \
            np.column_stack([getattr(self, c)[idx] for c in VARIABLES])

        # A regular dataset may have singleton axes (e.g. a fixed location
        # with time/altitude varying). SciPy's linear RGI rejects singleton
        # dimensions. Squeeze those dimensions and interpolate only across
        # axes that genuinely vary; outside-domain checks still consider all
        # active coordinates before the interpolator is called.
        keep_positions = [i for i, a in enumerate(active) if len(uniq[a]) > 1]
        self._rgi_axes = [active[i] for i in keep_positions]
        for i in reversed([i for i in range(len(active)) if i not in keep_positions]):
            V = np.take(V, 0, axis=i)
        self._rgi = {}
        if not keep_positions:
            return                         # single state: caller uses nearest
        pts = tuple(uniq[a] for a in self._rgi_axes)
        for name, kw in (("linear", dict(method="linear", fill_value=np.nan)),
                         ("nearest", dict(method="nearest", fill_value=None)),
                         ("extrap", dict(method="linear", fill_value=None))):
            self._rgi[name] = {}
            for k, var in enumerate(VARIABLES):
                if np.any(np.isfinite(V[..., k])):
                    self._rgi[name][var] = RGI(pts, V[..., k], bounds_error=False, **kw)

    # ---------------- interpolation core ----------------
    def _outside_axes(self, q, active, bounds=None) -> List[str]:
        b = self.bounds() if bounds is None else bounds
        out = []
        for a in active:
            lo, hi = b[a]
            tol = 1e-9 * max(1.0, abs(lo), abs(hi))
            x = q[AXES.index(a)]
            if x < lo - tol or x > hi + tol:
                out.append(a)
        return out

    def _log(self, method, q, extrapolated, note):
        self.n_queries += 1
        if extrapolated:
            self.n_extrapolated += 1
            if not self._warned:
                self._warned = True
                warnings.warn("EnvDataRecord query outside the sampled domain "
                              "(%s): the value is an extrapolation, not data"
                              % method, ExtrapolationWarning, stacklevel=4)
        if len(self.interpolation_log) >= 5000:
            del self.interpolation_log[:1000]
        self.interpolation_log.append(
            "%s t=%.1f lat=%.4f lon=%.4f alt=%.1f%s | %s" % (
                method, q[0], q[1], q[2], q[3],
                "; EXTRAPOLATED" if extrapolated else "", note))

    def _nn(self, q, scales, active):
        valid = self.rows_complete() & np.isfinite(self.u) & np.isfinite(self.v)
        idx = np.where(valid)[0]
        if len(idx) == 0:
            raise ValueError("no complete-coordinate samples with both u and v are available")
        X = np.column_stack([getattr(self, a)[idx] for a in active])
        s = np.array(scales, dtype=float)[[AXES.index(a) for a in active]]
        Q = np.array(q, dtype=float)[[AXES.index(a) for a in active]]
        d = np.linalg.norm((X - Q) / s, axis=1)
        return int(idx[int(np.argmin(d))])

    def _vals_at(self, row):
        return {c: float(getattr(self, c)[row]) for c in VARIABLES}

    def _idw_vals(self, q, scales, power, k, active):
        pos = [AXES.index(a) for a in active]
        s = np.array(scales, dtype=float)[pos]
        Q = np.array(q, dtype=float)[pos]
        keep = self.rows_complete() & (np.isfinite(self.u) & np.isfinite(self.v))
        idx = np.where(keep)[0]
        X = np.column_stack([getattr(self, a)[idx] for a in active])
        d = np.linalg.norm((X - Q) / s, axis=1)
        order = np.argsort(d)[:min(int(k), len(idx))]
        if d[order[0]] < 1e-12:                    # exact sample
            return self._vals_at(int(idx[order[0]]))
        w = 1.0 / np.maximum(d[order], 1e-12) ** power
        out = {}
        for c in VARIABLES:
            vals = getattr(self, c)[idx[order]]
            fin = np.isfinite(vals)
            out[c] = float(np.sum(w[fin] * vals[fin]) / np.sum(w[fin])) if np.any(fin) else np.nan
        return out

    def _axis_vals(self, q, axis, scales, extrapolation="flag-nearest"):
        """Interpolate along ``axis`` on the nearest sample line.

        Coordinates are sorted before interpolation.  ``flag-nearest`` clamps
        outside queries to the nearest endpoint; ``allow`` performs an explicit
        linear extrapolation using the nearest two distinct coordinates.
        Conflicting duplicate coordinates are rejected rather than averaged
        silently.
        """
        active = self.active_axes()
        if axis not in active:
            raise ValueError("axis '%s' carries no finite coordinate in this record" % axis)
        other = [a for a in active if a != axis]
        idx = np.where(self.rows_complete())[0]
        j = AXES.index(axis)
        if other:
            X = np.column_stack([getattr(self, a)[idx] for a in other])
            s = np.array(scales, dtype=float)[[AXES.index(a) for a in other]]
            Q = np.array(q, dtype=float)[[AXES.index(a) for a in other]]
            d = np.linalg.norm((X - Q) / s, axis=1)
            ref = int(idx[int(np.argmin(d))])
            m = np.ones(len(idx), dtype=bool)
            for a in other:
                m &= np.isclose(getattr(self, a)[idx], getattr(self, a)[ref], rtol=0, atol=1e-6)
            line = idx[m]
        else:
            line = idx
        x = np.asarray(getattr(self, axis)[line], dtype=float)
        if len(x) == 0 or np.any(~np.isfinite(x)):
            raise ValueError("selected interpolation line has no finite %s coordinates" % axis)
        lo, hi = float(np.min(x)), float(np.max(x))
        tol = 1e-9 * max(1.0, abs(lo), abs(hi))
        outside_axis = bool(q[j] < lo - tol or q[j] > hi + tol)
        out = {}
        for c in VARIABLES:
            y = np.asarray(getattr(self, c)[line], dtype=float)
            fin = np.isfinite(y) & np.isfinite(x)
            if not np.any(fin):
                out[c] = np.nan
                continue
            xv, yv = x[fin], y[fin]
            order = np.argsort(xv, kind="mergesort")
            xv, yv = xv[order], yv[order]
            # Repeated coordinates are only unambiguous when they carry the
            # same value for this variable.  Do not silently average conflicting
            # observations into an invented interpolation point.
            unique_x, first, counts = np.unique(xv, return_index=True, return_counts=True)
            if np.any(counts > 1):
                reduced_y = []
                for start, count in zip(first, counts):
                    group = yv[start:start + count]
                    if not np.allclose(group, group[0], rtol=1e-10, atol=1e-12,
                                       equal_nan=True):
                        raise ValueError("conflicting duplicate %s coordinates on interpolation line for %s" % (axis, c))
                    reduced_y.append(float(group[0]))
                xv, yv = unique_x, np.asarray(reduced_y, dtype=float)
            if len(xv) == 1:
                out[c] = float(yv[0])
                continue
            xq = float(q[j])
            if xq < xv[0] or xq > xv[-1]:
                if extrapolation == "allow":
                    if xq < xv[0]:
                        xa, xb, ya, yb = xv[0], xv[1], yv[0], yv[1]
                    else:
                        xa, xb, ya, yb = xv[-2], xv[-1], yv[-2], yv[-1]
                    out[c] = float(ya + (xq - xa) * (yb - ya) / (xb - xa))
                else:
                    out[c] = float(yv[0] if xq < xv[0] else yv[-1])
            else:
                out[c] = float(np.interp(xq, xv, yv))
        return out, outside_axis, len(line)

    def interp(self, q, method: str = "multilinear", scales=DEFAULT_SCALES,
               power: float = 2.0, k: int = 8, extrapolation: str = None) -> dict:
        """Interpolate all variables at ``q = (time_s, lat_deg, lon_deg, alt_m)``.

        Returns a dict with ``values`` (per variable), ``extrapolated``,
        ``outside_axes``, ``note``, ``method`` and the ``scales`` used.
        """
        methods = ("nearest", "multilinear", "idw", "time", "vertical")
        if method not in methods:
            raise ValueError("method must be one of %s" % (methods,))
        pol = self.extrapolation if extrapolation is None else extrapolation
        if pol not in _EXTRAPOLATION_POLICIES:
            raise ValueError("extrapolation must be one of %s" % (_EXTRAPOLATION_POLICIES,))
        # Copy to avoid mutating caller-owned coordinate arrays during
        # longitude-convention normalization.
        q = np.array(q, dtype=float, copy=True).reshape(-1)
        if len(q) != 4:
            raise ValueError("query must be (time_s, lat_deg, lon_deg, alt_m)")
        active = self.active_axes()
        if not active:
            raise ValueError("record has no finite coordinates")
        # Normalize a query longitude to the dataset's declared convention.
        # This handles equivalent longitudes such as -10 and 350 degrees.
        # It does not unwrap grids that straddle the antimeridian; those need
        # preprocessing to a continuous longitude axis before interpolation.
        if "lon" in active and np.isfinite(q[2]):
            lon_finite = self.lon[np.isfinite(self.lon)]
            if len(lon_finite):
                # Choose the geographically equivalent longitude closest to
                # the dataset's centre.  This works for local subsets on either
                # convention (e.g. 350..359 or -10..-1), unlike a simple
                # min/max test that fails for subsets near the antimeridian.
                centre = 0.5 * (float(np.min(lon_finite)) + float(np.max(lon_finite)))
                q[2] += 360.0 * np.round((centre - q[2]) / 360.0)
        if np.any(~np.isfinite(np.array(q)[[AXES.index(a) for a in active]])):
            raise ValueError("query coordinates must be finite on the active axes %s" % active)
        scales = np.array(scales, dtype=float).reshape(-1)
        if len(scales) != 4 or np.any(~np.isfinite(scales)) or np.any(scales <= 0):
            raise ValueError("scales must be four finite positive numbers (s, deg, deg, m)")
        if method == "idw":
            if not np.isfinite(power) or float(power) <= 0:
                raise ValueError("IDW power must be a finite positive number")
            if isinstance(k, (bool, np.bool_)) or int(k) != k or int(k) < 1:
                raise ValueError("IDW k must be a positive integer")
        outside = self._outside_axes(q, active)
        extrapolated = bool(outside)
        note = ""
        if extrapolated and pol == "nan":
            vals = {c: np.nan for c in VARIABLES}
            note = "outside the sampled domain on %s -> NaN (extrapolation='nan')" % outside
        elif method == "nearest":
            vals = self._vals_at(self._nn(q, scales, active))
            note = "nearest (scales=%s s/deg/deg/m)" % (tuple(scales.tolist()),)
        elif method == "idw":
            if extrapolated and pol == "flag-nearest":
                vals = self._vals_at(self._nn(q, scales, active))
                note = "IDW domain exceeded -> nearest in-domain sample (flagged)"
            else:
                vals = self._idw_vals(q, scales, power, k, active)
                note = ("idw (k=%d, power=%g, scales=%s s/deg/deg/m)"
                        % (min(int(k), int(np.sum(self.rows_complete()))), power, tuple(scales.tolist())))
                if extrapolated and pol == "allow":
                    note += "; IDW outside the sampled domain is an extrapolation"
        elif method in ("time", "vertical"):
            axis = "time" if method == "time" else "alt"
            if self._outside_axes(q, [a for a in active if a != axis]):
                vals = self._vals_at(self._nn(q, scales, active))
                note = ("nearest (no '%s' interpolation: the query is off the sampled "
                        "lines on the other axes)" % axis)
            else:
                vals, outside_axis, n_line = self._axis_vals(q, axis, scales, extrapolation=pol)
                extrapolated = extrapolated or outside_axis
                note = "%s-axis linear (nearest line of %d samples)" % (method, n_line)
                if outside_axis and pol == "allow":
                    note += "; LINEARLY EXTRAPOLATED (extrapolation='allow')"
                elif outside_axis:
                    note += "; nearest endpoint used (extrapolation='flag-nearest')"
        else:                                            # multilinear
            grid = self._grid_info()
            if grid is None:
                vals = self._vals_at(self._nn(q, scales, active))
                note = ("nearest (NOT multilinear: the samples do not form a complete "
                        "tensor grid; use 'idw', 'time' or 'vertical')")
            else:
                self._build_rgi()
                interp_axes = getattr(self, "_rgi_axes", active)
                singleton_outside = [a for a in active
                                     if a not in interp_axes and a in outside]
                if not interp_axes:
                    vals = self._vals_at(self._nn(q, scales, active))
                    note = "nearest (tensor grid has no varying coordinate axis)"
                elif singleton_outside and pol == "allow":
                    # No mathematical extrapolation is defined along a
                    # singleton coordinate axis. Do not silently ignore that
                    # coordinate and extrapolate along other dimensions.
                    vals = self._vals_at(self._nn(q, scales, active))
                    note = ("nearest valid-wind sample (query outside singleton "
                            "axis %s; linear extrapolation is undefined there)"
                            % singleton_outside)
                else:
                    pos = [AXES.index(a) for a in interp_axes]
                    xq = np.array(q, dtype=float)[pos].reshape(1, len(pos))
                if not interp_axes:
                    pass
                elif singleton_outside and pol == "allow":
                    pass
                elif extrapolated and pol == "flag-nearest":
                    # Do not use the grid RGI's nearest interpolator here:
                    # it can select an edge corner whose u/v values are NaN.
                    # Choose one coordinate-complete row with BOTH horizontal
                    # wind components finite, then take the full state from
                    # that same row so the wind vector is spatially coherent.
                    nearest_idx = self._nn(q, scales, active)
                    vals = self._vals_at(nearest_idx)
                    note = ("multilinear domain exceeded -> nearest valid-wind "
                            "sample (joint u/v; all variables from same row)")
                elif interp_axes:
                    kind = "extrap" if extrapolated else "linear"
                    vals, fallback = {}, []
                    for c in VARIABLES:
                        if c not in self._rgi[kind]:
                            vals[c] = np.nan
                            continue
                        y = float(self._rgi[kind][c](xq)[0])
                        if not np.isfinite(y) and c in self._rgi["nearest"]:
                            y2 = float(self._rgi["nearest"][c](xq)[0])
                            if np.isfinite(y2):
                                y = y2
                                fallback.append(c + " nearest-grid")
                        vals[c] = y

                    # Horizontal wind is a vector: if either component is
                    # missing, replace BOTH components using one jointly-valid
                    # sample. Mixing interpolated u with nearest-sample v would
                    # create a wind vector that never existed in the dataset.
                    if not (np.isfinite(vals.get("u", np.nan)) and
                            np.isfinite(vals.get("v", np.nan))):
                        nearest_valid_wind = self._vals_at(
                            self._nn(q, scales, active))
                        vals["u"] = nearest_valid_wind["u"]
                        vals["v"] = nearest_valid_wind["v"]
                        fallback.append("u/v nearest-valid-wind (joint sample)")
                    note = "multilinear"
                    if fallback:
                        note += "; fallback for %s (missing bracketing samples)" % fallback
                    if extrapolated:
                        note += "; LINEARLY EXTRAPOLATED (extrapolation='allow')"
        self._log(method, q, extrapolated, note)
        return {"values": vals, "extrapolated": extrapolated,
                "outside_axes": outside, "note": note, "method": method,
                "scales": tuple(scales.tolist())}

    # compatibility wrappers (values: [u, v, w, T, p])
    def interp_nearest(self, q: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Nearest-neighbour lookup of (u, v, w, T, p) at q=(t, lat, lon, alt).

        Returns (values, extrapolated_flag)."""
        r = self.interp(q, "nearest")
        return self._pack(r), r["extrapolated"]

    def interp_multilinear(self, q: np.ndarray) -> Tuple[np.ndarray, bool, str]:
        """Tensor-product linear interpolation on (t, lat, lon, alt).

        Returns (values, extrapolated_flag, note).  When the samples do not
        form a complete tensor grid the nearest sample is returned and the
        note says so (the method is never mislabelled)."""
        r = self.interp(q, "multilinear")
        return self._pack(r), r["extrapolated"], r["note"]

    def interp_idw(self, q, scales=DEFAULT_SCALES, power: float = 2.0, k: int = 8,
                   extrapolation: str = None) -> Tuple[np.ndarray, bool, str]:
        """Inverse-distance weighting with *declared* scales (s, deg, deg, m)."""
        r = self.interp(q, "idw", scales=scales, power=power, k=k, extrapolation=extrapolation)
        return self._pack(r), r["extrapolated"], r["note"]

    def interp_time(self, q, scales=DEFAULT_SCALES, extrapolation: str = None):
        """Linear interpolation in time along the nearest sample line."""
        r = self.interp(q, "time", scales=scales, extrapolation=extrapolation)
        return self._pack(r), r["extrapolated"], r["note"]

    def interp_vertical(self, q, scales=DEFAULT_SCALES, extrapolation: str = None):
        """Linear interpolation in altitude along the nearest sample line."""
        r = self.interp(q, "vertical", scales=scales, extrapolation=extrapolation)
        return self._pack(r), r["extrapolated"], r["note"]

    @staticmethod
    def _pack(r):
        v = r["values"]
        return np.array([v["u"], v["v"], v["w"], v["temperature"], v["pressure"]])

    def derive_density(self) -> "EnvDataRecord":
        """Copy with density computed where pressure and temperature are both
        finite (ideal gas, dry air).  Rows without p and T stay NaN: no
        density is invented."""
        p, T = self.pressure, self.temperature
        ok = np.isfinite(p) & np.isfinite(T) & (T > 0)
        new = np.array(self.density, dtype=float)
        new[ok] = p[ok] / (R_DRY_AIR * T[ok])
        prov = (self.provenance.copy() if self.provenance is not None else Provenance())
        prov.transformations.append(
            "density derived from p and T (ideal gas, dry air) for %d of %d rows"
            % (int(np.sum(ok)), len(p)))
        return self._replace(density=new, provenance=prov)

    def _replace(self, **changes) -> "EnvDataRecord":
        base = {c: getattr(self, c) for c in self._COLS}
        base.update(provenance=self.provenance, extrapolation=self.extrapolation)
        base.update(changes)
        return EnvDataRecord(**base)


# ----------------------------------------------------------------
# Loaders
# ----------------------------------------------------------------
_UNSET = object()

_CSV_ALIASES = {
    "time": ("time", "time_s", "timestamp", "datetime", "date_time",
             "valid_time", "date"),
    "lat": ("lat", "latitude", "lat_deg"),
    "lon": ("lon", "longitude", "lng", "long", "lon_deg"),
    "alt": ("alt", "altitude", "height", "height_m", "alt_m", "msl"),
    "u": ("u", "u_ms", "u_m_s", "eastward_wind", "u_component_of_wind"),
    "v": ("v", "v_ms", "v_m_s", "northward_wind", "v_component_of_wind"),
    "w": ("w", "w_ms", "vertical_velocity", "upward_air_velocity"),
    "temperature": ("temperature", "temp", "t_k", "air_temperature", "t"),
    "pressure": ("pressure", "press", "p_pa", "p", "sp"),
    "density": ("density", "rho"),
    "humidity": ("humidity", "rh", "relative_humidity"),
    "speed": ("speed", "wind_speed", "ws", "spd", "wspd"),
    "direction": ("dir_deg", "dir", "direction", "wdir", "wd",
                   "wind_direction"),
}
# canonical column -> (SI unit, quantity for convert_units); SI = default
_CSV_DEFAULT = {"lat": ("degrees", "angle"), "lon": ("degrees", "angle"),
                "alt": ("m", "length"), "u": ("m/s", "speed"),
                "v": ("m/s", "speed"), "w": ("m/s", "speed"),
                "temperature": ("K", "temperature"),
                "pressure": ("Pa", "pressure"),
                "speed": ("m/s", "speed"),
                "direction": ("degrees", "angle")}
_KINDS = ("reanalysis", "forecast", "observation", "synthetic", "unknown")
_PROV_TEXT_FIELDS = {
    "source_organisation": ("source_organisation", "source organization",
                            "organisation", "source", "institution"),
    "dataset_name": ("dataset_name", "dataset name", "dataset", "title"),
    "data_kind": ("data_kind", "data kind", "kind"),
    "license": ("license", "licence"),
    "retrieval_date": ("retrieval_date", "retrieval date", "retrieved"),
    "initialization_time": ("initialization_time", "initialisation time",
                            "init_time", "initialization time"),
    "lead_time_hours": ("lead_time_hours", "lead time", "lead_time"),
    "citation": ("citation", "citation requirement"),
    "validity_period": ("validity_period", "validity period"),
    "time_reference": ("time_reference", "time reference", "time_origin"),
    "calendar": ("calendar",),
}


def _fill_provenance(prov: "Provenance", text: Dict[str, str]) -> "Provenance":
    """Fill still-unknown provenance fields from self-describing metadata
    (CSV header comments or NetCDF global attributes)."""
    for fld, keys in _PROV_TEXT_FIELDS.items():
        for k in keys:
            v = text.get(k)
            if v is None:
                continue
            cur = getattr(prov, fld)
            empty = cur is None or cur == "" or cur == "unknown" or \
                (isinstance(cur, tuple) and cur == ("unknown", "unknown"))
            if empty and str(v).strip():
                if fld == "lead_time_hours":
                    v = float(v)
                elif fld == "validity_period" and isinstance(v, str):
                    parts = re.split(r"\s+to\s+", v.strip(), maxsplit=1)
                    v = (parts[0], parts[-1]) if len(parts) == 2 else (v.strip(), v.strip())
                setattr(prov, fld, v)
            break
    if prov.data_kind not in _KINDS:
        raise ValueError("data_kind must be one of %s, got %r"
                         % (_KINDS, prov.data_kind))
    if prov.data_kind == "forecast" and not prov.initialization_time:
        warnings.warn("dataset declared as a forecast without an "
                      "initialization_time: error-versus-lead-time analysis "
                      "is impossible for it", RuntimeWarning, stacklevel=3)
    return prov


def _humidity_fraction(values, unit):
    if unit is None or _norm_unit(unit) in ("1", "fraction", "kg/kg", "0-1", "kg kg-1"):
        return np.asarray(values, dtype=float), "humidity: fraction (no change)"
    if _norm_unit(unit) in ("%", "percent"):
        return np.asarray(values, dtype=float) / 100.0, "humidity: % -> fraction (/100)"
    raise UnitError("unrecognised humidity unit %r (expected '1', 'kg/kg' or '%%')" % (unit,))


def _density_units(values, unit):
    if unit is None or _norm_unit(unit) in ("kg m-3", "kg/m^3", "kg m^-3", "kg m**-3"):
        return np.asarray(values, dtype=float), "density: kg/m^3 (no change)"
    if _norm_unit(unit) in ("g m-3", "g/m^3"):
        return np.asarray(values, dtype=float) / 1000.0, "density: g/m^3 -> kg/m^3"
    raise UnitError("unrecognised density unit %r (expected 'kg m-3')" % (unit,))


def _from_csv(cls: "EnvDataRecord", path: str, provenance=None, time_unit=None,
              wind_from_meteorological: bool = False, direction_col="dir_deg",
              units=None, columns=None, speed_unit=None,
              direction_convention="from", humidity_unit=None,
              extrapolation="flag-nearest", **kw) -> "EnvDataRecord":
    """Load a point table (or a flattened grid) from CSV.

    Required columns (canonical names; aliases and ``columns`` accepted):
    ``time, lat, lon, alt`` and either ``u, v`` (m/s) or, with
    ``wind_from_meteorological=True``, ``speed`` and ``dir_deg`` (wind FROM
    direction).  Optional: ``w, temperature, pressure, density, humidity``.
    Missing variables stay NaN.  Units: SI by default; declare others with
    ``units={"u": "kt", "alt": "ft", "time": "minutes", "temperature": "degC"}``
    or in a ``# units: speed=kt; alt=ft; time=minutes`` header comment.
    Leading ``# key: value`` lines fill the provenance (source_organisation,
    dataset_name, data_kind, license, initialization_time, ...).
    """
    import pandas as pd
    head = _read_header_comments(path)
    df = pd.read_csv(path, comment="#")
    df.columns = [str(c).strip().lower() for c in df.columns]
    alias = dict(_CSV_ALIASES)
    alias["direction"] = (str(direction_col).strip().lower(),) + alias["direction"]

    def find(c):
        if columns and c in columns:
            name = str(columns[c]).strip().lower()
            if name not in df.columns:
                raise ValueError("columns['%s'] = %r is not a CSV column (found %s)"
                                 % (c, columns[c], list(df.columns)))
            return name
        for cand in alias[c]:
            if cand in df.columns:
                return cand
        return None

    umap = dict(head.get("_units", {}))
    if units:
        umap.update({str(k).strip().lower(): v for k, v in units.items()})
    if time_unit:
        umap["time"] = time_unit
    if speed_unit:
        umap["speed"] = speed_unit
    if humidity_unit:
        umap["humidity"] = humidity_unit
    prov = _fill_provenance(
        _merge_prov(provenance, path),
        {k: v for k, v in head.items() if not k.startswith("_")})
    cols, notes = {}, []
    for c in ("time", "lat", "lon", "alt"):
        name = find(c)
        if name is None:
            raise ValueError("CSV must contain a '%s' column (found %s)"
                             % (c, list(df.columns)))
        if c == "time":
            raw = df[name]
            declared = umap.get("time")
            if not pd.api.types.is_numeric_dtype(raw):
                arr, note = parse_time(raw.astype(str), None)
                prov.time_reference = UNIX_EPOCH
                notes.append("time column '%s': %s" % (name, note))
            else:
                arr, note = parse_time(raw.to_numpy(dtype=float), declared,
                                       calendar=prov.calendar)
                if declared is None:
                    # Numeric values without a CF reference date are source-relative
                    # seconds, not Unix epoch seconds. Do not retain Provenance's
                    # calendar-time default for a relative numeric axis.
                    if prov.time_reference == UNIX_EPOCH:
                        prov.time_reference = "source-relative seconds (no calendar)"
                else:
                    prov.time_reference = (UNIX_EPOCH if "since" in str(declared)
                                           else "source axis converted to seconds (no calendar)")
                    prov.units["time"] = "%s (file) -> s" % declared
                notes.append("time column '%s': %s" % (name, note))
        else:
            default_unit, quantity = _CSV_DEFAULT[c]
            unit = umap.get(c, default_unit)
            arr, note = convert_units(df[name].to_numpy(dtype=float), unit, quantity)
            if str(unit) != default_unit:
                prov.units[c] = "%s (file) -> degrees" % unit
                notes.append("%s column '%s': %s" % (c, name, note))
        cols[c] = arr
    if wind_from_meteorological:
        sname, dname = find("speed"), find("direction")
        if not sname or not dname:
            raise ValueError("wind_from_meteorological requires 'speed' and a "
                             "direction column (found %s)" % list(df.columns))
        speed, note = convert_units(df[sname].to_numpy(dtype=float),
                                   umap.get("speed", "m/s"), "speed")
        dirs, dnote = convert_units(df[dname].to_numpy(dtype=float),
                                    umap.get("direction", "degrees"), "angle")
        uv = np.array([meteorological_to_vector(s, d, direction_convention)
                       for s, d in zip(speed, dirs)])
        cols["u"], cols["v"] = uv[:, 0], uv[:, 1]
        notes.append("speed column '%s': %s" % (sname, note))
        notes.append("wind column '%s': %s" % (dname, dnote))
        notes.append("converted meteorological (speed, direction FROM) -> (u, v) "
                     "vector components via meteorological_to_vector(); "
                     "convention='%s'" % direction_convention)
        prov.units["speed"] = "%s (file) -> m/s" % umap.get("speed", "m/s")
    else:
        for c in ("u", "v"):
            name = find(c)
            if name is None:
                raise ValueError("CSV must contain '%s' (or speed + direction "
                                 "with wind_from_meteorological=True)" % c)
            default_unit, quantity = _CSV_DEFAULT[c]
            cols[c], note = convert_units(df[name].to_numpy(dtype=float),
                                          umap.get(c, default_unit), quantity)
            if str(umap.get(c, default_unit)) != default_unit:
                prov.units[c] = "%s (file) -> m/s" % umap.get(c)
                notes.append("%s column '%s': %s" % (c, name, note))
    for c in ("w", "temperature", "pressure", "density", "humidity"):
        name = find(c)
        if name is None:
            cols[c] = np.full(len(df), np.nan)
            continue
        raw = df[name].to_numpy(dtype=float)
        if c == "density":
            arr, note = _density_units(raw, umap.get("density"))
        elif c == "humidity":
            arr, note = _humidity_fraction(raw, umap.get("humidity"))
        else:
            default_unit, quantity = _CSV_DEFAULT[c]
            arr, note = convert_units(raw, umap.get(c, default_unit), quantity)
        cols[c] = arr
        if c in ("density", "humidity"):
            notes.append("%s column '%s': %s" % (c, name, note))
        elif str(umap.get(c, default_unit)) != default_unit:
            prov.units[c] = "%s (file) -> %s" % (umap.get(c), c)
            notes.append("%s column '%s': %s" % (c, name, note))
    prov.transformations.extend(notes)
    lon = cols["lon"]
    prov.longitude_range = "0..360" if np.nanmax(lon) > 180.0 else "-180..180"
    return cls(time=cols["time"], lat=cols["lat"], lon=lon, alt=cols["alt"],
               u=cols["u"], v=cols["v"], w=cols["w"],
               temperature=cols["temperature"], pressure=cols["pressure"],
               density=cols["density"], humidity=cols["humidity"],
               provenance=prov, extrapolation=extrapolation)


def _merge_prov(provenance, path):
    """Start record provenance from the caller's object, else from the file
    (the file hash is always recorded)."""
    if provenance is not None:
        if not provenance.file_sha256:
            fp = Provenance.from_file(path)
            provenance.file_sha256, provenance.file_path = fp.file_sha256, fp.file_path
        return provenance
    return Provenance.from_file(path)


def _dec(x):
    return x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x)


def _vattr(var, name):
    """Attribute of a scipy netcdf variable / global file as str or float."""
    a = getattr(var, name, None)
    if a is None:
        return None
    arr = np.asarray(a).ravel()
    if arr.size == 0:
        return None
    return _dec(arr[0]) if arr.dtype.kind in "SU" else float(arr[0])


def _netcdf_data(var):
    return np.ma.filled(var[:], np.nan).astype(float)


_SI = {"u": "m/s", "v": "m/s", "w": "m/s", "temperature": "K", "pressure": "Pa"}
_OPT_CANDS = {"w": ("w", "vertical_velocity", "w_z"),
              "temperature": ("temperature", "t", "ta", "air_temperature", "temp"),
              "pressure": ("pressure", "sp", "ps", "surface_pressure"),
              "density": ("density", "rho"),
              "humidity": ("humidity", "rh", "relative_humidity")}
_OUT_UNITS = {"time": "s", "lat": "degrees_north", "lon": "degrees_east",
              "alt": "m", "u": "m/s", "v": "m/s", "w": "m/s",
              "temperature": "K", "pressure": "Pa", "density": "kg m-3",
              "humidity": "1"}


def _file_kind(path):
    """('netcdf3' | 'netcdf4' | 'grib' | 'csv'), by file magic."""
    with open(path, "rb") as fh:
        magic = fh.read(8)
    if magic[:4] in (b"CDF\x01", b"CDF\x02"):
        return "netcdf3"
    if magic[:8] == b"\x89HDF\r\n\x1a\n":
        return "netcdf4"
    if magic[:4] == b"GRIB":
        return "grib"
    return "csv"


def _from_netcdf(cls: "EnvDataRecord", path: str, provenance=None, var_map=None,
                 units=None, level_to_altitude="isa", fixed=None,
                 assume_si: bool = False, time_unit=None,
                 extrapolation="flag-nearest", anchor_altitude_m=None,
                 **kw) -> "EnvDataRecord":
    """Load a gridded NetCDF3 (classic / 64-bit offset) file through scipy.

    The reader needs no optional library.  NetCDF4/HDF5 and GRIB files are
    refused with an explicit message (they need ``xarray``+``netCDF4`` /
    ``eccodes``+``cfgrib``, which are optional); nothing is faked.

    Parameters
    ----------
    var_map : optional mapping telling the reader where things are:
        ``u, v, w, temperature, pressure, density, humidity, geopotential``
        (variable names), ``time_dim, level_dim, lat_dim, lon_dim`` (dimension
        names) and ``time_var, level_var, lat_var, lon_var`` (coordinate
        variables).  By default names are recognised (u/v/10 m wind names,
        dimensions containing time / level / lat / lon).
    units : explicit units for variables whose ``units`` attribute is
        missing or wrong (e.g. ``{"level": "hPa"}``).
    level_to_altitude : ``'isa'`` (ISA height of each pressure level, default)
        or ``'hypsometric'`` (layer-mean temperature, needs a temperature
        variable).  If ``var_map['geopotential']`` is given the height is taken
        from the geopotential field instead (per point).
    fixed : declared constant coordinates for axes the file lacks
        (``{"lat": .., "lon": .., "alt": .., "time": ..}``) - required for
        latitude/longitude/height when the file has no such dimension.
    assume_si : accept variables without a ``units`` attribute as SI and
        record that assumption (default: refuse, because units are not
        guessed).
    """
    import scipy.io as sio
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    kind = _file_kind(path)
    if kind == "netcdf4":
        raise RuntimeError(
            "%s is a NetCDF4/HDF5 file. Reading it needs the optional packages "
            "'xarray' and 'netCDF4' (not part of the mandatory dependencies); "
            "export the dataset as NetCDF3 classic or CSV, or install them and "
            "convert. AeroEndure does not silently fake a NetCDF reader." % path)
    if kind == "grib":
        raise RuntimeError("%s is a GRIB file: use from_grib() (not implemented "
                           "without eccodes/cfgrib)" % path)
    if kind != "netcdf3":
        raise RuntimeError("%s is not a recognised NetCDF (CDF-1/CDF-2) file" % path)
    vm = {_dec(k): _dec(v) for k, v in (var_map or {}).items()}
    ud = {_dec(k): _dec(v) for k, v in (units or {}).items()}
    fixed = dict(fixed or {})
    if level_to_altitude not in ("isa", "hypsometric"):
        raise ValueError("level_to_altitude must be 'isa' or 'hypsometric'")
    notes, pmap = [], {}
    with sio.netcdf_file(path, "r", mmap=False) as nc:
        names = [_dec(n) for n in nc.variables]
        gtext = {_dec(k).strip().lower(): _dec(v).strip()
                 for k, v in nc._attributes.items()}

        def pick(key, cands):
            if vm.get(key):
                if vm[key] not in nc.variables:
                    raise ValueError("var_map['%s'] = %r is not a variable of "
                                     "this file (variables: %s)" % (key, vm[key], names))
                return vm[key]
            for c in cands:
                if c in names:
                    return c
            return None

        u_name = pick("u", ("u", "u10", "eastward_wind", "u_component_of_wind"))
        v_name = pick("v", ("v", "v10", "northward_wind", "v_component_of_wind"))
        if not u_name or not v_name:
            raise ValueError("cannot find the wind components: pass var_map="
                             "{'u': <name>, 'v': <name>} (variables: %s)" % names)
        uv = nc.variables[u_name]
        dims = [_dec(d) for d in uv.dimensions]
        if [_dec(d) for d in nc.variables[v_name].dimensions] != dims:
            raise ValueError("'%s' and '%s' must have the same dimensions" % (u_name, v_name))
        kind_of = {}
        for d in dims:
            k = None
            for key in ("time", "level", "lat", "lon"):
                if vm.get(key + "_dim") == d:
                    k = key
            if k is None:
                dl = d.lower()
                if "time" in dl or "step" in dl or "lead" in dl:
                    k = "time"
                elif any(s in dl for s in ("level", "isobar", "pressure", "plev",
                                           "height", "alt", "lev")):
                    k = "level"
                elif "lat" in dl:
                    k = "lat"
                elif "lon" in dl:
                    k = "lon"
            if k is None:
                raise ValueError("cannot classify dimension %r of '%s': pass "
                                 "var_map={'<time|level|lat|lon>_dim': %r}" % (d, u_name, d))
            kind_of[d] = k
        if len(set(kind_of.values())) != len(kind_of):
            raise ValueError("'%s' has two dimensions of the same kind" % u_name)

        def read_grid(name):
            var = nc.variables[name]
            if [_dec(d) for d in var.dimensions] != dims:
                raise ValueError("variable '%s' has dimensions %s but '%s' has %s: "
                                 "only variables on the same grid are read"
                                 % (name, [_dec(d) for d in var.dimensions], u_name, dims))
            data = _netcdf_data(var)
            sf, ao = _vattr(var, "scale_factor"), _vattr(var, "add_offset")
            if sf is not None or ao is not None:
                data = data * (sf if sf is not None else 1.0) + (ao if ao is not None else 0.0)
                notes.append("'%s': packed data unpacked (scale_factor=%s, add_offset=%s)"
                             % (name, sf, ao))
            return var, data

        def unit_of(key, name, var, si):
            u = ud.get(key) or _vattr(var, "units")
            if u is None or _norm_unit(u) == "":
                if assume_si:
                    notes.append("'%s': no units attribute; assumed %s (assume_si=True)"
                                 % (name, si))
                    return si
                raise UnitError("variable '%s' has no units attribute: declare it "
                                "with units={'%s': ...} or pass assume_si=True"
                                % (name, key))
            return u

        # ---- coordinates ------------------------------------------------
        coords = {}
        for d, k in kind_of.items():
            cname = vm.get(k + "_var")
            if cname is None and d in nc.variables and \
                    [_dec(x) for x in nc.variables[d].dimensions] == [d]:
                cname = d
            if cname is None:
                raise ValueError("dimension %r has no coordinate variable; pass "
                                 "var_map={'%s_var': <name>}" % (d, k))
            coords[k] = (cname, _netcdf_data(nc.variables[cname]).ravel(),
                         _vattr(nc.variables[cname], "units"))
        alt_axis, p_levels, alt_flat = None, None, None
        if "time" in coords:
            cname, cvals, cunit = coords["time"]
            tunit = ud.get("time") or cunit or time_unit
            time_var_obj = nc.variables[cname]
            cf_calendar = _vattr(time_var_obj, "calendar") or "standard"
            if tunit is None:
                raise UnitError("time coordinate '%s' has no units attribute: "
                                "declare time_unit='hours' (origin = first sample) "
                                "or units={'time': 'hours since 2020-01-01'}" % cname)
            tsec, tnote = parse_time(cvals, tunit, calendar=cf_calendar)
            notes.append("time coordinate '%s': %s" % (cname, tnote))
            has_calendar = bool(re.search(r"since", str(tunit), re.I))
        else:
            has_calendar = False
        if "level" in coords:
            cname, lvals, lunit = coords["level"]
            lunit = ud.get("level") or lunit
            lk = _norm_unit(lunit) if lunit is not None else None
            if lk in _PRESSURE_UNITS:
                p_levels = lvals * _PRESSURE_UNITS[lk]
                if not vm.get("geopotential"):
                    if level_to_altitude == "isa":
                        alt_axis = levels_to_altitude(p_levels)
                        notes.append("vertical coordinate '%s' (%s) read as pressure: "
                                     "height of each level from the ISA relation"
                                     % (cname, lunit))
            elif lk in _LENGTH_UNITS:
                alt_axis = convert_units(lvals, lunit, "length")[0]
                notes.append("vertical coordinate '%s' (%s) read as height" % (cname, lunit))
            else:
                raise UnitError("level coordinate '%s' has unit %r: it is neither a "
                                "pressure nor a height unit; declare units={'level': ...}"
                                % (cname, lunit))
            prov_vcoord = "pressure levels %s Pa" % np.round(p_levels, 1).tolist() \
                if p_levels is not None else "height levels %s m" % np.round(alt_axis, 1).tolist()

        # ---- data variables ---------------------------------------------
        col, pmap = {}, {}
        for key in ("u", "v", "w", "temperature", "pressure", "density", "humidity"):
            name = u_name if key == "u" else v_name if key == "v" \
                else pick(key, _OPT_CANDS.get(key, ()))
            if name is None:
                col[key] = None
                continue
            var, data = read_grid(name)
            pmap[key] = name
            u = unit_of(key, name, var, _SI.get(key, "SI"))
            if key in ("density", "humidity"):
                conv = _density_units(data, u) if key == "density" else _humidity_fraction(data, u)
            else:
                conv = convert_units(data, u, {"u": "speed", "v": "speed", "w": "speed",
                                              "temperature": "temperature",
                                              "pressure": "pressure"}[key])
            col[key] = conv[0]
            if str(u) != _SI.get(key) and key not in ("density", "humidity"):
                notes.append("'%s': %s" % (name, conv[1]))
        gname = vm.get("geopotential")
        if gname:
            var, data = read_grid(gname)
            alt_flat = convert_units(data, unit_of("geopotential", gname, var, "m^2 s-2"),
                                     "length")[0].ravel()
            notes.append("height taken from geopotential '%s' (z = geopotential / g0)"
                         % gname)
        if p_levels is not None and alt_axis is None and alt_flat is None:
            # hypsometric: needs the temperature on the same levels
            if col["temperature"] is None:
                raise ValueError("level_to_altitude='hypsometric' needs a temperature "
                                 "variable on the level coordinate")
            il = dims.index(next(d for d, k in kind_of.items() if k == "level"))
            t_mean = np.nanmean(col["temperature"], axis=tuple(i for i in range(col["temperature"].ndim) if i != il))
            alt_axis = levels_to_altitude(p_levels, t_mean, anchor_altitude_m)
            notes.append("height of each pressure level from the hypsometric equation "
                         "with the layer-mean temperature averaged over the file's "
                         "time/area (dry-air gas constant)")
            prov_vcoord = "pressure levels %s Pa -> height by hypsometric thickness" \
                % np.round(p_levels, 1).tolist()

        # ---- flatten to the point table ----------------------------------
        vec = {}
        for d in dims:
            k = kind_of[d]
            vec[k] = p_levels if (k == "level" and p_levels is not None) \
                else alt_axis if (k == "level" and alt_axis is not None) \
                else coords[k][1]
        grids = np.meshgrid(*[vec[kind_of[d]] for d in dims], indexing="ij")
        n = grids[0].size
        for d, g in zip(dims, grids):
            k = kind_of[d]
            if k == "level" and alt_axis is not None and p_levels is not None:
                col["alt"] = levels_to_altitude(g.ravel())     # pressure -> height
                if col["pressure"] is None:
                    col["pressure"] = np.asarray(g, dtype=float).ravel()
                    notes.append("pressure column = pressure of the level "
                                 "(coordinate data, not a separate variable)")
            elif k == "level" and alt_axis is not None:
                col["alt"] = g.ravel()                        # height levels
            else:
                col[k] = g.ravel()
        for key in ("time", "lat", "lon", "alt"):
            if key in col:
                col[key] = np.asarray(col[key], dtype=float).ravel()
                continue
            if key in fixed:
                col[key] = np.full(n, float(fixed[key]))
                notes.append("no '%s' dimension in the file: fixed value %s declared by the user"
                             % (key, fixed[key]))
            elif key == "time":
                col[key] = np.full(n, np.nan)
                notes.append("no time dimension: static field (the time axis is inactive)")
            else:
                raise ValueError("no %s information in the file: pass fixed={'%s': value} "
                                 "for a single-site dataset" % (key, key))
        for key in ("w", "temperature", "pressure", "density", "humidity"):
            if col.get(key) is None:
                col[key] = np.full(n, np.nan)
        if alt_flat is not None:
            col["alt"] = alt_flat
        for key in ("u", "v", "w", "temperature", "pressure", "density", "humidity"):
            col[key] = np.asarray(col[key], dtype=float).ravel()
    prov = _fill_provenance(_merge_prov(provenance, path), gtext)
    prov.time_reference = UNIX_EPOCH if has_calendar else \
        "source time axis converted to seconds (no calendar declared by the file)"
    if "cf_calendar" in locals():
        prov.calendar = str(cf_calendar)
    if p_levels is not None or alt_axis is not None:
        prov.vertical_coordinate = prov_vcoord
        prov.level_to_altitude = "geopotential" if alt_flat is not None else level_to_altitude
    prov.variable_map = pmap
    prov.transformations.extend(notes)
    lon = col["lon"]
    prov.longitude_range = "0..360" if np.nanmax(lon) > 180.0 else "-180..180"
    return cls(time=col["time"], lat=col["lat"], lon=lon, alt=col["alt"],
               u=col["u"], v=col["v"], w=col["w"], temperature=col["temperature"],
               pressure=col["pressure"], density=col["density"], humidity=col["humidity"],
               provenance=prov, extrapolation=extrapolation)


def _from_grib(cls, path, *args, **kwargs):
    import importlib.util
    have = all(importlib.util.find_spec(m) is not None for m in ("eccodes", "cfgrib"))
    raise RuntimeError(
        "GRIB import is not implemented in AeroEndure: "
        + ("'eccodes'/'cfgrib' are installed but no reader exists yet; convert the "
           "file to NetCDF3 classic or CSV" if have else
           "it needs the optional packages 'eccodes' and 'cfgrib', which are not "
           "installed here; convert the file to NetCDF3 classic or CSV"))


def _load(cls, path, **kw):
    """Load by file type: NetCDF3 / NetCDF4 / GRIB (refused) / CSV."""
    k = _file_kind(path)
    if k == "csv":
        return cls.from_csv(path, **kw)
    return cls.from_netcdf(path, **kw)


def _to_netcdf(self, path, title="AeroEndure environmental point table"):
    """Write the record as a self-describing NetCDF3 classic point table."""
    import scipy.io as sio
    n = len(self.time)
    with sio.netcdf_file(path, "w", version=1) as nc:
        nc.createDimension("point", n)
        nc.title = title
        nc.Conventions = "CF-1.8 (flattened point table)"
        if self.provenance is not None:
            p = self.provenance
            nc.source_organisation = p.source_organisation
            nc.dataset_name = p.dataset_name
            nc.data_kind = p.data_kind
            nc.license = p.license
            nc.file_sha256_of_source = p.file_sha256
            nc.history = " | ".join(p.transformations)[:8000]
        for c in self._COLS:
            v = nc.createVariable(c, "d", ("point",))
            v[:] = getattr(self, c)
            v.units = _OUT_UNITS[c]
    return path


EnvDataRecord.from_csv = classmethod(_from_csv)
EnvDataRecord.from_netcdf = classmethod(_from_netcdf)
EnvDataRecord.from_grib = classmethod(_from_grib)
EnvDataRecord.load = classmethod(_load)
EnvDataRecord.to_netcdf = _to_netcdf


# ----------------------------------------------------------------
# Environment model classification (Part III 5.3)
# ----------------------------------------------------------------
@dataclass(frozen=True)
class EnvModelClass:
    key: str
    description: str
    assumptions: Tuple[str, ...]
    required_inputs: Tuple[str, ...]
    validity_limits: Tuple[str, ...]
    references: Tuple[str, ...]
    implemented_by: str          # module.class or "not implemented"


ENV_MODEL_CLASSES: Dict[str, EnvModelClass] = {
    "standard_atmosphere": EnvModelClass(
        key="standard_atmosphere",
        description="U.S. Standard Atmosphere 1976 troposphere (0-11 km)",
        assumptions=("hydrostatic", "lapse rate 6.5 K/km", "dry ideal gas"),
        required_inputs=("altitude",),
        validity_limits=("0 <= h <= 11 km (clipped above)", "no wind"),
        references=("NOAA/NASA/USAF, U.S. Standard Atmosphere 1976, NOAA-S/T 76-1562",),
        implemented_by="aeroendure.environment.BaseEnvironment"),
    "synthetic_uniform_wind": EnvModelClass(
        key="synthetic_uniform_wind",
        description="Constant wind vector everywhere (research control case)",
        assumptions=("no spatial variation", "no time variation"),
        required_inputs=("wind vector",),
        validity_limits=("any altitude (not physical)",),
        references=("project assumption",),
        implemented_by="user via EnvironmentState"),
    "synthetic_spatial_wind": EnvModelClass(
        key="synthetic_spatial_wind",
        description="Analytic spatially varying wind (e.g. shear zones)",
        assumptions=("user-defined shear tensor",),
        required_inputs=("shear zones",),
        validity_limits=("inside configured zones",),
        references=("Siqueira et al. 2017 shear tensor",),
        implemented_by="aeroendure.environment.UrbanEnvironment"),
    "surface_log_profile": EnvModelClass(
        key="surface_log_profile",
        description="Neutral surface-layer logarithmic wind profile",
        assumptions=("neutral stability", "constant u*", "roughness z0"),
        required_inputs=("base wind at z_ref=6 m", "z0"),
        validity_limits=("z0 < z <= surface_layer_max_height (100 m default); "
                         "above the limit the value is HELD and flagged "
                         "(audit AE-108)",),
        references=("Stull 1988 ch. 9; Cole & Wickenheiser 2019 Eq 2.1",),
        implemented_by="aeroendure.environment.WindyEnvironment"),
    "observed_vertical_profile": EnvModelClass(
        key="observed_vertical_profile",
        description="Measured vertical wind/temperature profile (e.g. radiosonde)",
        assumptions=("data as measured", "observation errors are unknown"),
        required_inputs=("time, lat, lon, alt, u, v, [w, T, p]"),
        validity_limits=("within the sampled domain only"),
        references=("user dataset + provenance record",),
        implemented_by="aeroendure.envdata.EnvDataRecord (from_csv)"),
    "reanalysis_environment": EnvModelClass(
        key="reanalysis_environment",
        description="Historical reanalysis (e.g. ERA5): assimilated best estimate",
        assumptions=("not a forecast; uncertainties are analysis errors",
                     "gridded, temporally averaged"),
        required_inputs=("u, v on pressure levels + T, geopotential"),
        validity_limits=("grid/level domain; convert pressure->altitude"),
        references=("ECMWF ERA5, Hersbach et al. 2020, Q.J.R. Meteorol. Soc. "
                    "146(730), 1999-2049, doi:10.1002/qj.3803"),
        implemented_by="aeroendure.envdata.EnvDataRecord (from_netcdf/from_csv)"),
    "archived_forecast": EnvModelClass(
        key="archived_forecast",
        description="Archived NWP forecast with its original initialization and lead time",
        assumptions=("forecast error is part of the dataset",
                     "must retain init time + lead time in provenance"),
        required_inputs=("u, v (+T, p) + initialization_time + lead_time_hours"),
        validity_limits=("lead-time validity as documented by the producer"),
        references=("provider archive documentation"),
        implemented_by="aeroendure.envdata.EnvDataRecord + Provenance(init, lead)"),
    "stochastic_turbulence": EnvModelClass(
        key="stochastic_turbulence",
        description="Reduced-order stochastic turbulence (Dryden-shaped / VK-spectral)",
        assumptions=("stationarity", "frozen turbulence for spatial phase",
                     "reduced-order: NOT handling-qualities validated"),
        required_inputs=("intensity", "mean wind", "seed"),
        validity_limits=("statistics calibrated at the reference conditions "
                         "(audits AE-112/AE-113)"),
        references=("MIL-HDBK-1797; Beard & McLain ch.4; Cole & Wickenheiser 2019",),
        implemented_by="aeroendure.environment.TurbulentEnvironment"),
    "custom_user_environment": EnvModelClass(
        key="custom_user_environment",
        description="User-supplied point dataset with declared interpolation",
        assumptions=("honest interpolation only: nearest / multilinear / IDW",
                     "extrapolation flagged, never clamped silently"),
        required_inputs=("t,x,y,z,u,v,w CSV"),
        validity_limits=("sampled domain"),
        references=("audit AE-110"),
        implemented_by="aeroendure.environment.CustomEnvironment"),
}


def classify_environment(obj) -> Tuple[str, str]:
    """Return (class_key, note) for an environment object."""
    from aeroendure.environment import (BaseEnvironment, WindyEnvironment,
                                        UrbanEnvironment, CustomEnvironment,
                                        TurbulentEnvironment)
    from aeroendure.solar import SunEnvironment
    if isinstance(obj, EnvDataEnvironment):
        prov = obj.record.provenance
        kind = getattr(prov, "data_kind", "unknown") if prov is not None else "unknown"
        key = {"reanalysis": "reanalysis_environment",
               "forecast": "archived_forecast",
               "observation": "observed_vertical_profile"}.get(kind, "custom_user_environment")
        return key, ("imported dataset data_kind=%s method=%s n=%d"
                     % (kind, obj.method, len(obj.record.time)))
    if isinstance(obj, TurbulentEnvironment):
        return ("stochastic_turbulence",
                f"model={obj.turb_model} intensity={obj.intensity}")
    if isinstance(obj, UrbanEnvironment):
        return ("synthetic_spatial_wind", "shear zones active")
    if isinstance(obj, SunEnvironment):
        return ("synthetic_uniform_wind",
                "windy base + sun cycle; temperature ISA blended aloft")
    if isinstance(obj, WindyEnvironment):
        return ("surface_log_profile",
                f"held above {getattr(obj, 'surface_layer_max_height', 100.0)} m")
    if isinstance(obj, CustomEnvironment):
        return ("custom_user_environment", f"method={obj.method}")
    if isinstance(obj, BaseEnvironment):
        return ("standard_atmosphere", "ISA troposphere, calm wind")
    return ("unknown", type(obj).__name__)


# ----------------------------------------------------------------
# Simulator adapter
# ----------------------------------------------------------------
class EnvDataEnvironment(BaseEnvironment):
    """Use an :class:`EnvDataRecord` as the environment of a mission run.

    The simulator works in local metres ``(x, y, z)``; they are mapped to
    latitude/longitude with an equirectangular projection about the record's
    centre (``origin``): ``lat = lat0 + y / R``, ``lon = lon0 + x / (R cos lat0)``
    with R = 6371 km - a documented approximation for domains of a few tens
    of kilometres.  ``time_offset_s`` is added to the simulator time to get
    the record time (the unix time of the mission start when the record has
    a calendar).  Air properties come from the record when temperature and
    pressure are available there, otherwise from the ISA (recorded in
    ``air_source``).  A missing vertical wind is treated as zero and the fact
    is recorded in ``w_assumed_zero``; relative humidity falls back to the
    simulator default 0.5 when the record has none.
    """

    def __init__(self, record: EnvDataRecord, method: str = "auto",
                 origin=None, scales=DEFAULT_SCALES, extrapolation: str = None,
                 time_offset_s: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.record = record
        self.requested_method = str(method).lower()
        if self.requested_method == "auto":
            self.method, self.method_reason = record.recommend_interpolation()
        elif self.requested_method in ("nearest", "multilinear", "idw", "time", "vertical"):
            self.method = self.requested_method
            self.method_reason = "explicit user-selected interpolation method"
        else:
            raise ValueError("method must be 'auto', 'nearest', 'multilinear', 'idw', 'time' or 'vertical'")
        self.scales = np.array(scales, dtype=float)
        self.extrapolation_policy = extrapolation or record.extrapolation
        self.time_offset_s = float(time_offset_s)
        lat = record.lat[np.isfinite(record.lat)]
        lon = record.lon[np.isfinite(record.lon)]
        if origin is None and (len(lat) == 0 or len(lon) == 0):
            raise ValueError("record has no finite lat/lon: pass origin=(lat, lon)")
        self.lat0 = float(np.median(lat)) if origin is None else float(origin[0])
        self.lon0 = float(np.median(lon)) if origin is None else float(origin[1])
        self.n_extrapolated = 0
        self.n_queries = 0
        self.last_query = None
        self.w_assumed_zero = False
        self.humidity_defaulted = False
        self.air_source = None
        self._query_notes = {}
        prov = record.provenance
        if (prov is not None and prov.time_reference == UNIX_EPOCH
                and self.time_offset_s == 0.0 and not np.all(np.isnan(record.time))):
            warnings.warn("the record's time axis is unix seconds but "
                          "time_offset_s=0: mission time will be read as "
                          "1970-01-01. Pass time_offset_s = unix time of the "
                          "mission start.", RuntimeWarning, stacklevel=2)

    def local_to_latlon(self, x, y):
        lat = self.lat0 + np.rad2deg(np.asarray(y, dtype=float) / R_EARTH_M)
        lon = self.lon0 + np.rad2deg(np.asarray(x, dtype=float)
                                     / (R_EARTH_M * np.cos(np.deg2rad(self.lat0))))
        return lat, lon

    def latlon_to_local(self, lat, lon):
        x = R_EARTH_M * np.deg2rad(np.asarray(lon, dtype=float) - self.lon0) \
            * np.cos(np.deg2rad(self.lat0))
        y = R_EARTH_M * np.deg2rad(np.asarray(lat, dtype=float) - self.lat0)
        return x, y

    def update_state(self, t, position):
        lat, lon = self.local_to_latlon(position[0], position[1])
        z = float(np.asarray(position, dtype=float).reshape(-1)[2])
        r = self.record.interp((float(t) + self.time_offset_s, float(lat), float(lon), z),
                               method=self.method, scales=self.scales,
                               extrapolation=self.extrapolation_policy)
        self.n_queries += 1
        self.n_extrapolated += int(r["extrapolated"])
        self.last_query = r
        self._query_notes[r["note"]] = self._query_notes.get(r["note"], 0) + 1
        vals = r["values"]
        u, v, w = vals["u"], vals["v"], vals["w"]
        if not (np.isfinite(u) and np.isfinite(v)):
            raise ValueError("wind is undefined at this query (%s)" % r["note"])
        if not np.isfinite(w):
            w, self.w_assumed_zero = 0.0, True
        temp, pres = vals["temperature"], vals["pressure"]
        if np.isfinite(temp) and np.isfinite(pres):
            rho = vals["density"] if np.isfinite(vals["density"]) else pres / (R_DRY_AIR * temp)
            self.air_source = "record (temperature, pressure)"
        else:
            rho, temp, pres = self.isa_troposphere(z)
            self.air_source = "ISA fallback (record has no temperature/pressure here)"
        hum = vals["humidity"]
        if not np.isfinite(hum):
            hum, self.humidity_defaulted = 0.5, True
        return {"wind_vec": np.array([u, v, w]), "air_density": rho,
                "temperature": temp, "pressure": pres, "humidity": hum,
                "irradiance": None, "altitude": z}


# ----------------------------------------------------------------
# Forecast verification (Part IV: forecast vs reference)
# ----------------------------------------------------------------
def error_metrics(forecast, reference) -> Dict[str, float]:
    """Bias, RMSE, MAE and Pearson correlation of two paired samples."""
    f = np.asarray(forecast, dtype=float)
    r = np.asarray(reference, dtype=float)
    m = np.isfinite(f) & np.isfinite(r)
    n = int(np.sum(m))
    out = {"n": n, "bias": np.nan, "rmse": np.nan, "mae": np.nan, "corr": np.nan}
    if n == 0:
        return out
    d = f[m] - r[m]
    out["bias"], out["rmse"], out["mae"] = float(d.mean()), float(np.sqrt(np.mean(d ** 2))), float(np.mean(np.abs(d)))
    if n >= 2 and np.std(f[m]) > 0 and np.std(r[m]) > 0:
        out["corr"] = float(np.corrcoef(f[m], r[m])[0, 1])
    return out


@dataclass
class ForecastVerification:
    """Result of :func:`verify_forecast`.

    A reference (reanalysis or observation) is itself uncertain: these are
    differences against that reference, not errors against truth."""
    variable_metrics: Dict[str, Dict[str, float]]
    vector_rmse_ms: float
    u_bias_ms: float
    v_bias_ms: float
    n_pairs: int
    n_unmatched_forecast: int
    n_unmatched_reference: int
    direction_mae_deg: float
    direction_bias_deg: float
    direction_resultant_length: float
    n_direction_pairs: int
    min_speed_ms: float
    by_lead_time: List[Dict[str, float]]
    initialization_time: Optional[str]
    note: str

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["by_lead_time"] = [dict(x) for x in self.by_lead_time]
        return d


def verify_forecast(forecast: "EnvDataRecord", reference: "EnvDataRecord",
                    variables: Sequence[str] = ("u", "v", "wind_speed"),
                    min_speed: float = 0.5, tol=(60.0, 1e-4, 1e-4, 1.0),
                    lead_bin_h: float = 0.25) -> ForecastVerification:
    """Compare an archived forecast with a reference record.

    Rows are paired one-to-one on (time, lat, lon, alt) within ``tol`` =
    (s, deg, deg, m), using deterministic nearest-first maximum-cardinality
    matching. Longitude matching is periodic across 0/360. Unpaired rows are
    counted and reported, never dropped silently. Metrics:
    bias / RMSE / MAE / correlation per variable, vector RMSE (sqrt of the mean
    squared wind-vector error), circular direction error (only for speeds >=
    ``min_speed`` in both records, with the mean resultant length as the
    concentration measure) and the same summary per lead time when the
    forecast record declares its initialisation time.
    """
    from scipy.spatial import cKDTree
    if set(forecast.active_axes()) != set(reference.active_axes()):
        raise ValueError("forecast and reference must constrain the same axes "
                         "(forecast %s, reference %s)"
                         % (forecast.active_axes(), reference.active_axes()))
    if not np.isfinite(min_speed) or min_speed < 0:
        raise ValueError("min_speed must be finite and non-negative")
    if not np.isfinite(lead_bin_h) or lead_bin_h <= 0:
        raise ValueError("lead_bin_h must be finite and positive")
    active = forecast.active_axes()
    pos = [AXES.index(a) for a in active]
    all_tol = np.asarray(tol, dtype=float).reshape(-1)
    if len(all_tol) != 4 or np.any(~np.isfinite(all_tol)) or np.any(all_tol < 0):
        raise ValueError("tol must contain four finite non-negative values (s, deg, deg, m)")
    all_scales = np.asarray(DEFAULT_SCALES, dtype=float)
    scales = all_scales[pos]
    tol_active = all_tol[pos]

    def coord(rec, mask):
        out = np.column_stack([getattr(rec, a)[mask] for a in active])
        if "lon" in active:
            jlon = active.index("lon")
            out[:, jlon] = np.mod(out[:, jlon], 360.0)
        return out

    fm = forecast.rows_complete() & np.isfinite(forecast.u) & np.isfinite(forecast.v)
    rm = reference.rows_complete() & np.isfinite(reference.u) & np.isfinite(reference.v)
    F, R = coord(forecast, fm), coord(reference, rm)
    if len(R) == 0 or len(F) == 0:
        raise ValueError("no pairable wind rows")

    # Forecast/reference matching is one-to-one. The former nearest-neighbour
    # query allowed several forecast rows to claim the same reference row,
    # which understated unmatched reference samples and biased metrics for
    # uneven sampling. Build candidate edges within the rectangular tolerance
    # and use deterministic nearest-first augmenting paths to obtain a
    # maximum-cardinality bipartite match. Longitude images at +/-360 degrees
    # make matching continuous across the 0/360 seam.
    r_aug, r_map = [R], [np.arange(len(R), dtype=int)]
    if "lon" in active:
        jlon = active.index("lon")
        for shift in (-360.0, 360.0):
            shifted = R.copy()
            shifted[:, jlon] += shift
            r_aug.append(shifted)
            r_map.append(np.arange(len(R), dtype=int))
    R_tree_data = np.vstack(r_aug)
    R_tree_map = np.concatenate(r_map)
    radius = float(np.linalg.norm(tol_active / scales)) + 1e-12
    candidate_lists = []
    tree = cKDTree(R_tree_data / scales)
    for i, point in enumerate(F):
        raw = tree.query_ball_point(point / scales, r=radius)
        best = {}
        for aug_j in raw:
            j = int(R_tree_map[aug_j])
            delta = point - R[j]
            if "lon" in active:
                delta[active.index("lon")] = (delta[active.index("lon")] + 180.0) % 360.0 - 180.0
            if np.all(np.abs(delta) <= tol_active + 1e-12):
                dist = float(np.linalg.norm(delta / scales))
                if j not in best or dist < best[j]:
                    best[j] = dist
        candidate_lists.append([j for j, _ in sorted(best.items(), key=lambda item: (item[1], item[0]))])

    owner = np.full(len(R), -1, dtype=int)  # reference row -> forecast row
    def augment(fi_local, seen):
        for r_local in candidate_lists[fi_local]:
            if r_local in seen:
                continue
            seen.add(r_local)
            if owner[r_local] < 0 or augment(int(owner[r_local]), seen):
                owner[r_local] = fi_local
                return True
        return False

    for fi_local in sorted(range(len(F)), key=lambda i: (len(candidate_lists[i]), i)):
        augment(fi_local, set())
    matched = [(int(f_local), int(r_local)) for r_local, f_local in enumerate(owner) if f_local >= 0]
    matched.sort(key=lambda pair: pair[0])
    f_local = np.asarray([pair[0] for pair in matched], dtype=int)
    r_local = np.asarray([pair[1] for pair in matched], dtype=int)
    if len(f_local) == 0:
        raise ValueError("no one-to-one forecast/reference rows match within tol=%s" % tol_active.tolist())
    fi, ri = np.where(fm)[0][f_local], np.where(rm)[0][r_local]
    metrics = {}
    for var in variables:
        if var == "wind_speed":
            fv = np.hypot(forecast.u[fi], forecast.v[fi])
            rv = np.hypot(reference.u[ri], reference.v[ri])
        else:
            fv, rv = getattr(forecast, var)[fi], getattr(reference, var)[ri]
        metrics[var] = error_metrics(fv, rv)
    du, dv = forecast.u[fi] - reference.u[ri], forecast.v[fi] - reference.v[ri]
    sp_f = np.hypot(forecast.u[fi], forecast.v[fi])
    sp_r = np.hypot(reference.u[ri], reference.v[ri])
    calm = (sp_f >= min_speed) & (sp_r >= min_speed)
    dir_f = (np.rad2deg(np.arctan2(forecast.u[fi], forecast.v[fi])) + 180.0) % 360.0
    dir_r = (np.rad2deg(np.arctan2(reference.u[ri], reference.v[ri])) + 180.0) % 360.0
    dir_mae = dir_bias = rlen = np.nan
    if np.any(calm):
        err = direction_error_deg(dir_f[calm], dir_r[calm])
        dir_mae, dir_bias = float(np.mean(np.abs(err))), float(np.mean(err))
        rlen = circular_mean_resultant_length(err)
    by_lead = []
    prov = forecast.provenance
    init = getattr(prov, "initialization_time", None) if prov is not None else None
    if init and getattr(prov, "time_reference", "") == UNIX_EPOCH and \
            not np.any(np.isnan(forecast.time[fi])):
        lead_h = (forecast.time[fi] - _iso_to_epoch(init)) / 3600.0
        binned = np.round(lead_h / lead_bin_h) * lead_bin_h
        for b in np.unique(binned):
            m = np.isclose(binned, b)
            dd = direction_error_deg(dir_f[m & calm], dir_r[m & calm]) if np.any(m & calm) else np.array([])
            by_lead.append({"lead_time_h": float(b), "n": int(m.sum()),
                            "u_bias": float(du[m].mean()), "v_bias": float(dv[m].mean()),
                            "u_rmse": float(np.sqrt(np.mean(du[m] ** 2))),
                            "v_rmse": float(np.sqrt(np.mean(dv[m] ** 2))),
                            "vector_rmse": float(np.sqrt(np.mean(du[m] ** 2 + dv[m] ** 2))),
                            "direction_mae_deg": float(np.mean(np.abs(dd))) if len(dd) else np.nan})
        note = "grouped by lead time from initialisation %s (bins of %g h)" % (init, lead_bin_h)
    else:
        note = "no initialisation time declared (or no calendar): error versus lead time not available"
    rp = reference.provenance
    note += ("; reference = %s (%s): a reanalysis or observation is itself "
             "uncertain, the numbers are differences against that reference"
             % (getattr(rp, "dataset_name", "unknown"), getattr(rp, "data_kind", "unknown")))
    return ForecastVerification(
        variable_metrics=metrics, vector_rmse_ms=float(np.sqrt(np.mean(du ** 2 + dv ** 2))),
        u_bias_ms=float(du.mean()), v_bias_ms=float(dv.mean()), n_pairs=int(len(fi)),
        n_unmatched_forecast=int(len(F) - len(fi)),
        n_unmatched_reference=int(len(R) - len(np.unique(r_local))),
        direction_mae_deg=dir_mae, direction_bias_deg=dir_bias,
        direction_resultant_length=rlen, n_direction_pairs=int(np.sum(calm)),
        min_speed_ms=float(min_speed), by_lead_time=by_lead,
        initialization_time=init, note=note)


# ----------------------------------------------------------------
# Credential / secret hygiene (Part III)
# ----------------------------------------------------------------
def _pat(*parts):
    return re.compile("".join(parts), re.IGNORECASE)


SECRET_PATTERNS = [
    ("private-key-block", _pat(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----")),
    ("aws-access-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("uuid-style-key", _pat(r"key\s*[:=]\s*[\"']?"
                            r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")),
    ("key-assignment", _pat(r"(?:api|access|auth|secret|private|token|cdsapi)[_-]?key"
                            r"\s*[:=]\s*[\"']?[A-Za-z0-9_/+-]{12,}")),
    ("bearer-token", _pat(r"authorization\s*:\s*bearer\s+[A-Za-z0-9._~+/=-]{8,}")),
    ("password-assignment", _pat(r"\bpassw(?:or)?d\s*[:=]\s*[\"']?[^\s\"']{4,}")),
    ("client-secret", _pat(r"\bclient_?secret\s*[:=]\s*[\"']?[^\s\"']{8,}")),
]
_TEXT_EXT = (".py", ".md", ".txt", ".json", ".toml", ".cfg", ".ini", ".yml",
             ".yaml", ".sh", ".tex", ".cff", ".csv", ".env", ".rst")
_SECRET_FILE_RULES = (".cdsapirc", ".env", ".netrc", ".pem", ".p12", ".key",
                      "id_rsa", "id_ed25519", "id_ecdsa", "credentials", "secret")


def scan_for_credentials(root: str, skip_dirs=("__pycache__", ".git", "build", "dist")) -> List[dict]:
    """Scan a directory tree for hard-coded credentials / secret tokens.

    Returns a list of findings ``{file, line, kind, excerpt}`` (excerpt
    truncated); an empty list means nothing suspicious was found.  The test
    suite runs this over the package; the repository must stay empty."""
    found = []
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in skip_dirs]
        for fn in fns:
            low = fn.lower()
            if any(s in low for s in _SECRET_FILE_RULES):
                found.append({"file": os.path.relpath(os.path.join(dp, fn), root),
                              "line": 0, "kind": "suspicious-filename", "excerpt": fn})
            if not low.endswith(_TEXT_EXT):
                continue
            p = os.path.join(dp, fn)
            try:
                with open(p, "r", encoding="utf-8", errors="replace") as fh:
                    for i, line in enumerate(fh, 1):
                        for kind, rx in SECRET_PATTERNS:
                            m = rx.search(line)
                            if m:
                                found.append({"file": os.path.relpath(p, root), "line": i,
                                              "kind": kind, "excerpt": line.strip()[:80]})
            except OSError:
                continue
    return found


__all__ = [
    "UNIT_CONVENTIONS", "DEFAULT_SCALES", "UnitError", "ExtrapolationWarning",
    "convert_units", "parse_time", "isa_temperature", "isa_pressure",
    "pressure_to_altitude", "levels_to_altitude", "meteorological_to_vector",
    "vector_to_meteorological", "direction_error_deg",
    "circular_mean_resultant_length", "Provenance", "EnvDataRecord",
    "EnvModelClass", "ENV_MODEL_CLASSES", "classify_environment",
    "EnvDataEnvironment", "error_metrics", "ForecastVerification",
    "verify_forecast", "scan_for_credentials",
]
