# -*- coding: utf-8 -*-
"""
AeroEndure solar position & day-cycle environment (v2)
======================================================
Dependency-free NOAA solar-position algorithm + Haurwitz clear-sky model,
wired into the pipeline through a standard environment class.

Why: the v1 solar model harvested PV from a constant irradiance field, so
"when" the mission flew did not matter. With SunEnvironment the mission's
start time, season and latitude set the irradiance profile along the path --
dawn-patrol vs midday vs winter missions now produce different endurance
(T5: how much endurance does m^2 of PV add across seasons at Beijing latitude?).

References
----------
* NOAA Global Monitoring Laboratory, *General Solar Position Calculations*.
* Haurwitz, B. (1945), *Insolation in Relation to Cloudiness and Cloud
  Density*, Journal of Meteorology, 2(3), 154--166.
  DOI: 10.1175/1520-0469(1945)002<0154:IIRTCA>2.0.CO;2.
* Erbs, Klein & Duffie (1982), hourly diffuse-fraction correlation,
  Solar Energy 28(4), 293--302. DOI: 10.1016/0038-092X(82)90302-4.
* Liu & Jordan (1960), isotropic-sky transposition foundations,
  Solar Energy 4(3), 1--19. DOI: 10.1016/0038-092X(60)90062-1.
"""
from datetime import datetime, timedelta

import numpy as np

# allow direct execution (python aeroendure/solar.py) as well as package import
import os as _os
import sys as _sys
if __package__ in (None, ""):
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from aeroendure.environment import WindyEnvironment, BaseEnvironment


# ----------------------------------------------------------------
# Pure functions (testable without the pipeline)
# ----------------------------------------------------------------
def solar_position(lat_deg: float, lon_deg: float, when: datetime,
                   utc_offset_hours: float = 0.0):
    """
    NOAA approximate solar position.
    `when` is the LOCAL wall-clock time; `utc_offset_hours` converts it to
    solar-relevant UTC (e.g. Beijing = +8).
    Returns (elevation_deg, azimuth_deg, cos_zenith).
    """
    lat_deg = float(lat_deg); lon_deg = float(lon_deg)
    utc_offset_hours = float(utc_offset_hours)
    if not np.isfinite(lat_deg) or not -90.0 <= lat_deg <= 90.0:
        raise ValueError("latitude must be finite and within [-90, 90] degrees")
    if not np.isfinite(lon_deg) or not -180.0 <= lon_deg <= 180.0:
        raise ValueError("longitude must be finite and within [-180, 180] degrees")
    if not np.isfinite(utc_offset_hours) or not -14.0 <= utc_offset_hours <= 14.0:
        raise ValueError("UTC offset must be finite and within [-14, 14] hours")
    if not isinstance(when, datetime):
        raise TypeError("when must be a datetime instance")
    lat = np.radians(lat_deg)
    # NOAA degrees-form: work from the LOCAL clock time; the UTC offset
    # enters through time_offset (NOT by converting the clock to UTC).
    day = when.timetuple().tm_yday
    hour = when.hour + when.minute / 60.0 + when.second / 3600.0

    days_in_year = 366.0 if (when.year % 4 == 0 and (when.year % 100 != 0 or when.year % 400 == 0)) else 365.0
    # NOAA General Solar Position Calculations: use 366 in leap years.
    # https://gml.noaa.gov/grad/solcalc/solareqns.PDF
    gamma = 2.0 * np.pi / days_in_year * (day - 1 + (hour - 12.0) / 24.0)
    # equation of time (minutes)
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(gamma)
                       - 0.032077 * np.sin(gamma)
                       - 0.014615 * np.cos(2 * gamma)
                       - 0.040849 * np.sin(2 * gamma))
    # declination (radians)
    decl = (0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
            - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
            - 0.002697 * np.cos(3 * gamma) + 0.00148 * np.sin(3 * gamma))
    # true solar time (minutes): local clock + eqtime + 4*lon - 60*utc_offset
    time_offset = eqtime + 4.0 * lon_deg - 60.0 * float(utc_offset_hours)
    tst = hour * 60.0 + time_offset
    ha = np.radians(tst / 4.0 - 180.0)          # hour angle
    cos_zen = (np.sin(lat) * np.sin(decl)
               + np.cos(lat) * np.cos(decl) * np.cos(ha))
    cos_zen = float(np.clip(cos_zen, -1.0, 1.0))
    zenith = np.arccos(cos_zen)
    elevation = 90.0 - np.degrees(zenith)
    # azimuth from north, clockwise:
    #   x_north = cos(lat) sin(decl) - sin(lat) cos(decl) cos(ha)
    #   cos(A) = x_north / |horizontal projection| = x_north / sin(zenith)
    x_north = (np.cos(lat) * np.sin(decl)
               - np.sin(lat) * np.cos(decl) * np.cos(ha))
    sin_zen = max(np.sin(zenith), 1e-9)
    cos_az = float(np.clip(x_north / sin_zen, -1.0, 1.0))
    azimuth = np.degrees(np.arccos(cos_az))
    if np.sin(ha) > 0:              # afternoon: sun in the west half
        azimuth = 360.0 - azimuth
    return float(elevation), float(azimuth), cos_zen


def clear_sky_irradiance(elevation_deg: float) -> float:
    """Haurwitz clear-sky GHI [W/m^2]; 0 below the horizon."""
    cos_zen = np.cos(np.radians(90.0 - elevation_deg))
    if cos_zen <= 0.01:
        return 0.0
    return float(1098.0 * cos_zen * np.exp(-0.057 / cos_zen))


def poa_irradiance(ghi, elevation_deg, sun_azimuth_deg, tilt_deg=0.0,
                   surface_azimuth_deg=180.0, albedo=0.2, day_of_year=172,
                   dni=None, dhi=None):
    """Reduced-order plane-of-array irradiance.

    If measured/source DNI and DHI are supplied, they are used directly and
    checked against GHI. Otherwise GHI is decomposed using the hourly Erbs
    diffuse-fraction correlation. POA uses isotropic-sky transposition
    (beam + sky diffuse + ground reflection). This is more defensible than a
    fixed direct-beam fraction, but is still below Perez/anisotropic sky
    models and does not model clouds. Measured irradiance components are
    preferred whenever a dataset supplies them.

    Reference: Erbs, S.G., Klein, S.A. & Duffie, J.A. (1982), Estimation of the
    diffuse radiation fraction for hourly, daily and monthly-average global
    radiation, Solar Energy 28(4), 293-302, DOI 10.1016/0038-092X(82)90302-4.
    Sandia PVPMC POA transposition guidance:
    https://pvpmc.sandia.gov/modeling-guide/1-weather-design-inputs/plane-of-array-poa-irradiance/
    """
    G = np.asarray(ghi, dtype=float)
    elev_deg = np.asarray(elevation_deg, dtype=float)
    az_deg = np.asarray(sun_azimuth_deg, dtype=float)
    doy = np.asarray(day_of_year, dtype=float)
    if np.any(~np.isfinite(G)) or np.any(G < 0.0):
        raise ValueError("GHI must be finite and non-negative")
    if np.any(~np.isfinite(elev_deg)) or np.any((elev_deg < -90.0) | (elev_deg > 90.0)):
        raise ValueError("solar elevation must be finite and within [-90, 90] degrees")
    if np.any(~np.isfinite(az_deg)) or np.any(~np.isfinite(doy)) or np.any((doy < 1) | (doy > 366)):
        raise ValueError("solar azimuth must be finite and day_of_year must be within [1, 366]")
    if not np.isfinite(tilt_deg) or not 0.0 <= float(tilt_deg) <= 180.0:
        raise ValueError("panel tilt must be finite and within [0, 180] degrees")
    if not np.isfinite(surface_azimuth_deg) or not np.isfinite(albedo) or not 0.0 <= float(albedo) <= 1.0:
        raise ValueError("surface azimuth must be finite and albedo must be in [0, 1]")
    if (dni is None) != (dhi is None):
        raise ValueError("dni and dhi must either both be supplied or both be omitted")
    G, elev_deg, az_deg, doy = np.broadcast_arrays(G, elev_deg, az_deg, doy)
    elev = np.radians(elev_deg)
    az = np.radians(az_deg)
    tilt = np.radians(float(tilt_deg))
    surf = np.radians(float(surface_azimuth_deg))
    cosz = np.maximum(np.sin(elev), 0.0)

    if dni is None:
        g_sc = 1367.0
        g_on = g_sc * (1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0))
        g0h = g_on * cosz
        kt = np.divide(G, g0h, out=np.zeros_like(G), where=g0h > 1e-6)
        kt = np.clip(kt, 0.0, 1.5)
        kd = np.where(kt <= 0.22, 1.0 - 0.09 * kt,
             np.where(kt <= 0.80,
                0.9511 - 0.1604*kt + 4.388*kt**2 - 16.638*kt**3 + 12.336*kt**4,
                0.165))
        kd = np.clip(kd, 0.0, 1.0)
        # At low sun elevation the horizontal-to-normal conversion is
        # ill-conditioned. Below cos(zenith)=0.1, retain GHI as diffuse rather
        # than inventing an implausibly large DNI. Above that threshold, cap
        # DNI at extraterrestrial normal irradiance and assign the remaining
        # horizontal component to diffuse so DNI*cos(zenith)+DHI == GHI.
        stable_sun = cosz > 0.1
        diffuse = np.where(stable_sun, kd * G, G)
        direct = np.divide(np.maximum(G - diffuse, 0.0), cosz,
                           out=np.zeros_like(G), where=stable_sun)
        direct = np.minimum(direct, g_on)
        diffuse = np.maximum(G - direct * cosz, 0.0)
    else:
        direct, diffuse = np.broadcast_arrays(np.asarray(dni, dtype=float),
                                               np.asarray(dhi, dtype=float))
        direct, diffuse, G, elev, az, cosz = np.broadcast_arrays(
            direct, diffuse, G, elev, az, cosz)
        if (np.any(~np.isfinite(direct)) or np.any(~np.isfinite(diffuse)) or
                np.any(direct < 0.0) or np.any(diffuse < 0.0)):
            raise ValueError("DNI and DHI must be finite and non-negative")
        component_ghi = diffuse + direct * cosz
        tolerance = np.maximum(20.0, 0.10 * G)
        if np.any(np.abs(component_ghi - G) > tolerance):
            import warnings as _warnings
            _warnings.warn("supplied DNI/DHI do not reproduce GHI within 10% or 20 W/m²",
                           UserWarning, stacklevel=2)

    cos_inc = np.sin(elev)*np.cos(tilt) + np.cos(elev)*np.sin(tilt)*np.cos(az-surf)
    # Direct beam cannot illuminate a front-facing plane while the sun is
    # below the local horizon, even if a supplied dataset has non-zero
    # residual DNI values at night.
    beam = direct * np.maximum(cos_inc, 0.0) * (elev_deg > 0.0)
    sky = diffuse * (1.0 + np.cos(tilt)) / 2.0
    ground = G * float(albedo) * (1.0 - np.cos(tilt)) / 2.0
    return np.maximum(beam + sky + ground, 0.0)



def _diurnal_hydrostatic_state(altitude_m, surface_temperature_C,
                               scale_height_m=350.0, p0_Pa=101325.0):
    """Return a hydrostatically consistent ideal-gas state for a simple
    parameterized near-surface diurnal temperature anomaly.

    Temperature is ISA plus a surface anomaly decaying exponentially with
    geopotential height. Pressure follows dp/dH = -rho*g with rho=p/(R*T),
    integrated from standard sea-level pressure by 32-point Gauss-Legendre
    quadrature. This is a reduced-order thermal-boundary-layer model, not a
    meteorological forecast or an atmospheric-stability model.
    """
    h_geom = float(altitude_m)
    if not np.isfinite(h_geom) or h_geom < 0.0 or h_geom > 20000.0:
        raise ValueError("diurnal atmosphere altitude must be finite and in 0--20 km")
    if not np.isfinite(surface_temperature_C) or surface_temperature_C <= -273.15:
        raise ValueError("surface_temperature_C must be finite and above absolute zero")
    if not np.isfinite(scale_height_m) or scale_height_m <= 0.0:
        raise ValueError("scale_height_m must be finite and positive")
    if not np.isfinite(p0_Pa) or p0_Pa <= 0.0:
        raise ValueError("p0_Pa must be finite and positive")
    re = 6356766.0
    H = re * h_geom / (re + h_geom)
    R, g0 = 287.05287, 9.80665
    delta_surface = (float(surface_temperature_C) + 273.15) - 288.15

    def temperature_at_height(Hq):
        Hq = np.asarray(Hq, dtype=float)
        t_isa = np.where(Hq <= 11000.0, 288.15 - 0.0065 * Hq, 216.65)
        return t_isa + delta_surface * np.exp(-Hq / float(scale_height_m))

    if H == 0.0:
        pressure = float(p0_Pa)
    else:
        nodes, weights = np.polynomial.legendre.leggauss(32)
        # Split at the 11 km ISA layer boundary so quadrature integrates two
        # smooth temperature segments instead of crossing a lapse-rate kink.
        bounds = [0.0]
        if H > 11000.0:
            bounds.append(11000.0)
        bounds.append(H)
        integral = 0.0
        for lower, upper in zip(bounds[:-1], bounds[1:]):
            heights = 0.5 * (upper - lower) * nodes + 0.5 * (upper + lower)
            integral += 0.5 * (upper - lower) * float(
                np.sum(weights / temperature_at_height(heights)))
        pressure = float(p0_Pa) * np.exp(-g0 * integral / R)
    temperature = float(temperature_at_height(H))
    density = pressure / (R * temperature)
    return float(density), temperature, float(pressure)

def diurnal_temperature_C(elevation_deg: float, t_day_C: float = 30.0,
                          t_night_C: float = 18.0):
    """Simple air-temperature model: interpolate day/night by sun height."""
    frac = float(np.clip(elevation_deg / 60.0, 0.0, 1.0))
    return t_night_C + (t_day_C - t_night_C) * frac


# ----------------------------------------------------------------
# Pipeline environment class
# ----------------------------------------------------------------
class SunEnvironment(WindyEnvironment):
    """
    Wind + sun day-cycle environment: adds a physically consistent
    `irradiance` (and diurnal air temperature) to any windy/turbulent
    parent model. Feed it to SolarHybridSystem through the normal
    framework pipeline -- no other code changes needed.

    Parameters
    ----------
    lat, lon           : site coordinates (default: Beijing, BIT ~ 39.9N 116.4E)
    start_datetime     : mission start, LOCAL time, ISO string or datetime
    utc_offset_hours   : local UTC offset (Beijing +8)
    t_day_C, t_night_C : diurnal air-temperature model endpoints
    All WindyEnvironment/TurbulentEnvironment kwargs pass through.
    """
    def __init__(self, lat: float = 39.9069, lon: float = 116.4375,
                 start_datetime="2026-06-21 09:00:00", utc_offset_hours: float = 8.0,
                 t_day_C: float = 30.0, t_night_C: float = 18.0,
                 diurnal_scale_height_m: float = 350.0,
                 panel_tilt_deg: float = 0.0, panel_azimuth_deg: float = 180.0,
                 albedo: float = 0.2, **kwargs):
        super().__init__(**kwargs)
        self.lat = float(lat)
        self.lon = float(lon)
        if isinstance(start_datetime, str):
            self.start = datetime.fromisoformat(start_datetime)
        else:
            self.start = start_datetime
        self.utc_offset = float(utc_offset_hours)
        self.t_day_C = float(t_day_C)
        self.t_night_C = float(t_night_C)
        self.diurnal_scale_height_m = float(diurnal_scale_height_m)
        if not (np.isfinite(self.diurnal_scale_height_m) and self.diurnal_scale_height_m > 0.0):
            raise ValueError("diurnal_scale_height_m must be finite and positive")
        self.panel_tilt_deg = float(panel_tilt_deg)
        self.panel_azimuth_deg = float(panel_azimuth_deg)
        self.albedo = float(albedo)
        self.last_elevation = None

    def sun_elevation(self, t_seconds: float) -> float:
        """Sun elevation at mission-relative time t (s since start)."""
        when = self.start + timedelta(seconds=float(t_seconds))
        elev, _az, _cz = solar_position(self.lat, self.lon, when,
                                        self.utc_offset)
        return elev

    def update_state(self, t, position):
        state = super().update_state(t, position)      # wind + turbulence
        elev = self.sun_elevation(float(t))
        self.last_elevation = elev
        ghi = clear_sky_irradiance(elev)
        current_datetime = self.start + timedelta(seconds=float(t))
        _e, az, _cz = solar_position(self.lat, self.lon, current_datetime,
                                     self.utc_offset)
        state["ghi"] = ghi
        state["irradiance"] = float(poa_irradiance(
            ghi, elev, az, self.panel_tilt_deg, self.panel_azimuth_deg,
            self.albedo, current_datetime.timetuple().tm_yday))
        # Model a near-surface diurnal temperature anomaly as an exponential
        # perturbation to ISA. For default atmospheric pressure, integrate the
        # hydrostatic equation using that same temperature profile. This keeps
        # p, rho and T mutually consistent; the profile remains parameterized
        # and must not be mistaken for observed meteorology.
        z = float(np.asarray(position, dtype=float).reshape(-1)[2])
        t_surface_C = diurnal_temperature_C(elev, self.t_day_C, self.t_night_C)
        if self.temperature is None and self.pressure is None:
            rho, temp, pressure = _diurnal_hydrostatic_state(
                z, t_surface_C, self.diurnal_scale_height_m)
            state["temperature"] = temp
            state["pressure"] = pressure
            if self.air_density is None:
                state["air_density"] = rho
        else:
            # Respect explicit atmosphere overrides. When the caller supplies
            # pressure but not density, maintain the equation-of-state relation.
            _, t_isa, _ = BaseEnvironment.isa_1976(z)
            anomaly = (t_surface_C + 273.15 - 288.15) * np.exp(
                -max(z, 0.0) / self.diurnal_scale_height_m)
            if self.temperature is None:
                state["temperature"] = t_isa + anomaly
            pressure = float(state.get("pressure", np.nan))
            if self.air_density is None and np.isfinite(pressure) and pressure > 0.0 \
                    and np.isfinite(state["temperature"]) and state["temperature"] > 0.0:
                state["air_density"] = pressure / (287.05287 * state["temperature"])
        return state


# ----------------------------------------------------------------
# Self-test
# ----------------------------------------------------------------
if __name__ == "__main__":
    print("--- Testing Solar Module (v2) ---")
    # Beijing: summer solstice noon ~73 deg, winter solstice noon ~26 deg
    e_jun, _az, _ = solar_position(39.9069, 116.4375,
                                   datetime(2026, 6, 21, 12, 0), 8.0)
    e_dec, _az, _ = solar_position(39.9069, 116.4375,
                                   datetime(2026, 12, 21, 12, 0), 8.0)
    e_night, _az, _ = solar_position(39.9069, 116.4375,
                                     datetime(2026, 6, 21, 0, 0), 8.0)
    print(f"Beijing noon Jun 21 elevation: {e_jun:.1f} deg "
          f"-> GHI {clear_sky_irradiance(e_jun):.0f} W/m2")
    print(f"Beijing noon Dec 21 elevation: {e_dec:.1f} deg "
          f"-> GHI {clear_sky_irradiance(e_dec):.0f} W/m2")
    print(f"Beijing midnight elevation  : {e_night:.1f} deg")
    env = SunEnvironment(base_speed=4.0, seed=42)
    st = env.update_state(0.0, np.array([0.0, 0.0, 300.0]))
    print(f"SunEnvironment @ mission t=0: GHI {st['irradiance']:.0f} W/m2, "
          f"T {st['temperature'] - 273.15:.1f} C")
    print("OK")
