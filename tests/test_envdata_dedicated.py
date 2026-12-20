# -*- coding: utf-8 -*-
"""Dedicated envdata tests (audit Part III, v2.4).

Covers what test_v24_modules.py does NOT: NetCDF3 round-trip through
scipy.io, unit-conversion edge cases, ISA/hypsometric inversion, time
parsing, the EnvDataEnvironment adapter contract, verify_forecast
including the circular direction metric, missing-data behaviour,
to_netcdf export, provenance hashing, and the credential scanner.  Every
fixture is synthetic and written by the test itself.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aeroendure.envdata import (
    EnvDataRecord, Provenance, ExtrapolationWarning, UnitError,
    convert_units, parse_time, isa_temperature, isa_pressure,
    pressure_to_altitude, levels_to_altitude,
    meteorological_to_vector, vector_to_meteorological,
    direction_error_deg, circular_mean_resultant_length,
    EnvDataEnvironment, verify_forecast, error_metrics,
    scan_for_credentials,
)

LAT, LON = 39.9, 116.4


# ---------------------------------------------------------------- helpers
def _grid_df(t=(0.0, 3600.0), lon_off=(0.0, 1.0), z=(100.0, 500.0)):
    """Complete tensor grid around the site.

    ``lon_off`` is in DEGREES east of LON and ``u`` is written directly in
    terms of it: u = 5 + lon_off + 0.01 z, so the multilinear arithmetic is
    exact in the record's native axes (time s, lat deg, lon deg, alt m).
    """
    rows = []
    for ti in t:
        for lo in lon_off:
            for zi in z:
                rows.append({"time": ti, "lat": LAT, "lon": LON + lo,
                             "alt": zi, "u": 5.0 + lo + 0.01 * zi,
                             "v": 1.0, "w": 0.0})
    return pd.DataFrame(rows)


def _grid_csv(path):
    p = str(path)
    _grid_df().to_csv(p, index=False)
    return p


def _profile_df():
    """Two levels x 3 times at one site."""
    rows = []
    for t in (0.0, 600.0, 1200.0):
        rows.append({"time": t, "lat": LAT, "lon": LON, "alt": 100.0,
                     "u": 3.0, "v": 0.0, "w": 0.0})
        rows.append({"time": t, "lat": LAT, "lon": LON, "alt": 500.0,
                     "u": 7.0, "v": 2.0, "w": 0.0})
    return pd.DataFrame(rows)


# ======================================================= unit conversion
class TestConvertUnits:
    def test_ms_passthrough(self):
        arr, note = convert_units(np.array([10.0, 20.0]), "m/s", "speed")
        assert arr[0] == 10.0 and "m/s" in note

    def test_knots_to_ms(self):
        arr, note = convert_units(np.array([10.0]), "knots", "speed")
        assert arr[0] == pytest.approx(10.0 * 0.514444, rel=1e-4)
        assert "x" in note                      # factor recorded

    def test_hpa_and_degc(self):
        arr, _ = convert_units(np.array([850.0]), "hPa", "pressure")
        assert arr[0] == pytest.approx(85000.0)
        arr, _ = convert_units(np.array([0.0]), "degC", "temperature")
        assert arr[0] == pytest.approx(273.15)

    def test_numeric_factor_is_explicit(self):
        arr, note = convert_units(np.array([3.0]), 10.0, "speed")
        assert arr[0] == pytest.approx(30.0)

    def test_unknown_unit_raises(self):
        with pytest.raises(UnitError):
            convert_units(np.array([1.0]), "furlongs", "speed")


# ======================================================= ISA / hypsometry
class TestIsaHypsometric:
    def test_sea_level_values(self):
        assert isa_pressure(0.0) == pytest.approx(101325.0, rel=1e-6)
        assert isa_temperature(0.0) == pytest.approx(288.15, rel=1e-6)

    def test_lapse_rate(self):
        assert isa_temperature(1000.0) == pytest.approx(288.15 - 6.5, rel=1e-6)

    def test_pressure_to_altitude_inverts_isa(self):
        for h in (0.0, 500.0, 1500.0, 5000.0):
            assert pressure_to_altitude(isa_pressure(h)) == \
                pytest.approx(h, abs=0.5)

    def test_levels_to_altitude_anchored(self):
        p = np.array([100000.0, 95000.0, 90000.0])
        z = levels_to_altitude(p, anchor_altitude_m=250.0)
        assert z[0] == pytest.approx(250.0, abs=1.5)
        assert np.all(np.diff(z) > 0)


# ======================================================= time parsing
class TestParseTime:
    def test_iso_strings(self):
        t, note = parse_time(["2026-12-18T00:00:00", "2026-12-18T01:00:00"])
        assert t[1] - t[0] == pytest.approx(3600.0) and "ISO" in note

    def test_numeric_hours(self):
        t, note = parse_time([0.0, 1.5], units="hours")
        assert t[1] == pytest.approx(5400.0) and "hour" in note.lower()

    def test_epoch_seconds_passthrough(self):
        t, note = parse_time([0.0, 60.0], units="s")
        assert t[1] == 60.0 and "second" in note.lower()


# ======================================================= NetCDF3 I/O
class TestNetcdfRoundTrip:
    def test_write_read_round_trip(self, tmp_path):
        # to_netcdf writes a flattened point table (one 'point' dimension).
        # The NetCDF reader targets multi-axis reanalysis grids, and a single
        # 'point' dimension cannot be classified as a 4-axis grid - so the
        # honest contract is: export for archival/sharing, read back via CSV.
        src = _grid_csv(tmp_path / "grid.csv")
        rec = EnvDataRecord.from_csv(src)
        out = tmp_path / "grid.nc"
        rec.to_netcdf(str(out))
        assert out.read_bytes()[:3] == b"CDF"          # NetCDF3 classic
        import scipy.io as sio
        with sio.netcdf_file(str(out), "r", mmap=False) as nc:
            names = sorted(n for n in nc.variables)
            assert {"time", "lat", "lon", "alt", "u", "v"} <= set(names)
            u = nc.variables["u"][:]
            assert len(u) == len(rec.time)
            assert float(u.min()) == pytest.approx(
                float(np.nanmin(rec.u)), rel=1e-9)

    def test_grid_netcdf_read_with_var_map(self, tmp_path):
        # a 4-axis NetCDF3 grid read via from_netcdf: build a tiny grid with
        # dims (time, lat, lon, lev) and variable u(time, lat, lon, lev)
        import scipy.io as sio
        p = str(tmp_path / "grid.nc")
        t_ax = np.array([0.0, 3600.0])
        lat_ax = np.array([LAT])
        lon_ax = np.array([LON, LON + 1.0])
        lev_ax = np.array([100.0, 500.0])
        U = np.empty((2, 1, 2, 2))
        for i, t in enumerate(t_ax):
            for j, lo in enumerate(lon_ax):
                for k, z in enumerate(lev_ax):
                    U[i, 0, j, k] = 5.0 + (lo - LON) + 0.01 * z
        with sio.netcdf_file(p, "w", version=1) as nc:
            nc.createDimension("time", 2)
            nc.createDimension("latitude", 1)
            nc.createDimension("longitude", 2)
            nc.createDimension("level", 2)
            for name, ax, unit in (("time", t_ax, "s"),
                                    ("latitude", lat_ax, "degrees_north"),
                                    ("longitude", lon_ax, "degrees_east"),
                                    ("level", lev_ax, "m")):
                var = nc.createVariable(name, "d", (name,))
                var[:] = ax
                var.units = unit
            u = nc.createVariable("u", "d",
                                  ("time", "latitude", "longitude", "level"))
            u[:] = U
            u.units = "m/s"
            v = nc.createVariable("v", "d",
                                  ("time", "latitude", "longitude", "level"))
            v[:] = np.zeros_like(U) + 1.0
            v.units = "m/s"
        rec = EnvDataRecord.from_netcdf(p, assume_si=True)
        r = rec.interp((1800.0, LAT, LON + 0.5, 300.0))
        assert r["values"]["u"] == pytest.approx(8.5, rel=1e-6)
        assert r["values"]["v"] == pytest.approx(1.0, rel=1e-9)

    def test_missing_file_is_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            EnvDataRecord.from_netcdf("no_such_file.nc")


# ======================================================= interpolation
class TestInterpolationMethods:
    def test_idw_matches_at_sample(self, tmp_path):
        rec = EnvDataRecord.from_csv(_grid_csv(tmp_path / "g.csv"))
        r = rec.interp((0.0, LAT, LON, 100.0), method="idw")
        assert r["values"]["u"] == pytest.approx(5.0 + 0.01 * 100.0, rel=1e-6)

    def test_multilinear_midpoint(self, tmp_path):
        rec = EnvDataRecord.from_csv(_grid_csv(tmp_path / "g.csv"))
        # midway on every axis: t=1800, lon +0.5 deg, z=300 m
        # u = 5 + 0.5 + 0.01*300 = 8.5 exactly
        r = rec.interp((1800.0, LAT, LON + 0.5, 300.0))
        assert r["values"]["u"] == pytest.approx(8.5, rel=1e-6)

    def test_time_only_interpolation(self, tmp_path):
        p = str(tmp_path / "p.csv")
        _profile_df().to_csv(p, index=False)
        rec = EnvDataRecord.from_csv(p)
        packed, extrapolated, note = rec.interp_time((300.0, LAT, LON, 500.0))
        assert packed[0] == pytest.approx(7.0, rel=1e-6)

    def test_vertical_interpolation(self, tmp_path):
        p = str(tmp_path / "p.csv")
        _profile_df().to_csv(p, index=False)
        rec = EnvDataRecord.from_csv(p)
        packed, extrapolated, note = rec.interp_vertical((600.0, LAT, LON, 300.0))
        assert packed[0] == pytest.approx(5.0, rel=1e-6)

    def test_outside_domain_warns_and_counts(self, tmp_path):
        rec = EnvDataRecord.from_csv(_grid_csv(tmp_path / "g.csv"))
        with pytest.warns(ExtrapolationWarning):
            r = rec.interp((7200.0, LAT, LON, 100.0))
        assert r["extrapolated"] in (1, True)

    def test_method_validation(self, tmp_path):
        rec = EnvDataRecord.from_csv(_grid_csv(tmp_path / "g.csv"))
        with pytest.raises(ValueError):
            rec.interp((0.0, LAT, LON, 100.0), method="cubic")


# ======================================================= adapter
class TestEnvDataEnvironmentAdapter:
    def _env(self, tmp_path):
        rec = EnvDataRecord.from_csv(_grid_csv(tmp_path / "g.csv"))
        return EnvDataEnvironment(rec, time_offset_s=0.0)

    def test_update_state_contract(self, tmp_path):
        env = self._env(tmp_path)
        st = env.update_state(1800.0, np.array([500.0, 0.0, 300.0]))
        assert set(st) >= {"wind_vec", "air_density"}
        assert st["wind_vec"].shape == (3,)
        assert st["wind_vec"][1] == pytest.approx(1.0, rel=1e-6)

    def test_temperature_from_isa_when_missing(self, tmp_path):
        env = self._env(tmp_path)
        st = env.update_state(0.0, np.array([0.0, 0.0, 100.0]))
        assert st["temperature"] == pytest.approx(isa_temperature(100.0),
                                                 rel=1e-6)

    def test_query_bookkeeping(self, tmp_path):
        env = self._env(tmp_path)
        env.update_state(1800.0, np.array([500.0, 0.0, 300.0]))
        env.update_state(1800.0, np.array([500.0, 0.0, 300.0]))
        assert env.n_queries == 2
        assert env.last_query is not None


# ======================================================= verification
class TestVerifyForecast:
    def _pair(self, tmp_path, bias=0.0, dir_offset=0.0):
        base = _grid_df(t=(0.0, 3600.0), lon_off=(0.0,), z=(100.0, 500.0))
        fdf = base.copy()
        fdf["u"] = fdf["u"] + bias
        ang = np.radians(dir_offset)
        rdf = base.copy()
        rdf["u"] = base["u"] * np.cos(ang) - base["v"] * np.sin(ang)
        rdf["v"] = base["u"] * np.sin(ang) + base["v"] * np.cos(ang)
        f = str(tmp_path / "f.csv"); r = str(tmp_path / "r.csv")
        fdf.to_csv(f, index=False)
        rdf.to_csv(r, index=False)
        return EnvDataRecord.from_csv(f), EnvDataRecord.from_csv(r)

    def test_perfect_forecast_zero_error(self, tmp_path):
        f, r = self._pair(tmp_path)
        rep = verify_forecast(f, r)
        assert rep.n_pairs == 4
        assert rep.vector_rmse_ms == pytest.approx(0.0, abs=1e-9)
        assert rep.u_bias_ms == pytest.approx(0.0, abs=1e-9)
        assert rep.direction_mae_deg == pytest.approx(0.0, abs=1e-9)

    def test_biased_forecast_reports_bias(self, tmp_path):
        f, r = self._pair(tmp_path, bias=2.0)
        rep = verify_forecast(f, r)
        assert rep.u_bias_ms == pytest.approx(2.0, rel=1e-6)

    def test_direction_error_is_circular(self, tmp_path):
        # a 180-degree offset must report 180, not wrap to 0
        f, r = self._pair(tmp_path, dir_offset=180.0)
        rep = verify_forecast(f, r)
        assert rep.direction_mae_deg == pytest.approx(180.0, abs=1e-6)
        assert rep.direction_resultant_length == pytest.approx(1.0, abs=1e-6)

    def test_direction_error_deg_helper(self):
        assert direction_error_deg(10.0, 370.0) == pytest.approx(0.0, abs=1e-9)
        assert abs(direction_error_deg(0.0, 180.0)) == pytest.approx(180.0,
                                                                    abs=1e-9)
        assert abs(direction_error_deg(359.0, 1.0)) == pytest.approx(2.0,
                                                                    abs=1e-9)

    def test_resultant_length_detects_alignment(self):
        assert circular_mean_resultant_length([0.0, 2.0, 5.0, 359.0]) > 0.99
        assert circular_mean_resultant_length([0.0, 90.0, 180.0, 270.0]) < 0.01

    def test_unpaired_rows_counted_not_dropped(self, tmp_path):
        f, r = self._pair(tmp_path)
        # drop two reference rows -> those forecast rows are unpaired
        rdf = _grid_df(t=(0.0,), lon_off=(0.0,), z=(500.0,))
        r2 = str(tmp_path / "r2.csv")
        rdf.to_csv(r2, index=False)
        rep = verify_forecast(f, EnvDataRecord.from_csv(r2))
        assert rep.n_pairs >= 1
        assert rep.n_unmatched_reference == 0
        assert rep.n_unmatched_forecast >= 1


# ======================================================= credentials
class TestCredentialScanner:
    def test_finds_planted_key(self, tmp_path):
        root = tmp_path / "data"
        root.mkdir()
        (root / "era5.py").write_text(
            "API_KEY = '0123456789abcdef0123456789abcdef'  # AE-TEST-PLANT\n")
        hits = scan_for_credentials(str(tmp_path))
        assert len(hits) >= 1
        joined = " ".join(str(h) for h in hits)
        assert "era5.py" in joined

    def test_clean_tree_no_hits(self, tmp_path):
        (tmp_path / "clean.csv").write_text("t,x,y,z,u,v,w\n0,1,2,3,4,5,6\n")
        assert scan_for_credentials(str(tmp_path)) == []


# ======================================================= provenance
class TestProvenanceRound:
    def test_from_file_records_sha256(self, tmp_path):
        import hashlib
        p = tmp_path / "p.csv"
        p.write_text("time,lat,lon,alt,u,v\n0,39.9,116.4,100,5,1\n")
        prov = Provenance.from_file(str(p))
        assert prov.file_sha256 == hashlib.sha256(p.read_bytes()).hexdigest()

    def test_to_dict_and_copy(self, tmp_path):
        p = tmp_path / "p.csv"
        p.write_text("time,lat,lon,alt,u,v\n0,39.9,116.4,100,5,1\n")
        prov = Provenance.from_file(str(p))
        d = prov.to_dict()
        assert "file_sha256" in d
        c = prov.copy(dataset_name="other")
        assert c.dataset_name == "other"

    def test_unknown_field_rejected(self, tmp_path):
        p = tmp_path / "p.csv"
        p.write_text("time,lat,lon,alt,u,v\n0,39.9,116.4,100,5,1\n")
        with pytest.raises(TypeError):
            Provenance.from_file(str(p), no_such_field=1)


def test_automatic_interpolation_chooses_method_from_dataset_structure():
    # Full tensor grid with a fixed latitude must still use multilinear on
    # the genuinely varying time/longitude/altitude dimensions.
    def as_record(df):
        n = len(df)
        return EnvDataRecord(
            time=df["time"].to_numpy(dtype=float),
            lat=df["lat"].to_numpy(dtype=float),
            lon=df["lon"].to_numpy(dtype=float),
            alt=df["alt"].to_numpy(dtype=float),
            u=df["u"].to_numpy(dtype=float),
            v=df["v"].to_numpy(dtype=float),
            w=df["w"].to_numpy(dtype=float),
            temperature=df["temperature"].to_numpy(dtype=float)
                if "temperature" in df else np.full(n, np.nan),
            pressure=df["pressure"].to_numpy(dtype=float)
                if "pressure" in df else np.full(n, np.nan),
        )

    rec = as_record(_grid_df())
    method, reason = rec.recommend_interpolation()
    assert method == "multilinear"
    assert "time, lon, alt" in reason
    env = EnvDataEnvironment(rec, method="auto")
    assert env.method == "multilinear"
    assert env.requested_method == "auto"

    # A true point time series is more naturally handled along its time axis.
    rows = pd.DataFrame({
        "time": [0.0, 600.0, 1200.0],
        "lat": [LAT] * 3, "lon": [LON] * 3, "alt": [100.0] * 3,
        "u": [2.0, 4.0, 6.0], "v": [1.0, 1.0, 1.0],
        "w": [0.0, 0.0, 0.0],
    })
    point_series = as_record(rows)
    method, reason = point_series.recommend_interpolation()
    assert method == "time"
    assert "time series" in reason
    point_env = EnvDataEnvironment(point_series, method="auto")
    state = point_env.update_state(300.0, (0.0, 0.0, 100.0))
    assert state["wind_vec"][0] == pytest.approx(3.0)


def test_multilinear_squeezes_singleton_axes_without_losing_interpolation():
    df = _profile_df()
    rec = EnvDataRecord(
        time=df["time"].to_numpy(dtype=float),
        lat=df["lat"].to_numpy(dtype=float),
        lon=df["lon"].to_numpy(dtype=float),
        alt=df["alt"].to_numpy(dtype=float),
        u=df["u"].to_numpy(dtype=float), v=df["v"].to_numpy(dtype=float),
        w=df["w"].to_numpy(dtype=float),
        temperature=np.full(len(df), np.nan), pressure=np.full(len(df), np.nan),
    )
    result = rec.interp((600.0, LAT, LON, 300.0), method="multilinear")
    # The original grid has constant latitude and longitude. Linear RGI must
    # operate only on the genuinely varying time/altitude axes.
    assert result["values"]["u"] == pytest.approx(5.0)
    assert result["values"]["v"] == pytest.approx(1.0)
    assert not result["extrapolated"]
