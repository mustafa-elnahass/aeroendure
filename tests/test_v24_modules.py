"""Tests for the v2.4 environmental-data, visualization and algorithm
laboratory modules (Parts III–V and VIII of the mandate)."""
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from aeroendure.envdata import (EnvDataRecord, Provenance,
                                meteorological_to_vector,
                                vector_to_meteorological,
                                ENV_MODEL_CLASSES, classify_environment)
from aeroendure import visualization as V
from aeroendure import algolab


# ============================ envdata ============================
class TestMeteorologicalConversion:
    def test_from_west_blows_east(self):
        u, v = meteorological_to_vector(10.0, 270.0)
        assert u == pytest.approx(10.0)
        assert v == pytest.approx(0.0, abs=1e-12)

    def test_from_north_blows_south(self):
        u, v = meteorological_to_vector(5.0, 0.0)
        assert u == pytest.approx(0.0, abs=1e-12)
        assert v == pytest.approx(-5.0)

    def test_round_trip(self):
        for speed, direction in ((10.0, 270.0), (7.3, 45.0), (5.5, 123.0)):
            s2, d2 = vector_to_meteorological(
                *meteorological_to_vector(speed, direction))
            assert s2 == pytest.approx(speed, abs=1e-12)
            dd = (d2 - direction) % 360.0
            assert min(dd, 360 - dd) == pytest.approx(0.0, abs=1e-9)

    def test_to_convention(self):
        # 'to' convention: vector points toward the given direction
        u, v = meteorological_to_vector(10.0, 90.0, convention="to")
        assert u == pytest.approx(10.0)
        assert v == pytest.approx(0.0, abs=1e-12)


class TestProvenance:
    def test_file_hash_recorded(self, tmp_path):
        p = tmp_path / "d.csv"
        p.write_text("time,lat,lon,alt,u,v\n0,1,2,3,4,5\n")
        prov = Provenance.from_file(str(p), source_organisation="test-org",
                                    dataset_name="test-ds",
                                    data_kind="synthetic")
        assert len(prov.file_sha256) == 64
        assert prov.source_organisation == "test-org"
        d = prov.to_dict()
        assert d["file_sha256"] == prov.file_sha256
        assert d["data_kind"] == "synthetic"


class TestEnvDataRecord:
    @staticmethod
    def _write_grid(tmp_path):
        rows = []
        for t in (0.0, 10.0):
            for alt in (100.0, 200.0):
                rows.append(dict(time=t, lat=39.9, lon=116.4, alt=alt,
                                 u=1.0 + 0.01 * alt + 0.1 * t,
                                 v=0.5, temperature=288.0, pressure=1e5))
        p = tmp_path / "wind.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        return str(p)

    def test_csv_load_and_units(self, tmp_path):
        rec = EnvDataRecord.from_csv(self._write_grid(tmp_path))
        assert len(rec.time) == 4
        assert np.all(np.isnan(rec.w))          # vertical wind not invented
        assert rec.provenance is not None

    def test_multilinear_exact_on_grid(self, tmp_path):
        rec = EnvDataRecord.from_csv(self._write_grid(tmp_path))
        vals, ex, note = rec.interp_multilinear(np.array([10.0, 39.9, 116.4, 200.0]))
        assert vals[0] == pytest.approx(1.0 + 2.0 + 1.0)
        assert ex is False
        assert note == "multilinear"

    def test_multilinear_midpoint(self, tmp_path):
        rec = EnvDataRecord.from_csv(self._write_grid(tmp_path))
        vals, ex, _ = rec.interp_multilinear(np.array([5.0, 39.9, 116.4, 150.0]))
        # t mid + alt mid: u = 1 + 1.5 + 0.5 = 3.0
        assert vals[0] == pytest.approx(3.0)

    def test_extrapolation_flagged(self, tmp_path):
        rec = EnvDataRecord.from_csv(self._write_grid(tmp_path))
        _, ex, _ = rec.interp_multilinear(np.array([99.0, 39.9, 116.4, 150.0]))
        assert ex is True

    def test_nearest_lookup(self, tmp_path):
        rec = EnvDataRecord.from_csv(self._write_grid(tmp_path))
        vals, ex = rec.interp_nearest(np.array([0.0, 39.9, 116.4, 100.0]))
        assert vals[0] == pytest.approx(2.0)

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            EnvDataRecord(time=np.zeros(3), lat=np.zeros(4), lon=np.zeros(3),
                          alt=np.zeros(3), u=np.zeros(3), v=np.zeros(3),
                          w=np.zeros(3), temperature=np.zeros(3),
                          pressure=np.zeros(3))

    def test_meteorological_csv_conversion(self, tmp_path):
        rows = [dict(time=0, lat=39.9, lon=116.4, alt=100, speed=10.0,
                     dir_deg=270.0)]
        p = tmp_path / "met.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        rec = EnvDataRecord.from_csv(str(p), wind_from_meteorological=True)
        assert rec.u[0] == pytest.approx(10.0)
        assert rec.v[0] == pytest.approx(0.0, abs=1e-12)
        assert any("meteorological" in t for t in rec.provenance.transformations)


class TestEnvClassification:
    def test_registry_covers_nine_classes(self):
        assert len(ENV_MODEL_CLASSES) == 9
        for spec in ENV_MODEL_CLASSES.values():
            assert spec.description and spec.validity_limits \
                and spec.implemented_by

    def test_classify_objects(self):
        from aeroendure.environment import (BaseEnvironment,
                                            WindyEnvironment,
                                            TurbulentEnvironment)
        assert classify_environment(BaseEnvironment())[0] == "standard_atmosphere"
        assert classify_environment(WindyEnvironment())[0] == "surface_log_profile"
        key, note = classify_environment(TurbulentEnvironment(turbulence_model="Dryden"))
        assert key == "stochastic_turbulence" and "Dryden" in note

    def test_netcdf_degrades_explicitly(self, tmp_path):
        # v2.4: NetCDF3 is read through scipy; NetCDF4/HDF5 and GRIB files are
        # refused with a message naming the optional library; a missing file is
        # an error.
        with pytest.raises(FileNotFoundError):
            EnvDataRecord.from_netcdf("whatever.nc")
        h5 = tmp_path / "a.nc"
        h5.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\0" * 8)
        with pytest.raises(RuntimeError, match="xarray"):
            EnvDataRecord.from_netcdf(str(h5))
        gr = tmp_path / "b.grb"
        gr.write_bytes(b"GRIB" + b"\0" * 8)
        with pytest.raises(RuntimeError, match="eccodes"):
            EnvDataRecord.from_netcdf(str(gr))


# ============================ visualization ============================
class TestVisualizationOutputs:
    @staticmethod
    def _tmp():
        return os.path.join(tempfile.mkdtemp(), "fig.png")

    def test_speed_contour(self):
        lat = np.linspace(39.8, 40.0, 20); lon = np.linspace(116.3, 116.5, 20)
        lat, lon = np.meshgrid(lat, lon)
        out = V.plot_speed_contour(lat.ravel(), lon.ravel(),
                                   np.hypot(2, lat.ravel() * 0), self._tmp(),
                                   level_alt=500, source="synthetic")
        assert os.path.exists(out) and os.path.getsize(out) > 4000

    def test_quiver_and_barbs(self):
        lat = np.linspace(39.8, 40.0, 12); lon = np.linspace(116.3, 116.5, 12)
        lat, lon = np.meshgrid(lat, lon)
        V.plot_wind_quiver(lat.ravel(), lon.ravel(), np.full(lat.size, 3.0),
                           np.full(lat.size, 1.0), self._tmp(), source="synthetic")
        V.plot_wind_barbs(lat.ravel(), lon.ravel(), np.full(lat.size, 3.0),
                          np.full(lat.size, 1.0), self._tmp().replace('.png', '_b.png'),
                          source="synthetic")
        assert True

    def test_profile_and_time_height(self):
        V.plot_profile(np.array([50, 200, 500]), np.array([5, 9, 12]),
                       self._tmp(), quantity="wind speed", site="tower A")
        V.plot_time_height(np.arange(12), np.array([100, 300]),
                           np.random.default_rng(0).normal(10, 1, (2, 12)),
                           self._tmp().replace('.png', '_h.png'))
        assert True

    def test_autocorrelation_with_theory(self):
        rng = np.random.default_rng(2)
        tau = 2.0
        x = np.empty(2000)
        x[0] = 0.0
        for i in range(1, len(x)):
            x[i] = np.exp(-0.1 / tau) * x[i - 1] + \
                np.sqrt(1 - np.exp(-0.2 / tau)) * rng.normal()
        out = V.plot_autocorrelation(x, 0.1, self._tmp(), theory_tau=tau,
                                     label="OU process")
        assert os.path.exists(out)

    def test_energy_diagnostics_panels(self):
        from aeroendure.energy import LithiumBattery
        bat = LithiumBattery(V_nom=22.2, Q_nom_Ah=0.6)
        bat.soc_trajectory_from_power(np.full(30, 250.0), np.full(30, 60.0))
        out = V.plot_energy_diagnostics(bat.last_diagnostics, np.full(30, 60.0),
                                        self._tmp())
        assert os.path.getsize(out) > 8000

    def test_registry_gating(self):
        avail = V.available_plots(["lats", "lons", "u", "v", "speed"])
        assert "wind_speed_contour" in avail and "wind_quiver" in avail
        assert "drag_polar" not in avail      # no vehicle in session -> hidden
        avail2 = V.available_plots(["vehicle"])
        assert "drag_polar" in avail2 and "wind_quiver" not in avail2


# ============================ algolab ============================
class TestAlgorithmLab:
    def test_lbfgs_solves_sphere(self):
        r = algolab.run_benchmark("L-BFGS-B", "sphere")
        assert r.completed and r.converged
        assert r.f == pytest.approx(0.0, abs=1e-8)

    def test_slsqp_respects_disk_constraint(self):
        r = algolab.run_benchmark("SLSQP", "disk")
        assert r.feasible is True
        assert r.f == pytest.approx(-np.sqrt(2.0), abs=1e-5)

    def test_methods_without_nonlinear_constraint_support_are_rejected(self):
        for algo in ("L-BFGS-B", "Powell", "GeneticAlgorithm"):
            with pytest.raises(ValueError, match="does not enforce the nonlinear constraint"):
                algolab.run_benchmark(algo, "disk")

    def test_ga_completion_and_heuristic_convergence_are_separate(self):
        r = algolab.run_benchmark("GeneticAlgorithm", "sphere")
        assert r.completed is True
        assert isinstance(r.converged, bool)
        assert "heuristic plateau test" in r.message
        assert "global-optimum proof" in r.message

    def test_gp_bayesian_is_experimental(self):
        r = algolab.run_benchmark("GP-Bayesian (experimental)", "sphere")
        assert r.completed and not r.converged

    def test_matrix_runs_and_separates_flags(self):
        rows = algolab.summarize(algolab.run_matrix(
            algorithms=["L-BFGS-B", "SLSQP"],
            benchmarks=["sphere", "disk"]))
        assert len(rows) == 3                    # SLSQP skips unconstrained
        keys = {("completed", "converged", "feasible") for r in rows}
        assert all(("completed" in r and "converged" in r and "feasible" in r)
                   for r in rows)

    def test_study_categories_only_advertise_supported_studies(self):
        assert set(algolab.STUDY_CATEGORIES) == {
            "single_objective_continuous", "constrained_nonlinear",
            "multimodal_search"}
        # Multi-objective and related research directions remain documented
        # as unavailable rather than being presented as working controls.
        assert "NSGA-II" in algolab.UNIMPLEMENTED_STUDIES["multi_objective"]
