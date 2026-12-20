# Environmental Data Guide — AeroEndure v2.4

Importing real meteorological and forecast data into the AeroEndure pipeline,
without pretending it is something it is not.

## Why this module exists

The v2.3 `CustomEnvironment` "imported environmental data" with placeholder
interpolation. v2.4 gives that promise a real implementation
(`aeroendure.envdata`) and states its limits honestly:

| capability | v2.4 state |
| --- | --- |
| formats | CSV (point tables), NetCDF3 classic/64-bit offset via `scipy.io` |
| NetCDF4/HDF5 | refused with a message naming `xarray` (not installed by default) |
| GRIB | refused with a message naming `eccodes` |
| units | declared → SI; unknown units raise, nothing is guessed |
| time | ISO-8601 (with explicit `+00:00` offsets), `hours since`, `seconds since`; a bare numeric column needs `time_unit=` |
| interpolation | nearest / multilinear (exact only on a complete tensor grid) / IDW / time-axis / vertical-axis |
| extrapolation | flagged, never silent; policies `flag-nearest` (default), `nan` |
| verification | bias/RMSE/MAE/corr per variable, vector RMSE, circular direction error, per-lead-time |
| provenance | file SHA-256, source, data kind, licence, transformations — retained on every record |
| credentials | `scan_for_credentials` sweeps a data directory before anything is published |

## The one-file import (CSV point table)

```python
from aeroendure.envdata import EnvDataRecord, EnvDataEnvironment

rec = EnvDataRecord.from_csv("examples/envdata/small_point_table.csv")
env = EnvDataEnvironment(rec)                 # a BaseEnvironment for the pipeline
st = env.update_state(5400.0, [500.0, 0.0, 300.0])
st["wind_vec"]        # interpolated (u, v, w) in m/s, path-projected
```

Required columns: `time, lat, lon, alt` and either `u, v` (m/s) or
`speed` + `dir_deg` with `wind_from_meteorological=True` (meteorological
"wind FROM" convention is converted to vectors automatically). Optional:
`w, temperature, pressure, density, humidity`. Unknown units are an error:

```python
EnvDataRecord.from_csv("era5_points.csv", units={"u": "kt", "alt": "ft",
                                                 "time": "minutes"})
```

Self-describing files put `# key: value` header comments above the CSV
header; the loader reads source, data kind, licence, initialisation time and
units from them (see the generator `examples/envdata/make_examples.py`).

## Interpolation honesty

- `method="multilinear"` is true tensor-product linear interpolation — but
  it silently degrades to nearest-neighbour **with a note in the result** if
  the samples do not form a complete tensor grid. Check `r["note"]`.
- Queries outside the sampled domain raise an `ExtrapolationWarning` and are
  counted (`env.n_extrapolated`, `record.missing_summary()`). The value is
  the nearest in-domain sample (`extrapolation="flag-nearest"`), or NaN with
  `extrapolation="nan"`.
- `interp_time` / `interp_vertical` do 1-D linear interpolation along the
  nearest sample line — for profile or time-series data.

## Pressure levels

If the vertical coordinate is pressure, pass `level_to_altitude="hypsometric"`
(uses the record's temperature) or `"isa"` (ISA layer conversion) to
`from_netcdf`; in CSV the `alt` column is used directly —
`levels_csv_example.csv` ships both so the two conventions are compared.

## Forecast verification

```python
from aeroendure.envdata import verify_forecast
f = EnvDataRecord.from_csv("forecast.csv")     # declares initialization_time
r = EnvDataRecord.from_csv("analysis.csv")
rep = verify_forecast(f, r)
rep.vector_rmse_ms            # sqrt mean squared wind-vector error
rep.variable_metrics["u"]["bias"]
rep.direction_mae_deg         # circular, never wraps 180 -> 0
rep.by_lead_time              # the same summaries per lead-time bin
```

Rows are paired on (time, lat, lon, alt) within tolerance; unpaired rows are
counted (`n_unmatched_forecast`, `n_unmatched_reference`) and reported, never
dropped silently. Direction error is circular: a 180° error is 180°, and the
mean resultant length reports the concentration of the direction errors.
`examples/envdata/forecast_example.csv` plants a +1.5 m/s speed bias and a
12° direction offset; `verify_forecast` recovers both exactly — that is the
self-test for the metric implementations.

## Provenance and the credential scanner

```python
from aeroendure.envdata import Provenance, scan_for_credentials
prov = Provenance.from_file("era5.csv", source_organisation="ECMWF",
                            dataset_name="ERA5", data_kind="reanalysis",
                            license="Copernicus licence (2026); acknowledge ECMWF")
scan_for_credentials("data/")   # no API keys in what you are about to publish
```

`Provenance` retains file SHA-256, units in force, coordinate system,
transformations and the citation requirement; it is written into
`to_netcdf` output. `scan_for_credentials` sweeps a directory for
high-entropy keys, `.env` files and `api_key=`-style assignments and returns
the hits so nothing secret is archived by accident.

## NetCDF export

`record.to_netcdf("out.nc")` writes a self-describing NetCDF3 classic point
table (CF-1.8 flattened) with the provenance as global attributes. Reading
multi-axis reanalysis NetCDF3 grids uses `from_netcdf(path, var_map={...})`;
dimension/variable names that are not recognised must be declared in
`var_map` — an unclassifiable dimension is an explicit error, not a guess.

## Limits (stated plainly)

- NetCDF4/HDF5 and GRIB need optional libraries (`xarray`, `eccodes`) and
  are refused, not half-read.
- `multilinear` on scattered (non-tensor) data is IDW or nearest — the note
  always says which.
- The adapter projects the wind onto the path tangent in the pipeline; a
  vertical component `w` is carried but not used by the vehicle models.
- The time axis is unix seconds internally; `EnvDataEnvironment(time_offset_s=...)`
  states the mission-start epoch, otherwise a warning is emitted.

## Reference dataset

The reference reanalysis for workflows in the paper is ECMWF ERA5
(Hersbach et al. 2020, DOI `10.1002/qj.3803`, Copernicus Climate Change
Service). The synthetic examples in `examples/envdata/` exist so the
import-and-verify path can be tested without distributing third-party data.
