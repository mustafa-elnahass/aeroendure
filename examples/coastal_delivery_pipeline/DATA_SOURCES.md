# Real coastal environmental data: sources and import procedure

The included `coastal_benchmark.csv` is a deterministic **synthetic** field for
software regression and method demonstration. It is not a measurement,
forecast, or reanalysis. This note identifies real sources that can replace it
for a separate data-driven experiment. No external meteorological data are
bundled in this release.

## Recommended options

### 1. Open-Meteo Historical Weather API (easiest CSV workflow)

- Documentation: <https://open-meteo.com/en/docs/historical-weather-api>
- Select hourly `wind_speed_100m` and `wind_direction_100m`.
- Select one consistent model explicitly (for example ERA5 for a long,
  consistent historical record, or an available higher-resolution model for a
  more recent period). Do not leave the API's `Best Match` model selection on
  when comparing data across locations or dates: it can combine different
  underlying models.
- Set wind speed units to `ms` (m/s) and time format to ISO 8601. Download one
  CSV for each grid point, or otherwise ensure the resulting rows carry their
  own latitude and longitude.
- A single location does not make a spatial wind field. For a coastal-domain
  experiment, obtain a grid of points that covers the entire mission corridor
  with margin, and use matching time ranges at every point.
- `wind_speed_100m` and `wind_direction_100m` describe wind at 100 m above
  ground level (AGL). AeroEndure's imported altitude coordinate is geometric
  altitude (normally MSL). The conversion helper below therefore requires
  terrain elevation and computes `alt_msl = terrain_elevation_m + 100 m`.
- The API also offers 2 m temperature and surface pressure. These are not
  measurements at the 100 m wind level. The helper deliberately does not copy
  them into the 100 m atmospheric state; AeroEndure will use its documented
  ISA fallback for temperature/pressure unless matching-height variables are
  supplied separately. This is a limitation, not a physical equivalence.

The API's historical products include ERA5 at 0.25 degree (about 25 km),
ERA5-Land at 0.1 degree for land-surface variables, and ECMWF IFS at about
9 km for recent years. The available variables depend on the selected model.
For route-scale coastal work, 25 km ERA5 spacing may be too coarse to resolve
local sea-breeze gradients across a short mission. Check the actual grid
before interpreting a result.

### 2. Copernicus / ECMWF ERA5

- Dataset: <https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=overview>
- Time-series interface:
  <https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-timeseries?tab=download>
- Product guide / variable names:
  <https://confluence.ecmwf.int/pages/viewpage.action?pageId=639213149>

ERA5 is global, hourly, and regridded to a 0.25 degree regular latitude-
longitude grid for the atmospheric single-level product. The single-level
variable list includes 100 m eastward and northward wind components
(`100m_u_component_of_wind`, `100m_v_component_of_wind`) in m/s. These are a
particularly useful match for AeroEndure's `u` (eastward) and `v` (northward)
columns. The product is reanalysis: it is a retrospective, observation-
assimilating estimate, not the forecast that would necessarily have been
available before a flight.

The 100 m wind components are AGL. Convert the vertical coordinate to the
altitude convention used by AeroEndure using local terrain elevation. Single-
level 100 m winds do not provide a complete vertical profile. For missions
that vary materially in altitude, use an upper-air product and a documented
vertical-coordinate conversion instead of stretching one 100 m level across
altitude.

ERA5 data are available through the Climate Data Store in GRIB for the main
single-level product; the time-series product offers a point-oriented
workflow. Confirm the selected interface's export format and preserve its
metadata. AeroEndure currently accepts CSV and supported classic NetCDF paths;
GRIB and NetCDF4/HDF5 may require an external conversion step.

### 3. NOAA HRRR (United States and southern Canada)

- NOAA READY data guide: <https://www.ready.noaa.gov/READYmetdata.php>
- HRRR model information: <https://rapidrefresh.noaa.gov/hrrr/>

NOAA documents HRRR at 3 km, hourly forecast output, with pressure-level and
sigma-level fields. The READY description lists surface U10M/V10M and
upper-level UWND/VWND/WWND and temperature fields. This is a strong candidate
for a higher-resolution coastal forecast case inside its geographical
coverage. It is not a direct CSV drop-in: HRRR is distributed in GRIB-family
formats, and the current AeroEndure environmental importer does not directly
parse GRIB. A conversion stage (for example with an appropriate GRIB reader)
would be required, preserving forecast initialization time, lead time,
vertical coordinate, units, and grid metadata.

### 4. NOAA station and buoy observations (for comparison, not a complete grid)

- NOAA NCEI Integrated Surface Database (ISD):
  <https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database>
- NOAA National Data Buoy Center measurement descriptions:
  <https://www.ndbc.noaa.gov/obsdes.shtml>
- NDBC wind-height adjustment note:
  <https://www.ndbc.noaa.gov/faq/adjust_wind.shtml>

ISD provides hourly/synoptic surface observations from a large global station
network, including wind, gust, temperature, and pressure. NDBC provides
marine buoy observations, including wind direction and speed. These are
valuable for checking whether a gridded product is broadly consistent with
nearby observations, but they are point measurements, not a complete
space-time-height grid. NDBC wind measurements are taken at station-specific
sensor heights; standardized 10 m and 20 m products are also described by
NDBC. They must not be silently treated as 100 m winds.

## Open-Meteo CSV conversion helper

The adjacent `convert_open_meteo_csvs.py` script combines one CSV per location
into AeroEndure's flattened point-table format. Create a small manifest with
these columns:

```csv
file,lat,lon,terrain_elevation_m
point_01.csv,36.90,-76.10,3
point_02.csv,36.90,-76.00,4
point_03.csv,36.90,-75.90,2
```

Then run from `software/AeroEndure_v2`:

```bash
python examples/coastal_delivery_pipeline/convert_open_meteo_csvs.py \
  manifest.csv --output coastal_open_meteo.csv --speed-unit m/s \
  --wind-height-agl-m 100
```

The input files must contain `time`, `wind_speed_100m`, and
`wind_direction_100m`. The direction must be meteorological direction **from**
which the wind blows, clockwise from true north. The script converts this to
AeroEndure's eastward/northward components using the same conversion helper as
the core package. If the source exports km/h, use `--speed-unit km/h`.

The output timestamp is kept as ISO 8601 (UTC when the API export is UTC).
The parser converts those timestamps to Unix seconds. In the GUI Data tab, use
its automatic time-offset option so mission-relative time zero maps to the first
source timestamp; in a programmatic pipeline, set `time_offset_s` to the
mission-start Unix timestamp (normally the first timestamp for this example).
The output altitude is computed as terrain elevation plus the configured AGL
wind height, yielding an approximate MSL altitude coordinate. Verify whether
the terrain elevation is orthometric/geoid-referenced and consistent with the
source's vertical datum before a scientific comparison. The script does not
invent `w`, temperature, pressure, or humidity; missing optional fields remain
missing and AeroEndure's existing fallback policies apply. It writes
provenance comments but leaves the source licence marked for user verification.

## Required validation before replacing the synthetic grid

1. Check all timestamps, UTC/time-reference metadata, and forecast issue/lead
   times where applicable.
2. Check that the selected points span the entire route with a spatial margin.
3. Check AGL/MSL conversion and ensure the mission altitude is inside the
   environmental vertical domain. A 100 m AGL layer is not a 0--200 m vertical
   profile.
4. Check wind units and component convention. AeroEndure uses `u` eastward and
   `v` northward; meteorological direction is a direction **from**.
5. Check missing values, duplicate rows, tensor-grid completeness, and
   interpolation recommendation. Do not repair missing observations by
   silently filling them with zero wind.
6. Record data kind (`observation`, `forecast`, or `reanalysis`), retrieval
   date, source model, domain, resolution, licence, citation, file hash, and
   all transformations.
7. Run the same mission with the synthetic/control environment and the real
   dataset, report energy, duration, SOC, stall feasibility, solver status,
   interpolation provenance and extrapolation fraction.

## Live forecast and adaptive-replanning boundary

The existing pipeline can evaluate a preloaded, time-indexed environmental
field at mission time. It does **not** query a live forecast API, stream
observations, or perform online receding-horizon route replanning. The
frozen/time-updated comparison in the included study evaluates identical
precomputed speed schedules against different time-sampling modes; it is not
an adaptive guidance experiment. A true forecast-aware study needs archived
forecast initialisation/lead-time metadata, a forecast-provider adapter, an
update policy, and an online optimizer/replanner. Open-Meteo documents separate
Historical Forecast and Single Runs APIs for forecast-run archives; the
Historical Weather API is a retrospective weather product.

## Expected influence on the study

Real environmental data can change along-track wind, air density, mission
elapsed time, energy draw, stall margin and the ranking of prescribed route
candidates. The magnitude cannot be known before the dataset is selected and
run. In a low-gradient wind field, a small energy difference is plausible; in a
field with stronger headwind/tailwind variation, the difference can be larger.
A result with many extrapolated queries is not a valid data-driven coastal
comparison even if the simulator returns a number. The current GUI warns when
coverage is poor, and the report records the extrapolation fraction.

## Licence and attribution

Do not redistribute downloaded ERA5, Open-Meteo, NOAA or other third-party
files in the public repository until the exact product's current licence and
attribution terms have been checked. Keep raw source files separate from the
CC0 synthetic regression dataset. Cite the chosen data product and preserve
its original metadata.
