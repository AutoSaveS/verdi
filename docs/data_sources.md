# Data sources

Raw provider data is not distributed with this repository. Download it from
the providers under their own licences; the tables below list what each
variable needs. The machine-readable copies of these tables live in the code:
`STUDY_AREAS` and `DELTA_M` in `verdi/config.py`, `MODALITIES`,
`MODALITY_AVAILABILITY`, `V_COLUMNS` and `E_COLUMNS` in
`verdi/data/schema.py`, and `FIELD_MAP` in `verdi/data/census.py`. When this
page and the code disagree, the code is authoritative.

## Study areas

| | New York City | Paris | Melbourne |
|---|---|---|---|
| Centre | 40.71 N, 74.01 W | 48.86 N, 2.35 E | 37.81 S, 144.96 E |
| Climate (Koppen) | Cfa | Cfb | Cfb |
| Extent (km) | 46.3 × 53.1 | 54.2 × 49.7 | 50.2 × 53.1 |
| Area (km²) | 2458 | 2694 | 2666 |
| Summer window | Jun-Aug | Jun-Aug | Dec-Feb |
| Projected CRS | EPSG:32618 | EPSG:32631 | EPSG:32755 |
| Tree census | TreesCount! 2015 | Les Arbres de Paris | Urban Forest Visual |
| Census health field | Yes | No | Yes |
| Modalities retained | 5-6 | 3-4 | 1-2 |

Grid resolution is 100 m by default (`DELTA_M = 100`), ablated over
`DELTA_ABLATION_M = (50, 75, 100, 150, 200)`. City keys in the code are the
lower-case names `nyc`, `paris` and `melbourne` (`CITIES`).

## Sensing modalities

| ID | Modality | Resolution | Frequency | NYC | Paris | Melbourne |
|---|---|---|---|---|---|---|
| m1 | Satellite multispectral (Sentinel-2 / Landsat) | 10-30 m | 5-16 day | yes | yes | yes |
| m2 | Thermal infrared (Landsat 8/9 B10) | 100 m | 16-day | yes | no | no |
| m3 | Weather stations | point | hourly | yes | partial | no |
| m4 | ERA5-Land reanalysis | 9 km | hourly | yes | yes | no |
| m5 | SMAP soil moisture | 9 km | 2-3 day | yes | no | no |
| m6 | Static GIS | 10 m / vector | static | yes | yes | yes |

Per-city retained modality ranges: NYC 5-6 (six available; `m3` weather stations
partial at periphery), Paris 3-4 (`m1`, `m4`, `m6` full; `m3` partial `< 50 %`
coverage), Melbourne 1-2 (`m1`, `m6`). `MODALITY_AVAILABILITY` in
`verdi/data/schema.py` encodes the city-wide (≥ 50 % grid coverage) flags that
Stage 2 reads; `MODALITIES` carries the names, resolutions and frequencies.

## Vegetation variables (V)

`V_COLUMNS` in `verdi/data/schema.py`, in this order:

| ID | Name | Source | Derivation |
|---|---|---|---|
| v1 | species_diversity | Census | Shannon H' over species |
| v2 | dominant_spp_embed | Census | learnable embedding, d = 8 |
| v3 | tree_count | Census | spatial join and count |
| v4 | mean_dbh_cm | Census | harmonised units |
| v5 | canopy_cover_ratio | Sentinel-2 + ETH | NDVI > 0.4 area / grid area |
| v6 | planting_density | Census | trees per hectare |
| v7 | ndvi_mean | Sentinel-2 10 m | summer median, cloud-masked |
| v8 | ndvi_std | Sentinel-2 | within-grid pixel standard deviation |
| v9 | evi_mean | Sentinel-2 | EVI summer median |
| v10 | health_score | Census + Sentinel-2 | health grade combined with NDVI deviation |
| v11 | canopy_height_m | ETH canopy height 1 m | zonal mean |
| v12 | lai_mean | Sentinel-2 GEE | biophysical processor |

## Environmental variables (E)

`E_COLUMNS` in `verdi/data/schema.py`, in this order:

| ID | Name | Source | Derivation |
|---|---|---|---|
| e1 | impervious_ratio | ESA WorldCover v100 | built-up / grid area |
| e2 | building_coverage | City footprints | footprint intersection / grid area |
| e3 | building_height_m | City + GHSL | area-weighted mean |
| e4 | sky_view_factor | Derived | hemispherical viewshed, 200 m |
| e5 | hw_ratio | Heights + OSM | length-weighted mean height / width |
| e6 | lst_mean_K | Landsat 8/9 B10 | atmospherically corrected, summer mean |
| e7 | lst_max_K | Landsat 8/9 B10 | summer maximum |
| e8 | soil_type_embed | WRB class | learnable embedding |
| e9 | soil_oc_g_kg | SoilGrids v2.0, 0-30 cm | depth-weighted mean |
| e10 | soil_clay_pct | SoilGrids v2.0, 0-30 cm | depth-weighted mean |
| e11 | solar_rad_kwh | ERA5-Land SSRD | accumulation to kWh/m2 per year |
| e12 | wind_speed_ms | ERA5-Land u10, v10 | sqrt(u^2 + v^2), summer mean |
| e13 | dist_green_m | Parks and OSM | Euclidean distance from the cell centre |
| e14 | land_use_embed | WorldCover | dominant class embedding |

Eleven of the fourteen environmental variables come from globally uniform
products (`e1`, `e6`-`e12`, `e14`) or global GHSL and OpenStreetMap fallbacks
(`e3`, `e13`); three building-morphology variables (`e2`, `e4`, `e5`) rely on
municipal layers.

## Census field mapping

`verdi.data.census.harmonise(frame, city, circumference_unit="cm",
geometry_centroids=None)` maps the raw census columns through `FIELD_MAP`:

| Unified field | NYC | Melbourne | Paris |
|---|---|---|---|
| Species | `spc_latin` | `Scientific Name` | `GENRE` + `ESPECE` |
| DBH (cm) | `tree_dbh` × 2.54 | `Diameter Breast Height` | `CIRCONFERENCE` / π |
| Health (0-1) | `health`: Good / Fair / Poor | `ULE`: > 20 yr / 10-20 yr | not available (`None`) |
| Coordinates | `lat`, `lon` | GeoJSON centroid via `geometry_centroids` | `geo_point_2d` |

```python
from verdi.data import harmonise

trees = harmonise(raw, "paris", circumference_unit="cm")
trees = harmonise(raw_melbourne, "melbourne", geometry_centroids=centroids)
```

Contract of `harmonise`:

* The result carries the unified columns `species`, `dbh_cm`, `health_grade`,
  `health`, `lat`, `lon` and `city`.
* An unknown `city` or a missing source field raises
  `verdi.errors.DataError` naming the field, before any column is read.
* Frames with duplicate column names are rejected, and `circumference_unit`
  must be `"cm"` or `"in"` regardless of city.
* Non-numeric, infinite or negative DBH values and coordinates outside their
  WGS84 ranges raise `DataError`.
* Melbourne records carry no coordinate columns, so `geometry_centroids` — one
  row per census record, in the same order — is required for that city and is
  checked for alignment.
* `circumference_unit` selects how the Paris circumference is converted by
  `to_db_cm`; `"cm"` is the default.
* `completeness(frame, columns=None)` counts the populated fields of a record
  and feeds the `< 70 %` exclusion rule (`EXCLUDE_MIN_COMPLETENESS`); it rejects
  unknown columns, a bare string, a non-sequence and duplicated column names.

Health grades are harmonised later by `verdi.labels.harmonise_health`, using
`HEALTH_GRADES` in `verdi/config.py`: NYC Good / Fair / Poor = 1.0 / 0.6 / 0.2;
Melbourne `>20yr` = 1.0 and `10-20yr` = 0.6. Paris has no health field, so
`R*_A` is unavailable there. See [labels.md](labels.md).

## Validation and error reporting

`harmonise` and the schema helpers validate before reading or writing data and
raise `verdi.errors.DataError` (code `VERDI_DATA_ERROR`) naming the offending
`field` and `value`; `problems` lists every issue found in one pass and
`to_dict()` returns a JSON-friendly record. Raw provider downloads belong under
`data/raw/` (or `data/<city>/raw/`) and are ignored by Git, as are the
`data/example_<city>.csv` tables written by default script runs. When a script
fails validation it prints `error: ...` and exits with status `1`; malformed
command lines exit with `argparse`'s status `2`.

## Licensing

Each provider's terms apply. Sentinel-2 and Landsat imagery are open
(Copernicus and USGS public domain); ERA5-Land and SMAP are free with
attribution; SoilGrids and ESA WorldCover are CC-BY; OSM data is ODbL; GHSL is
open; the three municipal tree censuses are published by their cities under
their own open-data terms.
