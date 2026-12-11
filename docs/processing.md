# Processing pipeline

`verdi/data/` implements the data-processing steps of Section 2.2 and
Supplementary Section S4.5. Every module validates its inputs first and reports
every problem in one `verdi.errors.DataError` naming the offending column or
argument (see [README](../README.md#common-errors-and-troubleshooting)).

## Steps

1. Generate the Δ × Δ grid for the city (`verdi.data.grid.city_grid`, or
   `grid_from_extent((width_km, height_km), delta_m=...)` for a custom extent).
2. Census spatial join producing `v1`-`v4`, `v6`, `v10`.
3. Raster zonal statistics producing `v5`, `v7`-`v9`, `v11`-`v12`, `e1`,
   `e6`-`e7`.
4. Building footprint overlay producing `e2`-`e5`.
5. SoilGrids WCS and ERA5-Land bilinear interpolation producing `e8`-`e12`.
6. Proximity, land-use embedding and the three proxy labels (`e13`, `e14`,
   `R*_A`, `R*_B`, `R*_C`).

Satellite-derived variables use identical Google Earth Engine scripts
parameterised only by city boundary, summer window and output CRS.
Collections: `S2_SR_HARMONIZED`, `LC08/C02/T1_L2`, WorldCover `v100` (2020).
Cloud threshold below 10 %, pixel-wise median composite.

## Grid

`Grid` holds the origin, the cell size `delta_m` and the integer dimensions
`n_x`, `n_y`; `grid_from_extent` and `city_grid` build one, `assign_points`
maps UTM point coordinates onto cells (`cell_id` returns a string array even
when no cell is selected) and `cell_count_summary` reports cell counts across
the ablation resolutions `DELTA_ABLATION_M = (50, 75, 100, 150, 200)`.

Guards: extents and spacings must be finite and positive, the origin finite, the
dimensions positive integers, and point coordinates finite with matching shapes.
An out-of-bounds cell index or a mismatched coordinate pair raises `DataError`
before any counting happens.

Additional boundaries:

* non-numeric or string point coordinates, zero-dimensional inputs and
  non-one-dimensional cell indices raise `DataError` instead of leaking a
  `TypeError`/`ValueError` from NumPy;
* grid dimensions and spacings reject booleans;
* `cell_id` validates the integer dtype even for empty arrays;
* `index_of` treats the upper grid edge as outside and only divides coordinates
  that lie inside the grid, so very large finite coordinates outside the domain
  map to `-1` without an integer overflow;
* `assign_points` requires one-dimensional, numeric, shape-matched arrays.

## Census harmonisation

`verdi.data.census.harmonise(frame, city, circumference_unit="cm",
geometry_centroids=None)` returns the unified columns `species`, `dbh_cm`,
`health_grade`, `health`, `lat`, `lon` and `city`, driven by `FIELD_MAP`:

| Unified field | NYC | Melbourne | Paris |
|---|---|---|---|
| Species | `spc_latin` | `Scientific Name` | `GENRE` + `ESPECE` |
| DBH (cm) | `tree_dbh` × 2.54 | `Diameter Breast Height` | `CIRCONFERENCE` / π |
| Health (0-1) | `health` Good / Fair / Poor | `ULE` > 20 yr / 10-20 yr | not available |
| Coordinates | `lat`, `lon` | GeoJSON centroid (`geometry_centroids`) | `geo_point_2d` |

* DBH units are converted by `to_db_cm` (`"in"`, `"cm"` or `"circumference"`);
  pass the unit of the Paris circumference to `circumference_unit`.
* Melbourne records carry no coordinate columns, so `geometry_centroids` (one
  row per census record, in order) is required for that city and must be
  aligned with the frame.
* `DataError` is raised before any column is read for an unknown city or a
  missing source field, and for non-numeric, infinite or negative DBH values
  and coordinates outside their WGS84 ranges.
* Frames with duplicate column names are rejected, and `circumference_unit`
  must be `"cm"` or `"in"` for every city (validated up front, not only when a
  Paris circumference is converted).
* `completeness` counts the populated fields of a record and feeds the
  completeness exclusion below; it rejects a bare string, a non-sequence and
  duplicated requested columns.

## Exclusion criteria

A cell is dropped when any of the following holds (constants in
`verdi/config.py`):

| Rule | Constant | Threshold |
|---|---|---|
| Water body | `EXCLUDE_WATER_FRACTION` | water fraction > 80 % |
| No vegetation | `EXCLUDE_NDVI_IF_NO_TREES` | zero trees and NDVI < 0.15 |
| Completeness | `EXCLUDE_MIN_COMPLETENESS` | data completeness < 70 % |
| Physical outliers | `OUTLIER_BOUNDS` | NDVI outside `[0, 1]`, DBH above 200 cm, building height above 300 m |

## Standardisation

Per-city z-scores are fitted and the parameters saved for inference
(`ZScoreParams`, validated by `ZScoreParams.validate`).

```python
from verdi.data import fit, fit_transform, transform

params = fit(train_frame, columns)             # mean and population std (ddof=0)
train_z, all_z, params = fit_transform(frame, columns, split=partitions)
transform(new_frame, params, columns)          # reuse the saved parameters
```

* `fit_transform(frame, columns, split=None, fit_on="train", allow_nan=False)`
  fits on the training partition by default, so validation and test statistics
  do not leak into the transform; `fit_on="all"` (or no split supplied) fits on
  the whole city.
* `fit` rejects missing columns, duplicated requested or frame column names,
  bare-string column arguments and non-finite values, since they would produce
  `NaN` parameters. Columns with zero spread keep a standard deviation of 1 so
  the transform stays finite; the caller can spot them from `std == 1` together
  with a constant column.
* `transform` requires a `ZScoreParams` instance with valid parameters covering
  every transformed column and rejects non-finite inputs unless `allow_nan=True`,
  in which case missing values pass through as `NaN`.
* `ZScoreParams.validate` also rejects non-Series parameters, repeated column
  indices, non-numeric means/standard deviations and booleans; `from_frame`
  rejects non-DataFrame input and duplicate column labels.
* An unknown `fit_on` or split label, a `split` of the wrong length, a missing
  split label (`None`/`NaN`) or a training partition with no rows raises
  `DataError`.
* Categorical variables (`dominant_spp_embed`, `soil_type_embed`,
  `land_use_embed`) use learnable embeddings rather than z-scores.

## Spatial partitioning

* 5Δ × 5Δ super-blocks (`SUPERBLOCK_CELLS = 5`, `superblock_index`) are dealt
  to train / validation / test in 70 / 15 / 15 proportions
  (`SPLIT_FRACTIONS`).
* Each super-block takes a single split, so the partitions are disjoint and
  cover the domain. The blocks tile the domain contiguously, so the
  separation between partitions is at the block scale: two blocks in
  different partitions share a border, and cells across that border are one
  Δ apart. No cell-level buffer is applied and none is claimed.
* A further 10 % **of the training partition** per city is held out for
  cross-city generalisation (`CROSS_CITY_HOLDOUT = 0.10`, `cross_city_holdout`);
  it is drawn from the training blocks, so the hold-out is never part of the
  fitted parameters. The share must lie in `(0, 0.5]`.

```python
from verdi.data import make_partition, summarise, validate_partition

result = make_partition(grid, fractions=(0.7, 0.15, 0.15), seed=20260101)
summarise(result)          # cell counts and fractions per split
validate_partition(blocks, result.cells, result.holdout, block_of_cell)
```

* `assign_blocks` rejects fractions that do not sum to one or lie outside
  `(0, 1)`, and `superblock_index` requires a positive block size; bad calls
  raise `ConfigError` instead of producing a silently wrong split.
* `superblock_index`, `assign_blocks` and `cross_city_holdout` require a real
  `Grid` instance and raise `DataError` for any other object. `assign_blocks`
  also rejects a grid with too few super-blocks to populate train, validation
  and test when at least three blocks exist.
* `cross_city_holdout` rejects cells carrying missing (`None`/`NaN`) split
  labels before drawing a single hold-out cell.
* `validate_partition(blocks, cells, holdout=None, block_of_cell=None)` raises
  one `DataError` listing every problem when blocks are not a DataFrame or are
  empty, are assigned more than once or carry an unknown or missing label, when
  a cell is missing a split or carries more than one, when a cell's split
  disagrees with its super-block, or when a hold-out cell lies outside the
  training partition. Hold-out flags must be boolean (or `0`/`1`) with no
  missing entries. `make_partition` runs it on every generated split, and
  `summarise` validates that it receives a `PartitionResult` with a Series of
  cell labels.
* The assignment is deterministic for a given grid, seed and set of fractions;
  `PARTITION_SEED = 20260101` in `verdi/config.py` fixes it.

## Output table

Per-city Parquet files (CSV when `pyarrow` is absent) with the columns returned
by `verdi.data.schema.columns()`:

* identifiers and coordinates: `grid_id`, `x_utm`, `y_utm`, `lon`, `lat`, `city`;
* the standardised vegetation vector `V_COLUMNS` (`v1`-`v12`) and
  environmental vector `E_COLUMNS` (`e1`-`e14`);
* the latent factors `LATENT_COLUMNS` (`z_thermal` … `z_residual`, from
  `LATENT_FACTORS`);
* the three labels `R_A`, `R_B`, `R_C` with availability flags
  `R_A_available`, `R_B_available`, `R_C_available`;
* `dominant_species`, `tree_count_obs`, `completeness`, `partition` and the
  `cross_city_holdout` flag.

Schema guards:

| Function | Behaviour |
|---|---|
| `normalise_columns` | Canonicalises names (whitespace, case, documented aliases such as `id` → `grid_id` and `Longitude` → `lon`); rejects two columns that normalise to the same name |
| `validate_table(table, *, required=("grid_id",), finite=(), allow_nan=True, unique=("grid_id",))` | Missing required columns, duplicated/missing/blank identifiers, non-numeric or non-finite entries, `NaN` in a `finite=` column when `allow_nan=False`, `lon`/`lat` outside `(-180, 180)` / `(-90, 90)`, numeric values outside `RANGE_BOUNDS`, non-string text columns, `partition` values outside `train`/`validation`/`test`, non-boolean or missing flags, availability flags that disagree with their label column; bare-string `required`/`finite`/`unique` arguments are rejected |
| `coerce(table)` | Canonical names, every declared column present with the right dtype, availability flags recomputed from the labels, then `validate_table` |
| `write_table(table, path, prefer_parquet=True, validate=True)` | Requires a DataFrame and a non-empty path; validates before writing; falls back to CSV and says so when `pyarrow` is absent |
| `read_table(path, validate=True)` | Canonicalises names, rejects unsupported extensions instead of guessing at a format, wraps missing files, unreadable inputs and missing `pyarrow` in `DataError`, validates |

Numeric range guards (`RANGE_BOUNDS` in `verdi/data/schema.py`) cover
`R_A`/`R_B`/`R_C`, `completeness`, `canopy_cover_ratio`, `impervious_ratio`,
`building_coverage` and `sky_view_factor` in `[0, 1]`, `soil_clay_pct` in
`[0, 100]`, and non-negative `ndvi_std`, `tree_count` and `tree_count_obs`
(`NaN` remains allowed in sparse columns unless `allow_nan=False` or the column
is listed in `finite=`).

`scripts/_common.py` wraps `write_table` in an atomic write (temporary file
next to the destination, renamed into place only on success), so an
interrupted script never leaves a partial table behind. `write_frame` honours
the target suffix (`.csv` comma-separated, `.tsv` tab-separated), validates the
frame against the schema before writing and requires `--force` to replace an
existing file or a CSV created by a Parquet fallback. `read_table`
canonicalises column names and rejects unsupported extensions; missing files,
unreadable inputs and a missing `pyarrow` are reported as `DataError`.

## Error reporting

Every guard above raises `verdi.errors.DataError`, which derives from
`VerdiError` and records the offending `field`, the rejected `value` and every
`problem` found in one validation pass (code `VERDI_DATA_ERROR`).
`DataError.from_problems` aggregates a multi-issue report, `to_dict()` returns
a JSON-friendly record and the command-line scripts print the failure as
`error: ...` with exit status `1`.
