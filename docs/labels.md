# Proxy labels

The three labels are operational indicators, not measurements of ecological
resilience. They are built in `verdi/labels/`; the configurable settings and
their paper defaults are the module-level constants of `verdi/config.py`
(`R_A_WEIGHTS`, `R_A_MIN_SPECIES_N`, `HEALTH_GRADES`, `R_B_*`, `R_C_*`,
`PRIMARY_LABEL`).

| Label | What it is | Built from | Availability |
|---|---|---|---|
| `R*_A` | Relative cross-environment condition | Census health, within-species NDVI and DBH percentiles | NYC, Melbourne (Paris has no census health field) |
| `R*_B` | Short-term NDVI retention around qualifying heat events | ERA5-Land daily maximum temperature, Sentinel-2 pre/post pairs | Where a qualifying event and a cloud-free pair exist |
| `R*_C` | Relative deviation from a species baseline | Sentinel-2 NDVI | All cells in all three cities; the primary reported target |

`R*_C` is the only label complete across cities and is the primary target
(`PRIMARY_LABEL = "R_C"`). Other label combinations are implemented in
`verdi/labels/fusion.py`.

## The label contract

`verdi/labels/contract.py` fixes the invariants shared by every builder and
every fusion strategy:

* `LABELS = ("R_A", "R_B", "R_C")` are per-cell numbers in
  `LABEL_BOUNDS = (0.0, 1.0)`; infinite values are rejected as out of range.
* `NaN` means "label unavailable for this cell" and is never a value. No fusion
  imputes it: an unavailable label is dropped from the cell's weighted mean and
  the remaining weights are renormalised. A cell with no available label
  returns `NaN`.
* Every per-cell series is indexed by `grid_id` (`INDEX_NAME`) and holds at
  most one value per cell.
* A weight vector names every fused label, names nothing else, holds finite
  non-negative numbers and has a positive total; `require_unit_sum=True`
  additionally demands a total of one within `WEIGHT_SUM_TOL = 1e-6`, which is
  the form Supplementary Table S11 strategy S1 is written in.

Violations raise `verdi.errors.LabelError` (also a `ValueError`) naming the
label and the offending cells or values. Helpers: `resolve_columns`,
`validate_labels`, `check_label_range`, `ensure_label_series`,
`validate_weights` and `normalise_weights` (validates, then rescales to unit
sum so a fusion is invariant to the scale of the weights).

## R*_A

```
P_i  = 0.4 * health_i + 0.4 * ndvi_percentile_i + 0.2 * dbh_percentile_i
R*_A = rank(mean P over the cell) / N_s
```

`grid_r_a(trees, city, canopy_area_col="canopy_area_m2")`:

* Only species with at least `R_A_MIN_SPECIES_N = 500` individuals are scored; a
  tree of a smaller species stays in the frame with `eligible = False`, and
  cells with no eligible tree return `NaN`.
* Multi-species cells are averaged by canopy area. When `canopy_area_col` names
  a column of the frame the cell means are weighted by it and negative or
  non-numeric areas raise `LabelError`; when the column is absent or `None` the
  plain mean is used.
* Health grades are harmonised by `harmonise_health(grades, city)` from
  `HEALTH_GRADES`: NYC Good / Fair / Poor = 1.0 / 0.6 / 0.2; Melbourne
  `>20yr` = 1.0 and `10-20yr` = 0.6; Paris has no health field, so `R*_A` is
  unavailable there.
* The Melbourne ULE class below 10 years has no grade; such trees raise a
  `KeyError` rather than being silently dropped.
* `N_s` is the number of scored cells; the rank is ascending with average ties
  (higher composite condition ranks higher).
* The percentile scale is `pandas.rank(pct=True)` within species
  (`within_species_percentile`).
* `R*_A` shares the within-species NDVI component with `R*_C`, so agreement
  between the two labels is partly built in; the census health grade is the
  component that does not come from NDVI. `scripts/label_overlap.py` quantifies
  that agreement.
* Tree-level NDVI extraction (point or buffer) and the canopy-area source are
  caller-supplied columns of `trees`.

## R*_B

```
R*_B = 1 - |NDVI_post - NDVI_pre| / max(NDVI_pre, 0.2)   clipped to [0, 1]
```

* A qualifying heat event is at least `R_B_EVENT_MIN_DAYS = 3` consecutive days
  above the city-specific `R_B_EVENT_PERCENTILE = 95` percentile of the
  ERA5-Land `T_max` record for `R_B_ERA5_YEARS = (2018, 2023)`
  (`detect_heat_events`, after `daily_tmax` reduces the hourly series to a
  calendar-day maximum).
* Pre/post Sentinel-2 pairs must fall within `R_B_NDVI_WINDOW_DAYS = 14` days of
  the event (`days_before` / `days_after` in `[0, window]`) and have
  `cloud_pct` below `R_B_CLOUD_MAX_PCT = 10.0`; `valid_pair` checks both.
* Cells without a qualifying event or a usable pair are `NaN`.
* The denominator floor is `R_B_NDVI_FLOOR = 0.2` (`retention`); the result is
  clipped to `R_B_CLIP = (0.0, 1.0)`.

The absolute value means a greening response also lowers the value.

Pairs are `NdviPair` records (`grid_id`, `event_start`, `days_before`,
`days_after`, `ndvi_pre`, `ndvi_post`, `cloud_pct=0.0`). A blank cell
identifier or a negative or non-finite cloud percentage raises `LabelError` at
construction; a pair outside the window or too cloudy is filtered by
`valid_pair` instead, so a full candidate list can be passed to
`grid_r_b(pairs, grid_ids=None, case="mean")`.

Settings, exposed as arguments: the temperature variable and the hourly-to-daily
aggregation (`hours_per_day`, default 24), the base period of the percentile
(the series passed in), the anchor of the 14-day window (event start), whether
the cloud threshold is per scene or per pixel (per record), and how several
events in one cell are combined: `case="mean"` averages the per-event
retentions, `case="last"` keeps the most recent. `case` is checked before any
pair is read; when `grid_ids` is supplied, a pair for a cell outside it or a
repeated cell in `grid_ids` raises `LabelError` instead of being dropped.

## R*_C

```
R*_C = sigmoid( (NDVI_grid - baseline(species)) / spread(species) )
```

The baseline statistic is a parameter, `statistic="median"` or `"mean"`, and
is recorded with the run. Cells whose species has a single individual or zero
spread return `NaN`. `apply_minmax=True` adds a min-max rescaling to [0, 1]
after the sigmoid.

## What the labels do not measure

Recovery capacity, persistence, functional stability and post-disturbance
regeneration. The labels are city-relative rather than on a common absolute
scale.
