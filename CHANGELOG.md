# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Unified, typed configuration loading in `verdi/config.py` and public error
  exports:
  - `load_config()` accepts opt-in environment overrides via `env=` (for
    example `VERDI_CITY=paris` or `VERDI_TRAINING__BATCH_SIZE=64`, with
    `env_prefix` configurable) and enforces a `required=` list of `"field"` /
    `"section.field"` names. Sources apply in the order paper defaults → JSON
    file → environment → keyword overrides, merging nested section mappings at
    every step; malformed environment variables raise `ConfigError`.
  - `Config.from_json()` parses a JSON string or UTF-8 bytes (optional BOM).
    JSON config files are decoded as `utf-8-sig`, and non-UTF-8 or unreadable
    files raise `ConfigError` naming the path instead of leaking a raw
    `UnicodeDecodeError` or `OSError`.
  - `ConfigError` is exported as `VerdiConfigError` (the same class) from
    `verdi.errors`, `verdi.config` and the package root; `verdi.errors` adds
    `ERROR_CLASSES` and `error_for_code()` to map a recorded error code back
    to its class.
  - `tests/test_config.py` covers environment precedence and malformed
    variables, required-field enforcement, `Config.from_json()` round trips,
    BOM / non-UTF-8 / directory handling and the new error exports.

### Changed

- Documented the release workflow across the README and `docs/`:
  - The README error table now includes `MetricError` (`metric`, `field`,
    `value`, `partial`, `problems`), the stable error codes and `to_dict()`;
    the configuration section lists every symbol re-exported from
    `verdi/__init__.py`.
  - The README testing section documents `pytest.ini`, the `model` /
    `integration` markers, the `pytest.importorskip("torch")` behaviour and
    `tests/test_data_boundaries.py`.
  - `docs/processing.md`, `docs/labels.md`, `docs/model_reference.md` and
    `docs/data_sources.md` describe validation/error attributes, CLI exit
    behaviour and ignored `data/example_*` outputs consistently.
  - `.gitignore` now covers generated `data/example_*` tables, coverage and
    tool caches, and editor directories; stale `.pytest_cache` and
    `__pycache__` directories were removed from the working tree.

- Hardened the command-line scripts (`scripts/_common.py`, `build_labels.py`,
  `label_overlap.py`, `make_partition.py`):
  - `resolve_output` now refuses paths that exist as non-regular files, broken
    symlinks without `--force`, and output parents that are regular files
    instead of trying to create a directory there.
  - `atomic_write` validates its target, refuses to replace an existing file
    when called with `overwrite=False` (including a `.parquet` → `.csv`
    fallback under a different suffix), and wraps rename failures in a
    `ScriptError` naming the target path. All three scripts pass `--force`
    through to the write helpers.
  - `write_frame` honours the target suffix: `.csv` stays comma-separated even
    when `pyarrow` is installed, `.tsv` is written tab-separated, and unknown
    suffixes or non-DataFrame inputs raise `ScriptError` before anything is
    written. Schema validation still runs first, and `write_frame` no longer
    writes an index column by default.
  - `label_overlap.py` checks the optional `matplotlib` dependency before
    running the simulations or writing `--out`, closes the figure even when
    saving fails, treats non-finite values as missing in `spearman`, computes
    `spearman` from average ranks and Pearson correlation so it no longer
    requires SciPy, and reports non-numeric inputs as `ScriptError` instead of
    `ValueError`.
  - `build_table` in `build_labels.py` now fills the `*_available` flags and
    `cross_city_holdout` before writing, so the generated table passes the
    schema's flag validation.
  - New regression tests in `tests/test_scripts.py` cover the output path,
    format, fallback-overwrite, TSV, schema-validation and figure preflight
    cases; the README script conventions and error table were updated.

- Hardened the data-layer boundaries in `verdi/data/` so malformed inputs raise
  a structured `DataError` naming the offending field instead of leaking
  `TypeError`/`ValueError` or silently accepting invalid values:
  - `grid.py`: non-numeric, scalar and multi-dimensional point coordinates and
    non-one-dimensional/empty-float cell indices are rejected; `index_of` only
    divides coordinates that lie inside the grid (upper edge exclusive), so
    huge finite outside coordinates map to `-1` without integer overflow.
  - `schema.py`: `validate_table` now rejects missing/blank identifiers,
    non-string text columns, `partition` labels outside
    `train`/`validation`/`test`, non-boolean or missing flags, availability
    flags that disagree with their label column, and numeric values outside the
    new `RANGE_BOUNDS` table (`R_*`, `completeness`, coverage ratios, clay
    percentage, non-negative counts/`ndvi_std`); bare-string `required`,
    `finite` and `unique` arguments are rejected. `write_table` requires a
    DataFrame, and `read_table` wraps missing files, unreadable inputs and
    missing `pyarrow` in `DataError`.
  - `census.py`: duplicate frame columns and invalid `circumference_unit` values
    are rejected up front; `completeness` rejects bare strings, non-sequences
    and duplicated requested columns.
  - `standardize.py`: `ZScoreParams.validate` rejects non-Series parameters,
    repeated indices, non-numeric and boolean values; `from_frame` rejects
    non-DataFrame and duplicate-column inputs; `fit`/`transform` reject
    bare-string column arguments, duplicate frame columns and non-`ZScoreParams`
    objects; `fit_transform` rejects missing split labels.
  - `partition.py`: `superblock_index`, `assign_blocks` and `cross_city_holdout`
    require a `Grid`; `assign_blocks` rejects grids too small to populate all
    three splits; `cross_city_holdout` rejects missing cell labels;
    `validate_partition` rejects non-DataFrame/empty blocks, missing block or
    cell split labels and non-boolean/missing hold-out flags;
    `summarise` validates its `PartitionResult` argument.
- New regression tests in `tests/test_data_boundaries.py` covering the grid,
  schema, census, standardisation and partition boundaries above.
- Updated `docs/processing.md` and `docs/data_sources.md` with the new guard
  behaviour and the `RANGE_BOUNDS` table.

### Added

- `pytest.ini` registering the `model` and `integration` markers and setting
  `testpaths = tests`, so the documented `python -m pytest tests/` command runs
  without unknown-marker warnings.
- Optional `matplotlib>=3.7` dependency noted in `requirements.txt` for
  `scripts/label_overlap.py --figure`, alongside the existing optional
  `pyarrow` comment and the Python 3.9+ note.

- `ModelError` in `verdi/errors.py`: the error raised by `verdi.model` when a
  stage input, handoff tensor or loss violates its contract. It records the
  `stage`, `field` and observed `value`, derives from `ValueError` so existing
  guards keep working, and `ModelError.from_problems` aggregates a validation
  pass. Re-exported from `verdi/__init__.py`.
- Shared contract helpers in `verdi/model/contracts.py`: `require_tensor`,
  `require_shape`, `require_same_shape`, `require_batch`, `require_finite`,
  `require_finite_loss`, `require_positive_int`, `require_real`,
  `require_unit_interval` and `require_integer_tensor`. They reject wrong
  ranks/shapes, mismatched batch dimensions, empty batches, NaN or infinite
  entries, non-integer index tensors and out-of-range scalars before a stage
  or loss runs.
- Stage 1, 2 and 3 input contracts: `Stage1` validates feature widths, batch
  alignment, latent handoffs (`(B, 6)`), species/tau arguments and constructor
  dimensions; `Stage2` validates its modality table, query count and head
  divisibility, every `(x_n, xy_n, age_days)` observation, text-embedding
  width, sampling/sigma handoffs and `make_mask` arguments; `Stage3` validates
  attribution shapes, vulnerability thresholds, typed-component weights
  (strictly positive and summing to one), covariance layouts, unit-vector
  lengths and prompt levels.
- Loss guards in `verdi/model/losses.py`: Gaussian factor shapes and
  finiteness, non-empty weak-supervision pair sets with in-range integer
  indices, boolean masks matching the state shape with at least one valid
  position (`allow_empty=True` opts into a zero), paired `r_star`/`r_hat` and
  `z_gt`/`z_sens` handoffs, non-negative finite loss weights and `eta`, and
  finite-loss checks that raise `ModelError` naming the offending term instead
  of returning NaN or inf.
- Regression tests in `tests/test_model.py` for the stage shape/batch/NaN
  contracts, mask dimensions and empty masks, pair indices, positive typology
  weights, loss-weight validation and finite-loss guards.
- Dtype/device contract helpers in `verdi/model/contracts.py`:
  `require_dtype`, `require_floating`, `require_device`, `require_same_dtype`
  and `require_same_device`. Every stage tensor is checked against the model
  parameter dtype/device, loss inputs must share one floating dtype and device,
  and index tensors/masks must live on the tensor they index. `require_finite`
  and `require_finite_loss` also reject `meta` tensors and non-floating loss
  values instead of failing inside backend kernels.
- Explicit stage-handoff validation: `Stage1` checks `sample` is a bool, the
  latent `(B, K)` shapes, `reparameterise` dtype/device, `CrossAttention` 3-D
  widths and `z_base` integer species; `Stage2` checks observation and text
  dtype/device, `FourierFeatures`/`StalenessEmbedding`/`ModalityProjection`
  references, output head shapes and `sample_state`/`sigma` dtype/device;
  `Stage3` checks attribution dtype/device, integer label ranges in
  `Typology.extent`, string species, unit fields and prompt `history`.
- More dtype/device/handoff regression tests in `tests/test_model.py` and
  updated `docs/model_reference.md` contract tables.
- `DataError` in `verdi/errors.py`: the error raised by the `verdi.data`
  modules. It records the offending `field`, the rejected `value` and every
  `problem` found in one validation pass, and `DataError.from_problems`
  aggregates a multi-issue report just like `ConfigError`.
- Schema guards in `verdi/data/schema.py`: `normalise_columns` canonicalises
  column names (whitespace, case, documented aliases, rejecting collisions),
  `validate_table` rejects missing required columns, duplicated `grid_id`
  values, non-numeric or non-finite entries and `lon`/`lat` outside their WGS84
  ranges, and `coerce` normalises names, fills the declared columns with typed
  defaults, recomputes the availability flags and validates the result.
  `write_table` validates before writing, and `read_table` canonicalises names
  and rejects unsupported extensions instead of guessing at a format.
- Boundary checks across the data layer: `verdi/data/grid.py` validates grid
  extents, spacings, origins, dimensions, cell indices and point coordinates
  (finite, positive where required, matching shapes); `verdi/data/census.py`
  rejects unknown cities, missing source fields, non-numeric/infinite/negative
  DBH values and out-of-range coordinates, and requires `geometry_centroids`
  for the Melbourne GeoJSON records; `verdi/data/standardize.py` rejects
  missing/non-numeric/non-finite inputs, uncovered columns, non-positive
  standard deviations and malformed `split`/`fit_on` arguments.
- `validate_partition` in `verdi/data/partition.py`: enforces non-overlapping
  partitions by checking that blocks are assigned once with known split labels,
  that every cell carries exactly one known split inherited from its
  super-block, and that hold-out cells come from the training partition only.
  `make_partition` runs it on every generated split, and `cross_city_holdout`
  validates the cell labels before drawing anything.
- Regression tests in `tests/test_data.py` for the grid guards, schema
  normalisation/validation/coercion, CSV round-trip, z-score parameter guards,
  partition overlap detection and census harmonisation errors.
- `safe_ratio` in `verdi/eval/metrics.py`: explicit zero-division helper that
  returns a configurable default (`nan` by default) when the denominator is
  zero or either operand is non-finite. `verdi/eval/__init__.py` now also
  re-exports `cross_modal_pair_checks`, `LINKED_PAIRS`, `UNLINKED_MAX_R2` and
  `safe_ratio`.
- Regression tests in `tests/test_metrics.py` for constant-target and weighted
  R², mismatched/non-finite/empty inputs, the `nan` semantics of retention,
  C3 gaps and Cohen's d, bootstrap argument validation, strict cross-modal
  thresholds and threshold overrides, missing or conflicting pair errors, DCI
  single-dimension, constant-target and all-zero inputs, alignment-indicator
  shape/`eps` guards, Spearman length and degenerate cases, and the `[0, 1]`
  bounds of calibration error and acceptance statistics.

### Changed

- `verdi/eval/metrics.py` validates every input before scoring: arrays must be
  numeric, non-empty, finite and equally sized, probabilities must lie in
  `[0, 1]`, truth vectors must hold only `0`/`1`, and thresholds, bin counts
  and Lasso penalties are range-checked with `ValueError` naming the offending
  argument. Degenerate cases have documented, consistent semantics: `r2_score`
  scores `1.0` for exact and `0.0` for inexact predictions on a constant target,
  `retention`, `c3_gap` and `cohens_d` return `nan` on zero denominators or
  zero spread, `cmrg` propagates `nan`, `dci_scores` scores weightless latent
  dimensions and constant target columns as `0.0` instead of dividing by zero,
  and `expected_calibration_error` counts predictions of exactly `0.0` in the
  first bin (closed on both sides), skips empty bins and rejects out-of-range
  probabilities or empty inputs instead of returning `nan`.
- `cross_modal_pair_checks` applies its thresholds strictly (a value exactly on
  a threshold fails), accepts `thresholds`/`unlinked_max` overrides for
  sensitivity analyses, and rejects non-finite values, malformed pairs and
  pairs declared both linked and unlinked while still raising `KeyError` for
  missing pairs.
- `AcceptanceCriteria` validates its thresholds on construction (finite,
  non-negative, `0 < alpha < 1`); its `c1`, `c2` and `c3` helpers return `False`
  for non-finite statistics and `c1` rejects a `p_value` outside `[0, 1]`.

- `verdi/model/stage1.py`, `stage2.py`, `stage3.py` and `losses.py` now run
  their contract checks before computation and raise `ModelError` with the
  stage and field named, instead of surfacing bare shape/broadcast errors,
  silently skipping empty masks/pair sets, or letting NaN/inf losses reach the
  optimiser. Handoffs also reject mixed floating dtypes, cross-device tensors
  and non-floating inputs before any arithmetic; the end-to-end loss requires
  finite floating scalars with matching dtype/device, and `weak_supervision_align`
  / `masked_sensor_loss` require their flags to be booleans.
  `verdi/model/stage3.py` supports every declared covariance type
  (`full`, `tied`, `diag`, `spherical`) through `Typology.component_covariance`
  and preserves the expanded covariance in `ClusterContext`; `_as_numpy`
  converts malformed arrays into `ModelError` naming the field.

- `verdi/data/schema.py`, `standardize.py`, `grid.py`, `census.py` and
  `partition.py` now raise `DataError` with the offending column or argument
  named instead of surfacing bare `KeyError`/`ValueError`/`ZeroDivisionError`
  or silently producing `NaN`/`inf` values.
- `verdi/data/__init__.py` re-exports the new public helpers: `coerce`,
  `normalise_columns`, `read_table`, `validate_table`, `write_table`, `fit`,
  `transform`, `to_db_cm`, `completeness` and `validate_partition`.
- `verdi/data/grid.py` `cell_id` returns a string array even when no cell is
  selected, so empty point sets stay well typed.

- `verdi/errors.py` with the shared `VerdiError` base class and the
  `ConfigError` raised by configuration validation. `ConfigError` records the
  offending `field`, the rejected `value` and every `problem` found in one
  validation pass, so a misconfigured run reports everything at once.
- Typed, validated configuration in `verdi/config.py`: a `Config` object now
  bundles the run-level settings (`city`, `data_dir`, `output_dir`, `delta_m`,
  `split_fractions`, `cross_city_holdout`, `partition_seed`,
  `superblock_cells`) with the Stage 1–3, training and metric sections. Every
  field is checked on construction and invalid values fail fast with a message
  naming the field, the value and the acceptable range.
- Reusable validators in `verdi/config.py`: `validate_int`, `validate_real`,
  `validate_fraction`, `validate_bool`, `validate_nonempty_str`,
  `validate_choice`, `validate_path`, `validate_seed`, `validate_device`,
  `validate_int_tuple`, `validate_real_tuple` and `validate_split_fractions`.
- Configuration loading helpers: `Config.from_mapping` (JSON-style nested
  mappings, lists coerced to tuples, unknown keys rejected),
  `Config.replace` (validated copy), `Config.to_dict` (JSON-ready record of
  the settings a run used), `validate_config` and `load_config(path,
  **overrides)` for reading a JSON configuration file with section overrides.
- `verdi/__init__.py` now re-exports the public API: `Config`, the section
  configs, `CONFIG`, `load_config`, `validate_config`, `CITIES`, `VerdiError`
  and `ConfigError`.
- `tests/test_config.py` covering the schema defaults, immutability, split
  ratios, seeds, paths, grid settings, every model/training/metric section,
  aggregated error reporting, the loading helpers and the error hierarchy.
- `verdi/config.py` is now the single place where configuration is validated:
  the model sections (`Stage1Config`, `Stage2Config`, `Stage3Config`,
  `TrainingConfig`, `MetricsConfig`) validate their own fields, and `CITIES`
  is derived from `STUDY_AREAS` instead of being duplicated in the package
  `__init__`.
- `verdi/data/partition.py` validates its split arguments before assigning
  blocks: `assign_blocks` rejects fractions that do not sum to one or are
  outside `(0, 1)`, `cross_city_holdout` restricts the hold-out share to
  `(0, 0.5]`, and `superblock_index` requires a positive block size. Bad calls
  now raise `ConfigError` instead of producing a silently wrong split.

### Fixed

- `verdi/data/grid.py` `_as_float_array` now rejects numeric strings and
  non-numeric object entries (for example `index_of(["10.0"], [10.0])`), as
  documented in `docs/processing.md`, instead of letting NumPy coerce them to
  floats; `tests/test_data_boundaries.py` covers the grid coordinate guards.
- `tests/test_config.py::test_partition_validates_its_split_arguments` now
  builds a real `Grid` instead of the stale `_StubGrid` stand-in (which the
  partition guards reject with `DataError`) and asserts the non-`Grid`
  rejection explicitly, so the documented pytest workflow passes.
