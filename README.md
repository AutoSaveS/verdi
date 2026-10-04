<div align="center">

![VERDI](assets/banner.png)

![Tests](https://img.shields.io/badge/tests-pytest-8CC85A?labelColor=10221C)
![Python](https://img.shields.io/badge/python-3.9%2B-5AAAC8?labelColor=10221C)
![PyTorch](https://img.shields.io/badge/backend-PyTorch-8CC85A?labelColor=10221C)
![License](https://img.shields.io/badge/license-MIT-5AAAC8?labelColor=10221C)

**V**egetation–**E**nvironment **R**esilience **D**iagnostic **I**ntelligence —
proxy-label construction, data processing and the three-stage framework.

</div>

VERDI couples vegetation state and environmental conditions to assess three
operational, proxy-based resilience indicators for urban vegetation, and to
translate the resulting factor readouts into diagnostic narratives. The
implementation covers municipal tree censuses, Sentinel-2 and Landsat imagery,
ERA5-Land reanalysis, SMAP soil moisture and static GIS layers for three
metropolitan areas (New York City, Paris, Melbourne) on a 100 m grid.

> Code accompanying the paper *"From observation to evaluation: Coupling
> vegetation state and environmental conditions for real-time urban vegetation
> resilience assessment"* (Urban Forestry & Urban Greening).

## Contents

The label-construction and data-processing code implements Sections 2.2–2.3 and
Supplementary Section S4 of the paper; the Stage 1–3 model code implements
Sections 2.4–2.5 and Supplementary Sections S1 and S8. Stage 3 returns the
diagnostic prompts. Trained weights, the fine-tuned language model and
processed city datasets are not included; see [Data](#data).

The three labels are operational indicators of selected resilience dimensions;
they do not measure recovery, persistence, functional stability or
post-disturbance regeneration.

## Architecture

```mermaid
flowchart LR
    A["Observed and externally<br/>derived inputs"]:::data --> B["Stage 1<br/>Spatial World Model<br/>coupled latent, K=6"]:::model
    B --> C["Stage 2<br/>Masked Sensor Transformer<br/>fusion under missing modalities"]:::model
    C --> D["Stage 3<br/>attribution, typology,<br/>diagnostic prompts"]:::stage3
    D --> E["Proposed decision support<br/>retrospective scenarios"]:::use
    L["Proxy labels<br/>R*A, R*B, R*C"]:::label -.-> B
    L -.-> C
    classDef data fill:#10221C,stroke:#5AAAC8,color:#E9F4EE
    classDef model fill:#10221C,stroke:#8CC85A,color:#E9F4EE
    classDef label fill:#10221C,stroke:#9FB8AE,color:#E9F4EE
    classDef stage3 fill:#10221C,stroke:#8CC85A,color:#E9F4EE
    classDef use fill:#10221C,stroke:#9FB8AE,color:#E9F4EE
```

## Repository layout

| Path | Purpose |
|---|---|
| `verdi/config.py` | All parameters, their defaults, the typed `Config` and its validation |
| `verdi/errors.py` | Shared `VerdiError`, `ConfigError`, `DataError`, `LabelError` and `ModelError` types |
| `verdi/labels/` | `R*_A`, `R*_B`, `R*_C`, the label contract and the fusion strategies |
| `verdi/data/` | Census harmonisation, grid construction, exclusion rules, z-scores, spatial partitioning, output schema |
| `verdi/model/` | Stages 1–3, their input contracts and their losses |
| `verdi/eval/` | Prediction, representation and calibration metrics |
| `scripts/` | Runnable entry points for the labels and the spatial split |
| `docs/` | Label definitions, data sources, processing rules, model reference |
| `tests/` | Synthetic-data checks of the formulas, the split and the model shapes |
| `conftest.py` | Shared deterministic fixtures (grids, censuses, tables, script runner) |
| `pytest.ini` | pytest discovery root and the registered `model` / `integration` markers |

## Installation

VERDI requires Python 3.9 or newer. Everything is installed from
`requirements.txt`; there is no packaging step and no build extension.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

| Dependency | Used by | Notes |
|---|---|---|
| `numpy`, `pandas`, `scipy` | data layer, labels, metrics, Stage 3 mixture | required; SciPy backs the Spearman correlation and Gaussian mixture density |
| `scikit-learn` | Stage 3 typology clustering | required |
| `torch` | `verdi.model`, `verdi.eval.metrics` | required; tests that need it skip when absent |
| `pytest` | test suite | required |
| `pyarrow` | Parquet output in `verdi.data.schema` | **optional**; `write_table` falls back to CSV and says so |
| `matplotlib` | `scripts/label_overlap.py --figure` | **optional**; only needed for the figure |

`verdi.config` and `verdi.errors` import only the standard library, so
configuration can be validated in a minimal environment.

## Quick start

```bash
# Build the three labels on a synthetic city and write the output table
python scripts/build_labels.py --city nyc --cells 400

# Create and summarise the spatial split for a city
python scripts/make_partition.py --city melbourne

# Agreement between the labels that follows from their construction alone
python scripts/label_overlap.py --cells 4000 --seeds 5

# Run the checks
python -m pytest tests/
```

The scripts find the package from the repository root, so they run from any
directory without `pip install -e .`. `build_labels.py` simulates the city, so
its output exercises the plumbing and the label formulas; replace the synthetic
inputs with the provider data listed in
[docs/data_sources.md](docs/data_sources.md) to build the real tables. Default
script outputs (`data/example_<city>.csv`) and downloads under `data/raw/` are
ignored by Git.

## Command-line scripts

| Script | What it does | Options |
|---|---|---|
| `scripts/build_labels.py` | Simulates a census and a heat-event sample, computes `R_A`, `R_B`, `R_C` and `R_fused`, writes the schema-ordered table | `--city {nyc,paris,melbourne}` (default `nyc`), `--cells N >= 1` (default `400`), `--seed >= 0` (default `0`), `--out PATH` (`.csv`, `.parquet` or `.tsv`, default `data/example_<city>.csv`), `--force` |
| `scripts/make_partition.py` | Builds the city grid, assigns 5Δ × 5Δ super-blocks to train/validation/test, draws the cross-city hold-out and prints the per-split summary | `--city`, `--delta M >= 1` (default `100`), `--seed >= 0` (default `20260101`), `--fractions TRAIN,VAL,TEST` (default `0.7,0.15,0.15`, must sum to 1), `--out PATH` (`.csv`), `--force` |
| `scripts/label_overlap.py` | Measures the Spearman agreement between `R*_A`, `R*_C`, census health and `R*_B` over simulated cities, sweeping the health/condition link | `--cells N` (default `4000`, `>= 200` so one species clears the 500-tree `R*_A` threshold), `--seeds N` (default `5`), `--seed >= 0`, `--out PATH` (`.csv`), `--figure PATH` (`.pdf` or `.png`, needs `matplotlib`) |

Shared conventions, implemented in `scripts/_common.py`:

* **Validated arguments.** Bad integers, fractions, suffixes, directories and
  NUL bytes are rejected before any data is built. Missing output directories
  are created only when their parent is not a regular file, and `--out` must
  name a regular file.
* **Atomic outputs.** Every table is written to a hidden temporary file next to
  the destination and renamed into place only on success, so an interrupted
  run never leaves a half-written file behind. An existing `--out` (or an
  existing CSV produced by a `.parquet` fallback) is only replaced when
  `--force` is passed; `label_overlap.py` also refuses an `--out` and `--figure`
  that name the same file, and checks `matplotlib` before simulating or writing
  `--out`.
* **Output formats.** `build_labels.py` writes `.csv` as comma-separated text
  and `.tsv` as tab-separated text; `.parquet` uses `pyarrow` and falls back to
  a `.csv` file when `pyarrow` is not installed. `make_partition.py` and
  `label_overlap.py --out` always write CSV.
* **Determinism.** The same `--city`, `--cells` and `--seed` reproduce the same
  table byte for byte.
* **Exit codes.** `0` on success, `1` on a rejected argument, failed validation
  or failed write (with an `error:` line on stderr), `2` on a malformed command
  line (`argparse`).

## Proxy labels

| Label | Meaning | Built from | Availability |
|---|---|---|---|
| `R*_A` | Relative cross-environment condition | Census health and within-species NDVI and DBH percentiles | NYC, Melbourne (Paris has no census health field) |
| `R*_B` | Short-term NDVI retention around qualifying heat events | ERA5-Land daily maximum temperature, Sentinel-2 pre/post pairs | Cells with a qualifying event and a cloud-free pair |
| `R*_C` | Relative deviation from a species baseline | Sentinel-2 NDVI | All cells in all three cities; the primary reported target |

```python
from verdi.labels import grid_r_a, grid_r_b, grid_r_c, combine_availability_weighted

r_a = grid_r_a(trees, "nyc", canopy_area_col="canopy_area_m2")
r_b = grid_r_b(pairs, grid_ids)                       # pairs are NdviPair records
r_c = grid_r_c(cell_ndvi, cell_species)               # statistic="median" by default

fused = combine_availability_weighted(labels_frame)   # equal weight over what exists
```

The label contract lives in `verdi/labels/contract.py`: every label is a per-cell
number in `[0, 1]` on one `grid_id` index, `NaN` means "unavailable" and is
never imputed (it is dropped from a cell's weighted mean and the remaining
weights are renormalised), and a cell carries at most one row. Violations raise
`LabelError` naming the label and the offending cells. Formulas, thresholds,
the fusion strategies and the configurable settings are documented in
[docs/labels.md](docs/labels.md).

## Data schemas and validation

`verdi/data/` validates its inputs before computing anything and reports every
problem it finds in one `DataError` (see `verdi/errors.py`), naming the
offending column or argument:

| Function | Checks |
|---|---|
| `schema.normalise_columns` | Whitespace, case and documented aliases (`id` → `grid_id`, `Longitude` → `lon`, …); rejects two columns that normalise to the same name |
| `schema.validate_table` | Missing required columns, duplicated `grid_id`, non-numeric or non-finite values, missing values in finite-required columns, `lon`/`lat` outside their WGS84 ranges |
| `schema.coerce` | Canonical names, every declared column present with the right dtype, availability flags recomputed from the labels, then `validate_table` |
| `grid.grid_from_extent`, `Grid` | Finite positive extents and spacings, finite origin, positive integer grid dimensions, in-bounds cell indices, finite point coordinates with matching shapes |
| `census.harmonise` | Unknown city, missing source fields, non-numeric/infinite/negative DBH, out-of-range coordinates, aligned `geometry_centroids` |
| `standardize.fit`/`transform`/`fit_transform` | Missing/duplicate columns, non-numeric or non-finite values, positive finite standard deviations, known `fit_on` and split labels, a non-empty training partition |
| `partition.validate_partition` | Non-overlapping partitions: one split per cell and per super-block, known split labels only, hold-out cells drawn from training |

```python
from verdi.data import coerce, validate_table, write_table
from verdi.errors import DataError

table = coerce(raw)                      # canonical names, typed columns, flags
validate_table(table, finite=("ndvi_mean",))   # optional stricter pass
try:
    write_table(table, "outputs/nyc.parquet")
except DataError as error:
    print(error.field, error.problems)
```

`write_table` validates before writing and falls back to CSV when `pyarrow` is
absent; `read_table` canonicalises names and rejects unsupported extensions
instead of guessing at a format. `make_partition` runs `validate_partition` on
every split it returns, and `cross_city_holdout` checks the cell labels before
drawing anything. Column names are declared once in `verdi/data/schema.py`
(`V_COLUMNS`, `E_COLUMNS`, `LATENT_COLUMNS`, `LABEL_COLUMNS`, `FLAG_COLUMNS`);
the processing rules are in [docs/processing.md](docs/processing.md).

## Configuration

Every parameter lives in `verdi/config.py`. The module-level constants are the
values of the paper; `Config` bundles the settings of one run into an immutable
object and validates each field on construction, so a bad value fails where it
is defined instead of surfacing later in the data or model code:

```python
from verdi import Config, ConfigError, load_config

config = Config(city="paris", split_fractions=(0.6, 0.2, 0.2))
config.training.device          # 'cpu'
config.to_dict()                # JSON-ready record of the settings
Config.from_json(config.to_json()) == config   # True

# A JSON file plus keyword overrides; nested overrides are merged per section
config = load_config("run.json", training={"batch_size": 128})

# Optional environment overrides (opt-in via env=) and required fields
config = load_config(
    "run.json",
    env={"VERDI_CITY": "paris", "VERDI_TRAINING__BATCH_SIZE": "64"},
    required=("city", "training.lr"),
)

# Invalid settings raise one ConfigError listing every problem found
try:
    Config(city="boston", split_fractions=(0.5, 0.5, 0.5))
except ConfigError as exc:          # also exported as VerdiConfigError
    print(exc.field, exc.problems)   # 'city', all problems in one pass
```

| Field | Meaning | Default |
|---|---|---|
| `city` | Study city; one of `CITIES` (`nyc`, `paris`, `melbourne`) | `"nyc"` |
| `data_dir`, `output_dir` | Raw-data and output directories | `"data"`, `"outputs"` |
| `delta_m` | Grid cell size in metres, `> 0` | `100` |
| `split_fractions` | Train / validation / test shares, each in `(0, 1)`, summing to `1` | `(0.70, 0.15, 0.15)` |
| `cross_city_holdout` | Share of the training partition held out, in `(0, 0.5]` | `0.10` |
| `partition_seed` | Seed of the super-block assignment | `20260101` |
| `superblock_cells` | Side of a super-block in cells | `5` |
| `stage1`, `stage2`, `stage3` | Model sections (Section 2.4, Table S23) | paper values |
| `training` | Optimisation, seeds and loss weights (Table S24) | paper values |
| `metrics` | Calibration, bootstrap and threshold settings | paper values |

`Config.from_mapping` reads JSON-style nested mappings (lists become tuples,
unknown keys are rejected), `Config.from_json` parses the same structure from
a JSON string or UTF-8 bytes (a byte-order mark is accepted), and
`Config.replace` returns a validated copy. `load_config(path, env=...,
required=..., **overrides)` is the single entry point for building a run
configuration; its sources apply in order, each overriding the previous one:

1. the paper defaults of `Config`;
2. `path`, a JSON file (an unreadable, non-UTF-8 or malformed file raises
   `ConfigError` naming the path);
3. `env`, an optional mapping such as `os.environ`; keys that start with
   `env_prefix` (default `"VERDI_"`) name a field — `VERDI_CITY=paris`,
   `VERDI_TRAINING__BATCH_SIZE=64` (a double underscore separates a section
   from its field). Values are decoded as JSON when they parse as JSON and
   kept as plain text otherwise. The environment is never read unless `env`
   is passed, so a run stays reproducible by default;
4. `**overrides` keyword arguments, with nested mappings merged per section.

`required=("city", "training.batch_size")` rejects a load whose file,
environment and overrides leave any listed field unset, reporting every
missing name in one `ConfigError`.

`verdi/__init__.py` re-exports `Config`, the section configs
(`Stage1Config`, `Stage2Config`, `Stage3Config`, `TrainingConfig`,
`MetricsConfig`), `CONFIG`, `CONFIG_SCHEMA`, `SECTION_SCHEMAS`, `FieldSpec`,
`describe_config`, `load_config`, `validate_config`, `CITIES`, every error type
(`VerdiError`, `ConfigError` / `VerdiConfigError`, `DataError`, `LabelError`,
`ModelError`, `MetricError`), `ERROR_CODES`, `error_for_code` and
`__version__`; all package errors derive from `VerdiError`, so callers can
catch one base class. The settings a run used are recorded by `Config.to_dict()`
and summarised in [CHANGELOG.md](CHANGELOG.md).

## Model stages and loss contracts

`verdi/model/` validates each stage's inputs before computing and raises
`ModelError` (a `ValueError`) naming the stage, field and observed shape:

```python
from verdi.errors import ModelError
from verdi.model import Stage1, StageTwoLoss

model = Stage1(d_v=12, d_e=14)
try:
    out = model(v, e)        # v: (B, 12), e: (B, 14), both finite
except ModelError as error:
    print(error.stage, error.field, error.value)
```

Stage 1 checks feature widths, batch alignment and `(B, 6)` latent handoffs;
Stage 2 checks every observation, text-embedding width and sampling handoff;
Stage 3 checks attribution shapes, positive unit-sum typology weights,
covariance layouts and context lengths. In `verdi/model/losses.py` masks must
be boolean with the state shape and at least one valid position
(`allow_empty=True` permits an empty mask or pair set), pair indices must be
in range, supervised targets must arrive in pairs, loss weights must be finite
and non-negative, and a non-finite loss raises `ModelError` instead of
returning NaN. The shared guards live in `verdi/model/contracts.py`
(`require_tensor`, `require_shape`, `require_same_shape`, `require_batch`,
`require_finite`, `require_finite_loss`, `require_positive_int`,
`require_real`, `require_unit_interval`, `require_integer_tensor`). See
[docs/model_reference.md](docs/model_reference.md).

## Common errors and troubleshooting

Every error carries structured attributes, so a failure points at the fix:

| Error | Raised by | Attributes | Typical cause and fix |
|---|---|---|---|
| `ConfigError` (`VerdiConfigError`) | `verdi.config` | `field`, `value`, `problems` | Unknown `city`, split fractions that do not sum to 1, an out-of-range model section value, an unknown key in `Config.from_mapping`/`from_json`/a JSON config or a `VERDI_*` environment variable, a missing `required` field, or an unreadable/non-UTF-8 config file. Fix the named field; `problems` lists all issues from one pass. |
| `DataError` | `verdi.data` | `field`, `value`, `problems` | Missing required column, duplicated `grid_id`, non-numeric or infinite entry, `lon`/`lat` outside WGS84, an unknown census city, non-positive standard deviation, overlapping partition. Run `coerce`/`validate_table` on the frame first. |
| `LabelError` | `verdi.labels` | `label`, `value`, `problems` | Label value outside `[0, 1]`, a repeated cell, missing/unknown/negative/all-zero fusion weights, a quality or `alpha` frame indexed differently from `labels`. Align both frames on `grid_id`; supply one weight per fused label. |
| `ModelError` | `verdi.model` | `stage`, `field`, `value`, `problems` | Wrong rank or width, mismatched batch, empty batch, NaN/inf input, an all-False mask, out-of-range pair indices, a non-positive loss weight or a non-finite loss. Check the reported shape against the stage table. |
| `MetricError` | `verdi.eval.metrics` | `metric`, `field`, `value`, `partial`, `problems` | Empty, non-numeric, non-finite or differently sized arrays; probabilities outside `[0, 1]`; truth vectors holding values other than `0`/`1`; malformed thresholds, bin counts or Lasso penalties. `aggregate_metrics` reports the completed metrics in `partial` alongside every problem. |
| `KeyError` | `verdi.labels.r_a` | — | A Melbourne ULE class below 10 years has no harmonised health grade; such trees are reported instead of silently dropped. |
| `ScriptError` | `scripts/*` | — | Bad `--out` suffix, a directory or non-regular file instead of a file, a file where the output parent directory should be, an existing output (or fallback CSV) without `--force`, or `--figure` without `matplotlib`. Printed as `error: …` with exit status 1. |
| `SystemExit(2)` | `argparse` | — | Malformed command line: unknown option, non-integer `--cells`, or `--fractions` that do not sum to 1. |

All of `ConfigError`, `DataError`, `LabelError`, `ModelError` and `MetricError`
derive from `VerdiError` (and `LabelError`, `ModelError` and `MetricError` also
from `ValueError`), so one `except VerdiError` catches any rejected input.
`ConfigError` is also exported as `VerdiConfigError` (the same class). Each
class has a stable `code` (`VERDI_CONFIG_ERROR`, `VERDI_DATA_ERROR`,
`VERDI_LABEL_ERROR`, `VERDI_MODEL_ERROR`, `VERDI_METRIC_ERROR`) mapped back by
`ERROR_CODES`, and `error_for_code(code)` returns the class for a recorded code
(raising `KeyError` that lists the known codes for an unknown one);
`from_problems` on each class aggregates a multi-issue validation pass into a
single error, and `to_dict()` returns a JSON-friendly record for logs and
scripts.

## Testing

```bash
python -m pytest tests/                    # the whole suite
python -m pytest tests/test_config.py      # one module
python -m pytest tests/ -m "not model"     # exclude the marked PyTorch-only smoke test
python -m pytest tests/ -q --tb=short      # compact report
```

`pytest.ini` sets `testpaths = tests` and registers the `model` and
`integration` markers, so the commands above run without unknown-marker
warnings. `tests/test_model.py` and `tests/test_metrics.py` call
`pytest.importorskip("torch")` at import and skip cleanly when PyTorch or a
scientific dependency is unavailable; `-m "not model"` additionally deselects
the PyTorch-only end-to-end smoke test in `tests/test_pipeline.py`.

| Module | Covers |
|---|---|
| `tests/test_config.py` | Defaults, immutability, split ratios, seeds, paths, every model/training/metric section, aggregated errors, loading helpers, partition argument guards on a real grid, error hierarchy (stdlib only) |
| `tests/test_data.py` | Grid guards, schema normalisation/validation/coercion, CSV round-trip, z-score parameter guards, partition overlap detection, census harmonisation errors |
| `tests/test_data_boundaries.py` | Additional regression coverage for grid, schema, census, standardisation and partition boundaries |
| `tests/test_labels.py` | `R*_A`, `R*_B`, `R*_C` formulas, thresholds and the `LabelError` contract |
| `tests/test_model.py` | Stage shape/batch/NaN contracts, mask dimensions, pair indices, typology weights, loss-weight and finite-loss guards (needs `torch`; skips when absent) |
| `tests/test_metrics.py` | Degenerate-target semantics, bootstrap and calibration guards, cross-modal thresholds, DCI and alignment indicators (needs `torch`; skips when absent) |
| `tests/test_scripts.py` | Argument validation, determinism, exit codes, output formats, schema preflight and atomic writes for the three scripts |
| `tests/test_pipeline.py` | End-to-end smoke tests across config, data, labels, model and metrics (`integration`; one also marked `model`) |

Fixtures come from `conftest.py`: a shared seed (`0`) for every random input, a
locally seeded `rng`, synthetic `tree_census`, `summer_tmax`, `label_table`,
`schema_table`, `tiny_grid` and `study_grid` objects, a `script_runner` that
runs each script in a fresh hash-seeded interpreter, and `torch_module` /
`seeded_torch` fixtures that **skip** rather than fail when PyTorch is not
installed. Tests that need PyTorch skip through `pytest.importorskip("torch")`
(either at module import or inside the test); the registered `model` and
`integration` markers in `pytest.ini` identify the PyTorch-only end-to-end
smoke test and the pipeline smoke tests.

## Data

Raw provider data is not distributed here. The censuses (TreesCount! 2015,
Les Arbres de Paris, Melbourne Urban Forest Visual), imagery and derived
products are obtained from their original providers under their own licences:
Sentinel-2 and Landsat are open (Copernicus, USGS public domain), ERA5-Land and
SMAP are free with attribution, SoilGrids and ESA WorldCover are CC-BY, OSM data
is ODbL, and GHSL is open. Per-variable sources, resolutions, derivations and
the census field mapping are in [docs/data_sources.md](docs/data_sources.md);
the processing rules, exclusion criteria and partition scheme are in
[docs/processing.md](docs/processing.md).

## License

MIT — see [LICENSE](LICENSE). Provider data retains the licence of its source.
