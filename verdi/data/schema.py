"""The per-city output table.

Per-city Parquet files with grid identifiers, UTM/WGS84 coordinates,
standardized V and E vectors, the three resilience labels with availability
flags, dominant species, tree count, data completeness and partition
assignment (Supplementary Section S4.5). Column names are declared in one place so they can
be renamed without touching the label code.

The module also owns the schema guards: :func:`normalise_columns` canonicalises
column names (whitespace, case, documented aliases), :func:`coerce` adds the
declared columns with the right dtypes and :func:`validate_table` rejects
missing required fields, duplicated grid ids, non-numeric or non-finite values
and out-of-range coordinates. Every rejection raises
:class:`verdi.errors.DataError`.

Parquet output needs ``pyarrow``; :func:`write_table` falls back to CSV and
says so, because the dependency is optional in ``requirements.txt``.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..config import LATENT_FACTORS
from ..errors import DataError

#: Vegetation configuration vector (Supplementary Table S8).
V_COLUMNS: List[str] = [
    "species_diversity",      # v1  Shannon H' over species
    "dominant_spp_embed",     # v2  learnable, d = 8
    "tree_count",             # v3  spatial join + count
    "mean_dbh_cm",            # v4  harmonised units
    "canopy_cover_ratio",     # v5  NDVI > 0.4 area / grid area
    "planting_density",       # v6  trees per hectare
    "ndvi_mean",              # v7  summer median, cloud-masked
    "ndvi_std",               # v8  within-grid pixel standard deviation
    "evi_mean",               # v9  EVI summer median
    "health_score",           # v10 census health grade + NDVI deviation
    "canopy_height_m",        # v11 zonal mean of ETH canopy height
    "lai_mean",               # v12 GEE biophysical processor
]

#: Environmental condition vector (Supplementary Table S9).
E_COLUMNS: List[str] = [
    "impervious_ratio",       # e1  WorldCover built-up / grid area
    "building_coverage",      # e2  footprint intersection / grid area
    "building_height_m",      # e3  area-weighted mean
    "sky_view_factor",        # e4  hemispherical viewshed, 200 m
    "hw_ratio",               # e5  length-weighted mean H / W
    "lst_mean_K",             # e6  Landsat 8/9 B10, summer mean
    "lst_max_K",              # e7  Landsat 8/9 B10, summer maximum
    "soil_type_embed",        # e8  WRB class embedding
    "soil_oc_g_kg",           # e9  SoilGrids, 0-30 cm depth-weighted mean
    "soil_clay_pct",          # e10 SoilGrids, 0-30 cm depth-weighted mean
    "solar_rad_kwh",          # e11 SSRD accumulation, annual
    "wind_speed_ms",          # e12 sqrt(u10^2 + v10^2), summer mean
    "dist_green_m",           # e13 Euclidean distance to nearest green space
    "land_use_embed",         # e14 dominant WorldCover class embedding
]

#: Sensing modalities m1-m6 (Supplementary Table S19, Panel A).
MODALITIES: Dict[str, Dict[str, str]] = {
    "m1": {"name": "Satellite multispectral", "resolution": "10-30 m", "frequency": "5-16 d"},
    "m2": {"name": "Thermal infrared (Landsat 8/9 B10)", "resolution": "100 m", "frequency": "16 d"},
    "m3": {"name": "Weather stations", "resolution": "point", "frequency": "hourly"},
    "m4": {"name": "ERA5-Land reanalysis", "resolution": "9 km", "frequency": "hourly"},
    "m5": {"name": "SMAP soil moisture", "resolution": "9 km", "frequency": "2-3 d"},
    "m6": {"name": "Static GIS", "resolution": "vector", "frequency": "static"},
}

#: City-wide (>= 50 % grid coverage) modality availability (Supplementary Table S19, Panel A;
#: Paris also has partial < 50 % coverage for m3 weather stations, giving k = 3-4).
MODALITY_AVAILABILITY: Dict[str, Dict[str, bool]] = {
    "nyc": {"m1": True, "m2": True, "m3": True, "m4": True, "m5": True, "m6": True},
    "paris": {"m1": True, "m2": False, "m3": False, "m4": True, "m5": False, "m6": True},
    "melbourne": {"m1": True, "m2": False, "m3": False, "m4": False, "m5": False, "m6": True},
}

#: Latent factors exported for the typology step.
LATENT_COLUMNS: List[str] = [f"z_{name}" for name in LATENT_FACTORS]

#: Resilient-condition labels (Supplementary Section S4.3).
LABEL_COLUMNS: Tuple[str, ...] = ("R_A", "R_B", "R_C")

#: Availability / hold-out flags.
FLAG_COLUMNS: Tuple[str, ...] = (
    "R_A_available", "R_B_available", "R_C_available", "cross_city_holdout",
)

#: Identifier columns that must be present and unique.
ID_COLUMNS: Tuple[str, ...] = ("grid_id",)

#: Projected (metre) and geographic coordinate columns.
COORD_COLUMNS: Tuple[str, ...] = ("x_utm", "y_utm", "lon", "lat")

#: String-valued columns.
TEXT_COLUMNS: Tuple[str, ...] = ("grid_id", "city", "dominant_species", "partition")

#: Columns the table must carry before it can be used downstream.
REQUIRED_COLUMNS: Tuple[str, ...] = ("grid_id",)

#: Every column that must hold real numbers when present.
NUMERIC_COLUMNS: Tuple[str, ...] = (
    COORD_COLUMNS
    + tuple(V_COLUMNS)
    + tuple(E_COLUMNS)
    + tuple(LATENT_COLUMNS)
    + LABEL_COLUMNS
    + ("tree_count_obs", "completeness")
)

#: Valid WGS84 ranges for the geographic coordinate columns.
COORD_BOUNDS: Dict[str, Tuple[float, float]] = {
    "lon": (-180.0, 180.0),
    "lat": (-90.0, 90.0),
}

#: Common alternative spellings accepted by :func:`normalise_columns`.
COLUMN_ALIASES: Dict[str, str] = {
    "id": "grid_id",
    "grid": "grid_id",
    "gridid": "grid_id",
    "grid_index": "grid_id",
    "city_name": "city",
    "split": "partition",
    "partition_split": "partition",
    "x": "x_utm",
    "y": "y_utm",
    "longitude": "lon",
    "latitude": "lat",
}

#: Valid values of the ``partition`` column.
PARTITION_LABELS: Tuple[str, ...] = ("train", "validation", "test")

#: Finite range checks for numeric columns, as ``(minimum, maximum)``;
#: ``None`` leaves one side unbounded. Checked by :func:`validate_table`.
RANGE_BOUNDS: Dict[str, Tuple[Optional[float], Optional[float]]] = {
    "R_A": (0.0, 1.0),
    "R_B": (0.0, 1.0),
    "R_C": (0.0, 1.0),
    "completeness": (0.0, 1.0),
    "canopy_cover_ratio": (0.0, 1.0),
    "impervious_ratio": (0.0, 1.0),
    "building_coverage": (0.0, 1.0),
    "sky_view_factor": (0.0, 1.0),
    "ndvi_std": (0.0, None),
    "soil_clay_pct": (0.0, 100.0),
    "tree_count": (0.0, None),
    "tree_count_obs": (0.0, None),
}


def columns() -> List[str]:
    """Columns present in the per-city table."""
    return (
        ["grid_id", "x_utm", "y_utm", "lon", "lat", "city"]
        + V_COLUMNS
        + E_COLUMNS
        + LATENT_COLUMNS
        + ["R_A", "R_B", "R_C",
           "R_A_available", "R_B_available", "R_C_available",
           "dominant_species", "tree_count_obs", "completeness", "partition",
           "cross_city_holdout"]
    )


_CANONICAL_LOOKUP: Dict[str, str] = {name.lower(): name for name in columns()}


def normalise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``frame`` with canonical, de-duplicated column names.

    Leading/trailing whitespace, spaces, hyphens and repeated underscores are
    normalised, case is folded onto the declared names and the documented
    aliases (:data:`COLUMN_ALIASES`) are mapped onto their canonical form.
    Two source columns that normalise to the same name raise
    :class:`DataError` instead of silently shadowing one another.
    """
    if not isinstance(frame, pd.DataFrame):
        raise DataError(
            "expected a pandas DataFrame",
            field="table",
            value=type(frame).__name__,
        )
    if frame.columns.has_duplicates:
        duplicates = sorted({str(name) for name in frame.columns[frame.columns.duplicated()]})
        raise DataError("duplicate column names", field="columns", value=duplicates)

    lookup = {name.lower(): name for name in columns()}
    renames: Dict[object, str] = {}
    sources: Dict[str, List[str]] = {}
    for column in frame.columns:
        key = str(column).strip().lower()
        key = re.sub(r"[\s\-]+", "_", key)
        key = re.sub(r"_+", "_", key)
        target = lookup.get(key) or COLUMN_ALIASES.get(key, key)
        renames[column] = target
        sources.setdefault(target, []).append(str(column))

    clashes = {target: names for target, names in sources.items() if len(names) > 1}
    if clashes:
        raise DataError(
            "columns normalise to the same name",
            field="columns",
            value=clashes,
        )

    out = frame.copy()
    out.columns = [renames[column] for column in frame.columns]
    return out


def _as_float(series: pd.Series, column: str) -> pd.Series:
    """Coerce ``series`` to float, raising :class:`DataError` on bad entries."""
    boolean = series.map(lambda value: isinstance(value, (bool, np.bool_)))
    if boolean.any():
        raise DataError(
            f"column {column!r} contains non-numeric values",
            field=column,
            value=["boolean"],
        )
    cleaned = series.astype(object).where(series.notna(), np.nan)
    converted = pd.to_numeric(cleaned, errors="coerce").astype(float)
    bad = series.notna() & converted.isna()
    if bad.any():
        examples = [str(value) for value in series[bad].unique()[:5]]
        raise DataError(
            f"column {column!r} contains non-numeric values",
            field=column,
            value=examples,
        )
    return converted


def _is_missing(value: object) -> bool:
    """Return ``True`` for scalar missing markers (``None``, ``NaN``, ``pd.NA``)."""
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _is_bool_like(values: pd.Series) -> bool:
    """Return ``True`` when every non-missing entry is a boolean or ``0``/``1``."""
    for value in values.dropna().unique():
        if isinstance(value, (bool, np.bool_)):
            continue
        if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
            continue
        if isinstance(value, (float, np.floating)) and float(value) in (0.0, 1.0):
            continue
        return False
    return True


def _as_bool(series: pd.Series, column: str) -> pd.Series:
    """Coerce ``series`` to bool, treating missing entries as ``False``."""
    def convert(value: object) -> bool:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, np.integer)) and value in (0, 1):
            return bool(value)
        if isinstance(value, (float, np.floating)) and value in (0.0, 1.0):
            return bool(value)
        if isinstance(value, str):
            token = value.strip().lower()
            if token in {"true", "1", "yes"}:
                return True
            if token in {"false", "0", "no", ""}:
                return False
        raise DataError(
            f"column {column!r} is not boolean",
            field=column,
            value=repr(value),
        )

    cleaned = series.astype(object).where(series.notna(), False)
    return cleaned.map(convert).astype(bool)


def validate_table(
    table: pd.DataFrame,
    *,
    required: Sequence[str] = REQUIRED_COLUMNS,
    finite: Sequence[str] = (),
    allow_nan: bool = True,
    unique: Sequence[str] = ID_COLUMNS,
) -> pd.DataFrame:
    """Validate ``table`` against the schema and return it unchanged.

    Every problem found in one pass is reported through a single
    :class:`DataError`:

    * missing ``required`` columns;
    * duplicated or missing/blank values in the ``unique`` identifier columns;
    * non-numeric entries in any numeric column (declared columns plus
      ``finite``);
    * infinite values in any numeric column, and missing values in the
      ``finite`` columns (or everywhere when ``allow_nan`` is ``False``);
    * numeric values outside :data:`RANGE_BOUNDS`;
    * ``lon``/``lat`` outside their WGS84 ranges;
    * non-string values in :data:`TEXT_COLUMNS`;
    * ``partition`` values outside :data:`PARTITION_LABELS`;
    * non-boolean or missing entries in :data:`FLAG_COLUMNS`;
    * availability flags that disagree with their label column.
    """
    if not isinstance(table, pd.DataFrame):
        raise DataError(
            "expected a pandas DataFrame",
            field="table",
            value=type(table).__name__,
        )
    if table.columns.has_duplicates:
        duplicates = sorted({str(name) for name in table.columns[table.columns.duplicated()]})
        raise DataError("duplicate column names", field="columns", value=duplicates)
    for name, value in (("required", required), ("finite", finite), ("unique", unique)):
        if isinstance(value, (str, bytes)):
            raise DataError(
                f"{name} must be a sequence of column names",
                field=name,
                value=value,
            )
        try:
            entries = list(value)
        except TypeError as error:
            raise DataError(
                f"{name} must be a sequence of column names",
                field=name,
                value=type(value).__name__,
            ) from error
        bad_entries = [entry for entry in entries if not isinstance(entry, str)]
        if bad_entries:
            raise DataError(
                f"{name} must contain string column names",
                field=name,
                value=[repr(entry) for entry in bad_entries],
            )
        if len(set(entries)) != len(entries):
            raise DataError(
                f"{name} contains duplicate column names",
                field=name,
                value=entries,
            )

    problems: List[str] = []

    missing = [column for column in required if column not in table.columns]
    if missing:
        problems.append(f"missing required column(s): {', '.join(missing)}")

    for column in unique:
        if column not in table.columns:
            continue
        values = table[column]
        missing_ids = values.isna()
        if missing_ids.any():
            problems.append(
                f"column {column!r} has {int(missing_ids.sum())} missing value(s)"
            )
        blank = values.map(
            lambda value: isinstance(value, (str, np.str_)) and not value.strip()
        )
        if blank.any():
            problems.append(
                f"column {column!r} has {int(blank.sum())} blank value(s)"
            )
        mask = values.duplicated(keep=False) & values.notna()
        if mask.any():
            examples = [str(value) for value in values[mask].unique()[:5]]
            problems.append(
                f"duplicate values in {column!r}: {int(mask.sum())} rows, e.g. {examples}"
            )

    numeric = list(dict.fromkeys(
        [column for column in table.columns if column in NUMERIC_COLUMNS]
        + [column for column in finite if column in table.columns]
    ))
    for column in numeric:
        series = table[column]
        try:
            values = _as_float(series, column)
        except DataError as error:
            problems.append(str(error))
            continue
        array = values.to_numpy(dtype=float)
        n_inf = int(np.isinf(array).sum())
        if n_inf:
            problems.append(f"column {column!r} contains {n_inf} non-finite value(s)")
        n_nan = int(np.isnan(array).sum())
        if n_nan and (not allow_nan or column in finite):
            problems.append(f"column {column!r} contains {n_nan} missing value(s)")
        bounds = COORD_BOUNDS.get(column)
        if bounds is not None:
            low, high = bounds
            outside = (array < low) | (array > high)
            if outside.any():
                example = float(array[outside][0])
                problems.append(
                    f"column {column!r} has {int(outside.sum())} value(s) outside "
                    f"[{low:g}, {high:g}], e.g. {example:g}"
                )
        limits = RANGE_BOUNDS.get(column)
        if limits is not None:
            low, high = limits
            outside = np.zeros(array.shape, dtype=bool)
            if low is not None:
                outside |= array < low
            if high is not None:
                outside |= array > high
            outside &= ~np.isnan(array)
            if outside.any():
                example = float(array[outside][0])
                left = "-inf" if low is None else f"{low:g}"
                right = "+inf" if high is None else f"{high:g}"
                problems.append(
                    f"column {column!r} has {int(outside.sum())} value(s) outside "
                    f"[{left}, {right}], e.g. {example:g}"
                )

    for column in TEXT_COLUMNS:
        if column not in table.columns:
            continue
        values = table[column]
        bad = values.map(
            lambda value: (not _is_missing(value))
            and not isinstance(value, (str, np.str_))
        )
        if bad.any():
            examples = [repr(value) for value in values[bad].unique()[:5]]
            problems.append(
                f"column {column!r} must hold strings, e.g. {examples}"
            )

    if "partition" in table.columns:
        values = table["partition"].dropna()
        invalid = values[~values.astype(str).isin(PARTITION_LABELS)]
        if len(invalid):
            examples = sorted({str(value) for value in invalid.unique()})[:5]
            problems.append(
                f"column 'partition' has {len(invalid)} invalid label(s): {examples}"
            )

    for column in FLAG_COLUMNS:
        if column not in table.columns:
            continue
        values = table[column]
        missing_flags = int(values.isna().sum())
        if missing_flags:
            problems.append(
                f"flag column {column!r} contains {missing_flags} missing value(s)"
            )
        elif not _is_bool_like(values):
            problems.append(f"column {column!r} must be boolean")

    for label in LABEL_COLUMNS:
        flag = f"{label}_available"
        if label not in table.columns or flag not in table.columns:
            continue
        flags = table[flag]
        if flags.isna().any() or not _is_bool_like(flags):
            continue  # already reported by the flag check above
        expected = table[label].notna()
        mismatched = flags.astype(bool).ne(expected)
        if mismatched.any():
            problems.append(
                f"column {flag!r} disagrees with {label!r} availability in "
                f"{int(mismatched.sum())} row(s)"
            )

    if problems:
        raise DataError.from_problems(problems, header="invalid table")
    return table


def coerce(table: pd.DataFrame) -> pd.DataFrame:
    """Return the table with every declared column present, named and typed.

    Column names are canonicalised first (:func:`normalise_columns`), missing
    declared columns are added as ``NaN`` (numeric), ``False`` (flags) or
    ``pd.NA`` (text), and the availability flags are recomputed from the label
    columns so a missing label is reported unavailable. The result is checked
    with :func:`validate_table` before being returned in schema order.
    """
    out = normalise_columns(table)
    for column in columns():
        if column not in out.columns:
            if column in NUMERIC_COLUMNS:
                out[column] = np.nan
            elif column in FLAG_COLUMNS:
                out[column] = False
            else:
                out[column] = pd.NA

    for label in LABEL_COLUMNS:
        out[f"{label}_available"] = out[label].notna()

    for column in TEXT_COLUMNS:
        if column in out.columns:
            values = out[column].astype(object)
            out[column] = values.map(lambda value: value.strip() if isinstance(value, str) else value)
    for column in NUMERIC_COLUMNS:
        if column in out.columns:
            out[column] = _as_float(out[column], column)
    for column in FLAG_COLUMNS:
        if column in out.columns:
            out[column] = _as_bool(out[column], column)

    out = validate_table(out, required=REQUIRED_COLUMNS)
    return out[columns()]


def write_table(table: pd.DataFrame, path: str, prefer_parquet: bool = True,
                validate: bool = True) -> str:
    """Write the table as Parquet when ``pyarrow`` is available, else CSV.

    The table is validated against the schema first unless ``validate=False``.
    Returns the path actually written.
    """
    if not isinstance(table, pd.DataFrame):
        raise DataError(
            "expected a pandas DataFrame",
            field="table",
            value=type(table).__name__,
        )
    if not isinstance(path, str) or not path.strip():
        raise DataError("output path must be a non-empty string", field="path", value=path)
    if validate:
        validate_table(table, required=REQUIRED_COLUMNS)
    if prefer_parquet:
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            csv_path = path.rsplit(".", 1)[0] + ".csv"
            try:
                table.to_csv(csv_path, index=False)
            except (OSError, ValueError) as error:
                raise DataError(
                    f"failed to write table to {csv_path!r}: {error}",
                    field="path",
                    value=csv_path,
                ) from error
            return csv_path
        try:
            table.to_parquet(path, index=False)
        except (OSError, ValueError, ImportError) as error:
            raise DataError(
                f"failed to write table to {path!r}: {error}",
                field="path",
                value=path,
            ) from error
        return path
    try:
        table.to_csv(path, index=False)
    except (OSError, ValueError) as error:
        raise DataError(
            f"failed to write table to {path!r}: {error}",
            field="path",
            value=path,
        ) from error
    return path


def read_table(path: str, validate: bool = True) -> pd.DataFrame:
    """Read a table written by :func:`write_table`.

    Column names are canonicalised on read; ``validate`` runs
    :func:`validate_table` on the result. Unsupported extensions raise
    :class:`DataError` rather than being guessed at.
    """
    if not isinstance(path, str) or not path.strip():
        raise DataError("input path must be a non-empty string", field="path", value=path)
    lower = path.lower()
    try:
        if lower.endswith(".parquet"):
            frame = pd.read_parquet(path)
        elif lower.endswith(".csv"):
            frame = pd.read_csv(path)
        elif lower.endswith(".tsv"):
            frame = pd.read_csv(path, sep="\t")
        else:
            raise DataError(
                "unsupported table format; expected .parquet, .csv or .tsv",
                field="path",
                value=path,
            )
    except FileNotFoundError as error:
        raise DataError(
            "table file does not exist", field="path", value=path
        ) from error
    except ImportError as error:
        raise DataError(
            "reading .parquet tables requires pyarrow",
            field="path",
            value=path,
        ) from error
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise DataError(
            f"failed to read table: {error}", field="path", value=path
        ) from error
    frame = normalise_columns(frame)
    if validate:
        validate_table(frame, required=REQUIRED_COLUMNS)
    return frame
