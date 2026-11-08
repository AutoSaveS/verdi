"""The contract every proxy-label builder and fusion strategy shares.

All three labels are defined on the same grid-cell index and share the same
value range:

* ``R_A``, ``R_B`` and ``R_C`` are per-cell numbers in :data:`LABEL_BOUNDS`,
  that is ``[0, 1]``;
* ``NaN`` means "label unavailable for this cell" and is never a value. No
  fusion imputes it: an unavailable label is dropped from the weighted mean of
  its cell and the remaining weights are renormalised;
* a per-cell label series holds at most one value per grid cell.

The helpers here enforce that contract at the boundary of the builders
(``verdi.labels.r_a``, ``r_b``, ``r_c``) and of the fusion strategies
(``verdi.labels.fusion``). A violation raises :class:`verdi.errors.LabelError`
naming the label, the offending cells and the rejected values, instead of
silently producing a distorted model target.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..errors import LabelError

#: Canonical label names, in the order they are combined by fusion.
LABELS: Tuple[str, ...] = ("R_A", "R_B", "R_C")

#: Inclusive value range of every proxy label.
LABEL_BOUNDS: Tuple[float, float] = (0.0, 1.0)

#: Name of the index shared by the per-cell label series.
INDEX_NAME = "grid_id"

#: Absolute tolerance used when checking that weights sum to one.
WEIGHT_SUM_TOL = 1e-6

#: Maximum fraction of unavailable labels allowed in a fused cell or in a
#: label frame, by default. ``1.0`` allows every cell to be all-``NaN``;
#: smaller values reject frames or cells with too little label coverage.
MAX_MISSING_RATIO: float = 1.0

#: Maximum fraction of conflicting (disagreeing) labels allowed in a fused
#: cell, by default. A conflict is a pair of available labels whose values
#: differ by more than :data:`CONFLICT_TOL`. ``1.0`` disables conflict
#: rejection; ``0.0`` rejects any pair that disagrees.
MAX_CONFLICT_RATIO: float = 1.0

#: Absolute distance above which two available label values are considered
#: to be in conflict.
CONFLICT_TOL: float = 0.2

#: Priority order used when ``resolve_conflicts`` must pick a surviving label
#: for a conflicting cell: the primary label ``R_C`` wins first, then ``R_B``
#: and ``R_A``. Lower index means higher priority.
LABEL_PRIORITY: Tuple[str, ...] = ("R_C", "R_B", "R_A")


def validate_ratio(
    ratio: float,
    *,
    name: str = "ratio",
    upper: float = 1.0,
) -> float:
    """Validate a finite ratio in ``[0, upper]`` and return it as a float.

    Missing and conflict ratios are fractions of cells or label pairs, so a
    negative or non-finite value is always a programming mistake and a value
    above ``upper`` cannot be satisfied by any input.
    """
    value = validate_tolerance(ratio, name=name)
    if value > upper:
        raise LabelError(
            f"{name} must lie in [0, {upper:g}], got {ratio!r}",
            label=name,
            value=ratio,
            problems=[f"{name} exceeds its upper bound {upper:g}: {ratio!r}"],
        )
    return value


def validate_conflict_tol(tol: float) -> float:
    """Validate the tolerance that separates agreement from label conflict.

    Values outside ``[0, 1]`` are rejected: a negative tolerance would make
    every pair conflict, and one above the label range would make no pair
    conflict at all.
    """
    return validate_ratio(
        tol, name="conflict_tol", upper=LABEL_BOUNDS[1] - LABEL_BOUNDS[0]
    )


def _is_numeric(series: pd.Series) -> bool:
    """True for real-valued columns; booleans are not label values."""
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _sample(entries: Sequence[Tuple[object, float]], limit: int = 5) -> str:
    """Render the first ``limit`` ``(cell, value)`` pairs of an offender list."""
    shown = ", ".join(f"{key}={value:g}" for key, value in list(entries)[:limit])
    extra = len(entries) - limit
    return f"{shown} (+{extra} more)" if extra > 0 else shown


def _repeated(index: pd.Index) -> List[object]:
    """The repeated entries of ``index``, in first-appearance order."""
    return list(dict.fromkeys(index[index.duplicated()]))[:5]


def resolve_names(columns: Sequence[str], *, what: str = "columns") -> Tuple[str, ...]:
    """Validate a sequence of label names and return it as a tuple.

    A bare string is rejected: iterating it would split ``"R_C"`` into single
    characters and report three missing columns instead of one mistake. Empty
    sequences, non-string entries and repeated names are rejected for the same
    reason: every fusion names each participating label exactly once.
    """
    if isinstance(columns, (str, bytes)):
        shown = columns.decode() if isinstance(columns, bytes) else columns
        raise LabelError(
            f"{what} must be a sequence of label names such as ('R_C',), got the "
            f"bare string {shown!r}",
            label=what,
            value=shown,
            problems=[f"{what} is a bare string: {shown!r}"],
        )
    try:
        resolved = tuple(columns)
    except TypeError:
        raise LabelError(
            f"{what} must be a sequence of label names, got {type(columns).__name__}",
            label=what,
            problems=[f"{what} is not iterable"],
        ) from None
    if not resolved:
        raise LabelError(
            "at least one label column is required; pass columns=('R_C',) to fuse "
            "a single label",
            label=what,
            problems=[f"{what} must name at least one label"],
        )
    invalid = [name for name in resolved if not isinstance(name, str) or not name.strip()]
    if invalid:
        raise LabelError(
            f"{what} must contain non-empty label names, got {invalid!r}",
            label=what,
            problems=[f"invalid label names: {invalid!r}"],
        )
    duplicated = sorted({c for c in resolved if resolved.count(c) > 1})
    if duplicated:
        raise LabelError(
            f"label columns {duplicated} are listed more than once; a label may take "
            "part in a fusion at most once",
            label=what,
            problems=[f"duplicated label columns: {duplicated}"],
        )
    return resolved


def validate_tolerance(tol: float, *, name: str = "tol") -> float:
    """Validate a non-negative finite tolerance and return it as a float."""
    if isinstance(tol, bool) or not isinstance(tol, (int, float, np.integer, np.floating)):
        raise LabelError(
            f"{name} must be a real number, got {tol!r}",
            label=name,
            value=tol,
        )
    value = float(tol)
    if not math.isfinite(value) or value < 0.0:
        raise LabelError(
            f"{name} must be a finite number >= 0, got {tol!r}",
            label=name,
            value=tol,
            problems=[f"invalid tolerance: {tol!r}"],
        )
    return value


def _resolve_bounds(bounds: Tuple[float, float]) -> Tuple[float, float]:
    """Validate the inclusive ``(low, high)`` bounds of a label range."""
    if isinstance(bounds, (str, bytes)):
        raise LabelError(
            f"label bounds must be a (low, high) pair, got the bare string {bounds!r}",
            label="bounds",
            value=bounds,
            problems=[f"invalid bounds: {bounds!r}"],
        )
    try:
        pair = tuple(bounds)
    except TypeError:
        raise LabelError(
            f"label bounds must be a (low, high) pair, got {type(bounds).__name__}",
            label="bounds",
            problems=[f"bounds is not iterable: {bounds!r}"],
        ) from None
    if len(pair) != 2:
        raise LabelError(
            f"label bounds must hold exactly two numbers (low, high), got {pair!r}",
            label="bounds",
            value=bounds,
            problems=[f"invalid bounds: {pair!r}"],
        )
    numbers: List[float] = []
    for raw in pair:
        if isinstance(raw, bool) or not isinstance(raw, (int, float, np.integer, np.floating)):
            raise LabelError(
                f"label bounds must be real numbers, got {raw!r}",
                label="bounds",
                value=raw,
                problems=[f"non-numeric bound: {raw!r}"],
            )
        numbers.append(float(raw))
    low, high = numbers
    if not (math.isfinite(low) and math.isfinite(high)) or low > high:
        raise LabelError(
            f"label bounds must be finite with low <= high, got ({low!r}, {high!r})",
            label="bounds",
            value=bounds,
            problems=[f"invalid bounds: ({low!r}, {high!r})"],
        )
    return low, high


def resolve_columns(
    labels: pd.DataFrame,
    columns: Sequence[str] = LABELS,
) -> Tuple[str, ...]:
    """Check that ``labels`` carries ``columns`` and return them as a tuple.

    ``columns`` may be any non-empty subset of the label columns, in any order.
    The order is preserved and fixes the summation order of every fusion, so a
    result never depends on dictionary iteration order. A bare string, empty
    sequence, repeated label or non-string entry is rejected before the frame is
    inspected.
    """
    resolved = resolve_names(columns)
    if not isinstance(labels, pd.DataFrame):
        raise LabelError(
            "labels must be a pandas DataFrame indexed by grid cell, got "
            f"{type(labels).__name__}",
            label="labels",
        )
    missing = [c for c in resolved if c not in labels.columns]
    if missing:
        raise LabelError(
            f"labels frame is missing the columns {missing}; available columns are "
            f"{list(labels.columns)}",
            label="columns",
            problems=[f"missing label columns: {missing}"],
        )
    if labels.index.has_duplicates:
        repeated = _repeated(labels.index)
        raise LabelError(
            "labels frame repeats grid cells "
            f"{repeated}; a cell must carry exactly one row",
            label="labels",
            problems=[f"repeated cells: {repeated}"],
        )
    return resolved


def check_label_range(
    values: pd.DataFrame,
    columns: Sequence[str] = LABELS,
    *,
    bounds: Tuple[float, float] = LABEL_BOUNDS,
    max_reported: int = 5,
) -> pd.DataFrame:
    """Reject finite label values outside ``bounds``; ``NaN`` stays allowed.

    Infinite values are rejected as out of range, because a label is a bounded
    score and ``inf`` cannot be imputed away.
    """
    low, high = _resolve_bounds(bounds)
    if (
        isinstance(max_reported, bool)
        or not isinstance(max_reported, (int, np.integer))
        or max_reported < 1
    ):
        raise LabelError(
            f"max_reported must be an integer >= 1, got {max_reported!r}",
            label="max_reported",
            value=max_reported,
        )
    problems: List[str] = []
    for column in columns:
        series = values[column].astype(float)
        array = series.to_numpy(dtype=float)
        outside = ~np.isnan(array) & ((array < low) | (array > high))
        if not outside.any():
            continue
        offenders = [(idx, float(val)) for idx, val in series[outside].items()]
        problems.append(
            f"{column} has {len(offenders)} value(s) outside [{low:g}, {high:g}]: "
            f"{_sample(offenders, max_reported)}"
        )
    if problems:
        raise LabelError.from_problems(
            problems,
            header=f"label values must lie in [{low:g}, {high:g}]",
        )
    return values


def validate_labels(
    labels: pd.DataFrame,
    columns: Sequence[str] = LABELS,
    *,
    bounds: Tuple[float, float] = LABEL_BOUNDS,
) -> pd.DataFrame:
    """Return the numeric float view of ``columns`` after the contract checks.

    Checked in order: the input is a DataFrame carrying the columns, no cell is
    repeated, every column is real-valued and every finite value lies in
    ``bounds``. ``NaN`` is allowed and means "unavailable for this cell". An
    empty frame is valid and yields an empty float frame.
    """
    resolved = resolve_columns(labels, columns)
    if labels.empty:
        return pd.DataFrame(
            {column: pd.Series(np.nan, index=labels.index, dtype=float) for column in resolved},
            index=labels.index,
            columns=list(resolved),
        )
    problems: List[str] = []
    series: Dict[str, pd.Series] = {}
    for column in resolved:
        raw = labels[column]
        if not _is_numeric(raw):
            problems.append(f"{column} must be numeric, got dtype {raw.dtype}")
            continue
        series[column] = raw.astype(float)
    if problems:
        raise LabelError.from_problems(problems, header="label frame is not numeric")
    frame = pd.DataFrame(series, index=labels.index, columns=list(resolved))
    return check_label_range(frame, resolved, bounds=bounds)


def ensure_label_series(
    values: pd.Series,
    *,
    name: str,
    index: Optional[pd.Index] = None,
    bounds: Tuple[float, float] = LABEL_BOUNDS,
) -> pd.Series:
    """Return ``values`` as the canonical float series of one proxy label.

    The result is a ``float64`` series named ``name``, indexed by ``index``
    when one is supplied (cells that received no value become ``NaN``), holding
    no repeated cell and no value outside ``bounds``.
    """
    if not isinstance(name, str) or not name.strip():
        raise LabelError(
            f"a label series needs a non-empty name, got {name!r}",
            label="name",
            value=name,
            problems=[f"invalid label name: {name!r}"],
        )
    series = values if isinstance(values, pd.Series) else pd.Series(values)
    if not _is_numeric(series):
        raise LabelError(
            f"{name} must hold real numbers, got dtype {series.dtype}",
            label=name,
            problems=[f"{name} dtype {series.dtype} is not numeric"],
        )
    if series.index.has_duplicates:
        repeated = _repeated(series.index)
        raise LabelError(
            f"{name} repeats grid cells {repeated}; a cell must carry exactly one value",
            label=name,
            problems=[f"{name} repeated cells: {repeated}"],
        )
    numeric = series.astype(float)
    if index is not None:
        if index.has_duplicates:
            repeated = _repeated(index)
            raise LabelError(
                f"{name} cannot be aligned to an index that repeats {repeated}",
                label=name,
                problems=[f"repeated cells: {repeated}"],
            )
        numeric = numeric.reindex(index)
    if numeric.index.name is None:
        numeric.index.name = INDEX_NAME
    check_label_range(numeric.to_frame(name=name), [name], bounds=bounds)
    numeric.name = name
    return numeric.astype(float)


def validate_weights(
    weights: Mapping[str, float],
    columns: Sequence[str] = LABELS,
    *,
    require_unit_sum: bool = False,
    tol: float = WEIGHT_SUM_TOL,
) -> Dict[str, float]:
    """Validate a per-label weight mapping and return it as floats.

    A usable weight vector names every label being fused, names nothing else,
    holds finite non-negative numbers and has a positive total; otherwise the
    weighted mean is undefined for at least one cell. With
    ``require_unit_sum`` the total must also equal one within ``tol``, which is
    the form Supplementary Table S11 strategy S1 is written in. ``tol`` must be
    a finite non-negative number; a negative tolerance would reject even an
    exactly unit-sum vector.
    """
    tol = validate_tolerance(tol)
    if not isinstance(weights, Mapping):
        raise LabelError(
            "weights must be a mapping from label name to number, got "
            f"{type(weights).__name__}",
            label="weights",
        )
    resolved = resolve_names(columns)
    missing = [c for c in resolved if c not in weights]
    unknown = [key for key in weights if key not in resolved]
    problems: List[str] = []
    if missing:
        problems.append(
            f"no weight for {missing}; pass one weight per fused label {list(resolved)}"
        )
    if unknown:
        problems.append(
            f"weights name {unknown}, which is not being fused; valid keys are "
            f"{list(resolved)}"
        )
    if problems:
        raise LabelError.from_problems(problems, header="label weights do not match the fused labels")

    validated: Dict[str, float] = {}
    problems = []
    for column in resolved:
        raw = weights[column]
        if isinstance(raw, bool) or not isinstance(raw, (int, float, np.integer, np.floating)):
            problems.append(f"weights[{column!r}] must be a real number, got {raw!r}")
            continue
        number = float(raw)
        if not math.isfinite(number):
            problems.append(f"weights[{column!r}] must be finite, got {raw!r}")
            continue
        if number < 0.0:
            problems.append(f"weights[{column!r}] must be >= 0, got {number:g}")
            continue
        validated[column] = number
    if problems:
        raise LabelError.from_problems(problems, header="invalid label weights")

    total = sum(validated.values())
    if not total > 0.0:
        raise LabelError(
            f"label weights sum to {total:g}; at least one weight must be positive, "
            "otherwise the fused label is undefined for every cell",
            label="weights",
            value=total,
            problems=[f"weights sum to {total:g}"],
        )
    if require_unit_sum and abs(total - 1.0) > tol:
        raise LabelError(
            f"label weights sum to {total:g}, not 1 (tolerance {tol:g}); pass "
            "require_unit_sum=False to renormalise, or rescale the weights",
            label="weights",
            value=total,
            problems=[f"weights sum to {total:g}, expected 1 ± {tol:g}"],
        )
    return validated


def normalise_weights(
    weights: Mapping[str, float],
    columns: Sequence[str] = LABELS,
    *,
    tol: float = WEIGHT_SUM_TOL,
) -> Dict[str, float]:
    """Validate ``weights`` and rescale them to sum to exactly one.

    Renormalising makes a fusion invariant to the scale of the weight vector:
    ``{"R_A": 1, "R_B": 1, "R_C": 2}`` and ``{"R_A": 0.25, "R_B": 0.25, "R_C": 0.5}``
    give the same result.
    """
    validated = validate_weights(weights, columns, tol=tol)
    total = sum(validated.values())
    if abs(total - 1.0) <= tol:
        return validated
    return {column: value / total for column, value in validated.items()}
