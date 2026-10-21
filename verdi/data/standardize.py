"""Per-city z-score standardisation with saved parameters.

Supplementary Section S4.5: per-city z-scores with parameters saved for inference;
categorical variables use learnable embeddings. Parameters are fitted on the
training partition by default so that validation and test statistics do not
enter the transform; ``fit_on="all"`` fits on the whole city.

Inputs are checked before any statistics are computed: the requested columns
must exist and be unique, the values must be numeric and finite (no ``NaN`` by
default, no ``±inf`` ever) and saved parameters must carry one finite mean and
one positive finite standard deviation per standardised column. Every rejection
raises :class:`verdi.errors.DataError` naming the offending column.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..errors import DataError

#: Valid split labels of the per-city partition.
SPLIT_LABELS: Tuple[str, ...] = ("train", "validation", "test")


@dataclass
class ZScoreParams:
    """Means and standard deviations, one row per standardised column."""
    mean: pd.Series
    std: pd.Series

    def validate(self) -> "ZScoreParams":
        """Check that the parameters cover the same columns and are usable.

        Raises :class:`DataError` when the two Series index different columns,
        when an index repeats a column, when a value is non-numeric, when a
        mean is not finite, or when a standard deviation is not finite and
        strictly positive (dividing by it would produce ``inf``/``NaN``).
        """
        problems: List[str] = []
        if not isinstance(self.mean, pd.Series) or not isinstance(self.std, pd.Series):
            raise DataError(
                "z-score mean and std must be pandas Series",
                field="params",
                value=(type(self.mean).__name__, type(self.std).__name__),
            )
        if self.mean.index.has_duplicates or self.std.index.has_duplicates:
            problems.append("mean and std must not repeat a column")
        if list(self.mean.index) != list(self.std.index):
            problems.append("mean and std must index the same columns")
        for label, series in (("std", self.std), ("mean", self.mean)):
            for column in series.index:
                value = series[column]
                if isinstance(value, (bool, np.bool_)):
                    problems.append(
                        f"{label} for {column!r} must be numeric, got {value!r}"
                    )
                    continue
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    problems.append(
                        f"{label} for {column!r} must be numeric, got {value!r}"
                    )
                    continue
                if label == "std" and (not np.isfinite(number) or number <= 0):
                    problems.append(
                        f"std for {column!r} must be finite and positive, got {value!r}"
                    )
                elif label == "mean" and not np.isfinite(number):
                    problems.append(
                        f"mean for {column!r} must be finite, got {value!r}"
                    )
        if problems:
            raise DataError.from_problems(problems, header="invalid z-score parameters")
        return self

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"mean": self.mean, "std": self.std})

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> "ZScoreParams":
        if not isinstance(frame, pd.DataFrame):
            raise DataError(
                "expected a pandas DataFrame",
                field="frame",
                value=type(frame).__name__,
            )
        if frame.columns.has_duplicates:
            duplicates = sorted({str(name) for name in frame.columns[frame.columns.duplicated()]})
            raise DataError("duplicate column names", field="columns", value=duplicates)
        missing = [name for name in ("mean", "std") if name not in frame.columns]
        if missing:
            raise DataError(
                "z-score parameter frame is missing column(s)",
                field="frame",
                value=missing,
            )
        mean = pd.to_numeric(frame["mean"], errors="coerce").astype(float)
        std = pd.to_numeric(frame["std"], errors="coerce").astype(float)
        return cls(mean=mean, std=std).validate()


def _check_columns(frame: pd.DataFrame, columns: Sequence[str]) -> List[str]:
    """Return the requested columns as a list, rejecting empty/duplicate/missing."""
    if not isinstance(frame, pd.DataFrame):
        raise DataError(
            "expected a pandas DataFrame",
            field="frame",
            value=type(frame).__name__,
        )
    if frame.columns.has_duplicates:
        duplicates = sorted({str(name) for name in frame.columns[frame.columns.duplicated()]})
        raise DataError("duplicate column names in frame", field="frame", value=duplicates)
    if isinstance(columns, (str, bytes)):
        raise DataError(
            "columns must be a sequence of column names",
            field="columns",
            value=columns,
        )
    try:
        cols = [str(column) for column in columns]
    except TypeError as error:
        raise DataError(
            "columns must be a sequence of column names",
            field="columns",
            value=type(columns).__name__,
        ) from error
    if not cols:
        raise DataError("at least one column is required", field="columns", value=cols)
    duplicates = sorted({column for column in cols if cols.count(column) > 1})
    if duplicates:
        raise DataError(
            "duplicate column names requested", field="columns", value=duplicates
        )
    missing = [column for column in cols if column not in frame.columns]
    if missing:
        raise DataError(
            f"frame is missing column(s): {', '.join(missing)}",
            field="columns",
            value=missing,
            problems=[f"missing column {column!r}" for column in missing],
        )
    return cols


def _numeric_block(frame: pd.DataFrame, columns: Sequence[str], *,
                   allow_nan: bool = False) -> pd.DataFrame:
    """Extract ``columns`` as float, rejecting non-numeric/non-finite values."""
    block = pd.DataFrame(index=frame.index)
    problems: List[str] = []
    for column in columns:
        series = frame[column]
        boolean = series.map(lambda value: isinstance(value, (bool, np.bool_)))
        if boolean.any():
            problems.append(
                f"column {column!r} contains non-numeric value(s): booleans"
            )
            continue
        cleaned = series.astype(object).where(series.notna(), np.nan)
        converted = pd.to_numeric(cleaned, errors="coerce").astype(float)
        bad = series.notna() & converted.isna()
        if bad.any():
            examples = [str(value) for value in series[bad].unique()[:5]]
            problems.append(f"column {column!r} contains non-numeric value(s): {examples}")
            continue
        array = converted.to_numpy(dtype=float)
        n_inf = int(np.isinf(array).sum())
        if n_inf:
            problems.append(f"column {column!r} contains {n_inf} non-finite value(s)")
        n_nan = int(np.isnan(array).sum())
        if n_nan and not allow_nan:
            problems.append(f"column {column!r} contains {n_nan} missing value(s)")
        block[column] = converted
    if problems:
        raise DataError.from_problems(problems, header="invalid standardisation input")
    return block


def fit(frame: pd.DataFrame, columns: Sequence[str]) -> ZScoreParams:
    """Fit per-column mean and standard deviation (population, ddof=0).

    Columns with zero spread keep a standard deviation of 1 so the transform
    stays finite; the caller can spot them from ``std == 1`` combined with a
    constant column. Missing or non-finite values in the fitting data are
    rejected, since they would produce ``NaN`` parameters.
    """
    cols = _check_columns(frame, columns)
    values = _numeric_block(frame, cols, allow_nan=False)
    if values.empty:
        raise DataError("cannot fit z-score parameters on an empty frame", field="frame")
    mean = values.mean()
    std = values.std(ddof=0)
    std = std.replace(0.0, 1.0)
    return ZScoreParams(mean=mean, std=std).validate()


def transform(frame: pd.DataFrame, params: ZScoreParams,
              columns: Optional[Iterable[str]] = None, *,
              allow_nan: bool = False) -> pd.DataFrame:
    """Apply saved z-score parameters; returns a copy.

    The parameters must be valid (:meth:`ZScoreParams.validate`) and cover
    every transformed column. Non-finite inputs are rejected unless
    ``allow_nan=True``, in which case missing values pass through as ``NaN``.
    """
    if not isinstance(params, ZScoreParams):
        raise DataError(
            "expected ZScoreParams",
            field="params",
            value=type(params).__name__,
        )
    params.validate()
    cols = list(columns) if columns is not None else list(params.mean.index)
    cols = _check_columns(frame, cols)
    uncovered = [
        column for column in cols
        if column not in params.mean.index or column not in params.std.index
    ]
    if uncovered:
        raise DataError(
            "z-score parameters do not cover column(s)",
            field="columns",
            value=uncovered,
        )
    values = _numeric_block(frame, cols, allow_nan=allow_nan)
    out = frame.copy()
    out[cols] = (values - params.mean[cols]) / params.std[cols]
    return out


def fit_transform(frame: pd.DataFrame, columns: Sequence[str],
                  split: Optional[pd.Series] = None,
                  fit_on: str = "train", *,
                  allow_nan: bool = False) -> Tuple[pd.DataFrame, ZScoreParams]:
    """Fit on one partition and transform the frame.

    ``split`` is a per-row partition label ("train", "validation", "test").
    With ``fit_on="all"`` (or no split supplied) the parameters come from
    every row. An unknown ``fit_on`` label, a scalar or non-1D ``split``, a
    ``split`` whose length does not match the frame, unknown split labels or
    an empty fitting partition all raise :class:`DataError`.
    """
    if fit_on not in SPLIT_LABELS + ("all",):
        raise DataError(
            f"unknown fit_on {fit_on!r}; expected one of "
            f"{', '.join(SPLIT_LABELS + ('all',))}",
            field="fit_on",
            value=fit_on,
        )
    if split is None or fit_on == "all":
        params = fit(frame, columns)
    else:
        if isinstance(split, pd.Series):
            if len(split) != len(frame):
                raise DataError(
                    "split labels must have one entry per row",
                    field="split",
                    value=f"{len(split)} label(s) for {len(frame)} row(s)",
                )
            labels = split if split.index.equals(frame.index) else pd.Series(
                split.to_numpy(), index=frame.index
            )
        else:
            if isinstance(split, (str, bytes)):
                raise DataError(
                    "split must be a one-dimensional sequence of labels",
                    field="split",
                    value=split,
                )
            try:
                raw = np.asarray(split, dtype=object)
            except (TypeError, ValueError) as error:
                raise DataError(
                    "split must be a one-dimensional sequence of labels",
                    field="split",
                    value=type(split).__name__,
                ) from error
            if raw.ndim != 1:
                raise DataError(
                    "split must be one-dimensional",
                    field="split",
                    value=raw.shape,
                )
            if raw.shape[0] != len(frame):
                raise DataError(
                    "split labels must have one entry per row",
                    field="split",
                    value=f"{raw.shape[0]} label(s) for {len(frame)} row(s)",
                )
            labels = pd.Series(raw, index=frame.index)
        unknown = sorted(
            str(label) for label in set(labels.dropna().unique()) - set(SPLIT_LABELS)
        )
        if unknown:
            raise DataError(
                "unknown split labels", field="split", value=unknown
            )
        missing_labels = int(labels.isna().sum())
        if missing_labels:
            raise DataError(
                "split labels must not be missing",
                field="split",
                value=f"{missing_labels} missing label(s)",
            )
        mask = labels == fit_on
        if not mask.any():
            raise DataError(
                f"no rows in the {fit_on!r} partition to fit on",
                field="split",
                value=fit_on,
            )
        params = fit(frame[mask], columns)
    return transform(frame, params, columns, allow_nan=allow_nan), params
