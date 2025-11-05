"""R*_C: relative deviation from a species baseline.

Supplementary Eq. S18:

    R*_C = sigmoid( (NDVI_grid - NDVI~(s)) / sigma_NDVI(s) )

where the baseline and its spread are species-level. This is the only label
available in all three cities and it is the primary target.

The baseline statistic ("median" or "mean") is an argument, and
``apply_minmax`` adds an optional min-max rescaling after the sigmoid.

The builder obeys the label contract of :mod:`verdi.labels.contract`: the
result is a float ``R_C`` series in ``[0, 1]`` indexed by ``grid_id``, cells
whose species has a single observation or a zero spread are ``NaN``, and a
malformed input (misaligned series, non-numeric NDVI, unknown statistic,
incomplete ``baselines`` frame) raises :class:`verdi.errors.LabelError`.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ..config import R_C_APPLY_MINMAX, R_C_BASELINE_STATISTIC
from ..errors import LabelError
from .contract import ensure_label_series

#: Name of the label series this module builds.
LABEL_NAME = "R_C"

#: Baseline statistics describing the species-level NDVI centre.
STATISTICS = ("median", "mean")

#: Columns a species-baseline frame must carry.
BASELINE_COLUMNS = ("baseline", "spread", "n")


def _paired_frame(ndvi: pd.Series, species: pd.Series) -> pd.DataFrame:
    """Align per-cell NDVI with its species label and drop incomplete cells."""
    if not isinstance(ndvi, pd.Series) or not isinstance(species, pd.Series):
        raise LabelError(
            "R*_C needs per-cell NDVI and species Series, got "
            f"{type(ndvi).__name__} and {type(species).__name__}",
            label=LABEL_NAME,
        )
    if not pd.api.types.is_numeric_dtype(ndvi) or pd.api.types.is_bool_dtype(ndvi):
        raise LabelError(
            f"ndvi must be numeric, got dtype {ndvi.dtype}",
            label=LABEL_NAME,
        )
    if ndvi.index.has_duplicates:
        repeated = list(dict.fromkeys(ndvi.index[ndvi.index.duplicated()]))[:5]
        raise LabelError(
            f"R*_C received repeated grid cells {repeated}; a cell carries one row",
            label=LABEL_NAME,
            problems=[f"repeated cells: {repeated}"],
        )
    if not ndvi.index.equals(species.index):
        raise LabelError(
            "ndvi and species are indexed differently "
            f"({len(ndvi)} vs {len(species)} cells); align them on grid_id first so "
            "a cell is never scored against another cell's species",
            label=LABEL_NAME,
            problems=[f"ndvi cells: {len(ndvi)}", f"species cells: {len(species)}"],
        )
    return pd.DataFrame({"ndvi": ndvi.astype(float), "species": species}).dropna()


def species_baseline(
    ndvi: pd.Series,
    species: pd.Series,
    statistic: str = R_C_BASELINE_STATISTIC,
) -> pd.DataFrame:
    """Per-species baseline and spread of NDVI.

    Returns a frame indexed by species with columns ``baseline``,
    ``spread`` and ``n``. ``spread`` is the population standard deviation,
    falling back to NaN for a species with a single observation. Cells with a
    missing NDVI or species are skipped, and an input with no complete cell
    returns an empty frame that still carries the three columns.
    """
    if statistic not in STATISTICS:
        raise LabelError(
            f"baseline statistic must be one of {list(STATISTICS)}, got {statistic!r}",
            label=LABEL_NAME,
            value=statistic,
        )
    frame = _paired_frame(ndvi, species)
    if frame.empty:
        return pd.DataFrame(
            {
                "baseline": pd.Series(dtype=float),
                "spread": pd.Series(dtype=float),
                "n": pd.Series(dtype=int),
            }
        )
    grouped = frame.groupby("species")["ndvi"]
    centre = grouped.median() if statistic == "median" else grouped.mean()
    return pd.DataFrame(
        {"baseline": centre, "spread": grouped.std(ddof=0), "n": grouped.size()}
    )


def _validate_baselines(baselines: pd.DataFrame) -> pd.DataFrame:
    """Require a species-baseline frame with the baseline and spread columns."""
    if not isinstance(baselines, pd.DataFrame):
        raise LabelError(
            "baselines must be a pandas DataFrame indexed by species, got "
            f"{type(baselines).__name__}",
            label=LABEL_NAME,
        )
    missing = [c for c in ("baseline", "spread") if c not in baselines.columns]
    if missing:
        raise LabelError(
            f"baselines is missing {missing}; pass the frame returned by "
            "species_baseline(...) or fit one on the same species",
            label=LABEL_NAME,
            problems=[f"missing baseline columns: {missing}"],
        )
    return baselines


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Logistic sigmoid, evaluated as ``exp(-logaddexp(0, -x))``.

    The ``logaddexp`` form cannot overflow: ``exp(-x)`` for a large negative
    ``x`` would emit a RuntimeWarning and lose precision before underflowing,
    while a z-score on a species with a tiny spread easily reaches that range.
    """
    values = np.asarray(x, dtype=float)
    with np.errstate(invalid="ignore"):
        # NaN z-scores (single-cell or zero-spread species) propagate silently.
        return np.exp(-np.logaddexp(0.0, -values))


def grid_r_c(
    ndvi: pd.Series,
    species: pd.Series,
    statistic: str = R_C_BASELINE_STATISTIC,
    apply_minmax: bool = R_C_APPLY_MINMAX,
    baselines: Optional[pd.DataFrame] = None,
) -> pd.Series:
    """Per-cell ``R*_C`` from a cell's NDVI and its dominant species.

    ``ndvi`` and ``species`` are indexed by grid cell. ``baselines`` can be
    supplied to reuse the fit from another split; by default it is fitted on
    the values passed in.

    Cells whose species has a single individual, or a zero spread, return NaN;
    a split with no complete cell returns an all-NaN series on the same cells.
    """
    frame = _paired_frame(ndvi, species)
    if frame.empty:
        return ensure_label_series(
            pd.Series(np.nan, index=ndvi.index, dtype=float), name=LABEL_NAME
        )

    stats = (
        species_baseline(frame["ndvi"], frame["species"], statistic)
        if baselines is None
        else _validate_baselines(baselines)
    )

    joined = frame.join(stats, on="species")
    spread = joined["spread"].replace(0.0, np.nan)
    z = (joined["ndvi"] - joined["baseline"]) / spread
    values = sigmoid(z.to_numpy(dtype=float))
    out = pd.Series(values, index=joined.index, dtype=float)

    if apply_minmax:
        finite = values[np.isfinite(values)]
        if finite.size and float(finite.max()) > float(finite.min()):
            lo, hi = float(finite.min()), float(finite.max())
            out = (out - lo) / (hi - lo)
    return ensure_label_series(out.reindex(ndvi.index), name=LABEL_NAME)
