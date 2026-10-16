"""Combining the three proxy labels.

Two sets of strategies are implemented:

* Supplementary Table S11 - fusion strategies: fixed
  weights with a grid search (S1), three prediction heads (S2), learnable
  weights conditioned on city and species (S3), and availability-based
  weights from a data-quality score (S4).
* Supplementary Section S4.4 - label combinations:
  R*_C only, equal weights over available labels, availability weights with
  indicator weights, and a multi-head variant sharing the generator.

``R*_C`` alone is the primary configuration.

Every strategy here obeys the label contract of :mod:`verdi.labels.contract`:
the labels are per-cell numbers in ``[0, 1]`` on one grid-cell index, ``NaN``
means "unavailable" and is excluded rather than imputed, and the weights of a
cell are renormalised over the labels that cell actually has. A violation -
a value outside the range, a missing, unknown, negative or all-zero weight
vector, a repeated cell, a misaligned frame or an argument that conflicts with
the chosen strategy - raises :class:`verdi.errors.LabelError` naming the
offending label and cells. :func:`fuse` is the single entry point that
dispatches on a strategy name.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from ..errors import LabelError
from .contract import (
    LABEL_BOUNDS,
    LABELS,
    WEIGHT_SUM_TOL,
    normalise_weights,
    resolve_columns,
    validate_labels,
    validate_tolerance,
    validate_weights,
)

#: Names of the Supplementary Section S4.4 strategies, for scripts and documentation.
STRATEGIES = ("R_C_only", "equal_available", "availability_weighted", "multi_head")

#: Every strategy :func:`fuse` accepts: the combinations above plus the fixed
#: weighted fusion S1 of Supplementary Table S11.
FUSE_STRATEGIES = (
    "R_C_only",
    "equal_available",
    "availability_weighted",
    "fixed_weights",
    "multi_head",
)

#: The extra argument each strategy consumes, keyed by strategy name. Passing
#: an argument of another strategy is rejected as a conflict.
STRATEGY_ARGUMENTS: Dict[str, str] = {
    "fixed_weights": "weights",
    "availability_weighted": "quality",
    "multi_head": "alpha",
}


def _empty_result(index: pd.Index) -> pd.Series:
    """The fused label of a frame with no cells: empty, float, correctly indexed."""
    return pd.Series(np.nan, index=index, dtype=float)


def _check_aligned(frame: pd.DataFrame, labels: pd.DataFrame, *, what: str) -> None:
    """Require ``frame`` to be a DataFrame on the same cells as ``labels``."""
    if not isinstance(frame, pd.DataFrame):
        raise LabelError(
            f"{what} must be a pandas DataFrame indexed like labels, got "
            f"{type(frame).__name__}",
            label=what,
        )
    if frame.index.has_duplicates:
        repeated = list(dict.fromkeys(frame.index[frame.index.duplicated()]))[:5]
        raise LabelError(
            f"{what} repeats grid cells {repeated}; a cell must carry exactly one row",
            label=what,
            problems=[f"{what} repeated cells: {repeated}"],
        )
    if not frame.index.equals(labels.index):
        raise LabelError(
            f"{what} is indexed differently from labels "
            f"({len(frame)} vs {len(labels)} cells); align both frames on grid_id "
            "before fusing so a row is never matched to the wrong cell",
            label=what,
            problems=[f"labels cells: {len(labels)}", f"{what} cells: {len(frame)}"],
        )


def available_matrix(labels: pd.DataFrame, columns: Sequence[str] = LABELS) -> np.ndarray:
    """Boolean availability matrix, one column per label, in ``columns`` order.

    An empty frame yields a ``(0, len(columns))`` matrix so masks stay
    shape-consistent with non-empty batches.
    """
    resolved = resolve_columns(labels, columns)
    if labels.empty:
        return np.zeros((0, len(resolved)), dtype=bool)
    values = validate_labels(labels, resolved)
    return values[list(resolved)].notna().to_numpy(dtype=bool)


def combine_equal(labels: pd.DataFrame, columns: Sequence[str] = LABELS) -> pd.Series:
    """Equal-weight mean over the labels that are available for the cell.

    A cell with no available label returns ``NaN``; an empty frame returns an
    empty float series.
    """
    resolved = resolve_columns(labels, columns)
    if labels.empty:
        return _empty_result(labels.index)
    values = validate_labels(labels, resolved)
    return values.mean(axis=1, skipna=True).astype(float)


def combine_availability_weighted(
    labels: pd.DataFrame,
    quality: Optional[pd.DataFrame] = None,
    columns: Sequence[str] = LABELS,
) -> pd.Series:
    """Availability weights ``w_k = 1[available]`` (Supplementary Section S4.4), optionally
    multiplied by a per-label data-quality score ``q_k`` in [0, 1].

    ``w_k`` proportional to ``q_k`` is strategy S4 of Supplementary Table S11.
    A missing or zero quality score removes a label for that cell; if no label
    of positive weight remains, the cell is ``NaN``.
    """
    resolved = resolve_columns(labels, columns)
    scores = (
        _validate_quality(quality, labels, resolved) if quality is not None else None
    )
    if labels.empty:
        return _empty_result(labels.index)
    values = validate_labels(labels, resolved)
    weights = values.notna().astype(float)
    if quality is not None:
        scores = _validate_quality(quality, labels, resolved)
        weights = weights.mul(scores[list(resolved)].fillna(0.0), axis=1)
    numerator = (values.fillna(0.0) * weights).sum(axis=1)
    denominator = weights.sum(axis=1)
    fused = numerator / denominator.replace(0.0, np.nan)
    return fused.clip(*LABEL_BOUNDS).astype(float)


def _validate_quality(
    quality: pd.DataFrame,
    labels: pd.DataFrame,
    columns: Sequence[str],
) -> pd.DataFrame:
    """Check the per-label data-quality scores ``q_k`` used by strategy S4."""
    try:
        _check_aligned(quality, labels, what="quality")
        return validate_labels(quality, columns)
    except LabelError as error:
        raise LabelError(
            f"quality scores must be numeric fractions in [0, 1] on the label cells: "
            f"{error.message}",
            label="quality",
            problems=list(error.problems) or [error.message],
        ) from error


def weighted_fusion(
    labels: pd.DataFrame,
    weights: Mapping[str, float],
    columns: Sequence[str] = LABELS,
    *,
    require_unit_sum: bool = False,
    tol: float = WEIGHT_SUM_TOL,
) -> pd.Series:
    """Deterministic weighted mean of the labels available for each cell.

        R* = sum_k w_k R*_k / sum_k w_k        (k over the available labels)

    The weights are validated and their summation order is fixed by
    ``columns``, so the result does not depend on the iteration order of
    ``weights`` nor on the scale the caller used: ``{"R_A": 1, "R_B": 1,
    "R_C": 2}`` and ``{"R_A": 0.25, "R_B": 0.25, "R_C": 0.5}`` fuse to the
    same label. A label that is ``NaN`` for a cell, or whose weight is zero,
    leaves both sums and the remaining weights are renormalised over that
    cell; a cell with no available label of positive weight returns ``NaN``.

    ``require_unit_sum=True`` additionally rejects a weight vector that does
    not already sum to one, which is the form Supplementary Table S11 strategy
    S1 is written in. The default accepts any non-negative finite vector with
    a positive total and renormalises it.
    """
    resolved = resolve_columns(labels, columns)
    validated = validate_weights(weights, resolved, require_unit_sum=require_unit_sum, tol=tol)
    if labels.empty:
        return _empty_result(labels.index)
    values = validate_labels(labels, resolved)
    weights_series = pd.Series(validated, dtype=float).reindex(list(resolved))
    usable = values.notna() & (weights_series > 0.0)
    numerator = values.fillna(0.0).mul(weights_series, axis=1).sum(axis=1)
    denominator = usable.mul(weights_series, axis=1).sum(axis=1)
    fused = numerator / denominator.replace(0.0, np.nan)
    return fused.clip(*LABEL_BOUNDS).astype(float)


def combine_fixed_weights(
    labels: pd.DataFrame,
    weights: Dict[str, float],
    columns: Sequence[str] = LABELS,
    *,
    require_unit_sum: bool = False,
    tol: float = WEIGHT_SUM_TOL,
) -> pd.Series:
    """S1: R* = sum_k w_k R*_k, with the weights supplied by the caller.

    ``weights`` is a mapping over label names, for example
    ``{"R_A": 0.3, "R_B": 0.3, "R_C": 0.4}``. Weight selection by grid search
    is left to the caller; every candidate vector is validated by
    :func:`weighted_fusion`, so a negative, non-finite or all-zero candidate
    raises :class:`LabelError` instead of producing an empty target.
    """
    return weighted_fusion(
        labels, weights, columns, require_unit_sum=require_unit_sum, tol=tol
    )


def _validate_logits(
    alpha: pd.DataFrame,
    labels: pd.DataFrame,
    columns: Sequence[str],
    available: np.ndarray,
) -> np.ndarray:
    """Check the per-cell logits of strategy S3 and return them as floats."""
    if not isinstance(alpha, pd.DataFrame):
        raise LabelError(
            "alpha must be a pandas DataFrame of per-cell logits indexed like "
            f"labels, got {type(alpha).__name__}",
            label="alpha",
        )
    missing = [c for c in columns if c not in alpha.columns]
    if missing:
        raise LabelError(
            f"alpha is missing the logit columns {missing}; available columns are "
            f"{list(alpha.columns)}",
            label="alpha",
            problems=[f"missing logit columns: {missing}"],
        )
    _check_aligned(alpha, labels, what="alpha")
    problems = []
    for column in columns:
        raw = alpha[column]
        if not pd.api.types.is_numeric_dtype(raw) or pd.api.types.is_bool_dtype(raw):
            problems.append(f"alpha[{column!r}] must be numeric, got dtype {raw.dtype}")
    if problems:
        raise LabelError.from_problems(problems, header="alpha logits are not numeric")

    logits = alpha[list(columns)].to_numpy(dtype=float)
    # A logit for an unavailable label is ignored, so any value it holds is
    # harmless; a logit for an available label must be finite, because a NaN
    # there would silently reweight the cell.
    poisoned = available & ~np.isfinite(logits)
    if poisoned.any():
        rows, cols = np.where(poisoned)
        shown = ", ".join(
            f"{labels.index[i]}/{columns[j]}={logits[i, j]}"
            for i, j in list(zip(rows, cols))[:5]
        )
        raise LabelError(
            f"alpha has {int(poisoned.sum())} non-finite logit(s) for labels that are "
            f"available: {shown}; fill them or mark the label unavailable",
            label="alpha",
            problems=[f"{int(poisoned.sum())} non-finite logits on available labels"],
        )
    return logits


def combine_learnable_weights(
    labels: pd.DataFrame,
    alpha: pd.DataFrame,
    columns: Sequence[str] = LABELS,
) -> pd.Series:
    """S3: softmax over per-(city, species) logits ``alpha``.

    ``alpha`` is indexed like ``labels`` with one column per label. A label
    that is unavailable for a cell is excluded from the softmax before it is
    taken, so the weights are renormalised over the available labels and a
    missing logit never propagates a NaN into the combined score. Cells with
    no available label return NaN.

    A logit that is non-finite for a label the cell *does* have raises
    :class:`LabelError`: it cannot be masked away and would otherwise turn the
    whole cell into ``NaN``.
    """
    resolved = resolve_columns(labels, columns)
    if labels.empty:
        return _empty_result(labels.index)
    values = validate_labels(labels, resolved)
    available = values.notna().to_numpy(dtype=bool)
    logits = _validate_logits(alpha, labels, resolved, available)
    # A missing label must not enter the softmax: leaving it in would let an
    # unavailable label take weight away from the ones that are present.
    masked = np.where(available, logits, -np.inf)
    row_max = np.max(masked, axis=1, keepdims=True)
    row_max = np.where(np.isfinite(row_max), row_max, 0.0)
    exp = np.exp(masked - row_max)
    total = exp.sum(axis=1, keepdims=True)
    weights = np.divide(exp, total, out=np.zeros_like(exp), where=total > 0)
    weight_frame = pd.DataFrame(weights, index=labels.index, columns=list(resolved))
    fused = (values.fillna(0.0) * weight_frame).sum(axis=1)
    # A cell where every label is unavailable has no softmax mass at all and
    # must stay unavailable rather than collapse to 0.0.
    fused = fused.where(total.ravel() > 0.0, np.nan)
    return fused.clip(*LABEL_BOUNDS).astype(float)


def fuse(
    labels: pd.DataFrame,
    strategy: str = "availability_weighted",
    *,
    columns: Sequence[str] = LABELS,
    weights: Optional[Mapping[str, float]] = None,
    quality: Optional[pd.DataFrame] = None,
    alpha: Optional[pd.DataFrame] = None,
    require_unit_sum: bool = False,
    tol: float = WEIGHT_SUM_TOL,
) -> pd.Series:
    """Fuse the proxy labels with the named strategy.

    ``strategy`` is one of :data:`FUSE_STRATEGIES`:

    * ``"R_C_only"`` - the primary configuration: ``R*_C`` as it stands;
    * ``"equal_available"`` - equal weights over the available labels;
    * ``"availability_weighted"`` - indicator weights, optionally multiplied
      by the per-label ``quality`` scores (strategy S4);
    * ``"fixed_weights"`` - the caller's ``weights`` (strategy S1), validated
      and normalised by :func:`weighted_fusion`;
    * ``"multi_head"`` - softmax over the per-cell logits ``alpha`` (S3).

    An unknown strategy, an argument the strategy does not use, or a missing
    argument it does need raises :class:`LabelError` listing what was expected.
    """
    if strategy not in FUSE_STRATEGIES:
        raise LabelError(
            f"unknown fusion strategy {strategy!r}; choose one of {list(FUSE_STRATEGIES)}",
            label="strategy",
            value=strategy,
            problems=[f"unknown strategy: {strategy!r}"],
        )
    supplied = {"weights": weights, "quality": quality, "alpha": alpha}
    used = STRATEGY_ARGUMENTS.get(strategy)
    conflicting = sorted(
        name for name, value in supplied.items() if value is not None and name != used
    )
    if conflicting:
        raise LabelError(
            f"strategy {strategy!r} does not use {conflicting}; it combines the "
            "labels as they stand, so drop those arguments or switch strategy",
            label="strategy",
            value=strategy,
            problems=[f"unused arguments for {strategy!r}: {conflicting}"],
        )

    if strategy == "R_C_only":
        resolved = resolve_columns(labels, columns)
        if "R_C" not in resolved:
            raise LabelError(
                "'R_C_only' needs the R_C column to be among the fused labels "
                f"{list(resolved)}",
                label="R_C",
            )
        if labels.empty:
            return _empty_result(labels.index)
        return validate_labels(labels, ("R_C",))["R_C"].astype(float)
    if strategy == "equal_available":
        return combine_equal(labels, columns)
    if strategy == "availability_weighted":
        return combine_availability_weighted(labels, quality=quality, columns=columns)
    if strategy == "multi_head":
        if alpha is None:
            raise LabelError(
                "strategy 'multi_head' needs the per-cell logits alpha=DataFrame(...)",
                label="alpha",
            )
        return combine_learnable_weights(labels, alpha, columns)
    if weights is None:
        raise LabelError(
            "strategy 'fixed_weights' needs weights={'R_A': ..., 'R_B': ..., 'R_C': ...}",
            label="weights",
        )
    return weighted_fusion(
        labels, weights, columns, require_unit_sum=require_unit_sum, tol=tol
    )


def normalised_weight_vector(
    weights: Mapping[str, float],
    columns: Sequence[str] = LABELS,
) -> Tuple[float, ...]:
    """The validated, unit-sum weights of ``columns``, in ``columns`` order.

    Exposed so a caller (a grid search over strategy S1, for example) can
    validate and record the weight vector it is about to fuse with.
    """
    resolved = tuple(columns)
    validated = normalise_weights(weights, resolved)
    return tuple(validated[column] for column in resolved)
