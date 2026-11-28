"""Evaluation metrics for the VERDI experiments (Tables 5-9; Supplementary Sections S5-S9).

Validation and degenerate-case policy
-------------------------------------
Every helper in this module validates its inputs before computing a score, so
a malformed call fails where it is made instead of producing a silent ``nan``
or an off-by-one binned statistic:

* Array arguments must be numeric, non-empty, finite and (where a pair of
  arrays is consumed) of the same size; a violation raises :class:`ValueError`
  naming the offending argument. Scalars are accepted only where the metric
  is defined on scalar summaries and must be real numbers.
* Probabilities must lie in ``[0, 1]`` and truth/label arrays must hold only
  ``0``/``1`` values; thresholds and bin counts are range-checked.
* Zero-division semantics are explicit and consistent: scalar ratios with an
  undefined denominator (``retention``, ``c3_gap``) and standardised effect
  sizes with zero spread (``cohens_d``) return ``nan`` rather than ``inf`` or
  ``0.0``; a constant target passed to :func:`r2_score` scores ``1.0`` for
  exact predictions and ``0.0`` otherwise, matching the scikit-learn
  convention; latent dimensions or target factors that receive no weight in
  :func:`dci_scores` (the "absent class" case) contribute ``0.0`` instead of
  an undefined entropy. Acceptance helpers treat ``nan`` as "criterion not
  met".
* Classification helpers (:func:`classification_report`, :func:`binary_metrics`,
  :func:`multiclass_accuracy`, :func:`balanced_accuracy`) treat an empty
  prediction as a hard error naming ``y_pred``: it is always a caller bug,
  never a degenerate score. ``NaN``/``inf`` inputs are rejected everywhere
  instead of propagating silently. Zero-division in precision, recall, F1 or
  per-class recall returns ``0.0`` (no positive predictions, no support or an
  absent predicted class), while ``balanced_accuracy`` returns ``nan`` when no
  class has support and ``macro_averages`` ignores undefined per-class recalls.
  A class present in only one of ``y_true`` and ``y_pred`` is still reported
  (with zero support or zero predictions as appropriate); pass
  ``strict_labels=False`` to accept label alphabets that differ only by an
  absent class, or ``strict_labels=True`` to reject any mismatch. A
  single-class target with single-class predictions is scored normally and
  flagged ``single_class=True`` in the report so callers do not mistake a
  trivial 100 % score for evidence of skill.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from ..errors import MetricError

__all__ = [
    "ALIGNMENT_PAIRS",
    "AcceptanceCriteria",
    "LINKED_PAIRS",
    "MetricError",
    "UNLINKED_MAX_R2",
    "aggregate_metrics",
    "alignment_indicators",
    "balanced_accuracy",
    "binary_metrics",
    "c3_gap",
    "classification_report",
    "cmra",
    "cmrg",
    "cohens_d",
    "cross_modal_pair_checks",
    "dci_scores",
    "expected_calibration_error",
    "mae",
    "macro_averages",
    "multiclass_accuracy",
    "paired_bootstrap_ci",
    "r2_score",
    "retention",
    "rho_target",
    "rmse",
    "safe_ratio",
]


# --------------------------------------------------------------------------
# Input validation helpers
# --------------------------------------------------------------------------

def _metric(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Tag validation errors with the public metric name that raised them.

    Helpers attach the offending ``field`` and ``value`` but do not know which
    public metric called them; this decorator fills in ``metric`` on the way
    out and converts any stray :class:`ValueError` into a :class:`MetricError`
    so callers always receive the structured type.
    """

    def decorate(function: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return function(*args, **kwargs)
            except MetricError as exc:
                if exc.metric is None:
                    exc.metric = name
                    exc.context["metric"] = name
                raise
            except ValueError as exc:
                raise MetricError(str(exc), metric=name) from exc

        return wrapper

    return decorate


def _as_float_array(values: Any, name: str, *, allow_scalar: bool = False) -> np.ndarray:
    """Coerce ``values`` to a finite float array or raise :class:`MetricError`."""
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise MetricError(
            f"{name} must be numeric, got {type(values).__name__}",
            field=name,
            value=type(values).__name__,
        ) from exc
    if array.ndim == 0 and not allow_scalar:
        raise MetricError(
            f"{name} must be an array, got the scalar {array.item()!r}",
            field=name,
            value=array.item(),
        )
    if array.size == 0:
        raise MetricError(f"{name} is empty", field=name, value=0)
    if not np.all(np.isfinite(array)):
        n_bad = int(np.count_nonzero(~np.isfinite(array)))
        raise MetricError(
            f"{name} contains {n_bad} non-finite value(s)",
            field=name,
            value=n_bad,
        )
    return array


def _as_1d_float(values: Any, name: str) -> np.ndarray:
    """Coerce ``values`` to a flat, non-empty, finite float vector."""
    return _as_float_array(values, name).ravel()


def _as_scalar(value: Any, name: str) -> float:
    """Coerce ``value`` to a float (non-finite values are returned as-is)."""
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise MetricError(
            f"{name} must be a real number, got {value!r}",
            field=name,
            value=value,
        ) from exc


def _require_finite_scalar(value: Any, name: str) -> float:
    """Coerce ``value`` to a finite float or raise :class:`MetricError`."""
    scalar = _as_scalar(value, name)
    if not np.isfinite(scalar):
        raise MetricError(
            f"{name} must be finite, got {scalar!r}",
            field=name,
            value=scalar,
        )
    return scalar


def _require_same_size(a: np.ndarray, name_a: str, b: np.ndarray, name_b: str) -> None:
    if a.size != b.size:
        raise MetricError(
            f"{name_a} and {name_b} must have the same number of elements, "
            f"got {a.shape} and {b.shape}",
            field=name_a,
            value={"expected": int(a.size), "got": int(b.size)},
        )


def _paired_vectors(a: Any, b: Any, name_a: str = "y_true",
                    name_b: str = "y_pred") -> Tuple[np.ndarray, np.ndarray]:
    """Validate two equally sized vectors and return them flattened."""
    vec_a = _as_1d_float(a, name_a)
    vec_b = _as_1d_float(b, name_b)
    _require_same_size(vec_a, name_a, vec_b, name_b)
    return vec_a, vec_b


def _require_finite_true_values(correct: np.ndarray, name: str = "correct") -> None:
    bad = ~np.isin(correct, (0.0, 1.0))
    if np.any(bad):
        example = float(correct[bad][0])
        raise MetricError(
            f"{name} must contain only 0/1 (or boolean) values, got {example!r}",
            field=name,
            value=example,
        )


# --------------------------------------------------------------------------
# Prediction metrics
# --------------------------------------------------------------------------

@_metric("safe_ratio")
def safe_ratio(numerator: float, denominator: float, *,
               default: float = float("nan")) -> float:
    """Divide ``numerator`` by ``denominator`` with explicit zero-division semantics.

    A non-finite operand or a zero denominator yields ``default`` (``nan`` by
    default) instead of ``inf`` or a :class:`ZeroDivisionError`. Malformed
    scalar operands raise :class:`MetricError` naming the argument.
    """
    num = _as_scalar(numerator, "numerator")
    den = _as_scalar(denominator, "denominator")
    fallback = _as_scalar(default, "default")
    if den == 0.0 or not np.isfinite(den) or not np.isfinite(num):
        return fallback
    return float(num / den)


@_metric("r2_score")
def r2_score(y_true: np.ndarray, y_pred: np.ndarray,
             sample_weight: Optional[np.ndarray] = None) -> float:
    """Coefficient of determination, ``1 - SS_res / SS_tot``.

    Inputs are compared element-wise after flattening, so ``(n,)`` and
    ``(n, 1)`` predictions are accepted; mismatched sizes raise
    :class:`MetricError`. ``sample_weight`` must be finite, non-negative and of
    the same length as ``y_true``, with a positive total weight.

    A constant target (``SS_tot == 0``, including a single observation) has no
    variance to explain: exact predictions score ``1.0`` and any other
    prediction scores ``0.0``.
    """
    true, pred = _paired_vectors(y_true, y_pred)
    if sample_weight is None:
        residuals = true - pred
        ss_res = float(np.sum(residuals ** 2))
        ss_tot = float(np.sum((true - true.mean()) ** 2))
    else:
        weights = _as_1d_float(sample_weight, "sample_weight")
        _require_same_size(weights, "sample_weight", true, "y_true")
        if np.any(weights < 0.0):
            raise MetricError(
                "sample_weight must be non-negative",
                field="sample_weight",
                value=float(weights[weights < 0.0][0]),
            )
        total_weight = float(weights.sum())
        if total_weight <= 0.0:
            raise MetricError(
                "sample_weight must have a positive sum",
                field="sample_weight",
                value=total_weight,
            )
        mean = float(np.average(true, weights=weights))
        ss_res = float(np.sum(weights * (true - pred) ** 2))
        ss_tot = float(np.sum(weights * (true - mean) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return float(1.0 - ss_res / ss_tot)


@_metric("mae")
def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""
    true, pred = _paired_vectors(y_true, y_pred)
    return float(np.mean(np.abs(true - pred)))


@_metric("rmse")
def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    true, pred = _paired_vectors(y_true, y_pred)
    return float(np.sqrt(np.mean((true - pred) ** 2)))


@_metric("retention")
def retention(r2_partial: float, r2_full: float) -> float:
    """C2 retention, ``R^2_{k=partial} / R^2_{k=6}``.

    Returns ``nan`` when either input is non-finite or the full-model R^2 is
    zero, because retention is undefined without an explainable variance.
    """
    partial = _as_scalar(r2_partial, "r2_partial")
    full = _as_scalar(r2_full, "r2_full")
    if not (np.isfinite(partial) and np.isfinite(full)):
        return float("nan")
    return safe_ratio(partial, full)


@_metric("c3_gap")
def c3_gap(r2_reference: float, r2_verdi: float) -> float:
    """Relative gap for acceptance criterion C3, ``(R2_ref - R2_verdi) / R2_ref``.

    Returns ``nan`` when either input is non-finite or the reference R^2 is
    zero.
    """
    reference = _as_scalar(r2_reference, "r2_reference")
    verdi = _as_scalar(r2_verdi, "r2_verdi")
    if not (np.isfinite(reference) and np.isfinite(verdi)):
        return float("nan")
    return safe_ratio(reference - verdi, reference)


@_metric("cohens_d")
def cohens_d(a: np.ndarray, b: np.ndarray, paired: bool = False) -> float:
    """Cohen's d; the paired form uses the standard deviation of the differences.

    The paired form requires equally long samples of at least two pairs; the
    unpaired form requires at least three observations in total. A zero spread
    yields ``nan`` instead of an infinite effect size.
    """
    sample_a = _as_1d_float(a, "a")
    sample_b = _as_1d_float(b, "b")
    if paired:
        _require_same_size(sample_a, "a", sample_b, "b")
        if sample_a.size < 2:
            raise MetricError(
                "paired cohens_d requires at least two pairs",
                field="a",
                value=int(sample_a.size),
            )
        diff = sample_a - sample_b
        return safe_ratio(float(diff.mean()), float(diff.std(ddof=1)))
    if sample_a.size + sample_b.size < 3:
        raise MetricError(
            "unpaired cohens_d requires at least three observations in total",
            field="a",
            value=int(sample_a.size + sample_b.size),
        )
    var_a = float(sample_a.var(ddof=1)) if sample_a.size > 1 else 0.0
    var_b = float(sample_b.var(ddof=1)) if sample_b.size > 1 else 0.0
    dof = sample_a.size + sample_b.size - 2
    pooled = float(np.sqrt(((sample_a.size - 1) * var_a + (sample_b.size - 1) * var_b) / dof))
    return safe_ratio(float(sample_a.mean() - sample_b.mean()), pooled)


@_metric("paired_bootstrap_ci")
def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n: int = 10_000,
                        level: float = 0.95, seed: int = 0) -> Tuple[float, float]:
    """Percentile bootstrap interval for the mean paired difference.

    ``n`` must be a positive integer and ``level`` must lie strictly between
    ``0`` and ``1``; the paired samples must be finite, non-empty and equally
    long.
    """
    sample_a, sample_b = _paired_vectors(a, b, "a", "b")
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 1:
        raise MetricError(
            f"n must be a positive integer, got {n!r}",
            field="n",
            value=n,
        )
    level = _require_finite_scalar(level, "level")
    if not 0.0 < level < 1.0:
        raise MetricError(
            f"level must lie strictly between 0 and 1, got {level!r}",
            field="level",
            value=level,
        )
    rng = np.random.default_rng(seed)
    diff = sample_a - sample_b
    draws = rng.choice(diff, size=(int(n), diff.size), replace=True).mean(axis=1)
    lo = float(np.quantile(draws, (1.0 - level) / 2.0))
    hi = float(np.quantile(draws, 1.0 - (1.0 - level) / 2.0))
    return lo, hi


# --------------------------------------------------------------------------
# Representation metrics
# --------------------------------------------------------------------------

def _require_torch_batch(tensor: Any, name: str) -> torch.Tensor:
    """Validate a non-empty, finite torch batch tensor."""
    if not torch.is_tensor(tensor):
        raise MetricError(
            f"{name} must be a torch.Tensor, got {type(tensor).__name__}",
            field=name,
            value=type(tensor).__name__,
        )
    if tensor.ndim == 0:
        raise MetricError(
            f"{name} must be a batched tensor, got a scalar",
            field=name,
            value=0,
        )
    if tensor.numel() == 0:
        raise MetricError(
            f"{name} is empty (shape {tuple(tensor.shape)})",
            field=name,
            value=list(tensor.shape),
        )
    if not bool(torch.isfinite(tensor).all()):
        raise MetricError(
            f"{name} contains non-finite values",
            field=name,
            value="non-finite",
        )
    return tensor


@_metric("cmra")
def cmra(stage1, v: torch.Tensor, e: torch.Tensor) -> float:
    """Cross-modal reconstruction accuracy.

    Decodes ``V_hat_cross`` from a latent encoded through the environmental
    branch only (and symmetrically for ``E``), reporting mean R^2 over the two
    directions. ``stage1`` is a :class:`verdi.model.Stage1`. Both modalities
    must be non-empty, finite, batched tensors sharing a batch dimension.
    """
    v = _require_torch_batch(v, "v")
    e = _require_torch_batch(e, "e")
    if v.shape[0] != e.shape[0]:
        raise MetricError(
            f"v and e must share a batch dimension, got {tuple(v.shape)} and {tuple(e.shape)}",
            field="e",
            value=list(e.shape),
        )
    scores = []
    with torch.no_grad():
        h_e = stage1.encoder_e(e).unsqueeze(1)
        h_v = stage1.encoder_v(v).unsqueeze(1)
        # Zero the absent branch, then run the shared cross-attention and decoder.
        zeros_v = torch.zeros_like(h_v)
        zeros_e = torch.zeros_like(h_e)
        v_cross, _ = stage1.cross(zeros_v, h_e)
        _, e_cross = stage1.cross(h_v, zeros_e)
        v_hat, _ = stage1.decode(stage1.to_latent(
            torch.cat([v_cross.squeeze(1), h_e.squeeze(1)], dim=-1))[:, :stage1.K])
        _, e_hat = stage1.decode(stage1.to_latent(
            torch.cat([h_v.squeeze(1), e_cross.squeeze(1)], dim=-1))[:, :stage1.K])
    scores.append(r2_score(v.numpy().ravel(), v_hat.numpy().ravel()))
    scores.append(r2_score(e.numpy().ravel(), e_hat.numpy().ravel()))
    return float(np.mean(scores))


@_metric("cmrg")
def cmrg(r2_pretrained: float, r2_scratch: float) -> float:
    """Cross-modal reconstruction gain, ``R^2_pretrained - R^2_scratch``.

    Pass the means over the off-diagonal entries of the 6 x 6 cross-modal
    matrix to obtain the reported summary. Non-finite inputs propagate to
    ``nan`` because a gain over an undefined R^2 is undefined.
    """
    pretrained = _as_scalar(r2_pretrained, "r2_pretrained")
    scratch = _as_scalar(r2_scratch, "r2_scratch")
    if not (np.isfinite(pretrained) and np.isfinite(scratch)):
        return float("nan")
    return float(pretrained - scratch)


#: Modality pairs with an expected physical link, each with the minimum
#: reconstruction R^2 specified in advance (Supplementary Section S6.2). They
#: are checks of predictive association between modalities.
LINKED_PAIRS: Dict[Tuple[str, str], float] = {
    ("m2", "m5"): 0.30,   # thermal <-> soil moisture (evapotranspiration)
    ("m1", "m5"): 0.25,   # greenness <-> water (growth dynamics)
    ("m2", "m6"): 0.35,   # temperature <-> imperviousness (UHI)
    ("m1", "m2"): 0.30,   # reflectance <-> thermal (energy balance)
}
#: Pairs without an expected link should stay below this R^2 (e.g. m3-m6).
UNLINKED_MAX_R2 = 0.15


@_metric("cross_modal_pair_checks")
def cross_modal_pair_checks(
    r2: Dict[Tuple[str, str], float],
    unlinked: Sequence[Tuple[str, str]] = (("m3", "m6"),),
    *,
    thresholds: Optional[Mapping[Tuple[str, str], float]] = None,
    unlinked_max: Optional[float] = None,
) -> Dict[str, bool]:
    """Check reconstruction R^2 of selected modality pairs (Supplementary Section S6.2).

    ``r2`` maps an (i, j) pair of the 6 x 6 cross-modal matrix to its R^2; the
    order of a pair does not matter. Linked pairs pass when R^2 is *strictly*
    greater than the threshold in :data:`LINKED_PAIRS`; ``unlinked`` pairs pass
    when R^2 is *strictly* below :data:`UNLINKED_MAX_R2`, so a value exactly on
    a threshold fails. ``thresholds`` and ``unlinked_max`` override the module
    defaults for sensitivity analyses.

    Raises :class:`KeyError` when a required pair is absent from ``r2`` and
    :class:`ValueError` for non-finite R^2 values or thresholds, malformed
    pairs, or a pair declared both linked and unlinked.
    """
    linked: Dict[Tuple[str, str], float] = dict(LINKED_PAIRS if thresholds is None else thresholds)
    if not linked:
        raise MetricError(
            "at least one linked pair threshold is required",
            field="thresholds",
            value={},
        )
    resolved_linked: Dict[Tuple[str, str], float] = {}
    for pair, threshold in linked.items():
        if len(tuple(pair)) != 2:
            raise MetricError(
                f"linked pair {pair!r} must name exactly two modalities",
                field="thresholds",
                value=pair,
            )
        key = (str(pair[0]), str(pair[1]))
        resolved_linked[key] = _require_finite_scalar(
            threshold, f"thresholds[{key[0]}-{key[1]}]"
        )

    max_unlinked = _require_finite_scalar(
        UNLINKED_MAX_R2 if unlinked_max is None else unlinked_max, "unlinked_max"
    )
    unlinked_pairs: list[Tuple[str, str]] = []
    for pair in unlinked:
        if len(tuple(pair)) != 2:
            raise MetricError(
                f"unlinked pair {pair!r} must name exactly two modalities",
                field="unlinked",
                value=pair,
            )
        key = (str(pair[0]), str(pair[1]))
        if key in resolved_linked or key[::-1] in resolved_linked:
            raise MetricError(
                f"pair {key} cannot be both linked and unlinked",
                field="unlinked",
                value=list(key),
            )
        unlinked_pairs.append(key)

    def lookup(pair: Tuple[str, str]) -> float:
        if pair in r2:
            raw = r2[pair]
        elif pair[::-1] in r2:
            raw = r2[pair[::-1]]
        else:
            raise KeyError(f"no reconstruction R^2 for pair {pair}")
        value = _as_scalar(raw, f"r2[{pair[0]}-{pair[1]}]")
        if not np.isfinite(value):
            raise MetricError(
                f"reconstruction R^2 for pair {pair[0]}-{pair[1]} must be finite, got {value!r}",
                field=f"r2[{pair[0]}-{pair[1]}]",
                value=value,
            )
        return value

    out = {
        f"{i}-{j}": lookup((i, j)) > threshold
        for (i, j), threshold in resolved_linked.items()
    }
    out.update({f"{i}-{j}": lookup((i, j)) < max_unlinked for i, j in unlinked_pairs})
    return out


def _distribution_score(weights: np.ndarray, n_components: int) -> float:
    """``1 - H(p) / log(n_components)`` for a non-negative weight vector.

    A component that received no weight at all (an "absent class") scores
    ``0.0``; a single component is perfectly concentrated and scores ``1.0``.
    """
    total = float(weights.sum())
    if total <= 0.0:
        return 0.0
    if n_components <= 1:
        return 1.0
    p = weights / total
    nonzero = p > 0.0
    entropy = -float(np.sum(p[nonzero] * np.log(p[nonzero])) / np.log(n_components))
    return float(np.clip(1.0 - entropy, 0.0, 1.0))


@_metric("dci_scores")
def dci_scores(factors: np.ndarray, targets: np.ndarray, alpha: float = 0.02) -> Dict[str, float]:
    """Disentanglement, completeness and informativeness (DCI; Supplementary Section S5.1).

    Fits a Lasso regression matrix ``W`` in ``R^{D x K_tgt}`` from the estimated
    latent factors to the target variables (Eastwood & Williams, 2018),
    returning scores in ``[0, 1]``:

    * ``disentanglement``: ``sum_i rho_i (1 - H_{K_tgt}(P_{i,.}))`` weighted by
      relative latent importance ``rho_i``;
    * ``completeness``: mean ``1 - H_D(P_{.,j})`` over target factors ``j``;
    * ``informativeness``: mean clipped ``R^2`` in ``[0, 1]`` across targets.

    ``factors`` must be a finite ``(n_samples, n_latent)`` matrix and
    ``targets`` a finite ``(n_samples, n_targets)`` matrix sharing the sample
    axis, with at least two samples, one latent dimension and one target;
    ``alpha`` must be a positive finite Lasso penalty. A latent dimension with
    no Lasso weight (or a target factor explained by none) contributes ``0.0``
    to the relevant score, and a constant target column contributes ``0.0`` to
    informativeness instead of an undefined R^2.
    """
    from sklearn.linear_model import Lasso

    factors = _as_float_array(factors, "factors")
    targets = _as_float_array(targets, "targets")
    if factors.ndim != 2:
        raise MetricError(
            f"factors must be 2-D (n_samples, n_latent), got shape {factors.shape}",
            field="factors",
            value=list(factors.shape),
        )
    if targets.ndim != 2:
        raise MetricError(
            f"targets must be 2-D (n_samples, n_targets), got shape {targets.shape}",
            field="targets",
            value=list(targets.shape),
        )
    if factors.shape[0] != targets.shape[0]:
        raise MetricError(
            "factors and targets must share the sample axis, "
            f"got {factors.shape[0]} and {targets.shape[0]} rows",
            field="targets",
            value=list(targets.shape),
        )
    n_samples, n_latent = factors.shape
    n_targets = targets.shape[1]
    if n_samples < 2:
        raise MetricError(
            f"dci_scores needs at least two samples, got {n_samples}",
            field="factors",
            value=list(factors.shape),
        )
    if n_latent < 1 or n_targets < 1:
        raise MetricError(
            f"dci_scores needs at least one latent factor and one target, "
            f"got factors={factors.shape} and targets={targets.shape}",
            field="targets",
            value=list(targets.shape),
        )
    alpha = _require_finite_scalar(alpha, "alpha")
    if alpha <= 0.0:
        raise MetricError(
            f"alpha must be a positive Lasso penalty, got {alpha!r}",
            field="alpha",
            value=alpha,
        )

    importance = np.zeros((n_latent, n_targets), dtype=float)
    r2_per_target = np.zeros(n_targets, dtype=float)

    for j in range(n_targets):
        column = targets[:, j]
        if float(np.ptp(column)) == 0.0:
            # A constant target has no variance to explain: no Lasso weight and
            # no informative R^2 (the "absent class" convention of this module).
            continue
        model = Lasso(alpha=alpha).fit(factors, column)
        importance[:, j] = np.abs(model.coef_)
        pred = model.predict(factors)
        score = r2_score(column, pred)
        r2_per_target[j] = float(np.clip(score, 0.0, 1.0)) if np.isfinite(score) else 0.0

    informativeness = float(np.mean(r2_per_target))
    total_importance = float(importance.sum())
    if total_importance == 0.0:
        disentanglement = 0.0
        completeness = 0.0
    else:
        row_sums = importance.sum(axis=1)
        disent_per_dim = np.array(
            [_distribution_score(importance[i], n_targets) for i in range(n_latent)],
            dtype=float,
        )
        disentanglement = float(np.sum((row_sums / total_importance) * disent_per_dim))
        comp_per_target = np.array(
            [_distribution_score(importance[:, j], n_latent) for j in range(n_targets)],
            dtype=float,
        )
        completeness = float(np.mean(comp_per_target))

    return {
        "disentanglement": disentanglement,
        "completeness": completeness,
        "informativeness": informativeness,
        "mean": float(np.mean([disentanglement, completeness, informativeness])),
    }


ALIGNMENT_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("thermal", "lst_mean_K"),              # e6
    ("water", "soil_moisture_proxy"),       # e9 * e10 (soil_oc_g_kg * soil_clay_pct)
    ("wind", "wind_exposure"),              # e12 / e4 (wind_speed_ms / sky_view_factor)
    ("soil", "soil_quality"),               # e9 + e10 (soil_oc_g_kg + soil_clay_pct)
    ("competition", "canopy_competition"),  # v6 * v5  (planting_density * canopy_cover_ratio)
)
#: The five latent-indicator alignment pairs (Supplementary Table S16).
#: ``rho_target`` averages |Spearman| over the pairs.


@_metric("alignment_indicators")
def alignment_indicators(variables: Mapping[str, np.ndarray],
                         eps: float = 1e-6) -> Dict[str, np.ndarray]:
    """Derive the five target alignment indicators of Supplementary Table S16
    from raw schema columns, or pass through already computed indicators.

    Each consumed variable must be a finite, non-empty array; the two columns a
    derived indicator combines must share a shape. ``eps`` must be a positive
    finite floor used to guard the ``wind_speed_ms / sky_view_factor`` ratio.
    """
    if not isinstance(variables, Mapping):
        raise TypeError(
            f"variables must be a mapping of column name to array, got {type(variables).__name__}"
        )
    eps = _require_finite_scalar(eps, "eps")
    if eps <= 0.0:
        raise MetricError(
            f"eps must be a positive floor, got {eps!r}",
            field="eps",
            value=eps,
        )

    def column(name: str) -> Optional[np.ndarray]:
        if name not in variables:
            return None
        return _as_float_array(variables[name], name)

    def require_same_shape(name_a: str, a: np.ndarray, name_b: str, b: np.ndarray) -> None:
        if a.shape != b.shape:
            raise MetricError(
                f"{name_a} and {name_b} must have the same shape, got {a.shape} and {b.shape}",
                field=name_a,
                value={"expected": list(a.shape), "got": list(b.shape)},
            )

    out: Dict[str, np.ndarray] = {}

    lst = column("lst_mean_K")
    if lst is not None:
        out["lst_mean_K"] = lst

    soil_oc = column("soil_oc_g_kg")
    soil_clay = column("soil_clay_pct")

    moisture = column("soil_moisture_proxy")
    if moisture is not None:
        out["soil_moisture_proxy"] = moisture
    elif soil_oc is not None and soil_clay is not None:
        require_same_shape("soil_oc_g_kg", soil_oc, "soil_clay_pct", soil_clay)
        out["soil_moisture_proxy"] = soil_oc * soil_clay

    wind_exposure = column("wind_exposure")
    wind_speed = column("wind_speed_ms")
    sky_view = column("sky_view_factor")
    if wind_exposure is not None:
        out["wind_exposure"] = wind_exposure
    elif wind_speed is not None and sky_view is not None:
        require_same_shape("wind_speed_ms", wind_speed, "sky_view_factor", sky_view)
        out["wind_exposure"] = wind_speed / np.maximum(sky_view, eps)

    soil_quality = column("soil_quality")
    if soil_quality is not None:
        out["soil_quality"] = soil_quality
    elif soil_oc is not None and soil_clay is not None:
        require_same_shape("soil_oc_g_kg", soil_oc, "soil_clay_pct", soil_clay)
        out["soil_quality"] = soil_oc + soil_clay

    canopy_competition = column("canopy_competition")
    planting_density = column("planting_density")
    canopy_cover = column("canopy_cover_ratio")
    if canopy_competition is not None:
        out["canopy_competition"] = canopy_competition
    elif planting_density is not None and canopy_cover is not None:
        require_same_shape("planting_density", planting_density, "canopy_cover_ratio", canopy_cover)
        out["canopy_competition"] = planting_density * canopy_cover

    return out


@_metric("rho_target")
def rho_target(latent: Mapping[str, np.ndarray],
               indicators: Mapping[str, np.ndarray]) -> float:
    """Mean absolute Spearman correlation over the five alignment pairs.

    ``indicators`` may supply either the five indicator keys in
    :data:`ALIGNMENT_PAIRS` or the raw ``V``/``E`` columns from which
    :func:`alignment_indicators` derives them (Supplementary Table S16). Any
    absent factor or indicator raises ``KeyError`` rather than being dropped; a
    length mismatch between a factor and its indicator raises
    :class:`ValueError`. Factors with fewer than two observations or a constant
    series cannot define a rank correlation and are skipped, so a ``nan`` result
    means every pair was degenerate.
    """
    from scipy.stats import spearmanr

    if not isinstance(latent, Mapping):
        raise TypeError(
            f"latent must be a mapping of factor name to array, got {type(latent).__name__}"
        )
    resolved = alignment_indicators(indicators)
    values = []
    for latent_name, indicator_name in ALIGNMENT_PAIRS:
        if latent_name not in latent:
            raise KeyError(f"latent factor {latent_name!r} is missing")
        if indicator_name not in resolved:
            raise KeyError(
                f"indicator {indicator_name!r} is missing (supply it directly or "
                "provide its constituent V/E columns; see Supplementary Table S16)"
            )
        latent_values = _as_1d_float(latent[latent_name], f"latent[{latent_name!r}]")
        indicator_values = resolved[indicator_name].ravel()
        _require_same_size(
            latent_values, f"latent[{latent_name!r}]", indicator_values, f"indicator[{indicator_name!r}]"
        )
        if latent_values.size < 2:
            continue
        rho, _ = spearmanr(latent_values, indicator_values)
        if np.isfinite(rho):
            values.append(abs(float(rho)))
    return float(np.mean(values)) if values else float("nan")


# --------------------------------------------------------------------------
# Classification metrics
# --------------------------------------------------------------------------

#: Policy for class-label mismatches between ``y_true`` and ``y_pred``.
#: ``"ignore"`` uses the union of both alphabets (reporting zero support or
#: zero predictions for absent classes); ``"reject"`` requires identical label
#: sets; ``"intersect"`` scores only labels present in both arrays.
LabelPolicy = Union[str, bool]


def _as_label_array(values: Any, name: str, *, allow_empty: bool = False) -> np.ndarray:
    """Coerce a finite 1-D integer/string label vector, rejecting NaN and inf."""
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError):
        raise MetricError(
            f"{name} must be an array of class labels, got {type(values).__name__}",
            field=name,
            value=type(values).__name__,
        ) from None
    if raw.ndim == 0:
        raise MetricError(
            f"{name} must be a 1-D array of class labels, got the scalar {raw.item()!r}",
            field=name,
            value=raw.item(),
        )
    flat = raw.ravel()
    if flat.size == 0:
        if allow_empty:
            return np.array([], dtype=object)
        raise MetricError(f"{name} is empty", field=name, value=0)
    # Float arrays may look numeric while holding NaN/inf; reject those even
    # when they are integral-valued, and allow float labels only if finite.
    if np.issubdtype(flat.dtype, np.floating):
        bad = ~np.isfinite(flat)
        if np.any(bad):
            example = float(flat[bad][0])
            raise MetricError(
                f"{name} contains {int(bad.sum())} non-finite label(s), got {example!r}",
                field=name,
                value=example,
            )
    elif not np.issubdtype(flat.dtype, np.number) and not np.issubdtype(
        flat.dtype, np.str_
    ) and not np.issubdtype(flat.dtype, np.bytes_) and flat.dtype != object:
        raise MetricError(
            f"{name} must hold integer or string class labels, got {flat.dtype}",
            field=name,
            value=str(flat.dtype),
        )
    if np.issubdtype(flat.dtype, np.number) and np.any(flat != np.floor(flat)):
        example = float(flat[flat != np.floor(flat)][0])
        raise MetricError(
            f"{name} must hold discrete class labels, got {example!r}",
            field=name,
            value=example,
        )
    if flat.dtype == object:
        for entry in flat:
            if entry is None or (isinstance(entry, float) and not np.isfinite(entry)):
                raise MetricError(
                    f"{name} contains a non-finite label, got {entry!r}",
                    field=name,
                    value=entry,
                )
    return flat


def _resolved_classes(
    true: np.ndarray,
    pred: np.ndarray,
    labels: Optional[Sequence[Any]],
    *,
    strict_labels: bool,
) -> List[Any]:
    """Resolve the class alphabet shared by truth and predictions."""
    if labels is not None:
        try:
            resolved = list(labels)
        except TypeError:
            raise MetricError(
                f"labels must be a sequence of class labels, got {type(labels).__name__}",
                field="labels",
                value=type(labels).__name__,
            ) from None
        if not resolved:
            raise MetricError("labels must not be empty", field="labels", value=[])
        if len(set(resolved)) != len(resolved):
            raise MetricError("labels must not repeat a class", field="labels", value=resolved)
        try:
            hasher = set(resolved)
            unknown_true = [v for v in dict.fromkeys(true.tolist()) if v not in hasher]
            unknown_pred = [v for v in dict.fromkeys(pred.tolist()) if v not in hasher]
        except TypeError:
            hasher = set(map(str, resolved))
            unknown_true = [v for v in dict.fromkeys(true.tolist()) if str(v) not in hasher]
            unknown_pred = [v for v in dict.fromkeys(pred.tolist()) if str(v) not in hasher]
        if unknown_true or unknown_pred:
            raise MetricError(
                "y_true/y_pred contain labels absent from labels",
                field="labels",
                value={"y_true": unknown_true, "y_pred": unknown_pred},
            )
        return resolved

    true_classes = list(dict.fromkeys(true.tolist()))
    pred_classes = list(dict.fromkeys(pred.tolist()))
    try:
        only_true = [c for c in true_classes if c not in pred_classes]
        only_pred = [c for c in pred_classes if c not in true_classes]
        union = true_classes + only_pred
        ordered = union
    except TypeError:
        str_true = {str(c) for c in true_classes}
        str_pred = {str(c) for c in pred_classes}
        only_true = [c for c in true_classes if str(c) not in str_pred]
        only_pred = [c for c in pred_classes if str(c) not in str_true]
        ordered = true_classes + only_pred
    if strict_labels and (only_true or only_pred):
        raise MetricError(
            "y_true and y_pred must contain the same classes "
            f"(missing from y_pred: {only_true!r}; missing from y_true: {only_pred!r})",
            field="y_pred",
            value={"missing_from_pred": only_true, "missing_from_true": only_pred},
        )
    return ordered


def _strict_labels_option(strict_labels: Optional[bool], labels: Optional[Sequence[Any]]) -> bool:
    """Interpret the ``strict_labels``/``label_policy`` compatibility switch."""
    if strict_labels is None:
        return False
    if isinstance(strict_labels, bool):
        return strict_labels
    raise MetricError(
        f"strict_labels must be a boolean, got {strict_labels!r}",
        field="strict_labels",
        value=strict_labels,
    )


@_metric("classification_report")
def classification_report(
    y_true: Any,
    y_pred: Any,
    *,
    labels: Optional[Sequence[Any]] = None,
    strict_labels: Optional[bool] = None,
    label_policy: LabelPolicy = "ignore",
) -> Dict[str, Any]:
    """Per-class and macro statistics for discrete classification labels.

    Empty ``y_true`` or ``y_pred`` raises :class:`MetricError` naming the
    offending argument; ``NaN``/``inf`` and fractional labels are rejected.

    ``label_policy`` (or the ``strict_labels`` boolean alias) controls classes
    present in only one array:

    * ``"ignore"`` / ``False`` (default): score the union of both alphabets,
      reporting zero support or zero predicted count for absent classes;
    * ``"reject"`` / ``True``: require identical alphabets, raising
      :class:`MetricError` otherwise;
    * ``"intersect"``: score only classes present in both arrays.

    Explicit ``labels`` fixes the alphabet and order, provided every observed
    label is contained in it. Zero denominators yield ``0.0`` for precision,
    recall and F1 (an absent predicted class or unsupported true class),
    ``accuracy`` is the fraction of exact matches, ``macro_averages`` averages
    the defined per-class recalls (``nan`` when none are defined), and
    ``balanced_accuracy`` is ``nan`` when no class has support. A single-class
    evaluation is scored normally and flagged via ``single_class=True``.
    """
    if strict_labels is not None:
        policy = "reject" if _strict_labels_option(strict_labels, labels) else "ignore"
    else:
        policy = label_policy
    if policy not in ("ignore", "reject", "intersect"):
        raise MetricError(
            f"label_policy must be 'ignore', 'reject' or 'intersect', got {policy!r}",
            field="label_policy",
            value=policy,
        )

    true = _as_label_array(y_true, "y_true")
    pred = _as_label_array(y_pred, "y_pred")
    if true.size != pred.size:
        raise MetricError(
            f"y_true and y_pred must have the same number of elements, "
            f"got {true.size} and {pred.size}",
            field="y_pred",
            value={"expected": int(true.size), "got": int(pred.size)},
        )

    if policy == "intersect" and labels is not None:
        raise MetricError(
            "labels cannot be combined with label_policy='intersect'",
            field="label_policy",
            value=policy,
        )
    classes = _resolved_classes(true, pred, labels, strict_labels=(policy == "reject"))
    if policy == "intersect":
        try:
            true_set = set(true.tolist())
            pred_set = set(pred.tolist())
            classes = [c for c in classes if c in true_set and c in pred_set]
        except TypeError:
            true_set = {str(c) for c in true.tolist()}
            pred_set = {str(c) for c in pred.tolist()}
            classes = [c for c in classes if str(c) in true_set and str(c) in pred_set]

    correct = np.array([a == b for a, b in zip(true.tolist(), pred.tolist())], dtype=bool)
    accuracy = float(correct.mean())

    per_class: Dict[str, Dict[str, float]] = {}
    recalls: List[float] = []
    precisions: List[float] = []
    f1s: List[float] = []
    for cls in classes:
        try:
            is_true = np.array([v == cls for v in true.tolist()], dtype=bool)
            is_pred = np.array([v == cls for v in pred.tolist()], dtype=bool)
        except (TypeError, ValueError):
            is_true = np.array([str(v) == str(cls) for v in true.tolist()], dtype=bool)
            is_pred = np.array([str(v) == str(cls) for v in pred.tolist()], dtype=bool)
        support = int(is_true.sum())
        predicted = int(is_pred.sum())
        tp = int((is_true & is_pred).sum())
        precision = safe_ratio(tp, predicted, default=0.0)
        recall = safe_ratio(tp, support, default=0.0)
        f1 = safe_ratio(2.0 * precision * recall, precision + recall, default=0.0)
        per_class[str(cls)] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": float(support),
            "predicted": float(predicted),
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

    defined_recalls = [r for r in recalls if np.isfinite(r)]
    n_classes = len(classes)
    return {
        "accuracy": accuracy,
        "macro_averages": macro_averages(per_class),
        "balanced_accuracy": (float(np.mean(defined_recalls)) if defined_recalls else float("nan")),
        "per_class": per_class,
        "n_classes": n_classes,
        "single_class": n_classes == 1,
    }


@_metric("macro_averages")
def macro_averages(per_class: Mapping[str, Mapping[str, float]]) -> Dict[str, float]:
    """Average per-class ``precision``/``recall``/``f1`` from a report.

    Undefined (``nan``) entries are ignored; an empty mapping or a class with
    no defined recall yields ``nan`` for the corresponding average.
    """
    if not isinstance(per_class, Mapping):
        raise MetricError(
            f"per_class must be a mapping, got {type(per_class).__name__}",
            field="per_class",
            value=type(per_class).__name__,
        )
    out: Dict[str, float] = {}
    for metric_name in ("precision", "recall", "f1"):
        values: List[float] = []
        for name, stats in per_class.items():
            if not isinstance(stats, Mapping) or metric_name not in stats:
                raise MetricError(
                    f"per_class[{name!r}] must provide {metric_name!r}",
                    field="per_class",
                    value=name,
                )
            value = _as_scalar(stats[metric_name], f"per_class[{name!r}][{metric_name!r}]")
            if np.isfinite(value):
                values.append(value)
        out[metric_name] = float(np.mean(values)) if values else float("nan")
    return out


@_metric("multiclass_accuracy")
def multiclass_accuracy(y_true: Any, y_pred: Any, *,
                        strict_labels: Optional[bool] = None,
                        label_policy: LabelPolicy = "ignore") -> float:
    """Fraction of exactly matching labels; see :func:`classification_report`."""
    return float(classification_report(
        y_true, y_pred, strict_labels=strict_labels, label_policy=label_policy
    )["accuracy"])


@_metric("balanced_accuracy")
def balanced_accuracy(y_true: Any, y_pred: Any, *,
                      strict_labels: Optional[bool] = None,
                      label_policy: LabelPolicy = "ignore") -> float:
    """Mean per-class recall; ``nan`` when no class in ``y_true`` has support."""
    return float(classification_report(
        y_true, y_pred, strict_labels=strict_labels, label_policy=label_policy
    )["balanced_accuracy"])


@_metric("binary_metrics")
def binary_metrics(y_true: Any, y_pred: Any, *,
                   positive: Any = 1,
                   strict_labels: Optional[bool] = None,
                   label_policy: LabelPolicy = "ignore") -> Dict[str, float]:
    """Binary precision, recall, F1, accuracy and support for ``positive``.

    The two arrays may hold any two discrete labels (for example ``0``/``1`` or
    ``False``/``True``); ``positive`` names the class treated as positive. When
    ``positive`` is absent from both arrays its statistics are ``0.0``.
    Zero-division in precision, recall or F1 returns ``0.0`` rather than
    ``nan``/``inf``.
    """
    report = classification_report(
        y_true, y_pred, strict_labels=strict_labels, label_policy=label_policy
    )
    true = _as_label_array(y_true, "y_true")
    pred = _as_label_array(y_pred, "y_pred")
    try:
        is_pos_true = np.array([v == positive for v in true.tolist()], dtype=bool)
        is_pos_pred = np.array([v == positive for v in pred.tolist()], dtype=bool)
    except (TypeError, ValueError):
        is_pos_true = np.array([str(v) == str(positive) for v in true.tolist()], dtype=bool)
        is_pos_pred = np.array([str(v) == str(positive) for v in pred.tolist()], dtype=bool)
    tp = float((is_pos_true & is_pos_pred).sum())
    predicted = float(is_pos_pred.sum())
    support = float(is_pos_true.sum())
    stats = report["per_class"].get(str(positive))
    precision = stats["precision"] if stats is not None else safe_ratio(0.0, 0.0, default=0.0)
    recall = stats["recall"] if stats is not None else safe_ratio(0.0, 0.0, default=0.0)
    f1 = stats["f1"] if stats is not None else safe_ratio(0.0, 0.0, default=0.0)
    return {
        "tp": tp,
        "fp": predicted - tp,
        "fn": support - tp,
        "tn": float((~is_pos_true & ~is_pos_pred).sum()),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": float(report["accuracy"]),
        "support": support,
        "predicted_positive": predicted,
        "single_class": bool(report["single_class"]),
    }


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------

@_metric("expected_calibration_error")
def expected_calibration_error(probabilities: np.ndarray, correct: np.ndarray,
                               n_bins: int = 10) -> float:
    """Expected calibration error with ``n_bins`` equal-width bins.

    ``ECE = sum_b (|B_b| / N) |acc(B_b) - conf(B_b)|``; the acceptance
    threshold is ``ECE < 0.10`` per city under P3 (Supplementary Section S6.2).

    ``probabilities`` must be finite values in ``[0, 1]``, ``correct`` must hold
    only ``0``/``1`` (or boolean) outcomes of the same length, and ``n_bins``
    must be a positive integer. The lowest bin is closed on both sides, so
    predictions of exactly ``0.0`` are counted and the bin masses sum to one.
    Empty bins are skipped; empty inputs raise :class:`ValueError` rather than
    returning ``nan``.
    """
    probs = _as_1d_float(probabilities, "probabilities")
    truth = _as_1d_float(correct, "correct")
    _require_same_size(probs, "probabilities", truth, "correct")
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or int(n_bins) < 1:
        raise MetricError(
            f"n_bins must be a positive integer, got {n_bins!r}",
            field="n_bins",
            value=n_bins,
        )
    n_bins = int(n_bins)
    if np.any((probs < 0.0) | (probs > 1.0)):
        worst = float(probs[(probs < 0.0) | (probs > 1.0)][0])
        raise MetricError(
            f"probabilities must lie in [0, 1], got {worst!r}",
            field="probabilities",
            value=worst,
        )
    _require_finite_true_values(truth, "correct")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = probs.size
    ece = 0.0
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        if index == 0:
            mask = (probs >= lower) & (probs <= upper)
        else:
            mask = (probs > lower) & (probs <= upper)
        if not mask.any():
            continue
        confidence = float(probs[mask].mean())
        accuracy = float(truth[mask].mean())
        ece += (float(mask.sum()) / total) * abs(accuracy - confidence)
    return float(ece)


# --------------------------------------------------------------------------
# Acceptance criteria
# --------------------------------------------------------------------------

@dataclass
class AcceptanceCriteria:
    """Acceptance criteria C1-C3 (Tables 5-7).

    Thresholds are validated on construction: every threshold must be finite
    and non-negative and ``alpha`` must lie strictly between ``0`` and ``1``.
    The criterion helpers return ``False`` when the statistic they are given is
    non-finite, so ``nan`` never satisfies a criterion.
    """
    retention_threshold: float = 0.80      # C2
    c3_gap_threshold: float = 0.05         # C3
    alpha: float = 0.01                    # p < 0.01
    min_effect_size: float = 0.5           # d > 0.5

    @_metric("AcceptanceCriteria")
    def __post_init__(self) -> None:
        self.retention_threshold = self._require_non_negative(
            self.retention_threshold, "retention_threshold"
        )
        self.c3_gap_threshold = self._require_non_negative(
            self.c3_gap_threshold, "c3_gap_threshold"
        )
        self.min_effect_size = self._require_non_negative(
            self.min_effect_size, "min_effect_size"
        )
        alpha = _require_finite_scalar(self.alpha, "alpha")
        if not 0.0 < alpha < 1.0:
            raise MetricError(
                f"alpha must lie strictly between 0 and 1, got {alpha!r}",
                field="alpha",
                value=alpha,
            )
        self.alpha = alpha

    @staticmethod
    def _require_non_negative(value: Any, name: str) -> float:
        scalar = _require_finite_scalar(value, name)
        if scalar < 0.0:
            raise MetricError(
                f"{name} must be non-negative, got {scalar!r}",
                field=name,
                value=scalar,
            )
        return scalar

    @_metric("c1")
    def c1(self, p_value: float, effect_size: float) -> bool:
        """Coupled beats the concat VAE: ``p < 0.01`` and ``d > 0.5``.

        ``p_value`` must lie in ``[0, 1]``; either statistic being non-finite
        means the criterion is not met.
        """
        p = _as_scalar(p_value, "p_value")
        d = _as_scalar(effect_size, "effect_size")
        if not (np.isfinite(p) and np.isfinite(d)):
            return False
        if not 0.0 <= p <= 1.0:
            raise MetricError(
                f"p_value must lie in [0, 1], got {p!r}",
                field="p_value",
                value=p,
            )
        return bool(p < self.alpha and d > self.min_effect_size)

    @_metric("c2")
    def c2(self, retention_value: float) -> bool:
        """Retention of at least 80 %."""
        value = _as_scalar(retention_value, "retention_value")
        return bool(np.isfinite(value) and value >= self.retention_threshold)

    @_metric("c3")
    def c3(self, gap: float) -> bool:
        """Relative R^2 gap below 5 % against the discriminative reference."""
        value = _as_scalar(gap, "gap")
        return bool(np.isfinite(value) and value < self.c3_gap_threshold)


MetricFactory = Union[Callable[[], Any], float, int]


@_metric("aggregate_metrics")
def aggregate_metrics(
    metrics: Mapping[str, MetricFactory],
    *,
    allow_nan: bool = False,
) -> Dict[str, float]:
    """Evaluate a named mapping of metric callables, reporting partial failures together.

    Each entry is either a zero-argument callable or a pre-computed number.
    Every entry runs even when an earlier one fails, so one ``MetricError``
    reports all failing metrics at once through ``problems`` while ``partial``
    keeps the finite scores that did complete. A metric that returns ``nan``
    (for example a ratio with a zero denominator) fails unless ``allow_nan``
    is true; ``inf`` always fails. An empty mapping, non-mapping input or
    non-string/blank metric name raises :class:`MetricError` immediately.
    """
    if not isinstance(metrics, Mapping):
        raise MetricError(
            f"metrics must be a mapping of name to callable or score, "
            f"got {type(metrics).__name__}",
            field="metrics",
            value=type(metrics).__name__,
        )
    if not metrics:
        raise MetricError(
            "metrics must contain at least one entry",
            field="metrics",
            value={},
        )

    values: Dict[str, float] = {}
    problems: list[str] = []
    for raw_name, factory in metrics.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            problems.append(f"metric name must be a non-empty string, got {raw_name!r}")
            continue
        name = raw_name.strip()
        try:
            raw = factory() if callable(factory) else factory
            if isinstance(raw, bool):
                raise MetricError(
                    f"{name} must be a real number, got a boolean",
                    field=name,
                    value=raw,
                )
            value = _as_scalar(raw, name)
            if np.isnan(value):
                if not allow_nan:
                    raise MetricError(
                        f"{name} returned NaN (pass allow_nan=True to keep it)",
                        field=name,
                        value=value,
                    )
            elif not np.isfinite(value):
                raise MetricError(
                    f"{name} returned non-finite value {value!r}",
                    field=name,
                    value=value,
                )
            values[name] = value
        except Exception as exc:  # collect every failed metric, not just the first
            if isinstance(exc, MetricError):
                detail = f"{name}: {exc}"
            else:
                detail = f"{name}: {type(exc).__name__}: {exc}"
            problems.append(detail)

    finite_partial = {key: value for key, value in values.items() if np.isfinite(value)}
    if problems:
        raise MetricError.from_problems(
            problems,
            header="metric aggregation failed",
            metric="aggregate_metrics",
            partial=finite_partial,
        )
    return values
