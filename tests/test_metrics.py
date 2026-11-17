"""Checks of the evaluation helpers against Supplementary Sections S5 and S6.2."""

import numpy as np
import pytest

# ``verdi.eval.metrics`` imports PyTorch; skip cleanly where it is unavailable
# so the rest of the suite still collects and runs.
torch = pytest.importorskip("torch")

from verdi.eval.metrics import (
    LINKED_PAIRS,
    UNLINKED_MAX_R2,
    AcceptanceCriteria,
    MetricError,
    aggregate_metrics,
    alignment_indicators,
    c3_gap,
    cmrg,
    cohens_d,
    cross_modal_pair_checks,
    dci_scores,
    expected_calibration_error,
    mae,
    paired_bootstrap_ci,
    r2_score,
    retention,
    rho_target,
    rmse,
    safe_ratio,
)


# --------------------------------------------------------------------------
# Regression metrics
# --------------------------------------------------------------------------

def test_r2_score_is_one_for_perfect_predictions():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert r2_score(y, y.copy()) == pytest.approx(1.0)
    # Flattening makes (n,) and (n, 1) interchangeable.
    assert r2_score(y, y.reshape(-1, 1)) == pytest.approx(1.0)
    # Predicting the target mean explains no variance.
    assert r2_score(y, np.full_like(y, y.mean())) == pytest.approx(0.0)
    # A prediction exactly as wrong as the mean is clearly negative.
    assert r2_score(y, np.zeros_like(y)) == pytest.approx(-5.0)


def test_r2_score_constant_target_uses_sklearn_convention():
    constant = np.full(5, 7.0)
    # No variance to explain: exact predictions are perfect, others are not.
    assert r2_score(constant, constant.copy()) == 1.0
    assert r2_score(constant, np.full(5, 6.0)) == 0.0
    # A single observation is the degenerate one-sample case.
    assert r2_score(np.array([3.0]), np.array([3.0])) == 1.0
    assert r2_score(np.array([3.0]), np.array([2.0])) == 0.0


def test_r2_score_weighted_matches_manual_value():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.0, 2.0, 3.0, 5.0])
    weights = np.array([1.0, 1.0, 1.0, 2.0])
    mean = np.average(y_true, weights=weights)
    ss_res = np.sum(weights * (y_true - y_pred) ** 2)
    ss_tot = np.sum(weights * (y_true - mean) ** 2)
    assert r2_score(y_true, y_pred, sample_weight=weights) == pytest.approx(1.0 - ss_res / ss_tot)


@pytest.mark.parametrize("weight", [
    np.array([1.0, -1.0, 1.0, 1.0]),          # negative weight
    np.zeros(4),                              # zero total weight
    np.array([1.0, 1.0, 1.0]),                # wrong length
    np.array([1.0, 1.0, np.nan, 1.0]),        # non-finite weight
])
def test_r2_score_rejects_invalid_sample_weight(weight):
    y = np.arange(4, dtype=float)
    with pytest.raises(ValueError):
        r2_score(y, y.copy(), sample_weight=weight)


def test_r2_score_rejects_mismatched_or_non_finite_inputs():
    with pytest.raises(ValueError, match="same number of elements"):
        r2_score(np.arange(4.0), np.arange(3.0))
    with pytest.raises(ValueError, match="non-finite"):
        r2_score(np.array([1.0, np.nan, 3.0]), np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="empty"):
        r2_score(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="array"):
        r2_score(1.0, 1.0)


def test_mae_and_rmse_values_and_validation():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([2.0, 2.0, 5.0])
    assert mae(y_true, y_pred) == pytest.approx(1.0)
    assert rmse(y_true, y_pred) == pytest.approx(np.sqrt(5.0 / 3.0))
    for metric in (mae, rmse):
        with pytest.raises(ValueError):
            metric(y_true, np.array([1.0, 2.0]))
        with pytest.raises(ValueError):
            metric(np.array([1.0, np.inf]), np.array([1.0, 1.0]))


def test_safe_ratio_zero_division_semantics():
    assert safe_ratio(3.0, 4.0) == pytest.approx(0.75)
    assert np.isnan(safe_ratio(1.0, 0.0))
    assert safe_ratio(1.0, 0.0, default=0.0) == 0.0
    assert np.isnan(safe_ratio(np.nan, 1.0))
    assert np.isnan(safe_ratio(1.0, np.inf))
    with pytest.raises(ValueError):
        safe_ratio("not-a-number", 1.0)


def test_metric_validation_errors_are_structured_and_named():
    from verdi.errors import ERROR_CODES, VerdiError

    assert issubclass(MetricError, VerdiError)
    assert issubclass(MetricError, ValueError)
    assert ERROR_CODES["VERDI_METRIC_ERROR"] is MetricError

    with pytest.raises(MetricError) as mismatch:
        r2_score(np.arange(4.0), np.arange(3.0))
    error = mismatch.value
    assert error.metric == "r2_score"
    assert error.field == "y_true"
    assert error.code == "VERDI_METRIC_ERROR"
    assert error.to_dict()["context"]["metric"] == "r2_score"
    assert error.to_dict()["type"] == "MetricError"

    with pytest.raises(MetricError) as empty:
        expected_calibration_error(np.array([]), np.array([]))
    assert empty.value.metric == "expected_calibration_error"
    assert empty.value.field == "probabilities"
    assert "empty" in str(empty.value)

    with pytest.raises(MetricError) as scalar:
        safe_ratio("not-a-number", 1.0)
    assert scalar.value.metric == "safe_ratio"
    assert scalar.value.field == "numerator"
    assert scalar.value.value == "not-a-number"

    aggregated = MetricError.from_problems(
        ["first metric", "second metric"],
        metric="aggregate_metrics",
        partial={"mae": 0.25},
    )
    assert aggregated.problems == ("first metric", "second metric")
    assert aggregated.partial == {"mae": 0.25}
    assert "  - first metric" in str(aggregated)
    with pytest.raises(ValueError):
        MetricError.from_problems([])


def test_aggregate_metrics_returns_finite_scores_and_collects_partial_failures():
    result = aggregate_metrics({
        "mae": lambda: 0.25,
        "rmse": 0.5,
    })
    assert result == {"mae": 0.25, "rmse": 0.5}

    calls = []

    def good():
        calls.append("good")
        return 0.4

    def boom():
        calls.append("boom")
        raise RuntimeError("backend unavailable")

    def undefined():
        calls.append("undefined")
        return retention(0.5, 0.0)

    with pytest.raises(MetricError) as failed:
        aggregate_metrics({
            "good": good,
            "boom": boom,
            "retention": undefined,
            "rmse": lambda: 0.5,
        })
    error = failed.value
    assert error.metric == "aggregate_metrics"
    assert error.partial == {"good": 0.4, "rmse": 0.5}
    assert set(calls) == {"good", "boom", "undefined"}
    assert len(error.problems) == 2
    assert any("boom" in problem and "RuntimeError" in problem for problem in error.problems)
    assert any("retention" in problem and "NaN" in problem for problem in error.problems)

    # The NaN from an undefined ratio can be retained explicitly instead.
    kept = aggregate_metrics(
        {"retention": lambda: retention(0.5, 0.0)},
        allow_nan=True,
    )
    assert set(kept) == {"retention"} and np.isnan(kept["retention"])

    with pytest.raises(MetricError) as infinite:
        aggregate_metrics({"gain": lambda: float("inf")}, allow_nan=True)
    assert infinite.value.partial == {}
    assert any("gain" in problem for problem in infinite.value.problems)


def test_aggregate_metrics_rejects_empty_or_malformed_inputs():
    with pytest.raises(MetricError) as empty:
        aggregate_metrics({})
    assert empty.value.metric == "aggregate_metrics"
    assert empty.value.field == "metrics"

    with pytest.raises(MetricError) as not_mapping:
        aggregate_metrics([0.1, 0.2])  # type: ignore[arg-type]
    assert not_mapping.value.field == "metrics"

    with pytest.raises(MetricError) as blank_name:
        aggregate_metrics({"": lambda: 1.0, "good": lambda: 2.0})
    assert blank_name.value.partial == {"good": 2.0}
    assert any("non-empty string" in problem for problem in blank_name.value.problems)

    with pytest.raises(MetricError) as boolean:
        aggregate_metrics({"flag": lambda: True})
    assert any("boolean" in problem for problem in boolean.value.problems)


def test_retention_and_c3_gap_handle_zero_denominators():
    assert retention(0.64, 0.80) == pytest.approx(0.8)
    assert np.isnan(retention(0.6, 0.0))
    assert np.isnan(retention(0.6, np.nan))
    assert np.isnan(retention(np.inf, 0.8))

    assert c3_gap(0.80, 0.78) == pytest.approx(0.025)
    assert np.isnan(c3_gap(0.0, 0.1))
    assert np.isnan(c3_gap(0.8, np.nan))
    # A negative gap (VERDI better than the reference) is well defined.
    assert c3_gap(0.80, 0.85) == pytest.approx(-0.0625)


def test_cmrg_propagates_non_finite_inputs():
    assert cmrg(0.45, 0.30) == pytest.approx(0.15)
    assert np.isnan(cmrg(np.nan, 0.30))
    assert np.isnan(cmrg(0.45, np.inf))


# --------------------------------------------------------------------------
# Effect sizes and resampling
# --------------------------------------------------------------------------

def test_cohens_d_paired_and_unpaired():
    rng = np.random.default_rng(0)
    a = rng.normal(1.0, 1.0, 200)
    b = rng.normal(0.0, 1.0, 200)
    diff = a - b
    assert cohens_d(a, b, paired=True) == pytest.approx(diff.mean() / diff.std(ddof=1))

    n_a, n_b = a.size, b.size
    pooled = np.sqrt(((n_a - 1) * a.var(ddof=1) + (n_b - 1) * b.var(ddof=1)) / (n_a + n_b - 2))
    assert cohens_d(a, b, paired=False) == pytest.approx((a.mean() - b.mean()) / pooled)


def test_cohens_d_zero_spread_returns_nan():
    assert np.isnan(cohens_d(np.ones(4), np.ones(4), paired=True))
    assert np.isnan(cohens_d(np.full(4, 2.0), np.full(4, 2.0)))


def test_cohens_d_validates_sample_sizes():
    with pytest.raises(ValueError, match="same number of elements"):
        cohens_d(np.arange(4.0), np.arange(3.0), paired=True)
    with pytest.raises(ValueError, match="at least two pairs"):
        cohens_d(np.array([1.0]), np.array([0.0]), paired=True)
    with pytest.raises(ValueError, match="at least three observations"):
        cohens_d(np.array([1.0]), np.array([0.0]))
    with pytest.raises(ValueError):
        cohens_d(np.array([1.0, np.nan, 2.0]), np.array([0.0, 1.0, 2.0]))


def test_paired_bootstrap_ci_is_deterministic_and_brackets_the_mean():
    rng = np.random.default_rng(3)
    a = rng.normal(1.0, 0.5, 60)
    b = a - rng.normal(0.2, 0.1, 60)
    first = paired_bootstrap_ci(a, b, n=500, seed=7)
    second = paired_bootstrap_ci(a, b, n=500, seed=7)
    assert first == second
    lo, hi = first
    assert lo < float((a - b).mean()) < hi


def test_paired_bootstrap_ci_validates_arguments():
    a = np.arange(5.0)
    b = np.arange(5.0)
    with pytest.raises(ValueError, match="same number of elements"):
        paired_bootstrap_ci(a, b[:-1])
    with pytest.raises(ValueError, match="level"):
        paired_bootstrap_ci(a, b, level=1.0)
    with pytest.raises(ValueError, match="level"):
        paired_bootstrap_ci(a, b, level=0.0)
    with pytest.raises(ValueError, match="n must be"):
        paired_bootstrap_ci(a, b, n=0)
    with pytest.raises(ValueError, match="n must be"):
        paired_bootstrap_ci(a, b, n=True)
    with pytest.raises(ValueError, match="empty"):
        paired_bootstrap_ci(np.array([]), np.array([]))


# --------------------------------------------------------------------------
# Cross-modal reconstruction checks
# --------------------------------------------------------------------------

def test_cross_modal_pairs_use_the_supplementary_thresholds():
    # Pair values reported in Section 3.2: all linked pairs above, m3-m6 below.
    r2 = {("m2", "m6"): 0.42, ("m5", "m2"): 0.38, ("m1", "m2"): 0.36,
          ("m1", "m5"): 0.31, ("m3", "m6"): 0.05}
    assert all(cross_modal_pair_checks(r2).values())
    r2[("m2", "m6")] = 0.34                      # below its 0.35 threshold
    assert not cross_modal_pair_checks(r2)["m2-m6"]


def test_cross_modal_thresholds_are_strict_at_the_boundary():
    r2 = {}
    for pair, threshold in LINKED_PAIRS.items():
        r2[pair] = threshold + 0.01
    r2[("m3", "m6")] = UNLINKED_MAX_R2 - 0.01
    assert all(cross_modal_pair_checks(r2).values())

    # Lying exactly on a threshold does not pass, in either direction.
    on_linked = dict(r2)
    on_linked[("m2", "m6")] = LINKED_PAIRS[("m2", "m6")]
    assert not cross_modal_pair_checks(on_linked)["m2-m6"]

    on_unlinked = dict(r2)
    on_unlinked[("m3", "m6")] = UNLINKED_MAX_R2
    assert not cross_modal_pair_checks(on_unlinked)["m3-m6"]


def test_cross_modal_pair_lookup_is_orientation_independent():
    r2 = {(j, i): value for (i, j), value in {
        ("m2", "m6"): 0.42, ("m2", "m5"): 0.38, ("m1", "m2"): 0.36,
        ("m1", "m5"): 0.31, ("m6", "m3"): 0.05,
    }.items()}
    checks = cross_modal_pair_checks(r2)
    assert checks["m2-m6"] and checks["m1-m5"] and checks["m3-m6"]


def test_cross_modal_pair_checks_accept_threshold_overrides():
    r2 = {("m2", "m6"): 0.20, ("m1", "m2"): 0.10, ("m3", "m6"): 0.30}
    checks = cross_modal_pair_checks(
        r2,
        thresholds={("m2", "m6"): 0.15, ("m1", "m2"): 0.20},
        unlinked_max=0.35,
    )
    assert checks == {"m2-m6": True, "m1-m2": False, "m3-m6": True}


def test_cross_modal_pair_checks_reject_bad_inputs():
    r2 = {("m2", "m6"): 0.42, ("m2", "m5"): 0.38, ("m1", "m2"): 0.36,
          ("m1", "m5"): 0.31, ("m3", "m6"): 0.05}
    with pytest.raises(KeyError):
        cross_modal_pair_checks({("m2", "m6"): 0.42})

    non_finite = dict(r2)
    non_finite[("m2", "m6")] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        cross_modal_pair_checks(non_finite)

    with pytest.raises(ValueError, match="both linked and unlinked"):
        cross_modal_pair_checks(r2, unlinked=(("m2", "m6"),))
    with pytest.raises(ValueError, match="two modalities"):
        cross_modal_pair_checks(r2, unlinked=(("m3",),))
    with pytest.raises(ValueError, match="finite"):
        cross_modal_pair_checks(r2, unlinked_max=float("inf"))
    with pytest.raises(ValueError, match="finite"):
        cross_modal_pair_checks(r2, thresholds={("m2", "m6"): float("nan")})


# --------------------------------------------------------------------------
# Representation metrics
# --------------------------------------------------------------------------

def test_ece_is_zero_for_perfect_calibration():
    p = np.repeat(np.linspace(0.05, 0.95, 10), 1000)
    rng = np.random.default_rng(0)
    correct = rng.random(p.size) < p
    assert expected_calibration_error(p, correct) < 0.02


def test_ece_counts_predictions_of_exactly_zero():
    # A confidence of 0.0 sits in the first closed bin; a wrong confident-0
    # prediction must therefore register a full error.
    p = np.array([0.0, 0.0])
    correct = np.array([0.0, 1.0])
    assert expected_calibration_error(p, correct, n_bins=10) == pytest.approx(0.5)


def test_ece_single_bin_reduces_to_absolute_gap():
    p = np.array([0.2, 0.4, 0.8, 0.6])
    correct = np.array([1.0, 1.0, 1.0, 0.0])
    assert expected_calibration_error(p, correct, n_bins=1) == pytest.approx(
        abs(correct.mean() - p.mean())
    )


def test_ece_includes_both_probability_endpoints():
    # A confident-0 prediction that is wrong and a confident-1 prediction that
    # is wrong: both endpoints must be binned, so the ECE is exactly 1.
    p = np.array([0.0, 1.0])
    correct = np.array([1.0, 0.0])
    assert expected_calibration_error(p, correct, n_bins=10) == pytest.approx(1.0)


def test_ece_rejects_out_of_range_and_malformed_inputs():
    p = np.array([0.1, 0.9])
    correct = np.array([0.0, 1.0])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        expected_calibration_error(np.array([-0.1, 0.5]), correct)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        expected_calibration_error(np.array([0.1, 1.5]), correct)
    with pytest.raises(ValueError, match="0/1"):
        expected_calibration_error(p, np.array([0.0, 2.0]))
    with pytest.raises(ValueError, match="same number of elements"):
        expected_calibration_error(p, np.array([1.0]))
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error(p, correct, n_bins=0)
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error(p, correct, n_bins=True)
    with pytest.raises(ValueError, match="empty"):
        expected_calibration_error(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="non-finite"):
        expected_calibration_error(np.array([0.5, np.nan]), correct)


def test_dci_scores_distinguish_aligned_from_mixed_factors():
    rng = np.random.default_rng(0)
    factors = rng.normal(size=(300, 4))
    aligned = dci_scores(factors, factors.copy(), alpha=0.02)
    for key in ("disentanglement", "completeness", "informativeness", "mean"):
        assert 0.0 <= aligned[key] <= 1.0
    assert aligned["disentanglement"] > 0.95
    assert aligned["completeness"] > 0.95
    assert aligned["informativeness"] > 0.95

    hadamard = 0.5 * np.array([
        [1.0, 1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0, 1.0],
    ])
    mixed = dci_scores(factors, factors @ hadamard, alpha=0.02)
    assert 0.0 <= mixed["disentanglement"] < 0.15
    assert 0.0 <= mixed["completeness"] < 0.15
    assert mixed["informativeness"] > 0.90


def test_dci_scores_single_dimension_and_single_target():
    rng = np.random.default_rng(5)
    factors = rng.normal(size=(100, 1))
    targets = 2.0 * factors + 0.05 * rng.normal(size=(100, 1))
    single = dci_scores(factors, targets)
    assert single["disentanglement"] == pytest.approx(1.0)
    assert single["completeness"] == pytest.approx(1.0)
    assert single["informativeness"] > 0.95

    reversed_dims = dci_scores(rng.normal(size=(100, 3)), factors)
    for key in ("disentanglement", "completeness", "informativeness", "mean"):
        assert 0.0 <= reversed_dims[key] <= 1.0


def test_dci_scores_absent_dimension_and_constant_target_score_zero():
    rng = np.random.default_rng(6)
    n = 120
    informative = rng.normal(size=(n, 1))
    factors = np.column_stack([informative[:, 0], np.zeros(n)])
    targets = np.column_stack([2.0 * informative[:, 0], np.full(n, 3.0)])
    scores = dci_scores(factors, targets)
    for key in ("disentanglement", "completeness", "informativeness", "mean"):
        assert 0.0 <= scores[key] <= 1.0
    # The constant target contributes nothing, so the mean informativeness is
    # halved against the single informative target.
    assert scores["informativeness"] < 0.75

    zeros = dci_scores(np.zeros((n, 2)), np.zeros((n, 2)))
    assert zeros == {"disentanglement": 0.0, "completeness": 0.0,
                     "informativeness": 0.0, "mean": 0.0}


def test_dci_scores_rejects_malformed_inputs():
    factors = np.arange(12, dtype=float).reshape(4, 3)
    targets = np.arange(4, dtype=float).reshape(4, 1)
    with pytest.raises(ValueError, match="2-D"):
        dci_scores(factors.ravel(), targets)
    with pytest.raises(ValueError, match="2-D"):
        dci_scores(factors, targets.ravel())
    with pytest.raises(ValueError, match="sample axis"):
        dci_scores(factors, np.arange(5, dtype=float).reshape(5, 1))
    with pytest.raises(ValueError, match="at least two samples"):
        dci_scores(np.ones((1, 2)), np.ones((1, 2)))
    with pytest.raises(ValueError, match="non-finite"):
        dci_scores(np.where(factors > 10, np.nan, factors), targets)
    with pytest.raises(ValueError, match="alpha"):
        dci_scores(factors, targets, alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        dci_scores(factors, targets, alpha=float("nan"))


# --------------------------------------------------------------------------
# Alignment indicators
# --------------------------------------------------------------------------

def test_rho_target_supports_composite_and_raw_indicators():
    rng = np.random.default_rng(1)
    n = 120
    raw = {
        "lst_mean_K": rng.uniform(295.0, 312.0, n),
        "soil_oc_g_kg": rng.uniform(5.0, 40.0, n),
        "soil_clay_pct": rng.uniform(10.0, 45.0, n),
        "wind_speed_ms": rng.uniform(1.0, 6.0, n),
        "sky_view_factor": rng.uniform(0.2, 0.9, n),
        "planting_density": rng.uniform(5.0, 80.0, n),
        "canopy_cover_ratio": rng.uniform(0.05, 0.75, n),
    }
    derived = alignment_indicators(raw)
    assert np.allclose(derived["soil_moisture_proxy"], raw["soil_oc_g_kg"] * raw["soil_clay_pct"])
    assert np.allclose(derived["wind_exposure"], raw["wind_speed_ms"] / raw["sky_view_factor"])
    assert np.allclose(derived["soil_quality"], raw["soil_oc_g_kg"] + raw["soil_clay_pct"])
    assert np.allclose(derived["canopy_competition"], raw["planting_density"] * raw["canopy_cover_ratio"])

    latent = {
        "thermal": derived["lst_mean_K"],
        "water": -derived["soil_moisture_proxy"],
        "wind": derived["wind_exposure"],
        "soil": derived["soil_quality"],
        "competition": derived["canopy_competition"],
    }
    assert rho_target(latent, raw) == pytest.approx(1.0)
    assert rho_target(latent, derived) == pytest.approx(1.0)


def test_rho_target_raises_on_missing_indicator():
    latent = {k: np.arange(10, dtype=float) for k in ("thermal", "water", "wind", "soil", "competition")}
    with pytest.raises(KeyError):
        rho_target(latent, {"lst_mean_K": np.arange(10, dtype=float)})


def test_alignment_indicators_floor_sky_view_factor_and_prefer_direct_keys():
    speed = np.array([2.0, 4.0])
    sky = np.array([0.0, 0.5])
    derived = alignment_indicators({"wind_speed_ms": speed, "sky_view_factor": sky}, eps=1e-3)
    assert np.allclose(derived["wind_exposure"], speed / np.maximum(sky, 1e-3))

    direct = alignment_indicators({
        "wind_exposure": np.array([9.0, 9.0]),
        "wind_speed_ms": speed,
        "sky_view_factor": sky,
    })
    assert np.allclose(direct["wind_exposure"], [9.0, 9.0])
    assert set(direct) == {"wind_exposure"}


def test_alignment_indicators_rejects_malformed_columns():
    with pytest.raises(TypeError):
        alignment_indicators([("lst_mean_K", np.arange(3.0))])
    with pytest.raises(ValueError, match="same shape"):
        alignment_indicators({"soil_oc_g_kg": np.arange(3.0), "soil_clay_pct": np.arange(4.0)})
    with pytest.raises(ValueError, match="same shape"):
        alignment_indicators({"wind_speed_ms": np.arange(3.0), "sky_view_factor": np.arange(2.0)})
    with pytest.raises(ValueError, match="non-finite"):
        alignment_indicators({"lst_mean_K": np.array([1.0, np.inf])})
    with pytest.raises(ValueError, match="empty"):
        alignment_indicators({"lst_mean_K": np.array([])})
    with pytest.raises(ValueError, match="eps"):
        alignment_indicators({"lst_mean_K": np.arange(3.0)}, eps=0.0)
    with pytest.raises(ValueError, match="eps"):
        alignment_indicators({"lst_mean_K": np.arange(3.0)}, eps=float("nan"))


def test_rho_target_validates_lengths_and_degenerate_factors():
    n = 30
    indicators = {name: np.linspace(1.0, 2.0, n) for _, name in (
        ("thermal", "lst_mean_K"), ("water", "soil_moisture_proxy"),
        ("wind", "wind_exposure"), ("soil", "soil_quality"),
        ("competition", "canopy_competition"),
    )}
    latent = {name: np.linspace(0.0, 1.0, n) for name in
              ("thermal", "water", "wind", "soil", "competition")}

    with pytest.raises(ValueError, match="same number of elements"):
        bad = dict(latent)
        bad["thermal"] = np.linspace(0.0, 1.0, n - 1)
        rho_target(bad, indicators)

    constant = {name: np.full(n, 0.5) for name in latent}
    assert np.isnan(rho_target(constant, indicators))

    single = {name: np.array([1.0]) for name in latent}
    single_indicators = {name: np.array([1.0]) for name in indicators}
    assert np.isnan(rho_target(single, single_indicators))


# --------------------------------------------------------------------------
# Acceptance criteria
# --------------------------------------------------------------------------

def test_acceptance_criteria_defaults_match_the_protocol():
    criteria = AcceptanceCriteria()
    assert criteria.retention_threshold == pytest.approx(0.80)
    assert criteria.c3_gap_threshold == pytest.approx(0.05)
    assert criteria.alpha == pytest.approx(0.01)
    assert criteria.min_effect_size == pytest.approx(0.5)


def test_acceptance_criteria_reject_out_of_range_thresholds():
    with pytest.raises(ValueError, match="alpha"):
        AcceptanceCriteria(alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        AcceptanceCriteria(alpha=1.0)
    with pytest.raises(ValueError, match="retention_threshold"):
        AcceptanceCriteria(retention_threshold=-0.1)
    with pytest.raises(ValueError, match="c3_gap_threshold"):
        AcceptanceCriteria(c3_gap_threshold=float("nan"))
    with pytest.raises(ValueError, match="min_effect_size"):
        AcceptanceCriteria(min_effect_size=-1.0)


def test_acceptance_criteria_handle_nan_statistics_and_boundaries():
    criteria = AcceptanceCriteria()
    assert criteria.c1(0.005, 0.6) is True
    assert criteria.c1(0.01, 0.6) is False          # strict p < alpha
    assert criteria.c1(0.005, 0.5) is False         # strict d > threshold
    assert criteria.c1(float("nan"), 0.9) is False
    assert criteria.c1(0.001, float("inf")) is False
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        criteria.c1(1.5, 0.9)
    with pytest.raises(ValueError, match="real number"):
        criteria.c1("not-a-number", 0.9)

    assert criteria.c2(0.80) is True                # inclusive threshold
    assert criteria.c2(0.79) is False
    assert criteria.c2(float("nan")) is False
    assert criteria.c3(0.049) is True
    assert criteria.c3(0.05) is False               # strict gap < threshold
    assert criteria.c3(float("nan")) is False
    assert criteria.c3(float("inf")) is False


# --------------------------------------------------------------------------
# End-to-end metric smoke test
# --------------------------------------------------------------------------

def test_metric_suite_on_one_synthetic_experiment(rng):
    y_true = rng.uniform(0.2, 0.8, 120)
    y_pred = np.clip(y_true + rng.normal(0.0, 0.05, 120), 0.0, 1.0)

    assert 0.0 < r2_score(y_true, y_pred) <= 1.0
    assert 0.0 <= mae(y_true, y_pred) <= rmse(y_true, y_pred)
    effect = cohens_d(y_true, y_pred, paired=True)
    assert np.isfinite(effect)

    lo, hi = paired_bootstrap_ci(y_true, y_pred, n=500, seed=0)
    assert lo <= float((y_true - y_pred).mean()) <= hi

    mean_pred = float(y_pred.mean())
    assert 0.0 <= retention(0.80, mean_pred) <= 1.0
    assert np.isfinite(c3_gap(0.80, mean_pred))
    assert cmrg(0.80, 0.70) == pytest.approx(0.10)

    r2 = {pair: threshold + 0.05 for pair, threshold in LINKED_PAIRS.items()}
    r2[("m3", "m6")] = UNLINKED_MAX_R2 - 0.05
    assert all(cross_modal_pair_checks(r2).values())

    probabilities = np.clip(y_pred, 0.0, 1.0)
    correct = (rng.random(probabilities.size) < probabilities).astype(float)
    ece = expected_calibration_error(probabilities, correct, n_bins=5)
    assert 0.0 <= ece <= 1.0

    criteria = AcceptanceCriteria()
    assert criteria.c1(0.001, 0.8) is True
    assert criteria.c2(0.80) is True
    assert criteria.c3(0.01) is True


# --------------------------------------------------------------------------
# Parameterised boundary and error-path regressions
# --------------------------------------------------------------------------

def test_rho_target_rejects_non_mapping_and_missing_latent_factor():
    n = 10
    indicators = {
        "lst_mean_K": np.arange(n, dtype=float),
        "soil_moisture_proxy": np.linspace(1.0, 2.0, n),
        "wind_exposure": np.linspace(2.0, 3.0, n),
        "soil_quality": np.linspace(3.0, 4.0, n),
        "canopy_competition": np.linspace(4.0, 5.0, n),
    }
    latent = {name: np.linspace(0.0, 1.0, n) for name in
              ("thermal", "water", "wind", "soil", "competition")}

    with pytest.raises(TypeError, match="latent must be a mapping"):
        rho_target([("thermal", np.arange(n))], indicators)  # type: ignore[arg-type]

    missing = dict(latent)
    missing.pop("thermal")
    with pytest.raises(KeyError, match="latent factor 'thermal'"):
        rho_target(missing, indicators)


@pytest.mark.parametrize("n_bins", [-1, 2.5, "5", None])
def test_expected_calibration_error_rejects_non_integer_bin_counts(n_bins):
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error(np.array([0.2, 0.8]), np.array([0.0, 1.0]),
                                   n_bins=n_bins)


def test_ece_handles_a_single_boundary_prediction():
    assert expected_calibration_error(np.array([1.0]), np.array([1.0]), n_bins=10) == 0.0
    assert expected_calibration_error(
        np.array([1.0]), np.array([0.0]), n_bins=10
    ) == pytest.approx(1.0)


def test_aggregate_metrics_collects_non_numeric_entries():
    with pytest.raises(MetricError) as failed:
        aggregate_metrics({"object": object(), "good": lambda: 1.0})
    assert failed.value.partial == {"good": 1.0}
    assert any("object" in problem for problem in failed.value.problems)


def test_acceptance_criteria_c2_and_c3_boundary_inputs():
    criteria = AcceptanceCriteria()
    assert criteria.c1(0.0, 0.6) is True
    assert criteria.c1(1.0, 0.6) is False
    assert criteria.c2(float("inf")) is False
    with pytest.raises(ValueError, match="retention_value"):
        criteria.c2("0.8")
    with pytest.raises(ValueError, match="gap"):
        criteria.c3("0.1")


def test_retention_and_c3_gap_are_bounded_at_their_endpoints():
    assert retention(0.8, 0.8) == pytest.approx(1.0)
    assert retention(0.8, 0.0) == pytest.approx(0.0)
    assert c3_gap(0.8, 0.8) == pytest.approx(0.0)
