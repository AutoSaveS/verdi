"""Checks of the evaluation helpers against Supplementary Sections S5 and S6.2."""

import numpy as np
import pytest

from verdi.eval.metrics import (
    LINKED_PAIRS,
    UNLINKED_MAX_R2,
    AcceptanceCriteria,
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
