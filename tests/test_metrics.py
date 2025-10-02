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
)


def test_cross_modal_pairs_use_the_supplementary_thresholds():
    # Pair values reported in Section 3.2: all linked pairs above, m3-m6 below.
    r2 = {("m2", "m6"): 0.42, ("m5", "m2"): 0.38, ("m1", "m2"): 0.36,
          ("m1", "m5"): 0.31, ("m3", "m6"): 0.05}
    assert all(cross_modal_pair_checks(r2).values())
    r2[("m2", "m6")] = 0.34                      # below its 0.35 threshold
    assert not cross_modal_pair_checks(r2)["m2-m6"]


def test_ece_is_zero_for_perfect_calibration():
    p = np.repeat(np.linspace(0.05, 0.95, 10), 1000)
    rng = np.random.default_rng(0)
    correct = rng.random(p.size) < p
    assert expected_calibration_error(p, correct) < 0.02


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
