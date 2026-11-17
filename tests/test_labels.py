"""Checks of the proxy-label formulas against Supplementary Section S4.3.

The synthetic census and summer temperature series come from the shared
fixtures in ``conftest.py`` so every label test draws deterministic data.
"""

import numpy as np
import pandas as pd
import pytest

from verdi.errors import LabelError
from verdi.labels import (
    NdviPair,
    combine_availability_weighted,
    combine_equal,
    combine_fixed_weights,
    combine_learnable_weights,
    daily_tmax,
    detect_heat_events,
    grid_r_a,
    grid_r_b,
    grid_r_c,
    harmonise_health,
    retention,
    species_baseline,
    tree_composite,
    valid_pair,
)
from verdi.labels.fusion import fuse, normalised_weight_vector, weighted_fusion


# ---------------------------------------------------------------------------
# R*_A
# ---------------------------------------------------------------------------

def test_health_mapping_matches_table_s7():
    grades = pd.Series(["Good", "Fair", "Poor"])
    assert harmonise_health(grades, "nyc").tolist() == [1.0, 0.6, 0.2]
    assert harmonise_health(pd.Series([">20yr", "10-20yr"]), "melbourne").tolist() == [1.0, 0.6]


def test_paris_has_no_health_field():
    with pytest.raises(LabelError, match="no census health field"):
        harmonise_health(pd.Series(["Good"]), "paris")


def test_harmonise_health_rejects_unknown_city_unmapped_grade_and_non_series():
    with pytest.raises(LabelError, match="no health-grade mapping"):
        harmonise_health(pd.Series(["Good"]), "atlantis")
    with pytest.raises(LabelError, match="no harmonised value") as excinfo:
        harmonise_health(pd.Series(["Good", "Excellent"]), "nyc")
    assert excinfo.value.label == "R_A"
    assert any("Excellent" in problem for problem in excinfo.value.problems)
    with pytest.raises(LabelError, match="pandas Series"):
        harmonise_health(["Good"], "nyc")


def test_r_a_is_a_rank_in_the_unit_interval(tree_census):
    values = grid_r_a(tree_census, "nyc", canopy_area_col=None)
    assert values.notna().all()
    assert values.min() == pytest.approx(1.0 / len(values))
    assert values.max() == pytest.approx(1.0)
    assert values.name == "R_A"


def test_r_a_min_species_threshold(tree_census):
    """Species below 500 individuals are not scored."""
    small = tree_census.iloc[:100]
    assert grid_r_a(small, "nyc", canopy_area_col=None).isna().all()


def test_tree_composite_marks_small_species_ineligible(tree_census):
    mixed = tree_census.copy()
    mixed.loc[mixed.index[:500], "species"] = "Platanus x acerifolia"
    mixed.loc[mixed.index[500:], "species"] = "Acer platanoides"
    out = tree_composite(mixed, "nyc")
    assert out.loc[mixed.index[:500], "eligible"].all()
    assert not out.loc[mixed.index[500:], "eligible"].any()
    assert out.loc[mixed.index[500:], "P_i"].isna().all()


def test_tree_composite_handles_an_empty_census(tree_census):
    out = tree_composite(tree_census.iloc[0:0], "nyc")
    assert out.empty
    assert {"health", "eligible", "n_pct", "d_pct", "P_i"} <= set(out.columns)


def test_grid_r_a_validates_tree_columns_and_canopy_areas(tree_census):
    with pytest.raises(LabelError, match="pandas DataFrame"):
        grid_r_a([1, 2], "nyc")
    with pytest.raises(LabelError, match="missing"):
        grid_r_a(tree_census.drop(columns=["ndvi"]), "nyc", canopy_area_col=None)
    bad_dbh = tree_census.copy()
    bad_dbh["dbh_cm"] = bad_dbh["dbh_cm"].astype(str)
    with pytest.raises(LabelError, match="numeric"):
        grid_r_a(bad_dbh, "nyc", canopy_area_col=None)
    negative = tree_census.copy()
    negative.loc[negative.index[0], "canopy_area_m2"] = -1.0
    with pytest.raises(LabelError, match="negative") as excinfo:
        grid_r_a(negative, "nyc")
    assert excinfo.value.label == "R_A"
    bad_area = tree_census.copy()
    bad_area["canopy_area_m2"] = "wide"
    with pytest.raises(LabelError, match="numeric"):
        grid_r_a(bad_area, "nyc")


# ---------------------------------------------------------------------------
# R*_B
# ---------------------------------------------------------------------------

def test_retention_formula_and_floor():
    assert retention(0.5, 0.4) == pytest.approx(0.8)          # |0.4-0.5| / 0.5
    assert retention(0.1, 0.4) == pytest.approx(0.0)          # denominator floored at 0.2
    assert retention(0.5, 0.9) == pytest.approx(0.2)          # greening also lowers the value
    assert 0.0 <= retention(0.05, 0.02) <= 1.0


def test_retention_is_clipped():
    assert retention(0.2, 1.0) == pytest.approx(0.0)


def test_retention_rejects_a_non_positive_or_non_finite_floor():
    for bad in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(LabelError, match="floor"):
            retention(0.5, 0.4, floor=bad)
    assert np.isnan(retention(float("nan"), 0.4))
    assert np.isnan(retention(0.5, np.inf))


def test_heat_events_need_consecutive_days(summer_tmax):
    threshold = float(np.percentile(summer_tmax, 95))
    above = summer_tmax[summer_tmax > threshold]
    assert len(above) == 3, "the fixture must leave three days above the threshold"

    events = detect_heat_events(summer_tmax, percentile=95, min_days=3)
    assert events == [(pd.Timestamp("2020-07-01"), pd.Timestamp("2020-07-03"))]
    assert detect_heat_events(summer_tmax, percentile=95, min_days=5) == []


def test_heat_events_percentile_and_min_days_are_parameters(summer_tmax):
    days = lambda evs: sum((end - start).days + 1 for start, end in evs)
    assert days(detect_heat_events(summer_tmax, percentile=80, min_days=1)) > 0
    assert days(detect_heat_events(summer_tmax, percentile=99, min_days=3)) == 0
    assert detect_heat_events(summer_tmax.iloc[0:0]) == []


def test_detect_heat_events_validates_percentile_and_min_days(summer_tmax):
    for bad in (0.0, 100.0, -5.0, float("nan")):
        with pytest.raises(LabelError, match="percentile"):
            detect_heat_events(summer_tmax, percentile=bad)
    for bad in (0, -1, True, 2.5):
        with pytest.raises(LabelError, match="min_days"):
            detect_heat_events(summer_tmax, min_days=bad)


def test_daily_tmax_aggregates_by_calendar_day_and_validates_input():
    index = pd.date_range("2020-07-01", periods=48, freq="h")
    temperature = pd.Series(np.linspace(290.0, 300.0, 48), index=index)
    daily = daily_tmax(temperature)
    assert len(daily) == 2
    assert daily.iloc[0] == pytest.approx(temperature.iloc[:24].max())
    assert daily.iloc[1] == pytest.approx(temperature.iloc[24:].max())

    with pytest.raises(LabelError, match="pandas Series"):
        daily_tmax([1.0, 2.0])
    with pytest.raises(TypeError):
        daily_tmax(pd.Series([1.0, 2.0]))
    with pytest.raises(LabelError, match="numeric"):
        daily_tmax(pd.Series(["a", "b"], index=pd.date_range("2020-07-01", periods=2, freq="D")))


def test_ndvi_pair_and_valid_pair_validate_their_arguments():
    with pytest.raises(LabelError, match="grid cell"):
        NdviPair("  ", pd.Timestamp("2020-07-01"), 2, 3, 0.5, 0.4)
    for bad_cloud in (-1.0, float("nan"), float("inf")):
        with pytest.raises(LabelError, match="cloud_pct"):
            NdviPair("c1", pd.Timestamp("2020-07-01"), 2, 3, 0.5, 0.4, cloud_pct=bad_cloud)

    good = NdviPair("c1", pd.Timestamp("2020-07-01"), 2, 3, 0.5, 0.4, cloud_pct=5.0)
    assert valid_pair(good) is True
    assert valid_pair(good, window_days=1) is False
    with pytest.raises(LabelError, match="window_days"):
        valid_pair(good, window_days=-1)
    with pytest.raises(LabelError, match="window_days"):
        valid_pair(good, window_days=True)
    with pytest.raises(LabelError, match="cloud_max_pct"):
        valid_pair(good, cloud_max_pct=-0.1)
    with pytest.raises(LabelError, match="cloud_max_pct"):
        valid_pair(good, cloud_max_pct=float("nan"))


def test_grid_r_b_uses_only_usable_pairs():
    good = NdviPair("c1", pd.Timestamp("2020-06-08"), 2, 3, 0.55, 0.48, 4.0)
    cloudy = NdviPair("c2", pd.Timestamp("2020-06-08"), 2, 3, 0.55, 0.48, 40.0)
    late = NdviPair("c3", pd.Timestamp("2020-06-08"), 30, 30, 0.55, 0.48, 1.0)
    out = grid_r_b([good, cloudy, late], ["c1", "c2", "c3"])
    assert out["c1"] == pytest.approx(retention(0.55, 0.48))
    assert np.isnan(out["c2"]) and np.isnan(out["c3"])


def test_grid_r_b_combines_multiple_events_by_case():
    early = NdviPair("c1", pd.Timestamp("2020-06-01"), 2, 3, 0.70, 0.60)
    late = NdviPair("c1", pd.Timestamp("2020-08-01"), 2, 3, 0.80, 0.50)
    mean = grid_r_b([early, late], ["c1"], case="mean")
    last = grid_r_b([early, late], ["c1"], case="last")
    assert mean.loc["c1"] == pytest.approx(
        (retention(0.70, 0.60) + retention(0.80, 0.50)) / 2.0
    )
    assert last.loc["c1"] == pytest.approx(retention(0.80, 0.50))


def test_grid_r_b_validates_case_and_grid_ids():
    pair = NdviPair("c1", pd.Timestamp("2020-07-01"), 2, 3, 0.55, 0.48)
    with pytest.raises(LabelError, match="case must be"):
        grid_r_b([pair], ["c1"], case="median")
    with pytest.raises(LabelError, match="repeats"):
        grid_r_b([pair], ["c1", "c1"])
    with pytest.raises(LabelError, match="not in grid_ids"):
        grid_r_b([pair], ["c2"])


# ---------------------------------------------------------------------------
# R*_C
# ---------------------------------------------------------------------------

def test_species_baseline_statistic_is_explicit():
    ndvi = pd.Series([0.2, 0.4, 0.9])
    species = pd.Series(["s"] * 3)
    median = species_baseline(ndvi, species, "median")
    mean = species_baseline(ndvi, species, "mean")
    assert median.loc["s", "baseline"] == pytest.approx(0.4)
    assert mean.loc["s", "baseline"] == pytest.approx(0.5)
    with pytest.raises(LabelError, match="baseline statistic"):
        species_baseline(ndvi, species, "mode")


def test_r_c_is_a_sigmoid_ratio():
    index = list("abcdef")
    ndvi = pd.Series([0.5, 0.4, 0.3, 0.6, 0.55, 0.45], index=index)
    values = grid_r_c(ndvi, pd.Series(["s"] * 6, index=index))
    assert values.notna().all()
    assert values.between(0.0, 1.0).all()
    # Above the baseline gives > 0.5, below gives < 0.5 before min-max scaling.
    raw = grid_r_c(ndvi, pd.Series(["s"] * 6, index=index), apply_minmax=False)
    assert (raw[ndvi > ndvi.median()] > 0.5).all()


def test_grid_r_c_returns_nan_for_single_or_constant_species():
    index = list("abcd")
    ndvi = pd.Series([0.5, 0.5, 0.4, 0.6], index=index)
    species = pd.Series(["solo", "same", "same", "other"], index=index)
    out = grid_r_c(ndvi, species)
    # Single-cell species have zero spread, so no z-score (and no label) exists.
    assert np.isnan(out.loc["a"]) and np.isnan(out.loc["d"])
    assert out.loc["b"] == pytest.approx(0.7310585786300049)
    assert out.loc["c"] == pytest.approx(0.2689414213699951)

    scaled = grid_r_c(ndvi, species, apply_minmax=True)
    assert scaled.loc["b"] == pytest.approx(1.0)
    assert scaled.loc["c"] == pytest.approx(0.0)

    flat = pd.Series([0.4, 0.4, 0.4], index=list("xyz"))
    assert grid_r_c(flat, pd.Series(["s"] * 3, index=list("xyz"))).isna().all()


def test_grid_r_c_validates_inputs_and_baselines():
    index = ["a", "b", "c"]
    ndvi = pd.Series([0.5, 0.6, 0.4], index=index)
    species = pd.Series(["s", "s", "s"], index=index)
    with pytest.raises(LabelError, match="Series"):
        grid_r_c([0.5, 0.6], species)
    with pytest.raises(LabelError, match="numeric"):
        grid_r_c(pd.Series(["a", "b"], index=["a", "b"]),
                 pd.Series(["s", "s"], index=["a", "b"]))
    duplicated = pd.Series([0.5, 0.6], index=["a", "a"])
    with pytest.raises(LabelError, match="repeated"):
        grid_r_c(duplicated, pd.Series(["s", "s"], index=["a", "a"]))
    with pytest.raises(LabelError, match="indexed differently"):
        grid_r_c(ndvi, species.iloc[:2])
    with pytest.raises(LabelError, match="pandas DataFrame"):
        grid_r_c(ndvi, species, baselines=pd.Series([0.5]))
    with pytest.raises(LabelError, match="missing"):
        grid_r_c(ndvi, species,
                 baselines=pd.DataFrame({"baseline": [0.5]}, index=["s"]))
    assert grid_r_c(ndvi.iloc[0:0], species.iloc[0:0]).empty


# ---------------------------------------------------------------------------
# Label contract and fusion strategies
# ---------------------------------------------------------------------------

def test_label_contract_rejects_out_of_range_nan_and_infinite_values(label_table):
    for value in (1.2, -0.1, float("inf"), float("-inf")):
        bad = label_table.copy()
        bad.loc["c0", "R_A"] = value
        with pytest.raises(LabelError, match=r"\[0, 1\]"):
            combine_equal(bad)
    # NaN means "unavailable" and is always allowed.
    assert combine_equal(label_table).notna().sum() == 5


def test_label_contract_rejects_non_numeric_missing_and_repeated_cells(label_table):
    non_numeric = label_table.copy()
    non_numeric["R_B"] = "high"
    with pytest.raises(LabelError, match="not numeric"):
        combine_equal(non_numeric)

    with pytest.raises(LabelError, match="missing"):
        combine_equal(label_table.drop(columns=["R_C"]))
    with pytest.raises(LabelError, match="repeats"):
        combine_equal(pd.concat([label_table, label_table.iloc[:1]]))
    with pytest.raises(LabelError, match="DataFrame"):
        combine_equal([1.0, 2.0, 3.0])
    with pytest.raises(LabelError, match="at least one label"):
        combine_equal(label_table, columns=())
    with pytest.raises(LabelError, match="more than once"):
        combine_equal(label_table, columns=("R_A", "R_A"))


def test_combine_equal_and_availability_weighted_skip_missing_labels(label_table):
    equal = combine_equal(label_table)
    assert equal.loc["c0"] == pytest.approx((0.90 + 0.50 + 0.20) / 3.0)
    assert equal.loc["c2"] == pytest.approx((0.70 + 0.40) / 2.0)
    assert equal.loc["c3"] == pytest.approx((0.40 + 0.50) / 2.0)
    assert np.isnan(equal.loc["c5"])

    weighted = combine_availability_weighted(label_table)
    pd.testing.assert_series_equal(weighted, equal, check_names=False)


def test_availability_weighted_applies_quality_and_validates_it(label_table):
    quality = pd.DataFrame(
        {"R_A": 1.0, "R_B": 0.0, "R_C": 0.5}, index=label_table.index
    )
    fused = combine_availability_weighted(label_table, quality=quality)
    assert fused.loc["c0"] == pytest.approx((0.90 * 1.0 + 0.20 * 0.5) / 1.5)
    assert fused.loc["c2"] == pytest.approx((0.70 * 1.0 + 0.40 * 0.5) / 1.5)
    assert fused.loc["c3"] == pytest.approx(0.50)       # only R_C carries weight
    assert np.isnan(fused.loc["c5"])

    bad_quality = quality.copy()
    bad_quality.loc["c0", "R_A"] = 1.5
    with pytest.raises(LabelError, match="quality"):
        combine_availability_weighted(label_table, quality=bad_quality)
    misaligned = quality.drop(index="c5")
    with pytest.raises(LabelError, match="quality"):
        combine_availability_weighted(label_table, quality=misaligned)
    with pytest.raises(LabelError, match="quality"):
        combine_availability_weighted(label_table, quality=[1.0, 1.0, 1.0])


def test_fixed_weights_renormalise_over_available_labels(label_table):
    weights = {"R_A": 0.3, "R_B": 0.3, "R_C": 0.4}
    fused = combine_fixed_weights(label_table, weights)
    assert fused.loc["c0"] == pytest.approx(0.3 * 0.90 + 0.3 * 0.50 + 0.4 * 0.20)
    assert fused.loc["c2"] == pytest.approx((0.3 * 0.70 + 0.4 * 0.40) / 0.7)
    assert fused.loc["c3"] == pytest.approx((0.3 * 0.40 + 0.4 * 0.50) / 0.7)
    assert np.isnan(fused.loc["c5"])

    # The scale of the weight vector does not change the result.
    scaled = combine_fixed_weights(label_table, {"R_A": 0.75, "R_B": 0.75, "R_C": 1.0})
    pd.testing.assert_series_equal(scaled, fused, check_names=False)
    assert normalised_weight_vector({"R_A": 1, "R_B": 1, "R_C": 2}) == pytest.approx(
        (0.25, 0.25, 0.5)
    )
    pd.testing.assert_series_equal(
        weighted_fusion(label_table, weights), fused, check_names=False
    )


def test_fixed_weights_require_unit_sum_on_request(label_table):
    unit = {"R_A": 0.3, "R_B": 0.3, "R_C": 0.4}
    combine_fixed_weights(label_table, unit, require_unit_sum=True)
    with pytest.raises(LabelError, match="not 1"):
        combine_fixed_weights(label_table, {"R_A": 1.0, "R_B": 1.0, "R_C": 2.0},
                              require_unit_sum=True)


@pytest.mark.parametrize(
    "weights, match",
    [
        ({"R_A": 0.5, "R_B": 0.5}, "no weight"),
        ({"R_A": 0.4, "R_B": 0.3, "R_C": 0.3, "R_D": 0.0}, "not being fused"),
        ({"R_A": -0.1, "R_B": 0.6, "R_C": 0.5}, ">= 0"),
        ({"R_A": float("nan"), "R_B": 0.5, "R_C": 0.5}, "finite"),
        ({"R_A": True, "R_B": 0.5, "R_C": 0.5}, "real number"),
        ({"R_A": 0.0, "R_B": 0.0, "R_C": 0.0}, "sum to 0"),
        ([0.3, 0.3, 0.4], "mapping"),
    ],
)
def test_fixed_weights_reject_invalid_weight_vectors(label_table, weights, match):
    with pytest.raises(LabelError, match=match) as excinfo:
        combine_fixed_weights(label_table, weights)
    assert "weights" in str(excinfo.value)


def test_learnable_weights_softmax_masks_unavailable_labels(label_table):
    alpha = pd.DataFrame(1.0, index=label_table.index, columns=["R_A", "R_B", "R_C"])
    equal = combine_learnable_weights(label_table, alpha)
    assert equal.loc["c0"] == pytest.approx((0.90 + 0.50 + 0.20) / 3.0)
    assert equal.loc["c2"] == pytest.approx((0.70 + 0.40) / 2.0)
    assert np.isnan(equal.loc["c5"])

    shifted_alpha = alpha.copy()
    shifted_alpha.loc["c0", "R_A"] = 2.0
    shifted = combine_learnable_weights(label_table, shifted_alpha)
    assert shifted.loc["c0"] > equal.loc["c0"]
    assert shifted.loc["c1"] == pytest.approx(equal.loc["c1"])

    # A NaN logit on an unavailable label is ignored; on an available label it fails.
    harmless = alpha.copy()
    harmless.loc["c5", :] = np.nan
    harmless.loc["c3", "R_A"] = np.nan
    pd.testing.assert_series_equal(
        combine_learnable_weights(label_table, harmless), equal, check_names=False
    )
    poisoned = alpha.copy()
    poisoned.loc["c0", "R_A"] = np.nan
    with pytest.raises(LabelError, match="non-finite logit"):
        combine_learnable_weights(label_table, poisoned)


def test_learnable_weights_validate_the_logit_frame(label_table):
    alpha = pd.DataFrame(1.0, index=label_table.index, columns=["R_A", "R_B", "R_C"])
    with pytest.raises(LabelError, match="DataFrame"):
        combine_learnable_weights(label_table, [1.0, 1.0, 1.0])
    with pytest.raises(LabelError, match="missing"):
        combine_learnable_weights(label_table, alpha.drop(columns=["R_C"]))
    with pytest.raises(LabelError, match="indexed differently"):
        combine_learnable_weights(label_table, alpha.iloc[:-1])
    non_numeric = alpha.copy()
    non_numeric["R_B"] = "high"
    with pytest.raises(LabelError, match="not numeric"):
        combine_learnable_weights(label_table, non_numeric)


def test_fuse_dispatches_each_strategy_and_reports_bad_arguments(label_table):
    pd.testing.assert_series_equal(
        fuse(label_table, "R_C_only"), label_table["R_C"], check_names=False
    )
    pd.testing.assert_series_equal(
        fuse(label_table, "equal_available"),
        fuse(label_table, "availability_weighted"),
        check_names=False,
    )
    weights = {"R_A": 1.0, "R_B": 1.0, "R_C": 2.0}
    pd.testing.assert_series_equal(
        fuse(label_table, "fixed_weights", weights=weights),
        combine_fixed_weights(label_table, weights),
        check_names=False,
    )
    alpha = pd.DataFrame(0.0, index=label_table.index, columns=["R_A", "R_B", "R_C"])
    pd.testing.assert_series_equal(
        fuse(label_table, "multi_head", alpha=alpha),
        combine_learnable_weights(label_table, alpha),
        check_names=False,
    )

    with pytest.raises(LabelError, match="unknown fusion strategy"):
        fuse(label_table, "majority")
    with pytest.raises(LabelError, match="does not use"):
        fuse(label_table, "R_C_only", weights=weights)
    with pytest.raises(LabelError, match="needs the per-cell logits"):
        fuse(label_table, "multi_head")
    with pytest.raises(LabelError, match="needs weights"):
        fuse(label_table, "fixed_weights")
    with pytest.raises(LabelError, match="needs the R_C column"):
        fuse(label_table, "R_C_only", columns=("R_A", "R_B"))


def test_fusion_handles_empty_frames(label_table):
    empty = label_table.iloc[0:0]
    cases = [
        ("R_C_only", {}),
        ("equal_available", {}),
        ("availability_weighted", {}),
        ("fixed_weights", {"weights": {"R_A": 1.0, "R_B": 1.0, "R_C": 1.0}}),
        ("multi_head", {"alpha": empty}),
    ]
    for strategy, kwargs in cases:
        result = fuse(empty, strategy, **kwargs)
        assert result.empty
        assert result.dtype == float
    assert np.isnan(combine_equal(empty)).all()
    assert np.isnan(combine_availability_weighted(empty)).all()


# ---------------------------------------------------------------------------
# Shared fixtures and parameterised boundary regressions
# ---------------------------------------------------------------------------

def test_r_a_uses_the_default_canopy_area_column(tree_census):
    values = grid_r_a(tree_census, "nyc")
    assert values.notna().all()
    assert values.between(0.0, 1.0).all()
    assert values.name == "R_A"


def test_grid_r_b_empty_pairs_preserve_the_requested_cells():
    out = grid_r_b([], ["c2", "c1"])
    assert out.index.tolist() == ["c2", "c1"]
    assert out.isna().all()


def test_grid_r_b_returns_nan_when_every_pair_is_cloudy():
    pair = NdviPair("c1", pd.Timestamp("2020-07-01"), 2, 3, 0.55, 0.48, cloud_pct=40.0)
    out = grid_r_b([pair], ["c1"])
    assert out.isna().all()


def test_grid_r_b_validates_case_before_filtering_pairs():
    with pytest.raises(LabelError, match="case must be"):
        grid_r_b([], ["c1"], case="median")


def test_detect_heat_events_returns_empty_for_a_flat_series():
    flat = pd.Series(np.full(60, 25.0), index=pd.date_range("2020-06-01", periods=60, freq="D"))
    assert detect_heat_events(flat) == []


def test_daily_tmax_returns_empty_for_an_empty_datetime_series():
    empty = pd.Series([], index=pd.DatetimeIndex([], name="time"), dtype=float)
    assert daily_tmax(empty).empty


@pytest.mark.parametrize("column", ["R_A", "R_B", "R_C"])
@pytest.mark.parametrize("value", [1.2, -0.1, float("inf"), float("-inf")])
def test_label_contract_range_is_enforced_for_every_label(label_table, column, value):
    bad = label_table.copy()
    bad.loc["c0", column] = value
    with pytest.raises(LabelError, match=r"\[0, 1\]"):
        combine_equal(bad)
