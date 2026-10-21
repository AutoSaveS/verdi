"""Checks of the grid, the exclusion rules, the schema guards and the spatial split."""

import numpy as np
import pandas as pd
import pytest

from verdi.config import SPLIT_FRACTIONS
from verdi.data import (
    Grid,
    assign_points,
    cell_count_summary,
    city_grid,
    coerce,
    columns,
    completeness,
    grid_from_extent,
    harmonise,
    make_partition,
    normalise_columns,
    read_table,
    summarise,
    to_db_cm,
    validate_partition,
    validate_table,
    write_table,
)
from verdi.data.partition import assign_blocks, cross_city_holdout, superblock_index
from verdi.data.standardize import ZScoreParams, fit, fit_transform, transform
from verdi.errors import DataError


# --- grid ------------------------------------------------------------------

def test_grid_cell_count_matches_the_extent():
    grid = grid_from_extent((10.0, 5.0), delta_m=100.0)
    assert (grid.n_x, grid.n_y) == (100, 50)
    assert grid.n_cells == 5000


def test_city_grids_are_positive():
    for city in ("nyc", "paris", "melbourne"):
        assert city_grid(city).n_cells > 0


def test_grid_rejects_non_positive_extent():
    with pytest.raises(DataError):
        grid_from_extent((0.0, 5.0))
    with pytest.raises(DataError):
        grid_from_extent((5.0, -1.0))


def test_grid_rejects_non_finite_extent_or_origin():
    with pytest.raises(DataError):
        grid_from_extent((float("nan"), 5.0))
    with pytest.raises(DataError):
        grid_from_extent((float("inf"), 5.0))
    with pytest.raises(DataError):
        grid_from_extent((1.0, 1.0), origin=(float("inf"), 0.0))


def test_grid_rejects_non_positive_spacing():
    with pytest.raises(DataError):
        grid_from_extent((1.0, 1.0), delta_m=0.0)
    with pytest.raises(DataError):
        grid_from_extent((1.0, 1.0), delta_m=-50.0)


def test_grid_rejects_wrong_extent_arity():
    with pytest.raises(DataError):
        grid_from_extent((1.0, 2.0, 3.0))
    with pytest.raises(DataError):
        grid_from_extent((1.0, 2.0), origin=(1.0, 2.0, 3.0))


def test_grid_dataclass_rejects_bad_dimensions():
    with pytest.raises(DataError):
        Grid(x_min=0.0, y_min=0.0, n_x=0, n_y=10, delta_m=100.0)
    with pytest.raises(DataError):
        Grid(x_min=0.0, y_min=0.0, n_x=10, n_y=10, delta_m=-100.0)
    with pytest.raises(DataError):
        Grid(x_min=float("nan"), y_min=0.0, n_x=10, n_y=10, delta_m=100.0)


def test_index_of_rejects_non_finite_coordinates():
    grid = grid_from_extent((1.0, 1.0))
    with pytest.raises(DataError):
        grid.index_of(np.array([np.nan]), np.array([0.0]))
    with pytest.raises(DataError):
        grid.index_of(np.array([0.0]), np.array([np.inf]))


def test_index_of_rejects_mismatched_shapes():
    grid = grid_from_extent((1.0, 1.0))
    with pytest.raises(DataError):
        grid.index_of(np.array([0.0, 1.0]), np.array([0.0]))


def test_cell_id_rejects_invalid_indices():
    grid = grid_from_extent((1.0, 1.0))
    with pytest.raises(DataError):
        grid.cell_id(np.array([grid.n_x]), np.array([0]))
    with pytest.raises(DataError):
        grid.cell_id(np.array([-1]), np.array([0]))
    with pytest.raises(DataError):
        grid.cell_id(np.array([1.0]), np.array([0.0]))
    with pytest.raises(DataError):
        grid.cell_id(np.array([1, 2]), np.array([0]))


def test_assign_points_drops_points_outside_the_grid():
    grid = grid_from_extent((1.0, 1.0))
    frame = assign_points(grid, np.array([50.0, -5.0]), np.array([50.0, 50.0]))
    assert list(frame.index) == [0]
    assert frame["grid_id"].iloc[0] == "00000_00000"
    assert (frame["ix"] >= 0).all() and (frame["iy"] >= 0).all()


def test_assign_points_rejects_mismatched_or_non_finite_points():
    grid = grid_from_extent((1.0, 1.0))
    with pytest.raises(DataError):
        assign_points(grid, np.array([10.0, 20.0]), np.array([10.0]))
    with pytest.raises(DataError):
        assign_points(grid, np.array([np.nan]), np.array([10.0]))


# --- output schema ---------------------------------------------------------

def _table(**extra):
    data = {
        "grid_id": ["00000_00000", "00001_00000"],
        "x_utm": [50.0, 150.0],
        "y_utm": [50.0, 50.0],
        "lon": [-73.99, -73.98],
        "lat": [40.75, 40.76],
        "city": ["nyc", "nyc"],
    }
    data.update(extra)
    return pd.DataFrame(data)


def test_validate_table_accepts_a_well_formed_table():
    table = _table()
    assert validate_table(table, required=("grid_id", "city")) is table


def test_validate_table_rejects_missing_required_column():
    table = _table().drop(columns=["city"])
    with pytest.raises(DataError) as info:
        validate_table(table, required=("grid_id", "city"))
    assert "city" in str(info.value)


def test_validate_table_rejects_duplicate_grid_ids():
    table = _table(grid_id=["00000_00000", "00000_00000"])
    with pytest.raises(DataError) as info:
        validate_table(table)
    assert "duplicate" in str(info.value).lower()


def test_validate_table_rejects_non_finite_values():
    with pytest.raises(DataError) as info:
        validate_table(_table(ndvi_mean=[0.5, np.inf]))
    assert "ndvi_mean" in str(info.value)
    with pytest.raises(DataError):
        validate_table(_table(ndvi_mean=[0.5, -np.inf]))
    with pytest.raises(DataError):
        validate_table(_table(x_utm=[50.0, np.inf]))


def test_validate_table_rejects_non_numeric_values():
    with pytest.raises(DataError) as info:
        validate_table(_table(ndvi_mean=[0.5, "high"]))
    assert "ndvi_mean" in str(info.value)


def test_validate_table_rejects_missing_values_when_required():
    table = _table(ndvi_mean=[0.5, np.nan])
    validate_table(table)  # sparse columns are allowed by default
    with pytest.raises(DataError):
        validate_table(table, finite=("ndvi_mean",))
    with pytest.raises(DataError):
        validate_table(table, allow_nan=False)


def test_validate_table_rejects_coordinates_outside_wgs84():
    with pytest.raises(DataError) as info:
        validate_table(_table(lat=[40.75, 95.0]))
    assert "lat" in str(info.value)
    with pytest.raises(DataError):
        validate_table(_table(lon=[-73.99, -190.0]))


def test_validate_table_rejects_duplicate_column_labels():
    table = pd.DataFrame([[1, 2]], columns=["grid_id", "grid_id"])
    with pytest.raises(DataError):
        validate_table(table)


def test_normalise_columns_maps_aliases_case_and_whitespace():
    frame = pd.DataFrame({" Grid ID ": ["a"], "Longitude": [1.0], "latitude": [2.0]})
    out = normalise_columns(frame)
    assert list(out.columns) == ["grid_id", "lon", "lat"]


def test_normalise_columns_rejects_collisions():
    frame = pd.DataFrame({"grid_id": ["a"], "id": ["b"]})
    with pytest.raises(DataError):
        normalise_columns(frame)


def test_normalise_columns_rejects_duplicate_source_labels():
    frame = pd.DataFrame([[1, 2]], columns=["a", "a"])
    with pytest.raises(DataError):
        normalise_columns(frame)


def test_coerce_fills_declared_columns_with_types():
    out = coerce(_table(R_C=[0.5, np.nan]))
    assert list(out.columns) == columns()
    assert out["R_C_available"].tolist() == [True, False]
    assert out["R_A_available"].tolist() == [False, False]
    assert out["R_B_available"].tolist() == [False, False]
    assert out["cross_city_holdout"].dtype == bool
    assert out["ndvi_mean"].isna().all()
    assert out["ndvi_mean"].dtype == float
    assert out["partition"].isna().all()


def test_coerce_accepts_aliased_column_names():
    frame = _table().rename(columns={"grid_id": " Grid ID ", "lon": "Longitude"})
    out = coerce(frame)
    assert out["grid_id"].tolist() == ["00000_00000", "00001_00000"]
    assert out["lon"].tolist() == pytest.approx([-73.99, -73.98])


def test_coerce_normalises_flag_spellings():
    out = coerce(_table(cross_city_holdout=["yes", "false"]))
    assert out["cross_city_holdout"].tolist() == [True, False]
    with pytest.raises(DataError):
        coerce(_table(cross_city_holdout=["maybe", "false"]))


def test_coerce_rejects_non_numeric_declared_column():
    with pytest.raises(DataError):
        coerce(_table(ndvi_mean=["high", 0.4]))


def test_write_and_read_table_round_trip_csv(tmp_path):
    table = coerce(_table(R_A=[0.1, 0.2]))
    path = tmp_path / "city.csv"
    written = write_table(table, str(path), prefer_parquet=False)
    assert written == str(path)
    back = read_table(written)
    assert list(back.columns)[:5] == ["grid_id", "x_utm", "y_utm", "lon", "lat"]
    assert len(back) == len(table)


def test_write_table_rejects_invalid_table_and_empty_path(tmp_path):
    with pytest.raises(DataError):
        write_table(_table(grid_id=["a", "a"]), str(tmp_path / "x.csv"), prefer_parquet=False)
    with pytest.raises(DataError):
        write_table(_table(), "")


def test_read_table_rejects_unknown_format(tmp_path):
    with pytest.raises(DataError):
        read_table(str(tmp_path / "city.xlsx"))


# --- standardisation -------------------------------------------------------

def test_z_score_fit_on_train_partition():
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [10.0, 20.0, 30.0, 40.0]})
    split = pd.Series(["train", "train", "test", "test"])

    out, params = fit_transform(frame, ["a"], split=split, fit_on="train")
    assert params.mean["a"] == pytest.approx(1.5)
    # The training rows are standardised; the test rows are shifted by the
    # same parameters, so only the training subset has mean 0 and unit spread.
    assert out.loc[split == "train", "a"].mean() == pytest.approx(0.0, abs=1e-9)
    assert out.loc[split == "train", "a"].std(ddof=0) == pytest.approx(1.0)
    assert out["a"].iloc[2] > out["a"].iloc[0]


def test_transform_is_reversible_in_shape():
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    params = fit(frame, ["a"])
    out = transform(frame, params)
    assert out.shape == frame.shape
    assert out["a"].std(ddof=0) == pytest.approx(1.0)


def test_fit_rejects_non_finite_values():
    with pytest.raises(DataError):
        fit(pd.DataFrame({"a": [1.0, np.nan]}), ["a"])
    with pytest.raises(DataError):
        fit(pd.DataFrame({"a": [1.0, np.inf]}), ["a"])


def test_fit_rejects_non_numeric_values():
    with pytest.raises(DataError):
        fit(pd.DataFrame({"a": [1.0, "high"]}), ["a"])


def test_fit_rejects_missing_duplicate_and_empty_requests():
    with pytest.raises(DataError):
        fit(pd.DataFrame({"a": [1.0]}), ["b"])
    with pytest.raises(DataError):
        fit(pd.DataFrame({"a": [1.0, 2.0]}), ["a", "a"])
    with pytest.raises(DataError):
        fit(pd.DataFrame({"a": [1.0, 2.0]}), [])
    with pytest.raises(DataError):
        fit(pd.DataFrame({"a": []}), ["a"])


def test_fit_gives_constant_columns_unit_std():
    frame = pd.DataFrame({"a": [2.0, 2.0, 2.0]})
    params = fit(frame, ["a"])
    assert params.std["a"] == 1.0
    out = transform(frame, params)
    assert np.isfinite(out["a"]).all()
    assert (out["a"] == 0.0).all()


def test_transform_rejects_non_finite_input_unless_opted_in():
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    params = fit(frame, ["a"])
    with pytest.raises(DataError):
        transform(pd.DataFrame({"a": [1.0, np.nan, 3.0]}), params)
    with pytest.raises(DataError):
        transform(pd.DataFrame({"a": [1.0, np.inf, 3.0]}), params, allow_nan=True)
    out = transform(pd.DataFrame({"a": [1.0, np.nan, 3.0]}), params, allow_nan=True)
    assert np.isnan(out["a"].iloc[1])
    assert np.isfinite(out["a"].iloc[0])


def test_transform_rejects_uncovered_columns():
    params = fit(pd.DataFrame({"a": [1.0, 2.0]}), ["a"])
    with pytest.raises(DataError):
        transform(pd.DataFrame({"b": [1.0, 2.0]}), params, columns=["b"])
    with pytest.raises(DataError):
        transform(pd.DataFrame({"a": [1.0, 2.0]}), params, columns=["a", "zzz"])


def test_zscore_params_reject_non_positive_or_non_finite_std():
    with pytest.raises(DataError):
        ZScoreParams(mean=pd.Series({"a": 0.0}), std=pd.Series({"a": 0.0})).validate()
    with pytest.raises(DataError):
        ZScoreParams(mean=pd.Series({"a": 0.0}), std=pd.Series({"a": -1.0})).validate()
    with pytest.raises(DataError):
        ZScoreParams(mean=pd.Series({"a": 0.0}), std=pd.Series({"a": np.nan})).validate()
    with pytest.raises(DataError):
        ZScoreParams(
            mean=pd.Series({"a": 0.0, "b": 0.0}), std=pd.Series({"a": 1.0})
        ).validate()


def test_zscore_params_round_trip_through_frame():
    params = fit(pd.DataFrame({"a": [1.0, 2.0, 3.0]}), ["a"])
    restored = ZScoreParams.from_frame(params.to_frame())
    assert restored.mean["a"] == pytest.approx(params.mean["a"])
    assert restored.std["a"] == pytest.approx(params.std["a"])
    with pytest.raises(DataError):
        ZScoreParams.from_frame(pd.DataFrame({"mean": [0.0]}))


def test_fit_transform_rejects_bad_split_arguments():
    frame = pd.DataFrame({"a": [1.0, 2.0]})
    with pytest.raises(DataError):
        fit_transform(frame, ["a"], split=pd.Series(["train", "test"]), fit_on="training")
    with pytest.raises(DataError):
        fit_transform(frame, ["a"], split=pd.Series(["train"]))
    with pytest.raises(DataError):
        fit_transform(pd.DataFrame({"a": [1.0, 2.0, 3.0]}), ["a"],
                      split=pd.Series(["train", "test"]))
    with pytest.raises(DataError):
        fit_transform(frame, ["a"], split=pd.Series(["train", "holdout"]))
    with pytest.raises(DataError):
        fit_transform(frame, ["a"], split=pd.Series(["test", "test"]), fit_on="train")


def test_fit_transform_all_uses_every_row():
    frame = pd.DataFrame({"a": [0.0, 0.0, 3.0]})
    split = pd.Series(["train", "train", "test"])
    _, params = fit_transform(frame, ["a"], split=split, fit_on="all")
    assert params.mean["a"] == pytest.approx(1.0)


def test_fit_transform_ignores_validation_and_test_statistics():
    frame = pd.DataFrame({"a": [0.0, 2.0, 1000.0, 1000.0]})
    split = pd.Series(["train", "train", "validation", "test"])
    _, params = fit_transform(frame, ["a"], split=split, fit_on="train")
    assert params.mean["a"] == pytest.approx(1.0)
    assert params.std["a"] == pytest.approx(1.0)


# --- spatial partition -----------------------------------------------------

def test_split_is_disjoint_and_covers_the_grid():
    grid = grid_from_extent((5.0, 5.0), delta_m=100.0)
    result = make_partition(grid)
    counts = result.cells.value_counts()
    assert set(counts.index) <= {"train", "validation", "test"}
    assert counts.sum() == grid.n_cells
    assert result.cells.index.is_unique


def test_each_super_block_carries_a_single_split():
    """No block straddles two partitions, so the partitions stay contiguous."""
    grid = grid_from_extent((5.0, 5.0), delta_m=100.0)
    result = make_partition(grid)
    labels = result.blocks.set_index("block_id")["split"]
    assert labels.index.is_unique
    assert set(result.cells.unique()) <= set(labels.unique())


def test_realised_proportions_are_near_the_requested_split():
    grid = grid_from_extent((10.0, 10.0), delta_m=100.0)
    fractions = summarise(make_partition(grid))
    for split, target in zip(("train", "validation", "test"), SPLIT_FRACTIONS):
        assert fractions[split]["fraction"] == pytest.approx(target, abs=0.05)


def test_holdout_is_drawn_from_training_blocks_only():
    grid = grid_from_extent((5.0, 5.0), delta_m=100.0)
    result = make_partition(grid)
    held = result.cells[result.holdout]
    assert set(held.unique()) == {"train"}


def test_holdout_is_a_tenth_of_the_training_partition():
    """The hold-out fraction is taken against training, not against the city."""
    grid = grid_from_extent((10.0, 10.0), delta_m=100.0)
    result = make_partition(grid)
    n_train = int((result.cells == "train").sum())
    n_holdout = int(result.holdout.sum())
    assert n_train > 0
    assert n_holdout / n_train == pytest.approx(0.10, abs=0.02)


def test_partitions_separate_at_the_block_scale():
    """Separation is at the super-block scale, which is what the tiling allows."""
    grid = grid_from_extent((5.0, 5.0), delta_m=100.0)
    result = make_partition(grid)
    blocks = superblock_index(grid)
    per_block = result.cells.groupby(blocks["block_id"]).nunique()
    assert (per_block == 1).all()


def test_partition_is_deterministic():
    grid = grid_from_extent((3.0, 3.0), delta_m=100.0)
    first = make_partition(grid).cells
    second = make_partition(grid).cells
    assert first.equals(second)


def test_made_partition_passes_validation():
    grid = grid_from_extent((5.0, 5.0), delta_m=100.0)
    result = make_partition(grid)
    blocks_of_cell = superblock_index(grid)["block_id"]
    validate_partition(
        result.blocks, result.cells, holdout=result.holdout, block_of_cell=blocks_of_cell
    )


def test_validate_partition_rejects_unknown_labels():
    blocks = pd.DataFrame({"block_id": ["0_0"], "split": ["holdout"]})
    cells = pd.Series(["holdout"], index=["00000_00000"])
    with pytest.raises(DataError):
        validate_partition(blocks, cells)


def test_validate_partition_rejects_duplicate_blocks_and_cells():
    blocks = pd.DataFrame({"block_id": ["0_0", "0_0"], "split": ["train", "test"]})
    cells = pd.Series(["train"], index=["00000_00000"])
    with pytest.raises(DataError):
        validate_partition(blocks, cells)
    blocks = pd.DataFrame({"block_id": ["0_0"], "split": ["train"]})
    cells = pd.Series(["train", "train"], index=["00000_00000", "00000_00000"])
    with pytest.raises(DataError):
        validate_partition(blocks, cells)


def test_validate_partition_rejects_a_cell_outside_its_block_split():
    blocks = pd.DataFrame({"block_id": ["0_0"], "split": ["train"]})
    cells = pd.Series(["train", "test"], index=["00000_00000", "00000_00001"])
    mapping = pd.Series(["0_0", "0_0"], index=cells.index)
    with pytest.raises(DataError):
        validate_partition(blocks, cells, block_of_cell=mapping)


def test_validate_partition_rejects_holdout_outside_training():
    blocks = pd.DataFrame({"block_id": ["0_0", "0_1"], "split": ["train", "test"]})
    cells = pd.Series(["train", "test"], index=["00000_00000", "00000_00001"])
    holdout = pd.Series([False, True], index=cells.index)
    with pytest.raises(DataError):
        validate_partition(blocks, cells, holdout=holdout)


def test_validate_partition_rejects_misaligned_holdout():
    blocks = pd.DataFrame({"block_id": ["0_0"], "split": ["train"]})
    cells = pd.Series(["train"], index=["00000_00000"])
    holdout = pd.Series([True], index=["00001_00000"])
    with pytest.raises(DataError):
        validate_partition(blocks, cells, holdout=holdout)


def test_validate_partition_requires_block_columns():
    with pytest.raises(DataError):
        validate_partition(pd.DataFrame({"block_id": ["0_0"]}), pd.Series(["train"]))


def test_holdout_rejects_unknown_split_labels():
    grid = grid_from_extent((1.0, 1.0), delta_m=100.0)
    cells = pd.Series(["leak", "train"], index=["00000_00000", "00000_00001"])
    with pytest.raises(DataError):
        cross_city_holdout(grid, cells)


def test_holdout_is_empty_without_training_cells():
    grid = grid_from_extent((1.0, 1.0), delta_m=100.0)
    cells = pd.Series("test", index=superblock_index(grid).index)
    flags = cross_city_holdout(grid, cells)
    assert not flags.any()


def test_assign_blocks_covers_every_block_once():
    grid = grid_from_extent((5.0, 5.0), delta_m=100.0)
    blocks = assign_blocks(grid)
    assert blocks["block_id"].is_unique
    assert set(blocks["split"]) <= {"train", "validation", "test"}


# --- census harmonisation --------------------------------------------------

def _nyc_census(**extra):
    data = {
        "spc_latin": ["Quercus rubra", "Acer rubrum"],
        "tree_dbh": [10.0, 20.0],
        "health": ["Good", "Poor"],
        "lat": [40.75, 40.76],
        "lon": [-73.99, -73.98],
    }
    data.update(extra)
    return pd.DataFrame(data)


def test_harmonise_converts_nyc_units_and_grades():
    out = harmonise(_nyc_census(), "nyc")
    assert out["dbh_cm"].tolist() == pytest.approx([25.4, 50.8])
    assert out["species"].tolist() == ["Quercus rubra", "Acer rubrum"]
    assert out["health"].tolist() == pytest.approx([1.0, 0.2])
    assert out["lat"].tolist() == pytest.approx([40.75, 40.76])
    assert set(out["city"]) == {"nyc"}


def test_harmonise_rejects_unknown_city_and_missing_fields():
    with pytest.raises(DataError):
        harmonise(_nyc_census(), "berlin")
    with pytest.raises(DataError):
        harmonise(_nyc_census().drop(columns=["tree_dbh"]), "nyc")
    with pytest.raises(DataError):
        harmonise(_nyc_census().drop(columns=["lat"]), "nyc")


def test_harmonise_rejects_bad_dbh_values():
    with pytest.raises(DataError):
        harmonise(_nyc_census(tree_dbh=[-1.0, 20.0]), "nyc")
    with pytest.raises(DataError):
        harmonise(_nyc_census(tree_dbh=[np.inf, 20.0]), "nyc")
    with pytest.raises(DataError):
        harmonise(_nyc_census(tree_dbh=["wide", 20.0]), "nyc")


def test_harmonise_rejects_out_of_range_coordinates():
    with pytest.raises(DataError):
        harmonise(_nyc_census(lat=[40.75, 95.0]), "nyc")
    with pytest.raises(DataError):
        harmonise(_nyc_census(lon=[-73.99, -200.0]), "nyc")


def test_harmonise_paris_uses_circumference_and_has_no_health():
    frame = pd.DataFrame({
        "GENRE": ["Platanus"],
        "ESPECE": ["x hybrida"],
        "CIRCONFERENCE": [100.0],
        "geo_point_2d_lat": [48.85],
        "geo_point_2d_lon": [2.35],
    })
    out = harmonise(frame, "paris", circumference_unit="cm")
    assert out["dbh_cm"].iloc[0] == pytest.approx(100.0 / np.pi)
    assert out["species"].iloc[0] == "Platanus x hybrida"
    assert pd.isna(out["health"].iloc[0])
    assert out["lat"].iloc[0] == pytest.approx(48.85)
    with pytest.raises(DataError):
        harmonise(frame.drop(columns=["geo_point_2d_lat", "geo_point_2d_lon"]), "paris")


def test_harmonise_paris_reads_point_dictionaries():
    frame = pd.DataFrame({
        "GENRE": ["Platanus"],
        "ESPECE": ["x hybrida"],
        "CIRCONFERENCE": [100.0],
        "geo_point_2d": [{"lat": 48.85, "lon": 2.35}],
    })
    out = harmonise(frame, "paris")
    assert out["lat"].iloc[0] == pytest.approx(48.85)
    assert out["lon"].iloc[0] == pytest.approx(2.35)


def test_harmonise_melbourne_requires_aligned_centroids():
    frame = pd.DataFrame({
        "Scientific Name": ["Eucalyptus camaldulensis"],
        "Diameter Breast Height": [30.0],
        "ULE": [">20yr"],
    })
    with pytest.raises(DataError):
        harmonise(frame, "melbourne")
    too_short = pd.DataFrame({"lat": [-37.81], "lon": [144.96]})
    too_short = pd.concat([too_short, too_short], ignore_index=True)
    with pytest.raises(DataError):
        harmonise(frame, "melbourne", geometry_centroids=too_short)
    centroids = pd.DataFrame({"lat": [-37.81], "lon": [144.96]})
    out = harmonise(frame, "melbourne", geometry_centroids=centroids)
    assert out["dbh_cm"].iloc[0] == pytest.approx(30.0)
    assert out["lat"].iloc[0] == pytest.approx(-37.81)
    assert out["health"].iloc[0] == pytest.approx(1.0)


def test_to_db_cm_units_and_guards():
    values = pd.Series([10.0, 20.0])
    assert to_db_cm(values, "cm").tolist() == pytest.approx([10.0, 20.0])
    assert to_db_cm(values, "in").tolist() == pytest.approx([25.4, 50.8])
    with pytest.raises(DataError):
        to_db_cm(values, "mm")
    with pytest.raises(DataError):
        to_db_cm(pd.Series([-1.0]), "cm")
    with pytest.raises(DataError):
        to_db_cm(pd.Series([np.inf]), "in")


def test_completeness_scores_and_rejects_unknown_columns():
    frame = pd.DataFrame({"a": [1.0, np.nan], "b": [None, 2.0]})
    assert completeness(frame).tolist() == pytest.approx([0.5, 0.5])
    with pytest.raises(DataError):
        completeness(frame, ["a", "zzz"])
    with pytest.raises(DataError):
        completeness(frame.drop(columns=["a", "b"]))


# --- shared fixtures and integration smoke --------------------------------

def test_schema_columns_are_unique_and_cover_the_label_output():
    declared = columns()
    assert len(declared) == len(set(declared))
    assert {"grid_id", "city", "R_A", "R_B", "R_C"} <= set(declared)
    assert {"R_A_available", "R_B_available", "R_C_available"} <= set(declared)
    assert "R_fused" not in declared  # fusion is downstream of the schema


def test_shared_grid_fixtures_have_the_declared_cell_counts(tiny_grid, study_grid):
    assert (tiny_grid.n_x, tiny_grid.n_y) == (20, 10)
    assert (study_grid.n_x, study_grid.n_y) == (100, 50)
    assert sum(1 for _ in tiny_grid.centres()) == tiny_grid.n_cells
    assert sum(1 for _ in study_grid.centres()) == study_grid.n_cells

    summary = cell_count_summary(100.0)
    assert {"nyc", "paris", "melbourne"} <= set(summary)
    assert all(count > 0 for count in summary.values())


def test_schema_table_fixture_validates_and_coerces(schema_table):
    assert validate_table(schema_table, required=("grid_id", "city")) is schema_table
    coerced = coerce(schema_table)
    assert list(coerced.columns) == columns()
    assert coerced["grid_id"].tolist() == schema_table["grid_id"].tolist()
    # The fixture carries no labels, so every availability flag must be False.
    for label in ("R_A", "R_B", "R_C"):
        assert coerced[f"{label}_available"].eq(False).all()


def test_validate_table_rejects_non_dataframes_and_duplicate_column_names(schema_table):
    with pytest.raises(DataError, match="DataFrame"):
        validate_table({"grid_id": ["a"]}, required=("grid_id",))
    duplicated = pd.concat([schema_table, schema_table[["city"]]], axis=1)
    with pytest.raises(DataError, match="duplicate column names"):
        validate_table(duplicated, required=("grid_id", "city"))


def test_validate_table_reports_every_problem_in_one_pass():
    bad = _table(x_utm=[50.0, 150.0], lon=[-200.0, 10.0], lat=[95.0, 40.0])
    bad.loc[1, "grid_id"] = bad.loc[0, "grid_id"]
    bad["x_utm"] = [50.0, np.inf]
    with pytest.raises(DataError) as excinfo:
        validate_table(bad, required=("grid_id", "city", "missing_column"))
    error = excinfo.value
    joined = "\n".join(error.problems)
    assert "missing" in joined
    assert "duplicate" in joined
    assert "non-finite" in joined
    assert "lon" in joined and "lat" in joined
    assert len(error.problems) >= 4


def test_data_errors_record_the_offending_field_and_value(schema_table):
    with pytest.raises(DataError, match="missing required") as excinfo:
        validate_table(schema_table.drop(columns=["city"]), required=("grid_id", "city"))
    assert excinfo.value.field is None
    assert any("city" in problem for problem in excinfo.value.problems)

    with pytest.raises(DataError, match="non-empty") as excinfo:
        write_table(schema_table, "")
    assert excinfo.value.field == "path"
    assert excinfo.value.value == ""


def test_partition_summary_matches_the_made_split(tiny_grid):
    result = make_partition(tiny_grid, fractions=(0.6, 0.2, 0.2), seed=3)
    summary = summarise(result)
    assert summary["train"]["cells"] + summary["validation"]["cells"] + summary["test"]["cells"] == tiny_grid.n_cells
    assert summary["train"]["fraction"] == pytest.approx(0.6, abs=0.2)
    assert summary["cross_city_holdout"]["cells"] == int(result.holdout.sum())
    # The hold-out is drawn from training cells only.
    assert result.cells[result.holdout].eq("train").all()


def test_config_defaults_drive_the_partition(default_config, tiny_grid):
    assert default_config.delta_m == 100
    first = make_partition(
        tiny_grid,
        fractions=default_config.split_fractions,
        seed=default_config.partition_seed,
    )
    second = make_partition(
        tiny_grid,
        fractions=default_config.split_fractions,
        seed=default_config.partition_seed,
    )
    assert first.seed == default_config.partition_seed
    assert first.cells.equals(second.cells)
    assert first.holdout.equals(second.holdout)
    validate_partition(first.blocks, first.cells, first.holdout)


def test_cross_city_holdout_state_survives_a_csv_round_trip(tmp_path, tiny_grid):
    result = make_partition(tiny_grid, fractions=(0.6, 0.2, 0.2), seed=3)
    frame = pd.DataFrame(
        {
            "partition": result.cells,
            "cross_city_holdout": result.holdout.astype(bool),
        }
    )
    frame.index.name = "grid_id"
    path = write_table(coerce(pd.DataFrame({"grid_id": frame.index, "city": "nyc"})), str(tmp_path / "base.csv"))
    assert path.endswith(".csv")
    frame.to_csv(tmp_path / "partition.csv")
    reloaded = pd.read_csv(tmp_path / "partition.csv", index_col="grid_id")
    assert reloaded["partition"].equals(result.cells.rename("partition").reindex(reloaded.index))
    assert reloaded["cross_city_holdout"].astype(bool).equals(result.holdout.reindex(reloaded.index))
    validate_partition(result.blocks, reloaded["partition"], reloaded["cross_city_holdout"].astype(bool))


# --- shared fixtures and parameterised boundary regressions ----------------


@pytest.mark.parametrize("delta_m", [50.0, 100.0, 250.0])
def test_grid_centres_round_trip_through_index_of(delta_m):
    grid = grid_from_extent((1.0, 1.0), delta_m=delta_m)
    centres = list(grid.centres())
    assert len(centres) == grid.n_cells

    first_id, x0, y0 = centres[0]
    last_id, x1, y1 = centres[-1]
    ix, iy = grid.index_of(np.array([x0, x1]), np.array([y0, y1]))
    assert ix.tolist() == [0, grid.n_x - 1]
    assert iy.tolist() == [0, grid.n_y - 1]
    assert grid.cell_id(ix, iy).tolist() == [first_id, last_id]


@pytest.mark.parametrize("delta_m", [100.0, 500.0])
def test_cell_count_summary_matches_the_city_grids(delta_m):
    counts = cell_count_summary(delta_m)
    assert set(counts) == {"nyc", "paris", "melbourne"}
    for city, count in counts.items():
        assert count == city_grid(city, delta_m).n_cells
        assert count > 0


def test_assign_points_handles_empty_coordinate_arrays():
    grid = grid_from_extent((1.0, 1.0))
    frame = assign_points(grid, np.array([], dtype=float), np.array([], dtype=float))
    assert frame.empty
    assert list(frame.columns) == ["grid_id", "ix", "iy"]


def test_assign_points_rejects_a_non_grid_object():
    with pytest.raises(DataError, match="Grid"):
        assign_points(object(), np.array([0.0]), np.array([0.0]))  # type: ignore[arg-type]


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_partition_invariants_hold_across_seeds(study_grid, seed):
    result = make_partition(study_grid, seed=seed)
    validate_partition(result.blocks, result.cells, result.holdout)
    assert result.seed == seed
    assert result.cells.index.is_unique
    assert set(result.cells.unique()) == {"train", "validation", "test"}
    assert not result.holdout[result.cells != "train"].any()
    assert result.holdout.sum() > 0


def test_harmonise_reads_a_census_from_the_temp_data_dir(temp_data_dir):
    path = temp_data_dir / "nyc_census.csv"
    _nyc_census().to_csv(path, index=False)
    out = harmonise(pd.read_csv(path), "nyc")
    assert out["dbh_cm"].tolist() == pytest.approx([25.4, 50.8])
    assert out["health"].tolist() == pytest.approx([1.0, 0.2])
    assert set(out["city"]) == {"nyc"}


# --- standardisation / partition determinism regressions -------------------

def test_standardize_rejects_boolean_numeric_columns():
    frame = pd.DataFrame({"a": [True, False]})
    with pytest.raises(DataError, match="numeric"):
        fit(frame, ["a"])


def test_fit_transform_rejects_scalar_and_misshaped_split():
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    with pytest.raises(DataError, match="split"):
        fit_transform(frame, ["a"], split=1)  # type: ignore[arg-type]
    with pytest.raises(DataError, match="one entry per row"):
        fit_transform(frame, ["a"], split=np.array(["train", "test"]))
    with pytest.raises(DataError, match="split"):
        fit_transform(frame, ["a"], split="train")
    out, params = fit_transform(frame, ["a"], split=np.array(["train", "test", "test"]))
    assert list(out.columns) == ["a"]
    assert params.mean["a"] == pytest.approx(1.0)


def test_partition_is_deterministic_and_row_order_independent():
    grid = grid_from_extent((0.5, 0.5), delta_m=100.0)
    first = make_partition(grid, seed=7)
    second = make_partition(grid, seed=7)
    assert first.cells.equals(second.cells)
    assert first.holdout.equals(second.holdout)
    assert first.blocks.equals(second.blocks)

    shuffled = first.cells.sample(frac=1.0, random_state=3)
    holdout = cross_city_holdout(grid, shuffled, seed=7)
    assert set(holdout.index[holdout]) == set(first.holdout.index[first.holdout])
