"""Regression tests for data-layer boundary validation.

These cases cover malformed identifiers, numeric ranges, flag/text schemas,
empty or non-Grid inputs, malformed split arguments and non-boolean or
missing hold-out flags. Every rejection must surface as
:class:`verdi.errors.DataError` naming the offending field.
"""

import numpy as np
import pandas as pd
import pytest

from verdi.data import (
    Grid,
    assign_points,
    city_grid,
    coerce,
    completeness,
    grid_from_extent,
    harmonise,
    make_partition,
    read_table,
    summarise,
    validate_partition,
    validate_table,
    write_table,
)
from verdi.data.partition import (
    PartitionResult,
    assign_blocks,
    cross_city_holdout,
    superblock_index,
)
from verdi.data.standardize import ZScoreParams, fit, fit_transform, transform
from verdi.errors import DataError


# --- grid boundaries -------------------------------------------------------

def test_cell_id_rejects_empty_float_and_non_1d_indices():
    grid = grid_from_extent((1.0, 1.0))
    with pytest.raises(DataError, match="integers"):
        grid.cell_id(np.array([], dtype=float), np.array([], dtype=float))
    with pytest.raises(DataError, match="one-dimensional"):
        grid.cell_id(np.array([[0, 1]]), np.array([[0, 1]]))


def test_index_of_rejects_non_numeric_and_scalar_coordinates():
    grid = grid_from_extent((1.0, 1.0))
    with pytest.raises(DataError, match="numeric"):
        grid.index_of(["10.0"], [10.0])
    with pytest.raises(DataError, match="numeric"):
        grid.index_of("10", 10.0)
    with pytest.raises(DataError, match="one-dimensional"):
        grid.index_of(np.array(10.0), np.array(10.0))


def test_index_of_handles_huge_outside_coordinates_without_overflow():
    grid = grid_from_extent((1.0, 1.0), delta_m=100.0)
    ix, iy = grid.index_of(np.array([1e300, 50.0]), np.array([-1e300, 50.0]))
    assert ix.tolist() == [-1, 0]
    assert iy.tolist() == [-1, 0]


def test_index_of_treats_upper_edge_as_outside():
    grid = grid_from_extent((1.0, 1.0), delta_m=100.0)
    ix, iy = grid.index_of(np.array([1000.0, 999.9]), np.array([999.9, 999.9]))
    assert ix.tolist() == [-1, grid.n_x - 1]
    assert iy.tolist()[1] == grid.n_y - 1


def test_assign_points_rejects_non_numeric_and_2d_coordinates():
    grid = grid_from_extent((1.0, 1.0))
    with pytest.raises(DataError, match="numeric"):
        assign_points(grid, ["10.0"], ["10.0"])
    with pytest.raises(DataError, match="one-dimensional"):
        assign_points(grid, np.array([[10.0]]), np.array([[10.0]]))


def test_grid_rejects_bool_dimensions_and_unknown_city():
    with pytest.raises(DataError):
        Grid(x_min=0.0, y_min=0.0, n_x=True, n_y=10, delta_m=100.0)
    with pytest.raises(KeyError):
        city_grid("atlantis")


# --- schema boundaries -----------------------------------------------------

def test_validate_table_rejects_missing_and_blank_grid_id():
    table = pd.DataFrame({"grid_id": [None, "  "], "city": ["nyc", "nyc"]})
    with pytest.raises(DataError) as info:
        validate_table(table)
    joined = "\n".join(info.value.problems)
    assert "missing value" in joined
    assert "blank value" in joined


def test_validate_table_rejects_non_string_text_columns():
    table = pd.DataFrame({"grid_id": ["a", "b"], "city": [1, 2]})
    with pytest.raises(DataError, match="strings"):
        validate_table(table)
    with pytest.raises(DataError, match="strings"):
        coerce(table)


def test_validate_table_rejects_unknown_partition_labels():
    table = pd.DataFrame({"grid_id": ["a", "b"], "partition": ["train", "holdout"]})
    with pytest.raises(DataError, match="partition"):
        validate_table(table)


def test_validate_table_rejects_bad_flag_columns_and_availability_mismatch():
    table = pd.DataFrame({
        "grid_id": ["a", "b"],
        "R_A": [0.5, np.nan],
        "R_A_available": [True, True],
    })
    with pytest.raises(DataError, match="disagrees"):
        validate_table(table)

    bad_flag = pd.DataFrame({"grid_id": ["a", "b"], "cross_city_holdout": ["yes", "no"]})
    with pytest.raises(DataError, match="boolean"):
        validate_table(bad_flag)

    missing_flag = pd.DataFrame({"grid_id": ["a", "b"], "cross_city_holdout": [True, None]})
    with pytest.raises(DataError, match="missing"):
        validate_table(missing_flag)


def test_validate_table_accepts_boolean_like_flags_and_partition_labels():
    table = pd.DataFrame({
        "grid_id": ["a", "b"],
        "partition": ["train", "test"],
        "cross_city_holdout": [1, 0],
        "R_B": [0.2, np.nan],
        "R_B_available": [True, False],
    })
    assert validate_table(table) is table


def test_validate_table_enforces_numeric_range_bounds():
    cases = [
        ({"R_A": [0.5, 1.2]}, "R_A"),
        ({"completeness": [-0.1, 0.5]}, "completeness"),
        ({"tree_count_obs": [1.0, -2.0]}, "tree_count_obs"),
        ({"ndvi_std": [-0.1, 0.2]}, "ndvi_std"),
        ({"soil_clay_pct": [10.0, 120.0]}, "soil_clay_pct"),
    ]
    for extra, column in cases:
        table = pd.DataFrame({"grid_id": ["a", "b"], **extra})
        with pytest.raises(DataError, match=column):
            validate_table(table)


def test_validate_table_rejects_bare_string_sequences():
    table = pd.DataFrame({"grid_id": ["a", "b"]})
    for kwargs in ({"required": "grid_id"}, {"finite": "x"}, {"unique": "grid_id"}):
        with pytest.raises(DataError, match="sequence"):
            validate_table(table, **kwargs)


def test_coerce_rejects_out_of_range_labels():
    table = pd.DataFrame({"grid_id": ["a", "b"], "city": ["nyc", "nyc"], "R_A": [0.1, 1.5]})
    with pytest.raises(DataError, match="R_A"):
        coerce(table)


def test_write_table_rejects_non_dataframe_even_without_validation(tmp_path):
    with pytest.raises(DataError, match="DataFrame"):
        write_table({"grid_id": ["a"]}, str(tmp_path / "x.csv"),
                    prefer_parquet=False, validate=False)


def test_read_table_wraps_missing_file_and_directory_path(tmp_path):
    with pytest.raises(DataError, match="does not exist"):
        read_table(str(tmp_path / "missing.csv"))
    with pytest.raises(DataError, match="failed to read|does not exist|format"):
        read_table(str(tmp_path))


# --- census boundaries -----------------------------------------------------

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


def test_harmonise_rejects_duplicate_columns_and_bad_circumference_unit():
    duplicated = pd.concat([_nyc_census(), _nyc_census()[["tree_dbh"]]], axis=1)
    with pytest.raises(DataError, match="duplicate"):
        harmonise(duplicated, "nyc")
    with pytest.raises(DataError, match="circumference_unit"):
        harmonise(_nyc_census(), "nyc", circumference_unit="mm")


def test_harmonise_rejects_non_numeric_coordinates():
    with pytest.raises(DataError, match="lat"):
        harmonise(_nyc_census(lat=["north", "40.76"]), "nyc")
    with pytest.raises(DataError, match="lon"):
        harmonise(_nyc_census(lon=[-73.99, "east"]), "nyc")


def test_harmonise_keeps_nan_coordinates_as_missing():
    out = harmonise(_nyc_census(lat=[40.75, np.nan]), "nyc")
    assert np.isnan(out["lat"].iloc[1])
    assert out["lat"].iloc[0] == pytest.approx(40.75)


def test_completeness_rejects_bare_strings_and_duplicate_columns():
    frame = pd.DataFrame({"a": [1.0], "b": [2.0]})
    with pytest.raises(DataError, match="sequence"):
        completeness(frame, "ab")
    with pytest.raises(DataError, match="duplicate"):
        completeness(frame, ["a", "a"])
    with pytest.raises(DataError, match="sequence"):
        completeness(frame, 42)


# --- standardisation boundaries -------------------------------------------

def test_zscore_params_reject_bad_types_duplicates_and_non_numeric_values():
    with pytest.raises(DataError, match="Series"):
        ZScoreParams(mean={"a": 0.0}, std={"a": 1.0}).validate()  # type: ignore[arg-type]
    with pytest.raises(DataError, match="repeat"):
        ZScoreParams(
            mean=pd.Series([0.0, 0.0], index=["a", "a"]),
            std=pd.Series([1.0, 1.0], index=["a", "a"]),
        ).validate()
    with pytest.raises(DataError, match="numeric"):
        ZScoreParams(
            mean=pd.Series({"a": "zero"}), std=pd.Series({"a": 1.0})
        ).validate()
    with pytest.raises(DataError, match="numeric"):
        ZScoreParams(
            mean=pd.Series({"a": 0.0}), std=pd.Series({"a": True})
        ).validate()


def test_zscore_params_from_frame_rejects_bad_inputs():
    with pytest.raises(DataError, match="DataFrame"):
        ZScoreParams.from_frame({"mean": [0.0], "std": [1.0]})  # type: ignore[arg-type]
    duplicated = pd.DataFrame(
        [[0.0, 0.0, 1.0]], columns=["mean", "mean", "std"]
    )
    with pytest.raises(DataError, match="duplicate"):
        ZScoreParams.from_frame(duplicated)


def test_fit_and_transform_reject_bare_strings_and_wrong_param_type():
    frame = pd.DataFrame({"a": [1.0, 2.0]})
    with pytest.raises(DataError, match="sequence"):
        fit(frame, "a")
    with pytest.raises(DataError, match="sequence"):
        fit(frame, 3)
    params = fit(frame, ["a"])
    with pytest.raises(DataError, match="ZScoreParams"):
        transform(frame, {"a": 0.0})  # type: ignore[arg-type]
    duplicated_frame = pd.DataFrame([[1.0, 2.0]], columns=["a", "a"])
    with pytest.raises(DataError, match="duplicate"):
        fit(duplicated_frame, ["a"])


def test_fit_transform_rejects_missing_split_labels():
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    split = pd.Series(["train", None, "test"])
    with pytest.raises(DataError, match="missing"):
        fit_transform(frame, ["a"], split=split, fit_on="train")


# --- partition boundaries --------------------------------------------------

def test_superblock_index_rejects_non_grid():
    with pytest.raises(DataError, match="Grid"):
        superblock_index(object())  # type: ignore[arg-type]


def test_assign_blocks_rejects_non_grid_and_too_few_blocks():
    with pytest.raises(DataError, match="Grid"):
        assign_blocks(object(), fractions=(0.7, 0.15, 0.15), seed=1)  # type: ignore[arg-type]
    small = grid_from_extent((0.7, 0.7), delta_m=100.0)
    with pytest.raises(DataError, match="too few super-blocks"):
        assign_blocks(small, fractions=(0.7, 0.15, 0.15), seed=1)


def test_cross_city_holdout_rejects_non_grid_and_missing_labels():
    grid = grid_from_extent((1.0, 1.0), delta_m=100.0)
    cells = pd.Series(["train", "test"], index=["00000_00000", "00000_00001"])
    with pytest.raises(DataError, match="Grid"):
        cross_city_holdout(object(), cells)  # type: ignore[arg-type]
    with_nan = pd.Series(["train", None], index=["00000_00000", "00000_00001"])
    with pytest.raises(DataError, match="missing"):
        cross_city_holdout(grid, with_nan)


def test_validate_partition_rejects_bad_blocks_container_and_empty_blocks():
    cells = pd.Series(["train"], index=["00000_00000"])
    with pytest.raises(DataError, match="DataFrame"):
        validate_partition({"block_id": ["0_0"], "split": ["train"]}, cells)  # type: ignore[arg-type]
    empty = pd.DataFrame(columns=["block_id", "split"])
    with pytest.raises(DataError, match="empty"):
        validate_partition(empty, cells)


def test_validate_partition_rejects_missing_split_labels():
    blocks = pd.DataFrame({"block_id": ["0_0", "0_1"], "split": ["train", None]})
    cells = pd.Series(["train", None], index=["00000_00000", "00000_00001"])
    with pytest.raises(DataError) as info:
        validate_partition(blocks, cells)
    joined = "\n".join(info.value.problems)
    assert "missing split" in joined
    assert "missing a split" in joined


def test_validate_partition_rejects_non_boolean_and_missing_holdout_flags():
    blocks = pd.DataFrame({"block_id": ["0_0", "0_1"], "split": ["train", "test"]})
    cells = pd.Series(["train", "test"], index=["00000_00000", "00000_00001"])
    with pytest.raises(DataError, match="boolean"):
        validate_partition(blocks, cells, holdout=pd.Series(["yes", "no"], index=cells.index))
    with pytest.raises(DataError, match="missing"):
        validate_partition(blocks, cells, holdout=pd.Series([False, None], index=cells.index))


def test_validate_partition_accepts_integer_holdout_flags():
    blocks = pd.DataFrame({"block_id": ["0_0", "0_1"], "split": ["train", "test"]})
    cells = pd.Series(["train", "test"], index=["00000_00000", "00000_00001"])
    holdout = pd.Series([1, 0], index=cells.index)
    validate_partition(blocks, cells, holdout=holdout)


def test_make_partition_and_summarise_reject_wrong_types():
    grid = grid_from_extent((5.0, 5.0), delta_m=100.0)
    result = make_partition(grid)
    assert isinstance(result, PartitionResult)
    with pytest.raises(DataError, match="PartitionResult"):
        summarise(object())  # type: ignore[arg-type]
    bad = PartitionResult(
        blocks=result.blocks, cells="train", holdout=result.holdout, seed=1
    )
    with pytest.raises(DataError, match="Series"):
        summarise(bad)


# --- additional boundary regressions ---------------------------------------

def test_grid_index_of_rejects_extent_overflow():
    grid = Grid(x_min=0.0, y_min=0.0, n_x=10**400, n_y=1, delta_m=1.0)
    with pytest.raises(DataError, match="overflow"):
        grid.index_of(np.array([0.5]), np.array([0.5]))


def test_assign_points_empty_returns_typed_empty_frame():
    grid = grid_from_extent((0.1, 0.1), delta_m=100.0)
    out = assign_points(grid, np.array([], dtype=float), np.array([], dtype=float))
    assert out.empty
    assert list(out.columns) == ["grid_id", "ix", "iy"]


def test_harmonise_empty_frame_and_boolean_dbh_rejected():
    empty = pd.DataFrame(columns=["spc_latin", "tree_dbh", "health", "lat", "lon"])
    out = harmonise(empty, "nyc")
    assert out.empty
    assert list(out.columns) == [
        "species", "dbh_cm", "health_grade", "health", "lat", "lon", "city",
    ]
    with pytest.raises(DataError, match="numeric"):
        harmonise(_nyc_census(tree_dbh=[True, False]), "nyc")


def test_completeness_rejects_duplicate_frame_columns():
    frame = pd.concat(
        [pd.DataFrame({"a": [1.0]}), pd.DataFrame({"a": [2.0]})], axis=1
    )
    with pytest.raises(DataError, match="duplicate"):
        completeness(frame, ["a"])


def test_validate_table_rejects_non_string_or_duplicate_sequence_entries():
    table = pd.DataFrame({"grid_id": ["a", "b"]})
    with pytest.raises(DataError, match="string"):
        validate_table(table, required=[1])
    with pytest.raises(DataError, match="duplicate"):
        validate_table(table, finite=["x_utm", "x_utm"])


def test_write_table_wraps_path_errors(tmp_path):
    table = pd.DataFrame({"grid_id": ["a"]})
    with pytest.raises(DataError, match="write"):
        write_table(table, str(tmp_path), prefer_parquet=False, validate=False)


def test_summarise_rejects_holdout_misaligned_with_cells():
    grid = grid_from_extent((0.2, 0.2), delta_m=100.0)
    result = make_partition(grid, seed=11)
    bad = PartitionResult(
        blocks=result.blocks,
        cells=result.cells,
        holdout=result.holdout.iloc[::-1],
        seed=result.seed,
    )
    with pytest.raises(DataError, match="holdout"):
        summarise(bad)
