"""Checks of the command-line scripts: argument validation, determinism and atomic writes."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# The subprocess runner and the hidden-file probe live in conftest.py so every
# test module shares one hash-seeded interpreter setup.
from conftest import hidden_files, run_script  # noqa: E402
from scripts import _common, build_labels, label_overlap, make_partition  # noqa: E402
from scripts._common import ScriptError  # noqa: E402
from verdi.errors import ConfigError  # noqa: E402


# ---------------------------------------------------------------------------
# scripts._common
# ---------------------------------------------------------------------------

def test_positive_and_non_negative_int_types():
    assert _common.positive_int("3") == 3
    assert _common.non_negative_int("0") == 0
    for bad in ("0", "-1", "abc", "1.5"):
        with pytest.raises(argparse.ArgumentTypeError):
            _common.positive_int(bad)
    for bad in ("-1", "abc"):
        with pytest.raises(argparse.ArgumentTypeError):
            _common.non_negative_int(bad)


def test_split_fractions_type_accepts_and_rejects():
    assert _common.split_fractions("0.7,0.15,0.15") == pytest.approx((0.7, 0.15, 0.15))
    for bad in ("0.5,0.5,0.5", "0.7,0.2", "0.7,0.2,0.1,0.0", "a,b,c", "-0.1,0.6,0.5",
                "0.0,0.5,0.5", "1.0,0.0,0.0"):
        with pytest.raises(argparse.ArgumentTypeError):
            _common.split_fractions(bad)


def test_resolve_output_validates_paths_and_creates_parent(tmp_path):
    target = tmp_path / "nested" / "out.csv"
    assert _common.resolve_output(str(target), suffixes=(".csv",)) == str(target)
    assert target.parent.is_dir()

    with pytest.raises(ScriptError):
        _common.resolve_output("   ", suffixes=(".csv",))
    with pytest.raises(ScriptError):
        _common.resolve_output("bad\x00name.csv", suffixes=(".csv",))
    with pytest.raises(ScriptError):
        _common.resolve_output(str(tmp_path / "out.txt"), suffixes=(".csv",))
    with pytest.raises(ScriptError):
        _common.resolve_output(str(tmp_path), suffixes=(".csv",))
    assert _common.resolve_output(None) is None
    assert _common.resolve_output(None, default="data/x.csv") == str(Path("data/x.csv"))


def test_resolve_output_refuses_existing_file_unless_overwrite(tmp_path):
    target = tmp_path / "out.csv"
    target.write_text("old", encoding="utf-8")
    with pytest.raises(ScriptError, match="--force"):
        _common.resolve_output(str(target), suffixes=(".csv",))
    assert _common.resolve_output(str(target), suffixes=(".csv",), overwrite=True) == str(target)


def test_resolve_output_rejects_parent_that_is_a_file(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    with pytest.raises(ScriptError, match="not a directory"):
        _common.resolve_output(str(blocker / "out.csv"), suffixes=(".csv",))


def test_require_distinct_outputs_rejects_same_file(tmp_path):
    first = tmp_path / "same.csv"
    second = tmp_path / "sub" / ".." / "same.csv"
    with pytest.raises(ScriptError, match="same file"):
        _common.require_distinct_outputs([("--out", str(first)), ("--figure", str(second))])
    _common.require_distinct_outputs([("--out", str(tmp_path / "a.csv")),
                                     ("--figure", str(tmp_path / "b.pdf"))])
    _common.require_distinct_outputs([("--out", None), ("--figure", None)])


def test_atomic_write_keeps_destination_on_failure(tmp_path):
    target = tmp_path / "table.csv"
    target.write_text("original\n", encoding="utf-8")

    def failing_writer(path: str) -> str:
        Path(path).write_text("partial", encoding="utf-8")
        raise RuntimeError("disk full")

    with pytest.raises(RuntimeError):
        _common.atomic_write(str(target), failing_writer)
    assert target.read_text(encoding="utf-8") == "original\n"
    assert hidden_files(tmp_path) == []


def test_atomic_write_follows_writer_suffix_and_cleans_up(tmp_path):
    target = tmp_path / "table.parquet"

    def csv_fallback(path: str) -> str:
        produced = path.rsplit(".", 1)[0] + ".csv"
        Path(produced).write_text("grid_id\n", encoding="utf-8")
        return produced

    written = _common.atomic_write(str(target), csv_fallback)
    assert Path(written) == tmp_path / "table.csv"
    assert Path(written).read_text(encoding="utf-8") == "grid_id\n"
    assert not target.exists()
    assert hidden_files(tmp_path) == []


def test_atomic_write_refuses_existing_fallback_without_overwrite(tmp_path):
    target = tmp_path / "table.parquet"
    fallback = tmp_path / "table.csv"
    fallback.write_text("original\n", encoding="utf-8")

    def csv_writer(path: str) -> str:
        produced = path.rsplit(".", 1)[0] + ".csv"
        Path(produced).write_text("new\n", encoding="utf-8")
        return produced

    with pytest.raises(ScriptError, match="--force"):
        _common.atomic_write(str(target), csv_writer, overwrite=False)
    assert fallback.read_text(encoding="utf-8") == "original\n"
    assert hidden_files(tmp_path) == []

    written = _common.atomic_write(str(target), csv_writer, overwrite=True)
    assert Path(written) == fallback
    assert fallback.read_text(encoding="utf-8") == "new\n"
    assert not target.exists()
    assert hidden_files(tmp_path) == []


def test_atomic_write_rejects_invalid_targets(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(ScriptError, match="non-empty"):
        _common.atomic_write("  ", lambda path: path)
    with pytest.raises(ScriptError, match="directory"):
        _common.atomic_write(str(tmp_path), lambda path: path)
    with pytest.raises(ScriptError, match="does not exist"):
        _common.atomic_write(str(blocker / "out.csv"), lambda path: path)


def test_write_csv_and_write_frame_validate_arguments(tmp_path):
    frame = pd.DataFrame({"grid_id": ["g0"]})
    with pytest.raises(ScriptError, match="DataFrame"):
        _common.write_csv({"grid_id": ["g0"]}, str(tmp_path / "x.csv"))
    with pytest.raises(ScriptError, match="non-empty"):
        _common.write_csv(frame, "  ")
    with pytest.raises(ScriptError, match="DataFrame"):
        _common.write_frame({"grid_id": ["g0"]}, str(tmp_path / "x.csv"))
    with pytest.raises(ScriptError, match="non-empty"):
        _common.write_frame(frame, "")
    with pytest.raises(ScriptError, match="unsupported output suffix"):
        _common.write_frame(frame, str(tmp_path / "x.txt"))


def test_write_frame_honours_csv_and_tsv_suffixes(tmp_path):
    frame = pd.DataFrame({"grid_id": ["g0", "g1"], "R_C": [0.1, 0.2]})
    csv_path = tmp_path / "labels.csv"
    tsv_path = tmp_path / "labels.tsv"
    assert _common.write_frame(frame, str(csv_path)) == str(csv_path)
    assert _common.write_frame(frame, str(tsv_path)) == str(tsv_path)
    assert csv_path.read_text(encoding="utf-8").splitlines()[0] == "grid_id,R_C"
    assert tsv_path.read_text(encoding="utf-8").splitlines()[0] == "grid_id\tR_C"
    pd.testing.assert_frame_equal(pd.read_csv(csv_path), frame)
    pd.testing.assert_frame_equal(pd.read_csv(tsv_path, sep="\t"), frame)
    assert hidden_files(tmp_path) == []


def test_write_frame_validates_schema_before_writing(tmp_path):
    from verdi.errors import DataError

    target = tmp_path / "duplicates.csv"
    with pytest.raises(DataError):
        _common.write_frame(pd.DataFrame({"grid_id": ["a", "a"]}), str(target))
    assert not target.exists()
    assert hidden_files(tmp_path) == []


def test_write_frame_refuses_existing_fallback_without_overwrite(tmp_path, monkeypatch):
    from verdi.data import schema

    def csv_fallback(table, path, *, prefer_parquet=True, validate=True):
        produced = path.rsplit(".", 1)[0] + ".csv"
        table.to_csv(produced, index=False)
        return produced

    monkeypatch.setattr(schema, "write_table", csv_fallback)
    frame = pd.DataFrame({"grid_id": ["g0"]})
    existing = tmp_path / "table.csv"
    existing.write_text("old\n", encoding="utf-8")
    with pytest.raises(ScriptError, match="--force"):
        _common.write_frame(frame, str(tmp_path / "table.parquet"), overwrite=False)
    assert existing.read_text(encoding="utf-8") == "old\n"
    assert hidden_files(tmp_path) == []


def test_cli_maps_failures_to_exit_code_one(capsys):
    def failing():
        raise ScriptError("bad argument")

    assert _common.cli(failing) == _common.EXIT_FAILURE
    assert "error: bad argument" in capsys.readouterr().err
    assert _common.cli(lambda: _common.EXIT_OK) == 0


# ---------------------------------------------------------------------------
# scripts/build_labels.py
# ---------------------------------------------------------------------------

def test_build_table_is_deterministic():
    first = build_labels.build_table("nyc", 40, seed=3)
    second = build_labels.build_table("nyc", 40, seed=3)
    other = build_labels.build_table("nyc", 40, seed=4)
    pd.testing.assert_frame_equal(first, second)
    assert not first.equals(other)


def test_build_table_paris_has_no_r_a():
    table = build_labels.build_table("paris", 30, seed=0)
    assert table["R_A"].isna().all()
    assert table["R_C"].notna().any()


def test_build_labels_cli_writes_reproducible_output(tmp_path):
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    one = run_script("build_labels.py", "--city", "nyc", "--cells", "60",
                     "--seed", "3", "--out", first)
    two = run_script("build_labels.py", "--city", "nyc", "--cells", "60",
                     "--seed", "3", "--out", second)
    assert one.returncode == 0, one.stderr
    assert two.returncode == 0, two.stderr
    assert "seed=3" in one.stdout
    assert first.read_bytes() == second.read_bytes()
    frame = pd.read_csv(first)
    assert frame["grid_id"].is_unique
    assert {"R_A", "R_B", "R_C"}.issubset(frame.columns)
    assert hidden_files(tmp_path) == []


def test_build_labels_cli_different_seed_changes_output(tmp_path):
    first = tmp_path / "seed3.csv"
    second = tmp_path / "seed4.csv"
    assert run_script("build_labels.py", "--cells", "60", "--seed", "3",
                      "--out", first).returncode == 0
    assert run_script("build_labels.py", "--cells", "60", "--seed", "4",
                      "--out", second).returncode == 0
    assert first.read_bytes() != second.read_bytes()


def test_build_labels_cli_rejects_bad_cells_and_seed():
    for value in ("0", "-3", "abc"):
        result = run_script("build_labels.py", "--cells", value, "--out", "unused.csv")
        assert result.returncode == 2, result.stderr
        assert "--cells" in result.stderr
    result = run_script("build_labels.py", "--seed", "-1", "--out", "unused.csv")
    assert result.returncode == 2
    assert "--seed" in result.stderr


def test_build_labels_cli_rejects_invalid_output_paths(tmp_path):
    result = run_script("build_labels.py", "--cells", "20", "--out", tmp_path)
    assert result.returncode == 1
    assert "directory" in result.stderr

    result = run_script("build_labels.py", "--cells", "20", "--out", tmp_path / "out.txt")
    assert result.returncode == 1
    assert "must end in" in result.stderr

    result = run_script("build_labels.py", "--cells", "20", "--out", "   ")
    assert result.returncode == 1
    assert "non-empty path" in result.stderr
    assert list(tmp_path.iterdir()) == []


def test_build_labels_cli_refuses_duplicate_output_without_force(tmp_path):
    target = tmp_path / "example.csv"
    target.write_text("sentinel\n", encoding="utf-8")
    result = run_script("build_labels.py", "--cells", "20", "--out", target)
    assert result.returncode == 1
    assert "already exists" in result.stderr
    assert "--force" in result.stderr
    assert target.read_text(encoding="utf-8") == "sentinel\n"

    result = run_script("build_labels.py", "--cells", "20", "--out", target, "--force")
    assert result.returncode == 0, result.stderr
    assert "wrote" in result.stdout
    assert "sentinel" not in target.read_text(encoding="utf-8")
    assert hidden_files(tmp_path) == []


def test_build_labels_cli_writes_tsv_with_tab_separator(tmp_path):
    out = tmp_path / "labels.tsv"
    result = run_script("build_labels.py", "--city", "nyc", "--cells", "20",
                        "--out", out)
    assert result.returncode == 0, result.stderr
    header = out.read_text(encoding="utf-8").splitlines()[0]
    assert "\t" in header
    assert "," not in header
    frame = pd.read_csv(out, sep="\t")
    assert {"grid_id", "R_A", "R_B", "R_C"}.issubset(frame.columns)
    assert hidden_files(tmp_path) == []


# ---------------------------------------------------------------------------
# scripts/make_partition.py
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "fractions",
    ["0.5,0.5,0.5", "0.7,0.2", "0.7,0.2,0.1,0.0", "a,b,c", "-0.1,0.6,0.5",
     "0.0,0.5,0.5", "1.0,0.0,0.0", "0.7;0.15;0.15"],
)
def test_make_partition_cli_rejects_bad_split_ratios(fractions):
    result = run_script("make_partition.py", "--city", "nyc", "--delta", "1000",
                        "--fractions", fractions)
    assert result.returncode == 2, result.stderr
    assert "--fractions" in result.stderr


def test_make_partition_cli_rejects_bad_numeric_arguments():
    for flag, value in (("--delta", "0"), ("--delta", "-100"), ("--delta", "abc"),
                        ("--seed", "-1"), ("--seed", "abc")):
        result = run_script("make_partition.py", "--city", "nyc", flag, value)
        assert result.returncode == 2, result.stderr
        assert flag in result.stderr
    result = run_script("make_partition.py", "--city", "atlantis")
    assert result.returncode == 2
    assert "--city" in result.stderr


def test_make_partition_cli_writes_deterministic_split(tmp_path):
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    args = ("--city", "nyc", "--delta", "1000", "--seed", "5",
            "--fractions", "0.6,0.2,0.2")
    one = run_script("make_partition.py", *args, "--out", first)
    two = run_script("make_partition.py", *args, "--out", second)
    assert one.returncode == 0, one.stderr
    assert two.returncode == 0, two.stderr
    assert "seed 5" in one.stdout
    assert first.read_bytes() == second.read_bytes()

    frame = pd.read_csv(first, index_col=0)
    assert frame.index.is_unique
    assert set(frame["partition"]) == {"train", "validation", "test"}
    assert frame["partition"].value_counts()["train"] > frame["partition"].value_counts()["test"]
    holdout = frame["cross_city_holdout"].astype(bool)
    assert set(frame.loc[holdout, "partition"]) == {"train"}
    assert hidden_files(tmp_path) == []


def test_make_partition_cli_default_fractions_match_config(tmp_path):
    out = tmp_path / "default.csv"
    result = run_script("make_partition.py", "--city", "melbourne", "--delta", "1000",
                        "--out", out)
    assert result.returncode == 0, result.stderr
    frame = pd.read_csv(out, index_col=0)
    fractions = frame["partition"].value_counts(normalize=True)
    assert fractions["train"] == pytest.approx(0.70, abs=0.05)
    assert fractions["validation"] == pytest.approx(0.15, abs=0.05)
    assert fractions["test"] == pytest.approx(0.15, abs=0.05)


def test_make_partition_cli_rejects_invalid_output_and_duplicates(tmp_path):
    result = run_script("make_partition.py", "--city", "nyc", "--delta", "1000",
                        "--out", tmp_path / "split.txt")
    assert result.returncode == 1
    assert "must end in" in result.stderr

    result = run_script("make_partition.py", "--city", "nyc", "--delta", "1000",
                        "--out", tmp_path)
    assert result.returncode == 1
    assert "directory" in result.stderr

    target = tmp_path / "split.csv"
    target.write_text("sentinel\n", encoding="utf-8")
    result = run_script("make_partition.py", "--city", "nyc", "--delta", "1000",
                        "--out", target)
    assert result.returncode == 1
    assert "already exists" in result.stderr
    assert target.read_text(encoding="utf-8") == "sentinel\n"

    result = run_script("make_partition.py", "--city", "nyc", "--delta", "1000",
                        "--out", target, "--force")
    assert result.returncode == 0, result.stderr
    assert "sentinel" not in target.read_text(encoding="utf-8")
    assert hidden_files(tmp_path) == []


def test_make_partition_cli_rejects_empty_out_and_file_parent(tmp_path):
    result = run_script("make_partition.py", "--city", "nyc", "--delta", "1000",
                        "--out", "   ")
    assert result.returncode == 1
    assert "non-empty path" in result.stderr

    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    result = run_script("make_partition.py", "--city", "nyc", "--delta", "1000",
                        "--out", blocker / "split.csv")
    assert result.returncode == 1
    assert "not a directory" in result.stderr
    assert list(tmp_path.iterdir()) == [blocker]


# ---------------------------------------------------------------------------
# scripts/label_overlap.py
# ---------------------------------------------------------------------------

def test_spearman_matches_monotone_and_handles_degenerate_inputs():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert label_overlap.spearman(x, 2.0 * x + 1.0) == pytest.approx(1.0)
    assert label_overlap.spearman(x, -x) == pytest.approx(-1.0)
    assert np.isnan(label_overlap.spearman(x, np.ones_like(x)))
    assert np.isnan(label_overlap.spearman([1.0, 2.0], [1.0, 2.0]))
    with pytest.raises(ScriptError):
        label_overlap.spearman([1.0, 2.0, 3.0], [1.0, 2.0])


def test_spearman_ignores_non_finite_values_and_rejects_non_numeric():
    assert label_overlap.spearman(
        [1.0, 2.0, 3.0, 4.0, float("inf")], [1.0, 2.0, 3.0, 4.0, 0.0]
    ) == pytest.approx(1.0)
    assert np.isnan(label_overlap.spearman(
        [1.0, float("nan"), float("inf"), 4.0], [1.0, 2.0, 3.0, 4.0]
    ))
    with pytest.raises(ScriptError, match="numeric"):
        label_overlap.spearman(["a", "b", "c"], [1.0, 2.0, 3.0])


def test_validate_shares_rejects_bad_sums_and_keys():
    assert label_overlap.validate_shares(label_overlap.BASE_SHARES) == label_overlap.BASE_SHARES
    with pytest.raises(Exception):
        label_overlap.validate_shares({"Good": 0.7, "Fair": 0.2, "Poor": 0.2})
    with pytest.raises(Exception):
        label_overlap.validate_shares({"Good": 0.7, "Fair": 0.3})
    with pytest.raises(Exception):
        label_overlap.validate_shares({"Good": 0.7, "Fair": 0.2, "Poor": 0.1, "Other": 0.0})
    with pytest.raises(Exception):
        label_overlap.validate_shares({"Good": 1.5, "Fair": -0.3, "Poor": -0.2})


def test_simulate_city_is_deterministic_and_requires_r_a():
    first = label_overlap.simulate_city(0.0, label_overlap.BASE_SHARES, 200, 0)
    second = label_overlap.simulate_city(0.0, label_overlap.BASE_SHARES, 200, 0)
    pd.testing.assert_frame_equal(first, second)
    assert {"R_A", "R_C", "health"}.issubset(first.columns)
    assert len(first) > 0
    with pytest.raises(ScriptError):
        label_overlap.simulate_city(0.0, label_overlap.BASE_SHARES, 5, 0)


def test_label_overlap_cli_reports_statistics_and_writes_csv(tmp_path):
    out = tmp_path / "overlap.csv"
    result = run_script("label_overlap.py", "--cells", "200", "--seeds", "2",
                        "--seed", "0", "--out", out)
    assert result.returncode == 0, result.stderr
    assert "Spearman correlation" in result.stdout
    assert "R*_B vs R*_C" in result.stdout
    assert "overlap summary" in result.stdout

    frame = pd.read_csv(out)
    assert list(frame.columns) == list(label_overlap.SUMMARY_COLUMNS)
    assert set(frame["analysis"]) == {"link", "grade_shares", "r_b_vs_r_c"}
    assert len(frame) == len(label_overlap.LINKS) + len(label_overlap.ALTERNATIVE_SHARES) + 1
    rho = frame["r_a_vs_r_c_mean"].dropna()
    assert len(rho) == len(label_overlap.LINKS) + len(label_overlap.ALTERNATIVE_SHARES)
    assert rho.between(-1.0, 1.0).all()
    assert hidden_files(tmp_path) == []


def test_label_overlap_cli_is_reproducible(tmp_path):
    first = tmp_path / "a.csv"
    second = tmp_path / "b.csv"
    args = ("--cells", "200", "--seeds", "2", "--seed", "4")
    assert run_script("label_overlap.py", *args, "--out", first).returncode == 0
    assert run_script("label_overlap.py", *args, "--out", second).returncode == 0
    assert first.read_bytes() == second.read_bytes()


def test_label_overlap_cli_rejects_bad_arguments(tmp_path):
    for flag, value in (("--cells", "0"), ("--cells", "abc"), ("--seeds", "0"),
                        ("--seeds", "abc"), ("--seed", "-2")):
        result = run_script("label_overlap.py", flag, value)
        assert result.returncode == 2, result.stderr
        assert flag in result.stderr

    result = run_script("label_overlap.py", "--cells", "50", "--seeds", "1")
    assert result.returncode == 1
    assert "500-tree" in result.stderr

    result = run_script("label_overlap.py", "--cells", "200", "--seeds", "1",
                        "--figure", tmp_path / "figure.txt")
    assert result.returncode == 1
    assert "must end in" in result.stderr

    result = run_script("label_overlap.py", "--cells", "200", "--seeds", "1",
                        "--out", tmp_path / "stats.txt")
    assert result.returncode == 1
    assert "must end in" in result.stderr


def test_label_overlap_checks_figure_dependency_before_writing(monkeypatch, tmp_path):
    def missing_plotting():
        raise ScriptError("--figure needs matplotlib; install it or drop --figure")

    monkeypatch.setattr(label_overlap, "_load_pyplot", missing_plotting)
    stats = tmp_path / "stats.csv"
    figure = tmp_path / "overlap.pdf"
    with pytest.raises(ScriptError, match="matplotlib"):
        label_overlap.main(["--cells", "200", "--seeds", "1",
                            "--out", str(stats), "--figure", str(figure)])
    assert not stats.exists()
    assert not figure.exists()
    assert hidden_files(tmp_path) == []


def test_label_overlap_cli_refuses_duplicate_outputs(tmp_path):
    stats = tmp_path / "overlap.csv"
    stats.write_text("sentinel\n", encoding="utf-8")
    result = run_script("label_overlap.py", "--cells", "200", "--seeds", "1",
                        "--out", stats)
    assert result.returncode == 1
    assert "already exists" in result.stderr
    assert stats.read_text(encoding="utf-8") == "sentinel\n"

    figure = tmp_path / "overlap.pdf"
    figure.write_text("sentinel\n", encoding="utf-8")
    result = run_script("label_overlap.py", "--cells", "200", "--seeds", "1",
                        "--figure", figure)
    assert result.returncode == 1
    assert "already exists" in result.stderr
    assert figure.read_text(encoding="utf-8") == "sentinel\n"
    assert hidden_files(tmp_path) == []


def test_make_partition_parser_defaults():
    args = make_partition.build_parser().parse_args([])
    assert args.city == "nyc"
    assert args.delta == 100
    assert args.fractions == (0.70, 0.15, 0.15)
    assert args.seed >= 0


# ---------------------------------------------------------------------------
# Shared runner fixture and parser defaults
# ---------------------------------------------------------------------------

def test_build_labels_parser_defaults_match_the_documented_values():
    args = build_labels.build_parser().parse_args([])
    assert args.city == "nyc"
    assert args.cells == 400
    assert args.seed == 0
    assert args.out is None
    assert args.force is False


def test_script_runner_fixture_runs_with_a_pinned_environment(tmp_path, script_runner):
    out = tmp_path / "melbourne.csv"
    result = script_runner("build_labels.py", "--city", "melbourne", "--cells", "30",
                           "--seed", "1", "--out", out)
    assert result.returncode == 0, result.stderr
    assert "seed=1" in result.stdout
    assert "deterministic" in result.stdout
    assert out.is_file()
    assert hidden_files(tmp_path) == []


# ---------------------------------------------------------------------------
# Shared workspace fixtures, atomic-write and validation regressions
# ---------------------------------------------------------------------------

def test_split_fractions_tolerates_surrounding_whitespace():
    assert _common.split_fractions(" 0.7 , 0.15 , 0.15 ") == pytest.approx(
        (0.7, 0.15, 0.15)
    )


def test_atomic_write_accepts_a_writer_returning_none(tmp_path):
    target = tmp_path / "table.csv"

    def writer(path: str):
        Path(path).write_text("grid_id\n", encoding="utf-8")
        return None

    written = _common.atomic_write(str(target), writer)
    assert written == str(target)
    assert target.read_text(encoding="utf-8") == "grid_id\n"
    assert hidden_files(tmp_path) == []


def test_atomic_write_rejects_a_nul_target(tmp_path):
    with pytest.raises(ScriptError, match="NUL"):
        _common.atomic_write(str(tmp_path / "bad\x00name.csv"), lambda path: path)


def test_write_csv_refuses_existing_file_without_overwrite(tmp_path):
    frame = pd.DataFrame({"grid_id": ["g0", "g1"]})
    target = tmp_path / "table.csv"
    target.write_text("original\n", encoding="utf-8")

    with pytest.raises(ScriptError, match="already exists"):
        _common.write_csv(frame, str(target), overwrite=False)
    assert target.read_text(encoding="utf-8") == "original\n"

    written = _common.write_csv(frame, str(target), overwrite=True)
    assert written == str(target)
    assert "grid_id" in target.read_text(encoding="utf-8")
    assert hidden_files(tmp_path) == []


@pytest.mark.parametrize(
    "shares",
    [
        None,
        {"Good": "0.7", "Fair": "0.2", "Poor": "0.1"},
        {"Good": float("nan"), "Fair": 0.2, "Poor": 0.2},
        {"Good": True, "Fair": 0.0, "Poor": 0.0},
    ],
)
def test_validate_shares_rejects_malformed_values(shares):
    with pytest.raises(ConfigError, match="shares"):
        label_overlap.validate_shares(shares)


@pytest.mark.parametrize(
    "kwargs, field",
    [
        ({"city": "atlantis", "cells": 10}, "city"),
        ({"city": "nyc", "cells": 0}, "cells"),
        ({"city": "nyc", "cells": 2, "seed": -1}, "seed"),
    ],
)
def test_synthetic_census_validates_direct_arguments(kwargs, field):
    with pytest.raises(ConfigError) as excinfo:
        build_labels.synthetic_census(**kwargs)
    assert excinfo.value.field == field


def test_build_labels_cli_relative_output_stays_in_the_script_workspace(
    tmp_path, script_workspace
):
    result = script_workspace(
        "build_labels.py", "--city", "nyc", "--cells", "20", "--seed", "1",
        "--out", "labels.csv",
    )
    assert result.returncode == 0, result.stderr
    produced = tmp_path / "labels.csv"
    assert produced.is_file()
    assert not (ROOT / "labels.csv").exists()
    frame = pd.read_csv(produced)
    assert {"grid_id", "R_A", "R_B", "R_C"} <= set(frame.columns)


def test_output_dir_fixture_keeps_script_outputs_clean(output_dir, script_runner):
    target = output_dir / "labels.csv"
    result = script_runner("build_labels.py", "--city", "nyc", "--cells", "20",
                           "--seed", "1", "--out", target)
    assert result.returncode == 0, result.stderr
    assert target.is_file()
    assert hidden_files(output_dir) == []
