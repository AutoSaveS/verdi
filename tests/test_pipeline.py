"""End-to-end smoke tests across the config, data, label, model and metric layers.

Each test drives one plausible run through the real code paths on small,
deterministic inputs. Tests that need PyTorch skip when it is not installed, so
the torch-free halves of the pipeline still run in minimal environments.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import hidden_files
from scripts import build_labels
from verdi.config import Config
from verdi.data import (
    city_grid,
    columns,
    make_partition,
    read_table,
    summarise,
    validate_partition,
)
from verdi.labels import combine_availability_weighted
from verdi.labels.fusion import fuse


@pytest.mark.integration
def test_config_to_partition_smoke():
    config = Config(
        city="melbourne",
        delta_m=1000.0,
        split_fractions=(0.6, 0.2, 0.2),
        partition_seed=11,
        superblock_cells=2,
    )
    grid = city_grid(config.city, float(config.delta_m))
    result = make_partition(
        grid,
        fractions=config.split_fractions,
        seed=config.partition_seed,
    )
    assert result.seed == config.partition_seed
    validate_partition(result.blocks, result.cells, result.holdout)
    assert set(result.cells.index) == {cell[0] for cell in grid.centres()}
    assert set(result.cells.unique()) == {"train", "validation", "test"}
    assert result.cells[result.holdout].eq("train").all()

    coverage = summarise(result)
    assert coverage["train"]["fraction"] == pytest.approx(0.6, abs=0.15)
    assert coverage["validation"]["cells"] > 0
    assert coverage["test"]["cells"] > 0
    assert coverage["cross_city_holdout"]["cells"] == int(result.holdout.sum())


@pytest.mark.integration
def test_build_labels_to_fusion_smoke():
    config = Config(city="nyc")
    table = build_labels.build_table(config.city, cells=60, seed=7)
    assert len(table) == 60
    assert list(table.columns) == columns()
    assert table["grid_id"].is_unique
    assert {"R_A", "R_B", "R_C", "R_A_available"} <= set(table.columns)

    labels = table.set_index("grid_id")[["R_A", "R_B", "R_C"]]
    fused = combine_availability_weighted(labels)
    assert fused.notna().all()
    assert fused.between(0.0, 1.0).all()
    assert fuse(labels, "availability_weighted").notna().all()
    fixed = fuse(labels, "fixed_weights", weights={"R_A": 0.3, "R_B": 0.3, "R_C": 0.4})
    assert fixed.between(0.0, 1.0).all()
    pd.testing.assert_series_equal(
        fuse(labels, "R_C_only").dropna(),
        labels["R_C"].dropna(),
        check_names=False,
    )

    paris = build_labels.build_table("paris", cells=60, seed=7)
    assert paris["R_A"].isna().all()
    assert paris["R_C"].notna().all()
    paris_fused = fuse(
        paris.set_index("grid_id")[["R_A", "R_C"]],
        "equal_available",
        columns=("R_A", "R_C"),
    )
    # Paris has no health field, so R*_A is unavailable and fusion reduces to R*_C.
    pd.testing.assert_series_equal(paris_fused, paris.set_index("grid_id")["R_C"],
                                   check_names=False)


@pytest.mark.integration
def test_build_labels_to_metrics_smoke(default_config):
    pytest.importorskip("torch")
    from verdi.eval import metrics as M

    table = build_labels.build_table("nyc", cells=80, seed=7)
    labels = table.set_index("grid_id")[["R_A", "R_B", "R_C"]]
    assert combine_availability_weighted(labels).between(0.0, 1.0).all()

    y_true = combine_availability_weighted(labels).to_numpy(dtype=float)
    y_pred = table["R_C"].to_numpy(dtype=float)
    assert np.isfinite(M.mae(y_true, y_pred)) and M.mae(y_true, y_pred) >= 0.0
    assert np.isfinite(M.rmse(y_true, y_pred)) and M.rmse(y_true, y_pred) >= 0.0
    r2 = M.r2_score(y_true, y_pred)
    assert np.isfinite(r2) and r2 <= 1.0

    lo, hi = M.paired_bootstrap_ci(
        y_true, y_pred, n=200, seed=default_config.partition_seed,
        level=default_config.metrics.ci_level,
    )
    assert lo <= hi

    probabilities = np.clip(y_pred, 0.0, 1.0)
    correct = (probabilities > 0.5).astype(float)
    ece = M.expected_calibration_error(
        probabilities, correct, n_bins=default_config.metrics.ece_bins
    )
    assert 0.0 <= ece <= 1.0

    criteria = M.AcceptanceCriteria(
        retention_threshold=default_config.metrics.retention_threshold,
        alpha=default_config.metrics.alpha_adjusted,
    )
    assert criteria.c2(0.80) is True
    assert criteria.c3(0.01) is True


@pytest.mark.integration
def test_scripts_end_to_end_smoke(tmp_path, script_runner):
    part_path = tmp_path / "partition.csv"
    labels_path = tmp_path / "labels.csv"
    args = ("--city", "nyc", "--delta", "2000", "--seed", "5")

    part = script_runner("make_partition.py", *args, "--out", part_path)
    assert part.returncode == 0, part.stderr
    labels = script_runner("build_labels.py", "--city", "nyc", "--cells", "40",
                           "--seed", "5", "--out", labels_path)
    assert labels.returncode == 0, labels.stderr
    assert hidden_files(tmp_path) == []

    partition = pd.read_csv(part_path, index_col=0)
    assert partition.index.is_unique
    assert set(partition["partition"]) == {"train", "validation", "test"}
    assert partition["cross_city_holdout"].astype(bool).sum() >= 0

    table = pd.read_csv(labels_path)
    assert table["grid_id"].is_unique
    assert {"R_A", "R_B", "R_C"} <= set(table.columns)
    fused = combine_availability_weighted(table.set_index("grid_id")[["R_A", "R_B", "R_C"]])
    assert fused.between(0.0, 1.0).all()
    reloaded = read_table(str(labels_path), validate=False)
    assert "R_C" in reloaded.columns and len(reloaded) == len(table)

    # A second run of the label script reproduces the table byte for byte.
    again = tmp_path / "labels_again.csv"
    repeat = script_runner("build_labels.py", "--city", "nyc", "--cells", "40",
                           "--seed", "5", "--out", again)
    assert repeat.returncode == 0, repeat.stderr
    assert labels_path.read_bytes() == again.read_bytes()
    assert hidden_files(tmp_path) == []


@pytest.mark.model
@pytest.mark.integration
def test_model_and_metrics_smoke(default_config):
    pytest.importorskip("torch")
    import torch

    from verdi.eval import metrics as M
    from verdi.model import (
        CrossStageConsistency,
        Stage1,
        Stage2,
        StageOneLoss,
        StageTwoLoss,
        build_prompt,
        compile_context,
        end_to_end_loss,
        factor_attribution,
        fit_typology,
        reasoning_cascade,
    )

    torch.manual_seed(default_config.partition_seed)
    batch = 16
    stage1 = Stage1(d_v=12, d_e=14)
    v, e = torch.randn(batch, 12), torch.randn(batch, 14)
    out1 = stage1(v, e)
    z_base = stage1.z_base(
        out1["z"], out1["r_hat"], torch.zeros(batch, dtype=torch.long)
    )
    phi = factor_attribution(out1["z"], z_base)
    loss1, _ = StageOneLoss()(
        v, out1["v_hat"], e, out1["e_hat"], out1["mu"], out1["log_var"], out1["z"]
    )

    stage2 = Stage2({"m1": 12, "m4": 14}, d_v=12, d_e=14)
    observations = [
        ("m1", v, torch.rand(batch, 2), torch.rand(batch)),
        ("m4", e, torch.rand(batch, 2), torch.rand(batch)),
    ]
    out2 = stage2(observations)
    v_hat, e_hat = stage2.sample_state(out2)
    loss2, _ = StageTwoLoss()(
        v, out2["v_mu"], out2["v_log_var"], e, out2["e_mu"], out2["e_log_var"]
    )
    consistency = CrossStageConsistency()(out1["z"], torch.randn(batch, 6))
    total = end_to_end_loss(loss1, loss2, consistency)
    assert torch.isfinite(total)
    assert torch.isfinite(v_hat).all() and torch.isfinite(e_hat).all()

    typology = fit_typology(phi.detach(), seed=default_config.partition_seed)
    context = compile_context(
        typology, 0, phi.detach(), out1["r_hat"], torch.rand(batch),
        ["Platanus"] * batch, v, e,
    )
    prompt = build_prompt(context, 1)
    assert "Evidence:" in prompt and "Task:" in prompt
    cascade = reasoning_cascade(context)
    assert [record["level"] for record in cascade] == ["1", "2", "3"]

    r2 = M.r2_score(out2["v_mu"].detach().numpy().astype(float), v.numpy().astype(float))
    assert np.isfinite(r2) and r2 <= 1.0
    assert M.rmse(e.numpy().astype(float), e_hat.detach().numpy().astype(float)) >= 0.0

    logits = out2["v_mu"].detach().numpy().astype(float).ravel()
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    correct = (
        np.random.default_rng(default_config.partition_seed).random(probabilities.size)
        < probabilities
    ).astype(float)
    ece = M.expected_calibration_error(probabilities, correct, n_bins=5)
    assert 0.0 <= ece <= 1.0
