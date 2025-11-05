"""Checks of the configuration schema, its validation and the shared errors.

These tests import only the standard library and ``verdi.config``/``verdi.errors``
so they run without the numeric and model dependencies.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

import verdi
from verdi.config import (
    CITIES,
    CONFIG,
    LATENT_FACTORS,
    SPLIT_FRACTIONS,
    Config,
    MetricsConfig,
    Stage1Config,
    Stage2Config,
    Stage3Config,
    TrainingConfig,
    load_config,
    validate_bool,
    validate_choice,
    validate_config,
    validate_device,
    validate_fraction,
    validate_int,
    validate_int_tuple,
    validate_nonempty_str,
    validate_path,
    validate_real,
    validate_real_tuple,
    validate_seed,
    validate_split_fractions,
)
from verdi.errors import ConfigError, DataError, LabelError, ModelError, VerdiError


# --------------------------------------------------------------------------
# Defaults and public API
# --------------------------------------------------------------------------


def test_default_config_exposes_the_paper_values():
    assert CONFIG.city in CITIES
    assert CONFIG.delta_m == 100
    assert CONFIG.split_fractions == SPLIT_FRACTIONS
    assert CONFIG.cross_city_holdout == pytest.approx(0.10)
    assert CONFIG.training.seeds == 5
    assert CONFIG.stage1.latent_dim == len(LATENT_FACTORS)


def test_config_is_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        CONFIG.city = "paris"  # type: ignore[misc]


def test_package_reexports_the_public_api():
    assert verdi.Config is Config
    assert verdi.ConfigError is ConfigError
    assert verdi.VerdiError is VerdiError
    assert verdi.CITIES == CITIES
    assert verdi.CONFIG is CONFIG
    assert verdi.load_config is load_config
    for name in ("Config", "ConfigError", "VerdiError", "load_config", "CITIES"):
        assert name in verdi.__all__


def test_validate_config_returns_the_same_object():
    assert validate_config(CONFIG) is CONFIG


def test_to_dict_is_json_serialisable_and_round_trips():
    config = Config(city="paris")
    payload = config.to_dict()
    assert json.loads(json.dumps(payload))["city"] == "paris"
    assert Config.from_mapping(payload) == config


# --------------------------------------------------------------------------
# Split ratios, seeds, paths and grid settings
# --------------------------------------------------------------------------


def test_split_fractions_accepts_the_paper_split():
    assert validate_split_fractions((0.70, 0.15, 0.15)) == pytest.approx(SPLIT_FRACTIONS)


def test_split_fractions_rejects_a_bad_sum():
    with pytest.raises(ConfigError) as excinfo:
        validate_split_fractions((0.70, 0.20, 0.20))
    assert "must sum to 1.0" in str(excinfo.value)
    assert excinfo.value.field == "split_fractions"


def test_split_fractions_rejects_the_wrong_length():
    with pytest.raises(ConfigError, match="must have 3 entries"):
        validate_split_fractions((0.8, 0.2))


def test_split_fractions_rejects_values_outside_the_unit_interval():
    with pytest.raises(ConfigError, match=r"split_fractions\[0\] must lie in"):
        validate_split_fractions((1.0, 0.0, 0.0))
    with pytest.raises(ConfigError, match=r"split_fractions\[1\] must be a real number"):
        validate_split_fractions((0.8, "0.1", 0.1))


def test_split_fractions_rejects_a_non_sequence():
    with pytest.raises(ConfigError, match="must be a sequence of 3 fractions"):
        validate_split_fractions(5)


def test_config_rejects_an_invalid_split():
    with pytest.raises(ConfigError, match="split_fractions"):
        Config(split_fractions=(0.5, 0.5, 0.5))


def test_config_accepts_a_list_of_fractions_and_stores_a_tuple():
    config = Config(split_fractions=[0.6, 0.2, 0.2])
    assert config.split_fractions == pytest.approx((0.6, 0.2, 0.2))
    assert isinstance(config.split_fractions, tuple)


def test_seed_validation():
    assert validate_seed(20260101) == 20260101
    assert validate_seed(0) == 0
    for bad in (-1, True, 1.5, "7"):
        with pytest.raises(ConfigError):
            validate_seed(bad)


def test_config_rejects_a_bad_partition_seed():
    with pytest.raises(ConfigError, match="partition_seed"):
        Config(partition_seed=-1)
    with pytest.raises(ConfigError, match="partition_seed"):
        Config(partition_seed="20260101")


def test_paths_accept_path_like_and_reject_empty_values():
    assert validate_path(Path("data"), name="data_dir") == "data"
    config = Config(data_dir=Path("raw"))
    assert config.data_dir == "raw"
    for bad in ("", "   ", "a\x00b", 3):
        with pytest.raises(ConfigError):
            validate_path(bad, name="data_dir")


def test_config_rejects_empty_directories():
    with pytest.raises(ConfigError, match="data_dir"):
        Config(data_dir="")
    with pytest.raises(ConfigError, match="output_dir"):
        Config(output_dir="  ")


def test_delta_and_superblock_validation():
    for bad in (0, -100, "100", float("nan")):
        with pytest.raises(ConfigError, match="delta_m"):
            Config(delta_m=bad)
    with pytest.raises(ConfigError, match="superblock_cells"):
        Config(superblock_cells=0)


def test_cross_city_holdout_bounds():
    assert Config(cross_city_holdout=0.5).cross_city_holdout == pytest.approx(0.5)
    for bad in (0.0, -0.1, 0.6):
        with pytest.raises(ConfigError, match="cross_city_holdout"):
            Config(cross_city_holdout=bad)


def test_unknown_city_lists_the_supported_cities():
    with pytest.raises(ConfigError) as excinfo:
        Config(city="boston")
    message = str(excinfo.value)
    assert excinfo.value.field == "city"
    for city in ("nyc", "paris", "melbourne"):
        assert city in message


def test_fraction_validator_reports_its_open_interval():
    assert validate_fraction(0.5, name="p") == pytest.approx(0.5)
    with pytest.raises(ConfigError, match=r"\(0, 1\)"):
        validate_fraction(1.0, name="p")
    assert validate_fraction(0.0, name="p", lower_inclusive=True) == 0.0


# --------------------------------------------------------------------------
# Model, training and evaluation sections
# --------------------------------------------------------------------------


def test_stage1_rejects_a_latent_dim_that_does_not_match_the_factors():
    with pytest.raises(ConfigError, match="latent factors") as excinfo:
        Stage1Config(latent_dim=5)
    assert excinfo.value.field == "stage1.latent_dim"


def test_stage1_rejects_indivisible_attention_dimensions():
    with pytest.raises(ConfigError, match="must be divisible by stage1.attn_heads"):
        Stage1Config(attn_dim=130, attn_heads=4)


def test_stage1_rejects_a_reversed_beta_anneal():
    with pytest.raises(ConfigError, match="beta_end must be >= stage1.beta_start"):
        Stage1Config(beta_start=4.0, beta_end=1.0)


def test_stage1_rejects_malformed_hidden_sizes():
    with pytest.raises(ConfigError, match="must contain 2 integers"):
        Stage1Config(hidden=(128,))
    with pytest.raises(ConfigError, match=r"stage1\.hidden\[0\] must be an integer >= 1"):
        Stage1Config(hidden=(0, 128))


def test_stage2_rejects_out_of_range_probabilities():
    with pytest.raises(ConfigError, match="stage2.dropout"):
        Stage2Config(dropout=1.0)
    with pytest.raises(ConfigError, match="stage2.mask_ratio"):
        Stage2Config(mask_ratio=0.0)
    with pytest.raises(ConfigError, match="stage2.staleness_half_life_days"):
        Stage2Config(staleness_half_life_days=0.0)


def test_stage2_rejects_a_non_boolean_flag_and_bad_heads():
    with pytest.raises(ConfigError, match="use_gaussian_nll"):
        Stage2Config(use_gaussian_nll="yes")
    with pytest.raises(ConfigError, match="stage2.heads"):
        Stage2Config(d_model=250, heads=8)


def test_stage3_rejects_an_unknown_covariance_type():
    with pytest.raises(ConfigError) as excinfo:
        Stage3Config(covariance_type="diagonal")
    assert "spherical" in str(excinfo.value)
    assert excinfo.value.field == "stage3.covariance_type"


def test_stage3_rejects_inverted_thresholds():
    with pytest.raises(ConfigError, match="tau_vuln must be <= stage3.tau_baseline"):
        Stage3Config(tau_baseline=0.5, tau_vuln=0.8)
    with pytest.raises(ConfigError, match="stage3.tau_baseline"):
        Stage3Config(tau_baseline=1.2)


def test_stage3_rejects_missing_strings_and_counts():
    with pytest.raises(ConfigError, match="stage3.base_model"):
        Stage3Config(base_model="  ")
    with pytest.raises(ConfigError, match="stage3.reasoning_levels"):
        Stage3Config(reasoning_levels=0)
    with pytest.raises(ConfigError, match="stage3.n_clusters"):
        Stage3Config(n_clusters=-1)


def test_training_rejects_out_of_range_hyperparameters():
    with pytest.raises(ConfigError, match="training.batch_size"):
        TrainingConfig(batch_size=0)
    with pytest.raises(ConfigError, match="training.lr"):
        TrainingConfig(lr=0.0)
    with pytest.raises(ConfigError, match="training.lr"):
        TrainingConfig(lr=1.0)
    with pytest.raises(ConfigError, match="training.weight_decay"):
        TrainingConfig(weight_decay=-0.01)
    with pytest.raises(ConfigError, match="training.seeds"):
        TrainingConfig(seeds=0)
    with pytest.raises(ConfigError, match="training.early_stop_patience"):
        TrainingConfig(early_stop_patience=-1)


def test_training_validates_the_loss_weights():
    with pytest.raises(ConfigError, match="must contain 3 numbers"):
        TrainingConfig(loss_weights=(0.5, 0.5))
    with pytest.raises(ConfigError, match="non-negative"):
        TrainingConfig(loss_weights=(-1.0, 1.0, 1.0))
    with pytest.raises(ConfigError, match="positive total"):
        TrainingConfig(loss_weights=(0.0, 0.0, 0.0))


def test_training_rejects_an_anneal_longer_than_the_run():
    with pytest.raises(ConfigError, match="stage1_beta_anneal_epochs"):
        TrainingConfig(stage1_epochs=10, stage1_beta_anneal_epochs=50)


def test_training_validates_the_device_string():
    assert TrainingConfig(device="cuda:1").device == "cuda:1"
    with pytest.raises(ConfigError, match="training.device"):
        TrainingConfig(device="gpu")


def test_metrics_rejects_out_of_range_settings():
    with pytest.raises(ConfigError, match="metrics.ece_bins"):
        MetricsConfig(ece_bins=1)
    with pytest.raises(ConfigError, match="metrics.ci_level"):
        MetricsConfig(ci_level=1.0)
    with pytest.raises(ConfigError, match="metrics.alpha_adjusted"):
        MetricsConfig(alpha_adjusted=0.0)
    with pytest.raises(ConfigError, match="metrics.bootstrap_n"):
        MetricsConfig(bootstrap_n=0)
    with pytest.raises(ConfigError, match="metrics.retention_threshold"):
        MetricsConfig(retention_threshold=1.5)
    with pytest.raises(ConfigError, match="metrics.deepeval_bertscore_model"):
        MetricsConfig(deepeval_bertscore_model="")


# --------------------------------------------------------------------------
# Aggregated reporting, derivation and loading
# --------------------------------------------------------------------------


def test_all_problems_are_reported_in_one_error():
    with pytest.raises(ConfigError) as excinfo:
        Config(city="boston", delta_m=-1, split_fractions=(0.5, 0.5, 0.5))
    error = excinfo.value
    assert len(error.problems) == 3
    message = str(error)
    for field in ("city", "delta_m", "split_fractions"):
        assert field in message
    assert message.startswith("invalid Config:")


def test_validate_config_rejects_non_config_objects():
    with pytest.raises(ConfigError, match="expected a Config instance"):
        validate_config({"city": "nyc"})


def test_replace_validates_and_preserves_the_original():
    base = Config()
    other = base.replace(city="paris")
    assert other.city == "paris"
    assert base.city == "nyc"
    with pytest.raises(ConfigError, match="city"):
        base.replace(city="boston")
    with pytest.raises(ConfigError, match="unknown Config field"):
        base.replace(colour="red")


def test_from_mapping_accepts_lists_and_ignores_missing_keys():
    config = Config.from_mapping(
        {"split_fractions": [0.6, 0.2, 0.2], "training": {"loss_weights": [1, 1, 1]}}
    )
    assert config.split_fractions == pytest.approx((0.6, 0.2, 0.2))
    assert config.training.loss_weights == pytest.approx((1.0, 1.0, 1.0))
    assert config.training.batch_size == TrainingConfig().batch_size
    assert config.city == "nyc"


def test_from_mapping_rejects_unknown_keys():
    with pytest.raises(ConfigError, match="unknown configuration key"):
        Config.from_mapping({"colour": "red"})
    with pytest.raises(ConfigError, match="unknown training setting"):
        Config.from_mapping({"training": {"seed": 5}})


def test_from_mapping_rejects_ill_typed_values():
    with pytest.raises(ConfigError, match="superblock_cells must be an integer"):
        Config.from_mapping({"superblock_cells": "5"})
    with pytest.raises(ConfigError, match="partition_seed must be an integer"):
        Config.from_mapping({"partition_seed": 1.5})
    with pytest.raises(ConfigError, match="data_dir must be a string"):
        Config.from_mapping({"data_dir": 7})
    with pytest.raises(ConfigError, match="must be a mapping"):
        Config.from_mapping({"training": 5})
    with pytest.raises(ConfigError, match="configuration must be a mapping"):
        Config.from_mapping([("city", "nyc")])


def test_from_mapping_accepts_whole_float_seeds():
    config = Config.from_mapping({"partition_seed": 7.0})
    assert config.partition_seed == 7
    assert isinstance(config.partition_seed, int)


def test_load_config_without_a_file_uses_the_defaults():
    assert load_config() == CONFIG
    assert load_config(city="melbourne").city == "melbourne"


def test_load_config_reads_a_json_file(tmp_path):
    path = tmp_path / "run.json"
    path.write_text(
        json.dumps(
            {
                "city": "paris",
                "split_fractions": [0.6, 0.2, 0.2],
                "training": {"batch_size": 128},
            }
        ),
        encoding="utf-8",
    )
    config = load_config(path)
    assert config.city == "paris"
    assert config.split_fractions == pytest.approx((0.6, 0.2, 0.2))
    assert config.training.batch_size == 128
    assert config.training.lr == TrainingConfig().lr


def test_load_config_merges_section_overrides(tmp_path):
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"training": {"batch_size": 128}}), encoding="utf-8")
    config = load_config(path, training={"lr": 1e-3})
    assert config.training.batch_size == 128
    assert config.training.lr == pytest.approx(1e-3)


def test_load_config_reports_a_missing_file(tmp_path):
    with pytest.raises(ConfigError) as excinfo:
        load_config(tmp_path / "absent.json")
    assert "not found" in str(excinfo.value)
    assert excinfo.value.field == "path"


def test_load_config_reports_invalid_json(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid JSON"):
        load_config(path)


def test_load_config_rejects_a_non_object_document(tmp_path):
    path = tmp_path / "list.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ConfigError, match="must contain a JSON object"):
        load_config(path)


def test_load_config_validates_values_from_the_file(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"delta_m": -5}), encoding="utf-8")
    with pytest.raises(ConfigError, match="delta_m"):
        load_config(path)


# --------------------------------------------------------------------------
# Error types
# --------------------------------------------------------------------------


def test_error_hierarchy_and_context_formatting():
    error = VerdiError("boom", context={"field": "delta_m"})
    assert isinstance(error, Exception)
    assert isinstance(ConfigError("x"), VerdiError)
    assert str(error) == "boom (field='delta_m')"
    assert str(VerdiError("plain")) == "plain"
    single = ConfigError("too small", field="delta_m", value=-1)
    assert "too small" in str(single)
    assert "delta_m" in str(single)


def test_config_error_from_problems_lists_each_problem():
    error = ConfigError.from_problems(["first bad", "second bad"], header="invalid Config")
    assert error.problems == ("first bad", "second bad")
    assert "invalid Config:" in str(error)
    assert "  - first bad" in str(error)
    assert "  - second bad" in str(error)
    with pytest.raises(ValueError):
        ConfigError.from_problems([])


# --------------------------------------------------------------------------
# Partition helpers reject bad splits before assigning blocks
# --------------------------------------------------------------------------


class _StubGrid:
    """Minimal grid stand-in so the partition checks need no numeric stack."""

    def centres(self):
        return [(f"{i}_{j}", 0.0, 0.0) for i in range(10) for j in range(10)]


def test_partition_validates_its_split_arguments():
    partition = pytest.importorskip("verdi.data.partition")
    with pytest.raises(ConfigError, match="split_fractions"):
        partition.assign_blocks(_StubGrid(), fractions=(0.5, 0.5, 0.5))
    with pytest.raises(ConfigError, match="seed"):
        partition.assign_blocks(_StubGrid(), seed=-1)
    with pytest.raises(ConfigError, match="block_cells"):
        partition.superblock_index(_StubGrid(), block_cells=0)
