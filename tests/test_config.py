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
    validate_config,
    validate_fraction,
    validate_path,
    validate_seed,
    validate_split_fractions,
)
from verdi.errors import ConfigError, VerdiError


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
