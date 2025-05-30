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
