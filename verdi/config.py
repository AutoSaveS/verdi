"""Parameters of the VERDI workflow, and validation of the values they hold.

Values follow Section 2 and Supplementary Sections S1, S4, S8 and S9 of the
accompanying paper. Parameters that have no fixed value in the paper are
exposed here with a default so that each run can record the setting it used.

The module-level constants are the paper defaults. :class:`Config` bundles the
settings of one run into an immutable, typed object; every field is checked
when the object is built, so a malformed setting fails here with a message
naming the field, the value and the acceptable range, rather than surfacing
later in the data or model code. Rejected values raise
:class:`verdi.errors.ConfigError`.

:data:`CONFIG_SCHEMA` and :data:`SECTION_SCHEMAS` describe every field (type,
default, accepted range and meaning) as immutable :class:`FieldSpec` records,
and :func:`describe_config` returns the same information as JSON-ready plain
data. The schema is verified against the dataclasses at import time, so the
documented defaults cannot drift from the code; the dataclasses remain the
single source of truth for validation.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

from . import validation as _validation
from .errors import ConfigError, VerdiConfigError

__all__ = [
    "CITIES",
    "CONFIG",
    "CONFIG_SCHEMA",
    "COVARIANCE_TYPES",
    "DELTA_ABLATION_M",
    "DELTA_M",
    "EXCLUDE_MIN_COMPLETENESS",
    "EXCLUDE_NDVI_IF_NO_TREES",
    "EXCLUDE_WATER_FRACTION",
    "HEALTH_GRADES",
    "LATENT_FACTORS",
    "OUTLIER_BOUNDS",
    "PRIMARY_LABEL",
    "R_A_MIN_SPECIES_N",
    "R_A_WEIGHTS",
    "R_B_CLIP",
    "R_B_CLOUD_MAX_PCT",
    "R_B_ERA5_YEARS",
    "R_B_EVENT_MIN_DAYS",
    "R_B_EVENT_PERCENTILE",
    "R_B_NDVI_FLOOR",
    "R_B_NDVI_WINDOW_DAYS",
    "R_C_APPLY_MINMAX",
    "R_C_BASELINE_STATISTIC",
    "SECTION_SCHEMAS",
    "SPLIT_FRACTIONS",
    "STUDY_AREAS",
    "SUPERBLOCK_CELLS",
    "CROSS_CITY_HOLDOUT",
    "PARTITION_SEED",
    "Config",
    "FieldSpec",
    "MetricsConfig",
    "Stage1Config",
    "Stage2Config",
    "Stage3Config",
    "TrainingConfig",
    "VerdiConfigError",
    "describe_config",
    "load_config",
    "validate_bool",
    "validate_choice",
    "validate_config",
    "validate_device",
    "validate_fraction",
    "validate_int",
    "validate_int_tuple",
    "validate_nonempty_str",
    "validate_path",
    "validate_real",
    "validate_real_tuple",
    "validate_seed",
    "validate_split_fractions",
]

# --------------------------------------------------------------------------
# Proxy labels (Section 2.3; Supplementary Section S4.3)
# --------------------------------------------------------------------------

#: R*_A composite weights P_i = 0.4 h_i + 0.4 n_i + 0.2 d_i.
R_A_WEIGHTS: Dict[str, float] = {"health": 0.4, "ndvi_pct": 0.4, "dbh_pct": 0.2}

#: Minimum number of conspecific individuals for a species to be ranked.
R_A_MIN_SPECIES_N = 500

#: Census health grades harmonised to [0, 1] (Supplementary Table S7).
#: NYC: Good/Fair/Poor. Melbourne: ULE classes. Paris: no health field.
HEALTH_GRADES: Dict[str, Dict[str, float]] = {
    "nyc": {"Good": 1.0, "Fair": 0.6, "Poor": 0.2},
    "melbourne": {">20yr": 1.0, "10-20yr": 0.6},
    # The Melbourne ULE < 10 yr class has no grade; such trees raise KeyError.
    "paris": {},  # R*_A is unavailable: no census health field.
}

#: R*_B heat-event definition and NDVI retention window.
R_B_EVENT_MIN_DAYS = 3          # >=3 consecutive days above the percentile
R_B_EVENT_PERCENTILE = 95.0     # city-specific 95th percentile of T_max
R_B_ERA5_YEARS = (2018, 2023)   # ERA5-Land record used for the events
R_B_NDVI_WINDOW_DAYS = 14       # pre/post Sentinel-2 pairs within 14 days
R_B_CLOUD_MAX_PCT = 10.0        # cloud < 10 %
R_B_NDVI_FLOOR = 0.2            # denominator floor in Eq. S17
R_B_CLIP = (0.0, 1.0)           # "clipped to [0, 1]"

#: R*_C species-baseline deviation (Eq. S18).
#: Statistic used for the species baseline: "median" or "mean".
R_C_BASELINE_STATISTIC = "median"
#: Apply an additional min-max rescaling to [0, 1] after the sigmoid.
R_C_APPLY_MINMAX = False

#: Label fusion (Supplementary Section S4.4, Table S11).
#: R*_C is the primary target; it is available in all three cities.
PRIMARY_LABEL = "R_C"

# --------------------------------------------------------------------------
# Study areas and grid (Section 2.2, Table 3)
# --------------------------------------------------------------------------

#: Grid cell size in metres, and the sizes used for the resolution ablation.
DELTA_M = 100
DELTA_ABLATION_M = (50, 75, 100, 150, 200)

#: Metropolitan extents (Table 3) and projected CRS.
STUDY_AREAS: Dict[str, Dict[str, object]] = {
    "nyc": {"centre": (40.71, -74.01), "koppen": "Cfa", "extent_km": (46.3, 53.1),
            "area_km2": 2458, "crs": "EPSG:32618", "summer": "Jun-Aug"},
    "paris": {"centre": (48.86, 2.35), "koppen": "Cfb", "extent_km": (54.2, 49.7),
              "area_km2": 2694, "crs": "EPSG:32631", "summer": "Jun-Aug"},
    "melbourne": {"centre": (-37.81, 144.96), "koppen": "Cfb", "extent_km": (50.2, 53.1),
                  "area_km2": 2666, "crs": "EPSG:32755", "summer": "Dec-Feb"},
}

#: Study cities, in the order they appear in Table 3.
CITIES: Tuple[str, ...] = tuple(STUDY_AREAS)

#: Cell exclusion rules (Supplementary Section S4.5).
EXCLUDE_WATER_FRACTION = 0.80          # water-body fraction > 80 %
EXCLUDE_NDVI_IF_NO_TREES = 0.15        # n_trees = 0 and NDVI < 0.15
EXCLUDE_MIN_COMPLETENESS = 0.70        # data completeness < 70 %
OUTLIER_BOUNDS = {"ndvi": (0.0, 1.0), "dbh_cm": (0.0, 200.0),
                  "building_height_m": (0.0, 300.0)}

# --------------------------------------------------------------------------
# Spatial partitioning (Section 2.2; Supplementary Section S4.5)
# --------------------------------------------------------------------------

SUPERBLOCK_CELLS = 5                  # 5Δ x 5Δ super-blocks
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)  # train / validation / test
CROSS_CITY_HOLDOUT = 0.10             # 10 % of the training partition
#: Seed of the block assignment, fixed for reproducible splits.
PARTITION_SEED = 20260101

#: Names of the K = 6 latent factors.
LATENT_FACTORS = ("thermal", "water", "wind", "soil", "competition", "residual")

#: Covariance types accepted by the Stage 3 clustering step.
COVARIANCE_TYPES = ("full", "tied", "diag", "spherical")

# --------------------------------------------------------------------------
# Validators (shared implementations live in verdi.validation)
# --------------------------------------------------------------------------


def _type_name(value: object) -> str:
    return type(value).__name__


def _is_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def validate_bool(value: object, *, name: str) -> bool:
    """Return ``value`` if it is a boolean, else raise :class:`ConfigError`."""
    if not isinstance(value, bool):
        raise ConfigError(
            f"{name} must be True or False, got {value!r} ({_type_name(value)})",
            field=name,
            value=value,
        )
    return value


def validate_int(
    value: object,
    *,
    name: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> int:
    """Return ``value`` as an ``int`` inside the requested bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(
            f"{name} must be an integer, got {value!r} ({_type_name(value)})",
            field=name,
            value=value,
        )
    if minimum is not None and value < minimum:
        raise ConfigError(
            f"{name} must be an integer >= {minimum}, got {value}",
            field=name,
            value=value,
        )
    if maximum is not None and value > maximum:
        raise ConfigError(
            f"{name} must be an integer <= {maximum}, got {value}",
            field=name,
            value=value,
        )
    return value


def validate_real(
    value: object,
    *,
    name: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    min_inclusive: bool = True,
    max_inclusive: bool = True,
) -> float:
    """Return ``value`` as a finite ``float`` inside the requested interval."""
    if not _is_number(value):
        raise ConfigError(
            f"{name} must be a real number, got {value!r} ({_type_name(value)})",
            field=name,
            value=value,
        )
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number):
        raise ConfigError(
            f"{name} must be a finite number, got {value!r}",
            field=name,
            value=value,
        )
    low_open = "[" if min_inclusive else "("
    high_open = "]" if max_inclusive else ")"
    if minimum is not None and maximum is not None:
        interval = f"{low_open}{minimum:g}, {maximum:g}{high_open}"
    elif minimum is not None:
        interval = f"{low_open}{minimum:g}, inf)"
    elif maximum is not None:
        interval = f"(-inf, {maximum:g}{high_open}"
    else:
        interval = "(-inf, inf)"
    too_low = minimum is not None and (
        number < minimum if min_inclusive else number <= minimum
    )
    too_high = maximum is not None and (
        number > maximum if max_inclusive else number >= maximum
    )
    if too_low or too_high:
        raise ConfigError(
            f"{name} must lie in {interval}, got {number:g}",
            field=name,
            value=value,
        )
    return number


def validate_fraction(
    value: object,
    *,
    name: str,
    lower: float = 0.0,
    upper: float = 1.0,
    lower_inclusive: bool = False,
    upper_inclusive: bool = False,
) -> float:
    """Return ``value`` if it is a proportion inside ``(lower, upper)``."""
    return validate_real(
        value,
        name=name,
        minimum=lower,
        maximum=upper,
        min_inclusive=lower_inclusive,
        max_inclusive=upper_inclusive,
    )


def validate_nonempty_str(value: object, *, name: str) -> str:
    """Return ``value`` if it is a string carrying at least one character."""
    if not isinstance(value, str):
        raise ConfigError(
            f"{name} must be a string, got {value!r} ({_type_name(value)})",
            field=name,
            value=value,
        )
    if not value.strip():
        raise ConfigError(
            f"{name} must not be empty, got {value!r}",
            field=name,
            value=value,
        )
    return value


def validate_choice(value: object, *, name: str, choices: Iterable[str]) -> str:
    """Return ``value`` if it is one of ``choices``."""
    options = tuple(choices)
    if not isinstance(value, str) or value not in options:
        listed = ", ".join(repr(option) for option in options)
        raise ConfigError(
            f"{name} must be one of {listed}, got {value!r}",
            field=name,
            value=value,
        )
    return value


def validate_path(value: object, *, name: str) -> str:
    """Return ``value`` as a non-empty filesystem path string.

    The check is deliberately free of filesystem access: it accepts ``str``
    and ``os.PathLike`` objects, and rejects empty strings, whitespace-only
    values and paths containing NUL bytes. Whether the directory exists is a
    property of the machine, not of the configuration.
    """
    try:
        text = os.fspath(value)  # type: ignore[arg-type]
    except TypeError:
        raise ConfigError(
            f"{name} must be a filesystem path (str or os.PathLike), "
            f"got {value!r} ({_type_name(value)})",
            field=name,
            value=value,
        ) from None
    if isinstance(text, bytes):
        text = os.fsdecode(text)
    if not text.strip():
        raise ConfigError(
            f"{name} must be a non-empty path, got {value!r}",
            field=name,
            value=value,
        )
    if "\x00" in text:
        raise ConfigError(
            f"{name} must not contain NUL characters, got {value!r}",
            field=name,
            value=value,
        )
    return text


def validate_seed(value: object, *, name: str = "seed") -> int:
    """Return ``value`` if it is a non-negative integer seed."""
    return validate_int(value, name=name, minimum=0, maximum=2 ** 63 - 1)


def validate_device(value: object, *, name: str = "device") -> str:
    """Return ``value`` if it names a supported torch device string."""
    text = validate_nonempty_str(value, name=name)
    if not re.fullmatch(r"(cpu|cuda(:\d+)?|mps)", text):
        raise ConfigError(
            f"{name} must be 'cpu', 'cuda', 'cuda:<index>' or 'mps', got {text!r}",
            field=name,
            value=value,
        )
    return text


def validate_int_tuple(
    value: object,
    *,
    name: str,
    length: Optional[int] = None,
    minimum: Optional[int] = None,
) -> Tuple[int, ...]:
    """Return ``value`` as a tuple of integers, optionally of fixed length."""
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise ConfigError(
            f"{name} must be a sequence of integers, got {value!r}",
            field=name,
            value=value,
        )
    items = tuple(value)
    if length is not None and len(items) != length:
        raise ConfigError(
            f"{name} must contain {length} integers, got {len(items)}: {items!r}",
            field=name,
            value=value,
        )
    return tuple(
        validate_int(item, name=f"{name}[{index}]", minimum=minimum)
        for index, item in enumerate(items)
    )


def validate_real_tuple(
    value: object,
    *,
    name: str,
    length: Optional[int] = None,
) -> Tuple[float, ...]:
    """Return ``value`` as a tuple of real numbers, optionally of fixed length."""
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise ConfigError(
            f"{name} must be a sequence of numbers, got {value!r}",
            field=name,
            value=value,
        )
    items = tuple(value)
    if length is not None and len(items) != length:
        raise ConfigError(
            f"{name} must contain {length} numbers, got {len(items)}: {items!r}",
            field=name,
            value=value,
        )
    return tuple(
        validate_real(item, name=f"{name}[{index}]")
        for index, item in enumerate(items)
    )


def validate_split_fractions(
    fractions: object,
    *,
    name: str = "split_fractions",
    expected_len: int = 3,
    tol: float = 1e-6,
) -> Tuple[float, ...]:
    """Return the train/validation/test fractions if they are a valid split."""
    if isinstance(fractions, (str, bytes, Mapping)) or not isinstance(
        fractions, Iterable
    ):
        raise ConfigError(
            f"{name} must be a sequence of {expected_len} fractions, got {fractions!r}",
            field=name,
            value=fractions,
        )
    parts = tuple(fractions)
    if len(parts) != expected_len:
        raise ConfigError(
            f"{name} must have {expected_len} entries (train, validation, test), "
            f"got {len(parts)}: {parts!r}",
            field=name,
            value=fractions,
        )
    values = tuple(
        validate_fraction(part, name=f"{name}[{index}]")
        for index, part in enumerate(parts)
    )
    total = math.fsum(values)
    # Rounding guard so that e.g. (0.7, 0.15, 0.15) is accepted.
    if abs(total - 1.0) > tol:
        listed = ", ".join(f"{value:g}" for value in values)
        raise ConfigError(
            f"{name} must sum to 1.0, got {total:g} from ({listed})",
            field=name,
            value=values,
        )
    return values


# --------------------------------------------------------------------------
# Internal helpers for field groups
# --------------------------------------------------------------------------


def _apply_checks(
    obj: object,
    checks: Mapping[str, Callable[[Any], Any]],
    *,
    header: str,
) -> None:
    """Run every check over ``obj``; normalise the fields or raise once.

    Checks are callables taking ``obj`` and returning the normalised value of
    the field they key on (a check may key on a synthetic name when it only
    compares two fields). Every problem is collected first, so a single pass
    reports all invalid settings; when only one check fails, its own
    :class:`ConfigError` is re-raised so the field and value survive. Valid
    fields are written back through ``object.__setattr__`` so that e.g. a list
    becomes the documented tuple.
    """
    problems: List[str] = []
    failures: List[ConfigError] = []
    normalised: Dict[str, object] = {}
    for key, check in checks.items():
        try:
            normalised[key] = check(obj)
        except ConfigError as exc:
            problems.append(str(exc))
            failures.append(exc)
    if failures:
        if len(failures) == 1:
            # A lone problem keeps its field and value, so callers can point
            # straight at the offending setting.
            raise failures[0]
        raise ConfigError.from_problems(problems, header=f"invalid {header}")
    names = {f.name for f in dataclasses.fields(obj)}  # type: ignore[arg-type]
    for key, value in normalised.items():
        if key in names and getattr(obj, key) != value:
            object.__setattr__(obj, key, value)


def _validate_head_divisibility(
    dim: object,
    heads: object,
    *,
    dim_name: str,
    head_name: str,
) -> int:
    """Return ``dim`` if ``dim`` is divisible by ``heads``."""
    dim_value = validate_int(dim, name=dim_name, minimum=1)
    heads_value = validate_int(heads, name=head_name, minimum=1)
    if dim_value % heads_value != 0:
        raise ConfigError(
            f"{dim_name} ({dim_value}) must be divisible by {head_name} "
            f"({heads_value})",
            field=dim_name,
            value=dim,
        )
    return dim_value


def _validate_section(value: object, klass: type, *, name: str) -> object:
    """Return ``value`` if it is a valid ``klass`` instance.

    The section's own checks are re-run, so a section that was mutated after
    construction (for example through ``object.__setattr__``) is rejected by
    :func:`validate_config` instead of slipping through on its type alone.
    """
    if not isinstance(value, klass):
        raise ConfigError(
            f"{name} must be a {klass.__name__}, got {_type_name(value)}",
            field=name,
            value=value,
        )
    checks = _SECTION_CHECKS.get(name)
    if checks is not None:
        _apply_checks(value, checks, header=klass.__name__)
    return value


# --------------------------------------------------------------------------
# Model (Section 2.4; Supplementary Section S8, Table S23)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Stage1Config:
    """Stage 1, Spatial World Model (Section 2.4.1; Supplementary Table S23)."""
    hidden: Tuple[int, int] = (128, 128)     # d -> 128 -> 128, LayerNorm, ReLU
    attn_layers: int = 2                     # "2 layers, 4 heads, d_model=128"
    attn_heads: int = 4
    attn_dim: int = 128
    latent_dim: int = 6                      # K = 6 named factors
    decoder_hidden: Tuple[int, int] = (128, 256)
    head_hidden: Tuple[int, int] = (64, 32)  # H_psi: K -> 64 -> 32 -> 1
    beta_start: float = 1.0                  # beta-anneal 1 -> 4
    beta_end: float = 4.0
    lambda_tc: float = 1.0                   # "TC lambda = 1"
    lambda_align: float = 0.5                # "weak sup. lambda_a = 0.5"
    #: Weight of the resilience-prediction term of L_S1.
    lambda_resilience: float = 1.0

    def __post_init__(self) -> None:
        _apply_checks(self, _STAGE1_CHECKS, header="Stage1Config")


@dataclass(frozen=True)
class Stage2Config:
    """Stage 2, Masked Sensor Transformer (Section 2.4.2; Supplementary Table S23)."""
    d_model: int = 256                       # modality projection -> d = 256
    layers: int = 6                          # "6 layers, 8 heads, FFN 1024"
    heads: int = 8
    ffn_dim: int = 1024
    dropout: float = 0.1
    mask_ratio: float = 0.4                  # |M_mask| = floor(0.4 N_i)
    query_tokens: int = 3                    # q_V, q_E, q_R
    #: Number of Fourier-feature bands and staleness half-life in days.
    fourier_bands: int = 8
    staleness_half_life_days: float = 5.0
    #: Train the predicted sigma with a Gaussian negative log-likelihood on
    #: the reconstructed state, V_i ~ N(mu_V, sigma_V).
    use_gaussian_nll: bool = True

    def __post_init__(self) -> None:
        _apply_checks(self, _STAGE2_CHECKS, header="Stage2Config")


@dataclass(frozen=True)
class Stage3Config:
    """Stage 3, diagnostic reasoning (Section 2.4.3; Supplementary Table S23)."""
    n_clusters: int = 0                      # 0 = select C by BIC
    covariance_type: str = "full"
    #: Healthy-baseline threshold tau and vulnerability threshold tau_vuln.
    tau_baseline: float = 0.5
    tau_vuln: float = 0.4
    reasoning_levels: int = 3                # r1, r2, r3
    #: Fine-tuning configuration of the Stage 3 language model.
    base_model: str = "LLaMA-3-8B"
    lora_rank: int = 16                      # r = 16, alpha = 32
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    quantization: str = "4-bit GPTQ (~6 GB VRAM)"

    def __post_init__(self) -> None:
        _apply_checks(self, _STAGE3_CHECKS, header="Stage3Config")


@dataclass(frozen=True)
class TrainingConfig:
    """Training settings (Section 2.5; Supplementary Table S24)."""
    stage1_epochs: int = 150
    stage1_beta_anneal_epochs: int = 50
    stage2_pretrain_epochs: int = 100
    stage2_finetune_epochs: int = 50
    stage3_epochs: int = 3
    batch_size: int = 256
    lr: float = 1e-4                         # AdamW, lr = 1e-4
    weight_decay: float = 1e-2
    early_stop_patience: int = 20
    seeds: int = 5                           # five random seeds
    loss_weights: Tuple[float, float, float] = (0.4, 0.4, 0.2)  # lambda1..3
    #: Weights of the consistency term (eta) and of the latent term of L_S2.
    lambda_consistency: float = 1e-5
    lambda_latent: float = 1.0
    device: str = "cpu"

    def __post_init__(self) -> None:
        _apply_checks(self, _TRAINING_CHECKS, header="TrainingConfig")


@dataclass(frozen=True)
class MetricsConfig:
    """Evaluation settings (Tables 5-9; Supplementary Sections S6.2 and S9)."""
    ece_bins: int = 10                       # equal-width bins for ECE
    ece_threshold: float = 0.10              # ECE < 0.10, per city under P3 (Supplementary Section S6.2)
    bootstrap_n: int = 10_000                # paired bootstrap resamples
    alpha_adjusted: float = 0.0033           # Bonferroni-adjusted alpha
    ci_level: float = 0.95
    retention_threshold: float = 0.80        # C2 >= 80 %
    c3_gap_threshold: float = 0.05           # Delta R^2 < 5 %
    deepeval_bertscore_model: str = "deberta-xlarge-mnli"

    def __post_init__(self) -> None:
        _apply_checks(self, _METRICS_CHECKS, header="MetricsConfig")


# --------------------------------------------------------------------------
# Field checks for the sections above
# --------------------------------------------------------------------------


def _validate_latent_dim(value: object) -> int:
    dim = validate_int(value, name="stage1.latent_dim", minimum=1)
    expected = len(LATENT_FACTORS)
    if dim != expected:
        raise ConfigError(
            f"stage1.latent_dim must equal the number of named latent factors "
            f"({expected}: {', '.join(LATENT_FACTORS)}), got {dim}",
            field="stage1.latent_dim",
            value=value,
        )
    return dim


def _validate_beta_order(start: object, end: object) -> float:
    value = validate_real(end, name="stage1.beta_end", minimum=0.0)
    try:
        start_value = validate_real(start, name="stage1.beta_start", minimum=0.0)
    except ConfigError:
        return value  # the beta_start check reports its own problem
    if value < start_value:
        raise ConfigError(
            f"stage1.beta_end must be >= stage1.beta_start, got beta_end="
            f"{value:g} < beta_start={start_value:g}",
            field="stage1.beta_end",
            value=end,
        )
    return value


def _validate_tau_order(baseline: object, vuln: object) -> float:
    value = validate_fraction(vuln, name="stage3.tau_vuln")
    try:
        baseline_value = validate_fraction(baseline, name="stage3.tau_baseline")
    except ConfigError:
        return value
    if value > baseline_value:
        raise ConfigError(
            f"stage3.tau_vuln must be <= stage3.tau_baseline, got tau_vuln="
            f"{value:g} > tau_baseline={baseline_value:g}",
            field="stage3.tau_vuln",
            value=vuln,
        )
    return value


def _validate_anneal_epochs(anneal: object, total: object) -> int:
    value = validate_int(anneal, name="training.stage1_beta_anneal_epochs", minimum=1)
    try:
        total_value = validate_int(total, name="training.stage1_epochs", minimum=1)
    except ConfigError:
        return value
    if value > total_value:
        raise ConfigError(
            f"training.stage1_beta_anneal_epochs ({value}) must not exceed "
            f"training.stage1_epochs ({total_value})",
            field="training.stage1_beta_anneal_epochs",
            value=anneal,
        )
    return value


def _validate_loss_weights(value: object) -> Tuple[float, ...]:
    weights = validate_real_tuple(value, name="training.loss_weights", length=3)
    if any(weight < 0.0 for weight in weights):
        raise ConfigError(
            f"training.loss_weights entries must be non-negative, got {weights!r}",
            field="training.loss_weights",
            value=value,
        )
    if math.fsum(weights) <= 0.0:
        raise ConfigError(
            f"training.loss_weights must sum to a positive total, got {weights!r}",
            field="training.loss_weights",
            value=value,
        )
    return weights


_STAGE1_CHECKS: Dict[str, Callable[[Stage1Config], Any]] = {
    "hidden": lambda c: validate_int_tuple(
        c.hidden, name="stage1.hidden", length=2, minimum=1
    ),
    "attn_layers": lambda c: validate_int(
        c.attn_layers, name="stage1.attn_layers", minimum=1
    ),
    "attn_heads": lambda c: validate_int(
        c.attn_heads, name="stage1.attn_heads", minimum=1
    ),
    "attn_dim": lambda c: _validate_head_divisibility(
        c.attn_dim, c.attn_heads, dim_name="stage1.attn_dim", head_name="stage1.attn_heads"
    ),
    "latent_dim": lambda c: _validate_latent_dim(c.latent_dim),
    "decoder_hidden": lambda c: validate_int_tuple(
        c.decoder_hidden, name="stage1.decoder_hidden", length=2, minimum=1
    ),
    "head_hidden": lambda c: validate_int_tuple(
        c.head_hidden, name="stage1.head_hidden", length=2, minimum=1
    ),
    "beta_start": lambda c: validate_real(
        c.beta_start, name="stage1.beta_start", minimum=0.0
    ),
    "beta_end": lambda c: _validate_beta_order(c.beta_start, c.beta_end),
    "lambda_tc": lambda c: validate_real(
        c.lambda_tc, name="stage1.lambda_tc", minimum=0.0
    ),
    "lambda_align": lambda c: validate_real(
        c.lambda_align, name="stage1.lambda_align", minimum=0.0
    ),
    "lambda_resilience": lambda c: validate_real(
        c.lambda_resilience, name="stage1.lambda_resilience", minimum=0.0
    ),
}

_STAGE2_CHECKS: Dict[str, Callable[[Stage2Config], Any]] = {
    "d_model": lambda c: _validate_head_divisibility(
        c.d_model, c.heads, dim_name="stage2.d_model", head_name="stage2.heads"
    ),
    "layers": lambda c: validate_int(c.layers, name="stage2.layers", minimum=1),
    "heads": lambda c: validate_int(c.heads, name="stage2.heads", minimum=1),
    "ffn_dim": lambda c: validate_int(c.ffn_dim, name="stage2.ffn_dim", minimum=1),
    "dropout": lambda c: validate_fraction(
        c.dropout, name="stage2.dropout", lower=0.0, lower_inclusive=True
    ),
    "mask_ratio": lambda c: validate_fraction(c.mask_ratio, name="stage2.mask_ratio"),
    "query_tokens": lambda c: validate_int(
        c.query_tokens, name="stage2.query_tokens", minimum=1
    ),
    "fourier_bands": lambda c: validate_int(
        c.fourier_bands, name="stage2.fourier_bands", minimum=1
    ),
    "staleness_half_life_days": lambda c: validate_real(
        c.staleness_half_life_days,
        name="stage2.staleness_half_life_days",
        minimum=0.0,
        min_inclusive=False,
    ),
    "use_gaussian_nll": lambda c: validate_bool(
        c.use_gaussian_nll, name="stage2.use_gaussian_nll"
    ),
}

_STAGE3_CHECKS: Dict[str, Callable[[Stage3Config], Any]] = {
    "n_clusters": lambda c: validate_int(c.n_clusters, name="stage3.n_clusters", minimum=0),
    "covariance_type": lambda c: validate_choice(
        c.covariance_type, name="stage3.covariance_type", choices=COVARIANCE_TYPES
    ),
    "tau_baseline": lambda c: validate_fraction(c.tau_baseline, name="stage3.tau_baseline"),
    "tau_vuln": lambda c: _validate_tau_order(c.tau_baseline, c.tau_vuln),
    "reasoning_levels": lambda c: validate_int(
        c.reasoning_levels, name="stage3.reasoning_levels", minimum=1
    ),
    "base_model": lambda c: validate_nonempty_str(c.base_model, name="stage3.base_model"),
    "lora_rank": lambda c: validate_int(c.lora_rank, name="stage3.lora_rank", minimum=1),
    "lora_alpha": lambda c: validate_int(c.lora_alpha, name="stage3.lora_alpha", minimum=1),
    "lora_dropout": lambda c: validate_fraction(
        c.lora_dropout, name="stage3.lora_dropout", lower=0.0, lower_inclusive=True
    ),
    "quantization": lambda c: validate_nonempty_str(
        c.quantization, name="stage3.quantization"
    ),
}

_TRAINING_CHECKS: Dict[str, Callable[[TrainingConfig], Any]] = {
    "stage1_epochs": lambda c: validate_int(
        c.stage1_epochs, name="training.stage1_epochs", minimum=1
    ),
    "stage1_beta_anneal_epochs": lambda c: _validate_anneal_epochs(
        c.stage1_beta_anneal_epochs, c.stage1_epochs
    ),
    "stage2_pretrain_epochs": lambda c: validate_int(
        c.stage2_pretrain_epochs, name="training.stage2_pretrain_epochs", minimum=1
    ),
    "stage2_finetune_epochs": lambda c: validate_int(
        c.stage2_finetune_epochs, name="training.stage2_finetune_epochs", minimum=1
    ),
    "stage3_epochs": lambda c: validate_int(
        c.stage3_epochs, name="training.stage3_epochs", minimum=1
    ),
    "batch_size": lambda c: validate_int(c.batch_size, name="training.batch_size", minimum=1),
    "lr": lambda c: validate_fraction(c.lr, name="training.lr"),
    "weight_decay": lambda c: validate_real(
        c.weight_decay, name="training.weight_decay", minimum=0.0
    ),
    "early_stop_patience": lambda c: validate_int(
        c.early_stop_patience, name="training.early_stop_patience", minimum=0
    ),
    "seeds": lambda c: validate_int(c.seeds, name="training.seeds", minimum=1),
    "loss_weights": lambda c: _validate_loss_weights(c.loss_weights),
    "lambda_consistency": lambda c: validate_real(
        c.lambda_consistency, name="training.lambda_consistency", minimum=0.0
    ),
    "lambda_latent": lambda c: validate_real(
        c.lambda_latent, name="training.lambda_latent", minimum=0.0
    ),
    "device": lambda c: validate_device(c.device, name="training.device"),
}

_METRICS_CHECKS: Dict[str, Callable[[MetricsConfig], Any]] = {
    "ece_bins": lambda c: validate_int(c.ece_bins, name="metrics.ece_bins", minimum=2),
    "ece_threshold": lambda c: validate_fraction(
        c.ece_threshold, name="metrics.ece_threshold", lower=0.0, lower_inclusive=True
    ),
    "bootstrap_n": lambda c: validate_int(
        c.bootstrap_n, name="metrics.bootstrap_n", minimum=1
    ),
    "alpha_adjusted": lambda c: validate_fraction(
        c.alpha_adjusted, name="metrics.alpha_adjusted"
    ),
    "ci_level": lambda c: validate_fraction(c.ci_level, name="metrics.ci_level"),
    "retention_threshold": lambda c: validate_fraction(
        c.retention_threshold,
        name="metrics.retention_threshold",
        lower=0.0,
        lower_inclusive=True,
    ),
    "c3_gap_threshold": lambda c: validate_fraction(
        c.c3_gap_threshold, name="metrics.c3_gap_threshold", lower=0.0, lower_inclusive=True
    ),
    "deepeval_bertscore_model": lambda c: validate_nonempty_str(
        c.deepeval_bertscore_model, name="metrics.deepeval_bertscore_model"
    ),
}

#: Checks of each section, keyed by its field name on :class:`Config`. They are
#: re-run by :func:`validate_config` so a section mutated after construction
#: is still caught.
_SECTION_CHECKS: Dict[str, Mapping[str, Callable[[Any], Any]]] = {
    "stage1": _STAGE1_CHECKS,
    "stage2": _STAGE2_CHECKS,
    "stage3": _STAGE3_CHECKS,
    "training": _TRAINING_CHECKS,
    "metrics": _METRICS_CHECKS,
}


# --------------------------------------------------------------------------
# Run configuration
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    """Everything one run needs: study area, paths, split and the sections.

    The object is immutable and validated on construction, so a script can
    pass it around without re-checking: ``Config(...)`` either returns a
    consistent configuration or raises :class:`ConfigError` listing every
    invalid setting.
    """
    #: Study city; one of :data:`CITIES`.
    city: str = "nyc"
    #: Directory holding the raw provider data.
    data_dir: str = "data"
    #: Directory the processed tables and checkpoints are written to.
    output_dir: str = "outputs"
    #: Grid cell size in metres. Typed as ``float`` so fractional metre sizes
    #: survive ``Config.from_mapping`` coercion.
    delta_m: float = float(DELTA_M)
    #: Train / validation / test fractions of the super-blocks.
    split_fractions: Tuple[float, float, float] = SPLIT_FRACTIONS
    #: Share of the training partition held out for cross-city evaluation.
    cross_city_holdout: float = CROSS_CITY_HOLDOUT
    #: Seed of the super-block assignment.
    partition_seed: int = PARTITION_SEED
    #: Side of a super-block, in cells.
    superblock_cells: int = SUPERBLOCK_CELLS
    stage1: Stage1Config = field(default_factory=Stage1Config)
    stage2: Stage2Config = field(default_factory=Stage2Config)
    stage3: Stage3Config = field(default_factory=Stage3Config)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)

    def __post_init__(self) -> None:
        _apply_checks(self, _CONFIG_CHECKS, header="Config")

    # -- serialisation -----------------------------------------------------

    def to_dict(self) -> Dict[str, object]:
        """Plain-dict view of the settings, ready to be logged as JSON."""
        return dataclasses.asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        """Serialise the settings to a JSON object string.

        The result round-trips through :meth:`from_mapping` (via
        ``json.loads``), so it can be written next to a run's outputs and
        reloaded with :func:`load_config`.
        """
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, text: Union[str, bytes, bytearray]) -> "Config":
        """Build a validated configuration from a JSON object string.

        ``text`` may be a ``str`` or UTF-8 encoded bytes (an optional
        byte-order mark is ignored). The document must be a JSON object using
        the field names of :class:`Config`, as accepted by
        :meth:`from_mapping`; malformed JSON, a non-object document or an
        unknown key raises :class:`verdi.errors.ConfigError`.
        """
        if isinstance(text, (bytes, bytearray)):
            try:
                document = text.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise ConfigError(
                    f"configuration JSON is not valid UTF-8: {exc}",
                    field="config",
                ) from exc
        elif isinstance(text, str):
            document = text
        else:
            raise ConfigError(
                f"configuration JSON must be a string, got {_type_name(text)}",
                field="config",
                value=text,
            )
        try:
            loaded = json.loads(document)
        except json.JSONDecodeError as exc:
            raise ConfigError(
                f"configuration is not valid JSON: {exc}",
                field="config",
            ) from exc
        if not isinstance(loaded, Mapping):
            raise ConfigError(
                f"configuration JSON must contain an object, got "
                f"{_type_name(loaded)}",
                field="config",
            )
        return cls.from_mapping(loaded)

    @classmethod
    def defaults(cls) -> "Config":
        """Return a fresh copy of the paper-default configuration."""
        return cls()

    # -- derivation --------------------------------------------------------

    def replace(self, **changes: object) -> "Config":
        """Return a validated copy with ``changes`` applied to top-level fields."""
        allowed = {f.name for f in dataclasses.fields(self)}
        unknown = sorted(set(changes) - allowed)
        if unknown:
            raise ConfigError(
                f"unknown Config field(s): {', '.join(unknown)}; allowed fields are "
                f"{', '.join(sorted(allowed))}",
                field=f"config.{unknown[0]}",
                value=changes[unknown[0]],
            )
        return dataclasses.replace(self, **changes)  # type: ignore[arg-type]

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> "Config":
        """Build a validated configuration from a nested mapping.

        The mapping uses the field names of :class:`Config`; a section such as
        ``"training"`` takes a nested mapping of :class:`TrainingConfig`
        fields. Missing keys keep their defaults, sequences may be given as
        lists, and unknown or ill-typed keys raise :class:`ConfigError`.
        """
        if not isinstance(data, Mapping):
            raise ConfigError(
                f"configuration must be a mapping of field names to values, "
                f"got {_type_name(data)}",
                field="config",
                value=data,
            )
        bad_keys = [key for key in data if not isinstance(key, str)]
        if bad_keys:
            raise ConfigError(
                f"configuration keys must be strings, got {bad_keys[0]!r} "
                f"({_type_name(bad_keys[0])})",
                field="config",
                value=bad_keys[0],
            )
        sections = _SECTION_TYPES
        scalars = _SCALAR_FIELDS
        unknown = sorted(set(data) - set(scalars) - set(sections))
        if unknown:
            allowed = sorted(set(scalars) | set(sections))
            raise ConfigError(
                f"unknown configuration key(s): {', '.join(unknown)}; allowed keys "
                f"are {', '.join(allowed)}",
                field=f"config.{unknown[0]}",
                value=data[unknown[0]],
            )
        defaults = cls()
        kwargs: Dict[str, object] = {}
        for key in scalars:
            if key in data:
                kwargs[key] = _coerce_value(
                    data[key], getattr(defaults, key), name=key
                )
        for name, klass in sections.items():
            if name in data:
                kwargs[name] = _build_section(klass, data[name], prefix=name)
        return cls(**kwargs)


#: Top-level scalar fields of :class:`Config`.
_SCALAR_FIELDS: Tuple[str, ...] = (
    "city",
    "data_dir",
    "output_dir",
    "delta_m",
    "split_fractions",
    "cross_city_holdout",
    "partition_seed",
    "superblock_cells",
)

#: Top-level section fields of :class:`Config`.
_SECTION_TYPES: Dict[str, type] = {
    "stage1": Stage1Config,
    "stage2": Stage2Config,
    "stage3": Stage3Config,
    "training": TrainingConfig,
    "metrics": MetricsConfig,
}

_CONFIG_CHECKS: Dict[str, Callable[[Config], Any]] = {
    "city": lambda c: validate_choice(c.city, name="city", choices=CITIES),
    "data_dir": lambda c: validate_path(c.data_dir, name="data_dir"),
    "output_dir": lambda c: validate_path(c.output_dir, name="output_dir"),
    "delta_m": lambda c: validate_real(
        c.delta_m, name="delta_m", minimum=0.0, min_inclusive=False
    ),
    "split_fractions": lambda c: validate_split_fractions(
        c.split_fractions, name="split_fractions"
    ),
    "cross_city_holdout": lambda c: validate_fraction(
        c.cross_city_holdout,
        name="cross_city_holdout",
        upper=0.5,
        upper_inclusive=True,
    ),
    "partition_seed": lambda c: validate_seed(c.partition_seed, name="partition_seed"),
    "superblock_cells": lambda c: validate_int(
        c.superblock_cells, name="superblock_cells", minimum=1
    ),
    "stage1": lambda c: _validate_section(c.stage1, Stage1Config, name="stage1"),
    "stage2": lambda c: _validate_section(c.stage2, Stage2Config, name="stage2"),
    "stage3": lambda c: _validate_section(c.stage3, Stage3Config, name="stage3"),
    "training": lambda c: _validate_section(c.training, TrainingConfig, name="training"),
    "metrics": lambda c: _validate_section(c.metrics, MetricsConfig, name="metrics"),
}


def validate_config(config: Config) -> Config:
    """Validate ``config`` and return it, so validation can be chained.

    :class:`Config` already validates on construction; this entry point exists
    for callers that receive a configuration object from elsewhere and want an
    explicit check. The nested sections are re-validated too, so a section
    mutated after construction is still caught. Every problem found is
    reported in one :class:`verdi.errors.ConfigError`.
    """
    if not isinstance(config, Config):
        raise ConfigError(
            f"expected a Config instance, got {_type_name(config)}",
            field="config",
            value=config,
        )
    _apply_checks(config, _CONFIG_CHECKS, header="Config")
    return config


# --------------------------------------------------------------------------
# Loading from a mapping or a JSON file
# --------------------------------------------------------------------------


def _coerce_value(value: object, reference: object, *, name: str) -> object:
    """Coerce ``value`` to the type of ``reference``, or raise ConfigError."""
    if isinstance(reference, bool):
        return validate_bool(value, name=name)
    if isinstance(reference, tuple):
        if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
            raise ConfigError(
                f"{name} must be a list of {len(reference)} values, got {value!r}",
                field=name,
                value=value,
            )
        items = list(value)
        if len(items) != len(reference):
            raise ConfigError(
                f"{name} must contain {len(reference)} values, got {len(items)}: {items!r}",
                field=name,
                value=value,
            )
        return tuple(
            _coerce_value(item, ref, name=f"{name}[{index}]")
            for index, (item, ref) in enumerate(zip(items, reference))
        )
    if isinstance(reference, float):
        return validate_real(value, name=name)
    if isinstance(reference, int):
        if isinstance(value, bool) or not _is_number(value):
            raise ConfigError(
                f"{name} must be an integer, got {value!r} ({_type_name(value)})",
                field=name,
                value=value,
            )
        if float(value) != int(value):  # type: ignore[arg-type]
            raise ConfigError(
                f"{name} must be an integer, got {value!r}",
                field=name,
                value=value,
            )
        return int(value)  # type: ignore[arg-type]
    if isinstance(reference, str):
        if not isinstance(value, str):
            raise ConfigError(
                f"{name} must be a string, got {value!r} ({_type_name(value)})",
                field=name,
                value=value,
            )
        return value
    return value  # validated by the section's own checks


def _build_section(klass: type, values: object, *, prefix: str) -> object:
    """Build one section dataclass from a nested mapping."""
    if not isinstance(values, Mapping):
        raise ConfigError(
            f"{prefix} must be a mapping of {klass.__name__} fields, "
            f"got {_type_name(values)}",
            field=prefix,
            value=values,
        )
    allowed = {f.name for f in dataclasses.fields(klass)}
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ConfigError(
            f"unknown {prefix} setting(s): {', '.join(unknown)}; allowed settings "
            f"are {', '.join(sorted(allowed))}",
            field=f"{prefix}.{unknown[0]}",
            value=values[unknown[0]],
        )
    defaults = klass()
    kwargs = {
        key: _coerce_value(value, getattr(defaults, key), name=f"{prefix}.{key}")
        for key, value in values.items()
    }
    return klass(**kwargs)


def _parse_env_value(raw: object, *, name: str) -> object:
    """Decode one environment value: JSON when it parses, plain text otherwise."""
    if not isinstance(raw, str):
        raise ConfigError(
            f"environment value for {name} must be a string, got "
            f"{_type_name(raw)}",
            field=name,
            value=raw,
        )
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _collect_env_overrides(env: object, *, prefix: str) -> Dict[str, object]:
    """Collect ``prefix``-tagged environment variables into a config mapping.

    ``VERDI_CITY=paris`` sets the top-level ``city`` field and
    ``VERDI_TRAINING__BATCH_SIZE=128`` sets ``training.batch_size``; the double
    underscore separates a section from its field. Values are decoded as JSON
    when they parse as JSON (numbers, booleans, lists, objects) and kept as
    plain text otherwise, so ``VERDI_CITY=paris`` and
    ``VERDI_STAGE2__USE_GAUSSIAN_NLL=false`` both behave as expected. A
    variable that does not name a field raises :class:`ConfigError`.
    """
    if not isinstance(env, Mapping):
        raise ConfigError(
            f"env must be a mapping of variable names to values, got "
            f"{_type_name(env)}",
            field="env",
            value=env,
        )
    hint = (
        f"must name a field, e.g. {prefix}CITY or "
        f"{prefix}TRAINING__BATCH_SIZE"
    )
    collected: Dict[str, object] = {}
    for raw_key in sorted(env, key=str):
        if not isinstance(raw_key, str) or not raw_key.startswith(prefix):
            continue
        suffix = raw_key[len(prefix):]
        parts = suffix.lower().split("__")
        if not suffix or len(parts) > 2 or any(not part for part in parts):
            raise ConfigError(
                f"environment variable {raw_key!r} {hint}",
                field="env",
                value=raw_key,
            )
        value = _parse_env_value(env[raw_key], name=raw_key)
        if len(parts) == 1:
            if isinstance(collected.get(parts[0]), dict):
                raise ConfigError(
                    f"environment variable {raw_key!r} conflicts with a nested "
                    f"setting of {parts[0]!r}",
                    field="env",
                    value=raw_key,
                )
            collected[parts[0]] = value
            continue
        section, field_name = parts
        nested = collected.setdefault(section, {})
        if not isinstance(nested, dict):
            raise ConfigError(
                f"environment variable {raw_key!r} conflicts with "
                f"{prefix}{section.upper()}",
                field="env",
                value=raw_key,
            )
        nested[field_name] = value
    return collected


def _merge_overrides(
    target: Dict[str, object], updates: Mapping[str, object]
) -> None:
    """Merge ``updates`` into ``target``, combining nested section mappings."""
    for key, value in updates.items():
        current = target.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            target[key] = {**current, **value}
        else:
            target[key] = value


def _normalise_required(required: object) -> Tuple[str, ...]:
    """Return ``required`` as a tuple of field names, or raise ConfigError."""
    if isinstance(required, (str, bytes)) or not isinstance(required, Iterable):
        raise ConfigError(
            "required must be a sequence of field names such as "
            f"('city', 'training.batch_size'), got {required!r}",
            field="required",
            value=required,
        )
    names: List[str] = []
    for name in required:
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(
                f"required field names must be non-empty strings, got {name!r}",
                field="required",
                value=name,
            )
        _, dot, field_name = name.partition(".")
        if dot and (not field_name or "." in field_name):
            raise ConfigError(
                f"required field {name!r} must be 'field' or 'section.field'",
                field="required",
                value=name,
            )
        names.append(name)
    return tuple(dict.fromkeys(names))


_NOT_SET = object()


def _missing_required(
    required: Iterable[str], provided: Mapping[str, object]
) -> List[str]:
    """Return the ``required`` names that ``provided`` does not set."""
    missing: List[str] = []
    for name in required:
        section, dot, field_name = name.partition(".")
        if not dot:
            if name not in provided:
                missing.append(name)
            continue
        value = provided.get(section, _NOT_SET)
        if value is _NOT_SET:
            missing.append(name)
        elif isinstance(value, Mapping) and field_name not in value:
            missing.append(name)
    return missing


def load_config(
    path: Optional[Union[str, os.PathLike]] = None,
    *,
    env: Optional[Mapping[str, str]] = None,
    env_prefix: str = "VERDI_",
    required: Iterable[str] = (),
    **overrides: object,
) -> Config:
    """Build a validated :class:`Config` from a JSON file, environment and overrides.

    Sources are applied in order, each taking precedence over the previous one:

    1. the paper defaults of :class:`Config`;
    2. ``path``, when given: a JSON object using the field names of
       :class:`Config` (lists become tuples; a UTF-8 byte-order mark is
       accepted);
    3. ``env``, when given: a mapping such as ``os.environ``. Every key that
       starts with ``env_prefix`` names a field, e.g. ``VERDI_CITY=paris`` or
       ``VERDI_TRAINING__BATCH_SIZE=128``, where a double underscore separates
       a section from its field. Values are decoded as JSON when they parse as
       JSON and kept as plain text otherwise. The environment is only read
       when ``env`` is passed, so a run stays reproducible unless a caller
       opts in;
    4. ``overrides`` keyword arguments, e.g. ``load_config(path,
       training={"lr": 1e-3})``. A nested mapping override is merged into the
       corresponding section instead of replacing it.

    ``required`` lists fields that must be set by one of the sources above,
    either as ``"city"`` or as ``"training.batch_size"``; a missing entry
    raises :class:`verdi.errors.ConfigError` naming every absent field.

    Any problem — an unreadable or non-UTF-8 file, malformed JSON, an unknown
    key or environment variable, a missing required field, an out-of-range
    value — raises :class:`verdi.errors.ConfigError`, also exported as
    :class:`verdi.errors.VerdiConfigError`.
    """
    if not isinstance(env_prefix, str) or not env_prefix.strip():
        raise ConfigError(
            f"env_prefix must be a non-empty string, got {env_prefix!r}",
            field="env_prefix",
            value=env_prefix,
        )
    required_names = _normalise_required(required)
    data: Dict[str, object] = {}
    if path is not None:
        location = validate_path(path, name="path")
        data = _read_json_mapping(location)
    if env is not None:
        _merge_overrides(data, _collect_env_overrides(env, prefix=env_prefix))
    _merge_overrides(data, overrides)
    config = Config.from_mapping(data)
    missing = _missing_required(required_names, data)
    if missing:
        raise ConfigError.from_problems(
            [
                f"{name} is required but was not set by the file, "
                "environment or overrides"
                for name in missing
            ],
            header="missing required configuration field(s)",
            field=missing[0] if len(missing) == 1 else None,
        )
    return config


def _read_json_mapping(location: str) -> Dict[str, object]:
    try:
        with open(location, "r", encoding="utf-8-sig") as handle:
            loaded = json.load(handle)
    except FileNotFoundError:
        raise ConfigError(
            f"configuration file not found: {location!r}",
            field="path",
            value=location,
        ) from None
    except UnicodeDecodeError as exc:
        raise ConfigError(
            f"configuration file {location!r} is not valid UTF-8: {exc}",
            field="path",
            value=location,
        ) from exc
    except OSError as exc:
        raise ConfigError(
            f"cannot read configuration file {location!r}: {exc}",
            field="path",
            value=location,
        ) from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"configuration file {location!r} is not valid JSON: {exc}",
            field="path",
            value=location,
        ) from exc
    if not isinstance(loaded, Mapping):
        raise ConfigError(
            f"configuration file {location!r} must contain a JSON object, "
            f"got {_type_name(loaded)}",
            field="path",
            value=location,
        )
    return dict(loaded)


#: Default configuration: the paper values, validated at import time.
CONFIG = Config()


# --------------------------------------------------------------------------
# Configuration schema (documentation and tooling)
# --------------------------------------------------------------------------


def _json_ready(value: object) -> object:
    """Convert tuples and mappings to JSON-friendly containers."""
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    return value


@dataclass(frozen=True)
class FieldSpec:
    """Immutable description of one configuration field.

    ``type`` and ``description`` are documentation; validation always stays in
    the dataclass that owns the field, so the schema cannot drift from it.
    """

    name: str
    type: str
    default: Any
    description: str = ""

    def to_dict(self) -> Dict[str, object]:
        """JSON-ready record of the field (defaults have tuples turned into lists)."""
        return {
            "name": self.name,
            "type": self.type,
            "default": _json_ready(self.default),
            "description": self.description,
        }


def _field_specs(klass: type) -> Tuple[FieldSpec, ...]:
    """Build the :class:`FieldSpec` tuple of a dataclass, in field order."""
    specs: List[FieldSpec] = []
    for item in dataclasses.fields(klass):
        if item.default is not dataclasses.MISSING:
            default: object = item.default
        elif item.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
            default = item.default_factory()
        else:
            default = None
        description = str((item.metadata or {}).get("description", ""))
        specs.append(FieldSpec(item.name, str(item.type), default, description))
    return tuple(specs)


#: Schema of the top-level :class:`Config` fields.
CONFIG_SCHEMA: Tuple[FieldSpec, ...] = _field_specs(Config)

#: Schema of each configuration section, keyed by section name.
SECTION_SCHEMAS: Dict[str, Tuple[FieldSpec, ...]] = {
    name: _field_specs(klass) for name, klass in _SECTION_TYPES.items()
}


def describe_config(config: Optional[Config] = None) -> Dict[str, object]:
    """Return the field schema together with the current values as plain data.

    ``config`` defaults to :data:`CONFIG`. Every field record carries its
    ``name``, declared ``type``, ``default``, ``description`` and current
    ``value``; tuples are converted to lists so the result is JSON-serialisable.
    """
    current = CONFIG if config is None else config
    if not isinstance(current, Config):
        raise ConfigError(
            f"describe_config expects a Config, got {_type_name(current)}",
            field="config",
            value=current,
        )
    return {
        "fields": [
            {**spec.to_dict(), "value": _json_ready(getattr(current, spec.name))}
            for spec in CONFIG_SCHEMA
        ],
        "sections": {
            name: [
                {
                    **spec.to_dict(),
                    "value": _json_ready(getattr(getattr(current, name), spec.name)),
                }
                for spec in specs
            ]
            for name, specs in SECTION_SCHEMAS.items()
        },
    }
