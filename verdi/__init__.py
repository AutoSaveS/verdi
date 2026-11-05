"""VERDI: proxy-label construction, data processing and the three-stage model.

``labels`` and ``data`` implement the operational definitions and processing
rules of Sections 2.2-2.3 and Supplementary Section S4; ``model`` implements
the architecture of Sections 2.4-2.5 and Supplementary Sections S1 and S8.
``config`` holds the typed, validated settings of a run and its schema, and
``errors`` the exception types every module raises, each with a stable
machine-readable code.
"""

from .config import (
    CITIES,
    CONFIG,
    CONFIG_SCHEMA,
    SECTION_SCHEMAS,
    Config,
    FieldSpec,
    MetricsConfig,
    Stage1Config,
    Stage2Config,
    Stage3Config,
    TrainingConfig,
    describe_config,
    load_config,
    validate_config,
)
from .errors import (
    ERROR_CODES,
    ConfigError,
    DataError,
    LabelError,
    MetricError,
    ModelError,
    VerdiError,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # Configuration
    "CITIES",
    "CONFIG",
    "CONFIG_SCHEMA",
    "Config",
    "FieldSpec",
    "MetricsConfig",
    "SECTION_SCHEMAS",
    "Stage1Config",
    "Stage2Config",
    "Stage3Config",
    "TrainingConfig",
    "describe_config",
    "load_config",
    "validate_config",
    # Errors
    "ConfigError",
    "DataError",
    "ERROR_CODES",
    "LabelError",
    "MetricError",
    "ModelError",
    "VerdiError",
]
