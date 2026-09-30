"""Shared validation primitives for configuration and every VERDI subpackage.

The package keeps one set of checks for types, finite real numbers, integer and
real ranges, fractions, choices, names, paths, tuples and missing keys. Checks
return the normalised value on success and raise an error derived from
:class:`verdi.errors.VerdiError` on failure; the ``error`` keyword selects the
concrete class (for example :class:`~verdi.errors.ConfigError` for a setting or
:class:`~verdi.errors.DataError` for a table field) while the message, the
structured ``context`` and the offending ``field`` stay consistent everywhere.

All helpers are deliberately free of third-party dependencies: ``verdi.config``
and ``verdi.validation`` can validate a run in a standard-library-only
environment. Bare strings and bytes are never iterated as sequences, booleans
are never accepted as numbers, and NaN/infinity are rejected wherever a finite
value is expected.

==========================  ===============================================
Helper                      Contract
==========================  ===============================================
:func:`require_type`        exact ``isinstance`` guard with a named expected type
:func:`require_mapping`     mapped container with string keys when requested
:func:`require_iterable`    sequence-like iterable, excluding str/bytes/mappings
:func:`validate_bool`       ``True`` or ``False`` (bool is not an int)
:func:`validate_int`        integer within inclusive optional bounds
:func:`validate_real`       finite real in an optional open/closed interval
:func:`validate_fraction`   finite real in an optional proportion interval
:func:`validate_nonempty_str`  string with non-whitespace content
:func:`validate_choice`     member of an explicit set of options
:func:`validate_path`       ``str``/``os.PathLike`` without NUL bytes
:func:`validate_device`     ``cpu``, ``cuda``, ``cuda:<index>`` or ``mps``
:func:`validate_int_tuple`  fixed-length tuple of bounded integers
:func:`validate_real_tuple` fixed-length tuple of finite reals
:func:`validate_split_fractions`  three positive fractions summing to one
:func:`require_key`         mapping lookup with an actionable missing-key error
:func:`interval_text`       formatting of an open/closed numeric interval
==========================  ===============================================
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable, Iterable, Mapping
from typing import Dict, Optional, Tuple, Type, TypeVar, Union

from .errors import ConfigError, VerdiError

__all__ = [
    "ErrorFactory",
    "interval_text",
    "require_iterable",
    "require_key",
    "require_mapping",
    "require_type",
    "validate_bool",
    "validate_choice",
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

T = TypeVar("T")

#: Callable error constructors accepted by the ``error`` keyword.
ErrorFactory = Union[Type[VerdiError], Callable[..., VerdiError]]


def _type_name(value: object) -> str:
    return type(value).__name__


def _is_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def raise_error(
    error: ErrorFactory,
    message: str,
    *,
    field: str,
    value: object,
    **extra: object,
) -> VerdiError:
    """Construct ``error(message, field=field, value=value, **extra)``.

    Centralises the field/value context attached to validation failures so that
    every subclass of :class:`~verdi.errors.VerdiError` reports the same keys.
    """
    return error(message, field=field, value=value, **extra)  # type: ignore[call-arg]


def interval_text(
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    *,
    min_inclusive: bool = True,
    max_inclusive: bool = True,
) -> str:
    """Format an interval such as ``"[0, 1)"`` or ``"(0, inf)"``."""
    low = "[" if min_inclusive else "("
    high = "]" if max_inclusive else ")"
    left = f"{minimum:g}" if minimum is not None else "-inf"
    right = f"{maximum:g}" if maximum is not None else "inf"
    return f"{low}{left}, {right}{high}"


def require_type(
    value: object,
    expected: Union[Type[T], Tuple[Type[T], ...]],
    *,
    name: str,
    error: ErrorFactory = ConfigError,
    **extra: object,
) -> T:
    """Return ``value`` if it is an instance of ``expected``."""
    if not isinstance(value, expected):
        if isinstance(expected, tuple):
            options = ", ".join(item.__name__ for item in expected)
        else:
            options = expected.__name__
        raise_error(
            error,
            f"{name} must be a {options}, got {value!r} ({_type_name(value)})",
            field=name,
            value=value,
            **extra,
        )
    return value  # type: ignore[return-value]


def require_mapping(
    value: object,
    *,
    name: str,
    string_keys: bool = False,
    error: ErrorFactory = ConfigError,
    **extra: object,
) -> Mapping[object, object]:
    """Return ``value`` if it is a mapping, optionally with string keys."""
    if not isinstance(value, Mapping):
        raise_error(
            error,
            f"{name} must be a mapping, got {_type_name(value)}",
            field=name,
            value=value,
            **extra,
        )
    if string_keys:
        bad = [key for key in value if not isinstance(key, str)]
        if bad:
            raise_error(
                error,
                f"{name} keys must be strings, got {bad[0]!r} "
                f"({_type_name(bad[0])})",
                field=name,
                value=value,
                **extra,
            )
    return value


def require_iterable(
    value: object,
    *,
    name: str,
    kind: str = "sequence",
    error: ErrorFactory = ConfigError,
    **extra: object,
) -> Iterable[object]:
    """Return ``value`` as an iterable, rejecting scalars, text and mappings."""
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise_error(
            error,
            f"{name} must be a {kind}, got {value!r} ({_type_name(value)})",
            field=name,
            value=value,
            **extra,
        )
    return value


def validate_bool(
    value: object,
    *,
    name: str,
    error: ErrorFactory = ConfigError,
    **extra: object,
) -> bool:
    """Return ``value`` if it is a boolean, else raise ``error``."""
    if not isinstance(value, bool):
        raise_error(
            error,
            f"{name} must be True or False, got {value!r} ({_type_name(value)})",
            field=name,
            value=value,
            **extra,
        )
    return value


def validate_int(
    value: object,
    *,
    name: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
    error: ErrorFactory = ConfigError,
    **extra: object,
) -> int:
    """Return ``value`` as an ``int`` inside inclusive optional bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise_error(
            error,
            f"{name} must be an integer, got {value!r} ({_type_name(value)})",
            field=name,
            value=value,
            **extra,
        )
    if minimum is not None and value < minimum:
        raise_error(
            error,
            f"{name} must be an integer >= {minimum}, got {value}",
            field=name,
            value=value,
            **extra,
        )
    if maximum is not None and value > maximum:
        raise_error(
            error,
            f"{name} must be an integer <= {maximum}, got {value}",
            field=name,
            value=value,
            **extra,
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
    error: ErrorFactory = ConfigError,
    **extra: object,
) -> float:
    """Return ``value`` as a finite ``float`` inside the requested interval."""
    if not _is_number(value):
        raise_error(
            error,
            f"{name} must be a real number, got {value!r} ({_type_name(value)})",
            field=name,
            value=value,
            **extra,
        )
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number):
        raise_error(
            error,
            f"{name} must be a finite number, got {value!r}",
            field=name,
            value=value,
            **extra,
        )
    too_low = minimum is not None and (
        number < minimum if min_inclusive else number <= minimum
    )
    too_high = maximum is not None and (
        number > maximum if max_inclusive else number >= maximum
    )
    if too_low or too_high:
        interval = interval_text(
            minimum,
            maximum,
            min_inclusive=min_inclusive,
            max_inclusive=max_inclusive,
        )
        raise_error(
            error,
            f"{name} must lie in {interval}, got {number:g}",
            field=name,
            value=value,
            **extra,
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
    error: ErrorFactory = ConfigError,
    **extra: object,
) -> float:
    """Return ``value`` if it is a proportion inside ``(lower, upper)``."""
    return validate_real(
        value,
        name=name,
        minimum=lower,
        maximum=upper,
        min_inclusive=lower_inclusive,
        max_inclusive=upper_inclusive,
        error=error,
        **extra,
    )


def validate_nonempty_str(
    value: object,
    *,
    name: str,
    error: ErrorFactory = ConfigError,
    **extra: object,
) -> str:
    """Return ``value`` if it is a string carrying at least one character."""
    if not isinstance(value, str):
        raise_error(
            error,
            f"{name} must be a string, got {value!r} ({_type_name(value)})",
            field=name,
            value=value,
            **extra,
        )
    if not value.strip():
        raise_error(
            error,
            f"{name} must not be empty, got {value!r}",
            field=name,
            value=value,
            **extra,
        )
    return value


