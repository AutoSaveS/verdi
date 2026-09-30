"""Exception types shared by every VERDI module.

All errors raised by the package derive from :class:`VerdiError`, so calling
code can catch one base class. :class:`ConfigError` is the error produced by
``verdi.config`` when a setting is missing, malformed or inconsistent;
:class:`DataError` is raised by the data layer, :class:`LabelError` by the
proxy-label builders and their fusion strategies, :class:`ModelError` by
the model stages and loss terms when a tensor, mask or handoff breaks its
contract, and :class:`MetricError` by the evaluation metrics when an array,
probability, statistic or metric suite violates its contract. Each records the
offending field, the rejected value and every problem found in a validation
pass, so a failure points at the fix instead of surfacing later in the model
code.

Every class carries a stable machine-readable :attr:`VerdiError.code`, and
:data:`ERROR_CODES` maps each code back to its class. The codes are part of
the public API: they do not change when a message is reworded, which makes
them safe to match in logs, scripts and downstream guards. Use
:meth:`VerdiError.to_dict` to obtain a JSON-friendly record of a failure, and
:func:`error_for_code` to map a recorded code back to its class.

``VerdiConfigError`` is the public, package-prefixed name of
:class:`ConfigError`; the two names refer to the same class, so either can be
used in ``except`` clauses and ``pytest.raises`` guards.

================  =========================
Class             Code
================  =========================
``VerdiError``    ``VERDI_ERROR``
``ConfigError``   ``VERDI_CONFIG_ERROR``
``DataError``     ``VERDI_DATA_ERROR``
``LabelError``    ``VERDI_LABEL_ERROR``
``ModelError``    ``VERDI_MODEL_ERROR``
``MetricError``   ``VERDI_METRIC_ERROR``
================  ======================
"""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple, Type

__all__ = [
    "ConfigError",
    "DataError",
    "ERROR_CLASSES",
    "ERROR_CODES",
    "LabelError",
    "MetricError",
    "ModelError",
    "VerdiConfigError",
    "VerdiError",
    "error_for_code",
    "format_problems",
]


def format_problems(
    problems: Iterable[str],
    *,
    header: str,
) -> Tuple[str, Tuple[str, ...]]:
    """Return ``(message, items)`` for one validation pass.

    ``message`` is ``header`` followed by one ``"  - <problem>"`` line per
    entry. A bare string is rejected because iterating it would split the
    text into single characters; an empty iterable is rejected because an
    error without a problem has nothing to report. Both raise
    :class:`ValueError`, which signals a programming mistake rather than bad
    user input. ``header`` itself must be a non-empty string.
    """
    if not isinstance(header, str) or not header.strip():
        raise ValueError("format_problems requires a non-empty header string")
    if isinstance(problems, (str, bytes)):
        raise ValueError(
            "from_problems requires an iterable of problem strings, "
            "not a bare string"
        )
    try:
        items = tuple(str(problem) for problem in problems)
    except TypeError:
        bad_problems = ValueError(
            "from_problems requires an iterable of problem strings, "
            f"got {type(problems).__name__}"
        )
        raise bad_problems from None
    if not items:
        raise ValueError("from_problems requires at least one problem")
    listing = "\n".join(f"  - {item}" for item in items)
    return f"{header}:\n{listing}", items


class VerdiError(Exception):
    """Base class for every error raised by VERDI.

    Parameters
    ----------
    message:
        Human-readable description of what went wrong and how to fix it.
    context:
        Optional key/value pairs attached to the error. They are appended to
        the string form of the exception, so the offending field or value is
        visible in a traceback without extra formatting.

    Attributes
    ----------
    code:
        Stable machine-readable identifier, unique per concrete class and
        independent of the human-readable message.
    message:
        The human-readable description passed on construction.
    context:
        Dictionary of attached key/value pairs (empty when none were given).
    problems:
        Every problem found in one validation pass; empty unless the error
        was built with :meth:`from_problems`.
    """

    #: Stable error code; overridden by every concrete subclass.
    code: str = "VERDI_ERROR"
    #: Header used by :meth:`from_problems` when none is supplied.
    default_header: str = "invalid inputs"
    #: Class-level default so :meth:`to_dict` works on plain errors too.
    problems: Tuple[str, ...] = ()

    def __init__(
        self,
        message: str,
        *,
        context: Optional[Mapping[str, object]] = None,
    ) -> None:
        self.message = str(message)
        self.context = dict(context) if context else {}
        super().__init__(self.message)

    def __str__(self) -> str:
        if not self.context:
            return self.message
        details = ", ".join(
            f"{key}={self.context[key]!r}" for key in sorted(self.context)
        )
        return f"{self.message} ({details})"

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.message!r}, code={self.code!r})"

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-friendly record of the error.

        The result holds the class name (``type``), the stable ``code``, the
        human-readable ``message``, the structured ``context`` and the
        ``problems`` collected in a validation pass.
        """
        return {
            "type": type(self).__name__,
            "code": self.code,
            "message": self.message,
            "context": dict(self.context),
            "problems": list(self.problems),
        }

    @classmethod
    def from_problems(
        cls,
        problems: Iterable[str],
        *,
        header: Optional[str] = None,
        **context: object,
    ) -> "VerdiError":
        """Build one error from every problem found in a validation pass."""
        message, items = format_problems(
            problems,
            header=cls.default_header if header is None else header,
        )
        error = cls(message, context=context or None)
        error.problems = items
        return error


class DataError(VerdiError):
    """A data frame, grid, census or partition violates its invariants.

    Raised by the ``verdi.data`` modules when an input is missing a required
    field, holds non-finite or non-numeric values, repeats an identifier, or
    carries a split/coordinate that cannot be valid. Like :class:`ConfigError`
    it records the offending ``field``, the rejected ``value`` and every
    ``problem`` found in one validation pass.

    Parameters
    ----------
    message:
        Human-readable description of what went wrong and how to fix it.
    field:
        Name of the offending column, argument or structure.
    value:
        The rejected value (or a summary of the offending entries).
    problems:
        Every problem found in a single validation pass.
    """

    code: str = "VERDI_DATA_ERROR"
    default_header: str = "invalid data"

    def __init__(
        self,
        message: str,
        *,
        field: Optional[str] = None,
        value: Optional[object] = None,
        problems: Optional[Sequence[str]] = None,
    ) -> None:
        context: dict = {}
        if field is not None:
            context["field"] = field
        if value is not None:
            context["value"] = value
        super().__init__(message, context=context)
        self.field = field
        self.value = value
        self.problems: Tuple[str, ...] = tuple(problems) if problems else ()

    @classmethod
    def from_problems(
        cls,
        problems: Iterable[str],
        *,
        header: Optional[str] = None,
        field: Optional[str] = None,
    ) -> "DataError":
        """Build one error from every problem found in a validation pass."""
        message, items = format_problems(
            problems,
            header=cls.default_header if header is None else header,
        )
        return cls(message, field=field, problems=items)


class LabelError(VerdiError, ValueError):
    """A proxy label, its weights or its fusion arguments break the contract.

    Raised by ``verdi.labels`` when a label value falls outside ``[0, 1]``, a
    per-cell label series repeats a grid cell, label weights are missing,
    unknown, non-finite, negative or sum to zero, or when a fusion is asked
    for arguments that conflict with the chosen strategy.

    ``LabelError`` also derives from :class:`ValueError`, so callers that guard
    the label formulas with ``except ValueError`` keep working while the
    message now names the label, the cell and the offending value.

    Attributes
    ----------
    label:
        Name of the offending label or argument, e.g. ``"R_A"`` or ``"weights"``.
        ``None`` when the error spans several labels at once.
    value:
        The rejected value, when one can be attributed to a single label.
    problems:
        Every problem found in a single validation pass.
    """

    code: str = "VERDI_LABEL_ERROR"
    default_header: str = "invalid label inputs"

    def __init__(
        self,
        message: str,
        *,
        label: Optional[str] = None,
        value: Optional[object] = None,
        problems: Optional[Sequence[str]] = None,
    ) -> None:
        context: dict = {}
        if label is not None:
            context["label"] = label
        if value is not None:
            context["value"] = value
        super().__init__(message, context=context)
        self.label = label
        self.value = value
        self.problems: Tuple[str, ...] = tuple(problems) if problems else ()

    @classmethod
    def from_problems(
        cls,
        problems: Iterable[str],
        *,
        header: Optional[str] = None,
        label: Optional[str] = None,
    ) -> "LabelError":
        """Build one error from every problem found in a validation pass."""
        message, items = format_problems(
            problems,
            header=cls.default_header if header is None else header,
        )
        return cls(message, label=label, problems=items)


class ModelError(VerdiError, ValueError):
    """A model stage input, handoff tensor or loss violates its contract.

    Raised by ``verdi.model`` when a stage receives tensors of the wrong rank
    or shape, an empty batch, non-finite values, a mask that selects no
    positions, an out-of-range index or a non-positive loss weight. It also
    derives from :class:`ValueError`, so callers that guarded the stage
    formulas with ``except ValueError`` keep working while the message now
    names the stage, the field and the offending shape or value.

    Attributes
    ----------
    stage:
        Name of the stage or term that rejected the input, e.g. ``"stage1"``
        or ``"stage2"``. ``None`` when the error spans several stages.
    field:
        Name of the offending argument or tensor, e.g. ``"mask"`` or ``"z"``.
        ``None`` when the error spans several fields at once.
    value:
        The rejected value or a summary such as the observed tensor shape.
    problems:
        Every problem found in a single validation pass.
    """

    code: str = "VERDI_MODEL_ERROR"
    default_header: str = "invalid model inputs"

    def __init__(
        self,
        message: str,
        *,
        stage: Optional[str] = None,
        field: Optional[str] = None,
        value: Optional[object] = None,
        problems: Optional[Sequence[str]] = None,
    ) -> None:
        context: dict = {}
        if stage is not None:
            context["stage"] = stage
        if field is not None:
            context["field"] = field
        if value is not None:
            context["value"] = value
        super().__init__(message, context=context)
        self.stage = stage
        self.field = field
        self.value = value
        self.problems: Tuple[str, ...] = tuple(problems) if problems else ()

    @classmethod
    def from_problems(
        cls,
        problems: Iterable[str],
        *,
        header: Optional[str] = None,
        stage: Optional[str] = None,
        field: Optional[str] = None,
    ) -> "ModelError":
        """Build one error from every problem found in a validation pass."""
        message, items = format_problems(
            problems,
            header=cls.default_header if header is None else header,
        )
        return cls(message, stage=stage, field=field, problems=items)


class MetricError(VerdiError, ValueError):
    """An evaluation metric input, statistic or metric suite breaks its contract.

    Raised by :mod:`verdi.eval.metrics` when an array is empty, non-numeric,
    non-finite or differently sized, a probability or truth value is out of
    range, a scalar argument is malformed, or one or more metrics fail inside
    :func:`verdi.eval.metrics.aggregate_metrics`. ``partial`` carries the
    metrics that did complete so a partially failed suite still reports useful
    scores alongside every problem.

    ``MetricError`` also derives from :class:`ValueError`, so callers that
    guarded the metric formulas with ``except ValueError`` keep working while
    the message now names the metric, the field and the offending value.
    """

    code: str = "VERDI_METRIC_ERROR"
    default_header: str = "invalid metric inputs"

    def __init__(
        self,
        message: str,
        *,
        metric: Optional[str] = None,
        field: Optional[str] = None,
        value: Optional[object] = None,
        partial: Optional[Mapping[str, float]] = None,
        problems: Optional[Sequence[str]] = None,
    ) -> None:
        context: dict = {}
        if metric is not None:
            context["metric"] = metric
        if field is not None:
            context["field"] = field
        if value is not None:
            context["value"] = value
        if partial:
            context["partial"] = dict(partial)
        super().__init__(message, context=context)
        self.metric = metric
        self.field = field
        self.value = value
        self.partial: Dict[str, float] = dict(partial) if partial else {}
        self.problems: Tuple[str, ...] = tuple(problems) if problems else ()

    @classmethod
    def from_problems(
        cls,
        problems: Iterable[str],
        *,
        header: Optional[str] = None,
        metric: Optional[str] = None,
        field: Optional[str] = None,
        partial: Optional[Mapping[str, float]] = None,
    ) -> "MetricError":
        """Build one error from every problem found in a validation pass."""
        message, items = format_problems(
            problems,
            header=cls.default_header if header is None else header,
        )
        return cls(
            message,
            metric=metric,
            field=field,
            partial=partial,
            problems=items,
        )


class ConfigError(VerdiError):
    """A configuration value is missing, malformed or inconsistent.

    Attributes
    ----------
    field:
        Dotted name of the offending setting, e.g. ``"training.batch_size"``.
        ``None`` when one error covers several settings at once.
    value:
        The rejected value, when one can be attributed to a single field.
    problems:
        Every problem found in a single validation pass. Empty for a
        single-field error.
    """

    code: str = "VERDI_CONFIG_ERROR"
    default_header: str = "invalid configuration"

    def __init__(
        self,
        message: str,
        *,
        field: Optional[str] = None,
        value: Optional[object] = None,
        problems: Optional[Sequence[str]] = None,
    ) -> None:
        context: dict = {}
        if field is not None:
            context["field"] = field
        if value is not None:
            context["value"] = value
        super().__init__(message, context=context)
        self.field = field
        self.value = value
        self.problems: Tuple[str, ...] = tuple(problems) if problems else ()

    @classmethod
    def from_problems(
        cls,
        problems: Iterable[str],
        *,
        header: Optional[str] = None,
        field: Optional[str] = None,
    ) -> "ConfigError":
        """Build one error from every problem found in a validation pass.

        Collecting the problems means a misconfigured run reports all of them
        at once instead of one per re-run.
        """
        message, items = format_problems(
            problems,
            header=cls.default_header if header is None else header,
        )
        return cls(message, field=field, problems=items)


#: Public, package-prefixed name of :class:`ConfigError`.
#:
#: The two names are the same class, so ``except VerdiConfigError`` and
#: ``except ConfigError`` behave identically; the alias exists for callers
#: that prefer every error name under the ``Verdi*`` prefix.
VerdiConfigError = ConfigError

#: Every concrete error class, in hierarchy order.
ERROR_CLASSES: Tuple[Type[VerdiError], ...] = (
    VerdiError,
    ConfigError,
    DataError,
    LabelError,
    ModelError,
    MetricError,
)

#: Map of every stable error code to the class that raises it.
ERROR_CODES: Dict[str, Type[VerdiError]] = {
    cls.code: cls for cls in ERROR_CLASSES
}


def error_for_code(code: str) -> Type[VerdiError]:
    """Return the error class registered for ``code``.

    ``code`` is matched against the stable :attr:`VerdiError.code` values
    listed in :data:`ERROR_CODES`. An unknown or non-string code raises
    :class:`KeyError` whose message lists every known code, so a guard built
    from a corrupted log entry fails with an actionable message.
    """
    try:
        return ERROR_CODES[code]
    except (KeyError, TypeError):
        known = ", ".join(sorted(ERROR_CODES))
        raise KeyError(
            f"unknown VERDI error code {code!r}; known codes: {known}"
        ) from None
