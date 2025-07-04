"""Exception types shared by every VERDI module.

All errors raised by the package derive from :class:`VerdiError`, so calling
code can catch one base class. :class:`ConfigError` is the error produced by
``verdi.config`` when a setting is missing, malformed or inconsistent; it
records the offending field and value so a failure points at the fix instead
of surfacing later in the data or model code.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Optional, Sequence, Tuple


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
    """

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
        header: str = "invalid data",
    ) -> "DataError":
        """Build one error from every problem found in a validation pass."""
        items = [str(problem) for problem in problems]
        if not items:
            raise ValueError("from_problems requires at least one problem")
        listing = "\n".join(f"  - {item}" for item in items)
        return cls(f"{header}:\n{listing}", problems=items)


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
        header: str = "invalid configuration",
    ) -> "ConfigError":
        """Build one error from every problem found in a validation pass.

        Collecting the problems means a misconfigured run reports all of them
        at once instead of one per re-run.
        """
        items = [str(problem) for problem in problems]
        if not items:
            raise ValueError("from_problems requires at least one problem")
        listing = "\n".join(f"  - {item}" for item in items)
        return cls(f"{header}:\n{listing}", problems=items)
