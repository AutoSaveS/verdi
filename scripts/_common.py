"""Shared helpers for the command-line scripts in ``scripts/``.

The scripts follow three conventions, implemented here:

* **Validated arguments.** Integer, fraction and path options are parsed
  through :func:`positive_int`, :func:`non_negative_int`,
  :func:`split_fractions` and :func:`resolve_output`, so a bad value stops the
  script before any data is built or written.
* **Atomic outputs.** :func:`atomic_write` writes to a hidden temporary file
  next to the destination and renames it into place only when the writer
  succeeded, so an interrupted or failing run never leaves a half-written
  table behind; ``overwrite=False`` also refuses an existing destination or
  fallback file. :func:`write_csv` and :func:`write_frame` are the frame-level
  wrappers; :func:`write_frame` picks the format from the target suffix
  (``.csv``, tab-separated ``.tsv`` or ``.parquet``).
* **Nonzero exit codes.** :func:`cli` turns a :class:`ScriptError` or a
  :class:`verdi.errors.VerdiError` into an ``error:`` line on stderr and exit
  status 1; ``argparse`` already exits with status 2 on usage errors.
"""

from __future__ import annotations

import argparse
import os
import sys
import uuid
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from verdi.config import validate_split_fractions
from verdi.errors import VerdiError

#: Exit status of a successful run.
EXIT_OK = 0
#: Exit status of a run that failed validation or writing.
EXIT_FAILURE = 1
#: Exit status ``argparse`` uses for a malformed command line.
EXIT_USAGE = 2


class ScriptError(Exception):
    """A command-line argument or output path the script refuses to use."""


# ---------------------------------------------------------------------------
# argparse types
# ---------------------------------------------------------------------------

def positive_int(text: str) -> int:
    """``argparse`` type: an integer >= 1."""
    try:
        value = int(text)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected an integer >= 1, got {value}")
    return value


def non_negative_int(text: str) -> int:
    """``argparse`` type: an integer >= 0, used for seeds."""
    try:
        value = int(text)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"expected an integer >= 0, got {value}")
    return value


def split_fractions(text: str) -> Tuple[float, float, float]:
    """``argparse`` type: ``train,validation,test`` proportions summing to one."""
    parts = [part.strip() for part in str(text).split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"expected three comma-separated fractions (train,validation,test), "
            f"got {text!r}"
        )
    try:
        values = tuple(float(part) for part in parts)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected three numbers (train,validation,test), got {text!r}"
        ) from None
    try:
        validated = validate_split_fractions(values)
    except VerdiError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    return (validated[0], validated[1], validated[2])


# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------

def resolve_output(
    raw: Optional[str],
    *,
    name: str = "--out",
    default: Optional[str] = None,
    suffixes: Iterable[str] = (),
    overwrite: bool = False,
) -> Optional[str]:
    """Validate an output path and prepare its parent directory.

    Returns ``None`` when neither ``raw`` nor ``default`` is given. Rejects
    empty strings, NUL bytes, directories, unexpected file extensions and,
    unless ``overwrite`` is set, paths that already exist (the ``--force``
    guard against accidentally duplicating an output). The parent directory is
    created when it is missing.
    """
    value = default if raw is None else raw
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ScriptError(f"{name} must be a non-empty path, got {value!r}")
    if "\x00" in value:
        raise ScriptError(f"{name} must not contain NUL characters, got {value!r}")

    path = Path(value)
    if path.is_dir():
        raise ScriptError(f"{name} points at a directory, not a file: {value!r}")
    if path.exists() and not path.is_file():
        raise ScriptError(f"{name} must point at a regular file: {value!r}")
    allowed = {suffix.lower() for suffix in suffixes}
    if allowed and path.suffix.lower() not in allowed:
        listed = ", ".join(sorted(allowed))
        raise ScriptError(f"{name} must end in one of {listed}, got {value!r}")
    if (path.exists() or path.is_symlink()) and not overwrite:
        raise ScriptError(
            f"{name} already exists: {value!r} (pass --force to overwrite)"
        )

    parent = path.parent
    if str(parent):
        if parent.exists() and not parent.is_dir():
            raise ScriptError(f"{name} parent is not a directory: {str(parent)!r}")
        if not parent.exists():
            try:
                parent.mkdir(parents=True, exist_ok=True)
            except OSError as error:
                raise ScriptError(
                    f"cannot create output directory {str(parent)!r}: {error}"
                ) from None
    return str(path)


def require_distinct_outputs(pairs: Sequence[Tuple[str, Optional[str]]]) -> None:
    """Reject two output options that resolve to the same file."""
    seen: dict = {}
    for name, value in pairs:
        if value is None:
            continue
        key = os.path.normcase(str(Path(value).resolve()))
        if key in seen:
            raise ScriptError(
                f"{name} and {seen[key]} write to the same file: {value!r}"
            )
        seen[key] = name


# ---------------------------------------------------------------------------
# Atomic writes
# ---------------------------------------------------------------------------

def atomic_write(
    target: str,
    writer: Callable[[str], Optional[str]],
    *,
    overwrite: bool = True,
) -> str:
    """Write ``target`` through a temporary file, then rename it into place.

    ``writer`` receives the temporary path and returns the path it actually
    wrote, or ``None`` to mean the temporary path itself. The temporary file
    keeps the destination suffix so writers that choose a format from the
    extension behave as usual; when the writer returns a path with a different
    suffix (``write_table`` falls back to CSV without ``pyarrow``), the
    destination suffix follows the file that was actually written. On any
    exception the temporary file is removed and an existing destination is
    left untouched. With ``overwrite=False`` a fallback file that already
    exists under the new suffix is refused instead of silently replaced.
    """
    if not isinstance(target, str) or not target.strip():
        raise ScriptError(f"output path must be a non-empty string, got {target!r}")
    if "\x00" in target:
        raise ScriptError(f"output path must not contain NUL characters, got {target!r}")
    destination = Path(target)
    if destination.is_dir():
        raise ScriptError(f"output path points at a directory, not a file: {target!r}")
    if not overwrite and (destination.exists() or destination.is_symlink()):
        raise ScriptError(
            f"output file already exists: {target!r} (pass --force to overwrite)"
        )
    parent = destination.parent
    if not str(parent):
        parent = Path(".")
    if not parent.is_dir():
        raise ScriptError(f"output directory does not exist: {str(parent)!r}")
    token = uuid.uuid4().hex[:8]
    temporary = parent / f".{destination.stem}.{token}{destination.suffix}"
    produced: Optional[Path] = None
    try:
        written = writer(str(temporary))
        produced = Path(written) if written else temporary
        final = (
            destination
            if produced.suffix == temporary.suffix
            else destination.with_suffix(produced.suffix)
        )
        if final != destination and final.exists() and not overwrite:
            raise ScriptError(
                f"output fallback {str(final)!r} already exists "
                "(pass --force to overwrite)"
            )
        try:
            os.replace(produced, final)
        except OSError as error:
            raise ScriptError(f"cannot write {target!r}: {error}") from error
        return str(final)
    finally:
        for leftover in (temporary, produced):
            if leftover is None:
                continue
            try:
                leftover.unlink()
            except OSError:
                pass


def write_csv(
    frame: pd.DataFrame,
    target: str,
    *,
    index: bool = True,
    overwrite: bool = True,
) -> str:
    """Atomically write ``frame`` to CSV at ``target`` and return the path."""
    if not isinstance(frame, pd.DataFrame):
        raise ScriptError(f"expected a DataFrame to write, got {type(frame).__name__}")
    return atomic_write(
        target,
        lambda path: _dump_csv(frame, path, index=index),
        overwrite=overwrite,
    )


def _dump_csv(frame: pd.DataFrame, path: str, *, index: bool) -> str:
    frame.to_csv(path, index=index)
    return path


def write_frame(
    frame: pd.DataFrame,
    target: str,
    *,
    index: bool = False,
    prefer_parquet: bool = True,
    validate: bool = True,
    overwrite: bool = True,
) -> str:
    """Atomically write a schema table, choosing the format from ``target``.

    ``.csv`` is written as comma-separated text and ``.tsv`` as tab-separated
    text, so the file content matches the requested suffix regardless of
    whether ``pyarrow`` is installed. ``.parquet`` goes through
    :func:`verdi.data.schema.write_table`, which validates the schema and
    falls back to CSV when ``pyarrow`` is missing (or ``prefer_parquet`` is
    false). Schema validation runs first unless ``validate`` is false.
    ``overwrite=False`` also refuses to replace an existing CSV produced by a
    ``.parquet`` fallback under a different suffix.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ScriptError(f"expected a DataFrame to write, got {type(frame).__name__}")
    if not isinstance(target, str) or not target.strip():
        raise ScriptError(f"output path must be a non-empty string, got {target!r}")

    from verdi.data.schema import REQUIRED_COLUMNS, validate_table, write_table

    suffix = Path(target).suffix.lower()
    if suffix in (".csv", ".tsv"):
        separator = "\t" if suffix == ".tsv" else ","

        def dump(path: str) -> str:
            if validate:
                validate_table(frame, required=REQUIRED_COLUMNS)
            frame.to_csv(path, sep=separator, index=index)
            return path

        return atomic_write(target, dump, overwrite=overwrite)
    if suffix != ".parquet":
        raise ScriptError(
            f"unsupported output suffix {suffix or '(none)'!r}; "
            "expected .csv, .tsv or .parquet"
        )
    return atomic_write(
        target,
        lambda path: write_table(
            frame, path, prefer_parquet=prefer_parquet, validate=validate
        ),
        overwrite=overwrite,
    )


# ---------------------------------------------------------------------------
# Exit codes
# ---------------------------------------------------------------------------

def cli(main: Callable[[], int]) -> int:
    """Run ``main`` and map failures onto a message on stderr and exit code 1."""
    try:
        return int(main() or EXIT_OK)
    except ScriptError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILURE
    except VerdiError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILURE
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILURE


def hidden_files(directory: str) -> List[str]:
    """Names of the temporary files ``atomic_write`` leaves in ``directory``."""
    root = Path(directory)
    if not root.is_dir():
        return []
    return sorted(path.name for path in root.iterdir() if path.name.startswith("."))
