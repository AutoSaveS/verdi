"""Shared pytest fixtures for the VERDI test suite.

The fixtures here keep the tests deterministic and fast: every random input is
drawn from a locally seeded generator, the subprocess runner pins
``PYTHONHASHSEED``, and the optional PyTorch/NumPy fixtures skip instead of
failing when a dependency is not installed. Tests should prefer these fixtures
over re-declaring synthetic grids, censuses or tables locally.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np
import pandas as pd
import pytest

#: Repository root and the directory holding the command-line scripts.
ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"

#: Seed shared by every deterministic fixture and the global RNG guard.
DEFAULT_SEED = 0

# Make the package and ``scripts`` importable regardless of the directory from
# which ``pytest`` is invoked.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# Helpers shared with the test modules
# ---------------------------------------------------------------------------

def hidden_files(directory: Path) -> list:
    """Names of dot-files left behind in ``directory`` (atomic-write leftovers)."""
    return sorted(path.name for path in Path(directory).iterdir() if path.name.startswith("."))


def run_script(
    name: str,
    *args,
    cwd: Optional[Path] = None,
    env: Optional[dict] = None,
    timeout: int = 300,
) -> subprocess.CompletedProcess:
    """Run one of the scripts in a fresh interpreter, as a user would."""
    merged = dict(os.environ)
    merged["PYTHONPATH"] = str(ROOT) + os.pathsep + merged.get("PYTHONPATH", "")
    merged["PYTHONHASHSEED"] = "0"
    if env:
        merged.update({key: str(value) for key, value in env.items()})
    return subprocess.run(
        [sys.executable, str(SCRIPTS / name), *[str(arg) for arg in args]],
        cwd=str(cwd or ROOT),
        env=merged,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# Global determinism
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _deterministic_global_rng():
    """Seed the global ``random``/NumPy generators around every test.

    Tests should still prefer a local ``np.random.default_rng(...)``; this only
    guards code paths that reach for the legacy global state, so test order
    never changes a result.
    """
    random.seed(DEFAULT_SEED)
    np.random.seed(DEFAULT_SEED)
    yield
    random.seed(DEFAULT_SEED)
    np.random.seed(DEFAULT_SEED)


# ---------------------------------------------------------------------------
# Environment, configuration and the subprocess runner
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def project_root() -> Path:
    """Repository root directory."""
    return ROOT


@pytest.fixture(scope="session")
def scripts_dir() -> Path:
    """Directory containing the runnable ``scripts/*.py`` entry points."""
    return SCRIPTS


@pytest.fixture
def script_runner():
    """Callable running a script in a fresh, hash-seeded interpreter."""
    return run_script


@pytest.fixture
def rng() -> np.random.Generator:
    """Locally seeded NumPy generator (never the global state)."""
    return np.random.default_rng(DEFAULT_SEED)


@pytest.fixture
def assert_structured_error():
    """Return a helper asserting that a callable raises one structured error.

    The helper checks the concrete exception class, its stable ``code``, the
    JSON-friendly :meth:`VerdiError.to_dict` payload and any named attributes
    supplied by the test, then returns the error for further assertions.
    """
    from verdi.errors import VerdiError

    def check(error_type, call, *, code=None, **attributes):
        with pytest.raises(error_type) as excinfo:
            call()
        error = excinfo.value
        assert isinstance(error, VerdiError)
        assert error.code == (code or error_type.code)
        payload = error.to_dict()
        assert payload["type"] == type(error).__name__
        assert payload["code"] == error.code
        assert isinstance(payload["context"], dict)
        for name, value in attributes.items():
            assert getattr(error, name) == value
        return error

    return check


@pytest.fixture
def default_config():
    """The immutable default ``verdi.Config`` (paper values)."""
    from verdi.config import Config

    return Config()


# ---------------------------------------------------------------------------
# Grids and partitions
# ---------------------------------------------------------------------------

@pytest.fixture
def tiny_grid():
    """A 200-cell grid (20 x 10 at 100 m) for fast grid and partition checks."""
    from verdi.data import grid_from_extent

    return grid_from_extent((2.0, 1.0), delta_m=100.0)


@pytest.fixture
def study_grid():
    """A 5000-cell grid (100 x 50 at 100 m) with enough blocks for a split."""
    from verdi.data import grid_from_extent

    return grid_from_extent((10.0, 5.0), delta_m=100.0)


# ---------------------------------------------------------------------------
# Label inputs
# ---------------------------------------------------------------------------

@pytest.fixture
def tree_census() -> pd.DataFrame:
    """A synthetic NYC per-tree census: 600 trees, 10 per grid cell.

    The species is large enough to clear ``R_A_MIN_SPECIES_N`` and every cell
    holds ten trees, so per-tree ranks and cell weighted means are well
    defined. Deterministic for a fixed ``DEFAULT_SEED``.
    """
    rng = np.random.default_rng(DEFAULT_SEED)
    n, per_grid = 600, 10
    grids = [f"g{k:03d}" for k in range(n // per_grid)]
    return pd.DataFrame(
        {
            "grid_id": np.repeat(grids, per_grid),
            "species": "Platanus x acerifolia",
            "health_grade": rng.choice(["Good", "Fair", "Poor"], n),
            "ndvi": rng.uniform(0.2, 0.8, n),
            "dbh_cm": rng.uniform(10, 60, n),
            "canopy_area_m2": rng.uniform(4, 40, n),
        }
    )


@pytest.fixture
def summer_tmax() -> pd.Series:
    """Sixty days of wavy Tmax with one three-day heat spike (July 1-3, 2020).

    Sixty days are used because the 95th percentile then sits just above the
    fourth-largest value, so exactly the three spike days qualify; at thirty
    days the percentile lands inside the spike and only two days remain above
    it. The spike sits well above every baseline value.
    """
    rng = np.random.default_rng(DEFAULT_SEED)
    days = 60
    index = pd.date_range("2020-06-01", periods=days, freq="D")
    baseline = 24.0 + 3.0 * np.sin(np.arange(days) / 3.0) + rng.normal(0, 0.5, days)
    baseline[30:33] = [45.0, 46.0, 45.5]
    return pd.Series(baseline, index=index)


@pytest.fixture
def label_table() -> pd.DataFrame:
    """A six-cell label frame with mixed availability and no full cell."""
    index = pd.Index([f"c{k}" for k in range(6)], name="grid_id")
    return pd.DataFrame(
        {
            "R_A": [0.90, 0.80, 0.70, np.nan, 0.60, np.nan],
            "R_B": [0.50, 0.60, np.nan, 0.40, 0.50, np.nan],
            "R_C": [0.20, 0.30, 0.40, 0.50, 0.60, np.nan],
        },
        index=index,
    )


# ---------------------------------------------------------------------------
# Output-schema tables
# ---------------------------------------------------------------------------

def make_schema_table(**extra) -> pd.DataFrame:
    """A two-cell table satisfying the base schema; ``extra`` overrides columns."""
    data = {
        "grid_id": ["00000_00000", "00001_00000"],
        "x_utm": [50.0, 150.0],
        "y_utm": [50.0, 50.0],
        "lon": [-73.99, -73.98],
        "lat": [40.75, 40.76],
        "city": ["nyc", "nyc"],
    }
    data.update(extra)
    return pd.DataFrame(data)


@pytest.fixture
def schema_table() -> pd.DataFrame:
    """A well-formed two-cell output table (fresh copy per test)."""
    return make_schema_table()


# ---------------------------------------------------------------------------
# Isolated temporary inputs and outputs
# ---------------------------------------------------------------------------

@pytest.fixture
def temp_data_dir(tmp_path):
    """An empty temporary directory for synthetic input tables."""
    path = tmp_path / "data"
    path.mkdir()
    return path


@pytest.fixture
def output_dir(tmp_path) -> Iterator[Path]:
    """A clean temporary output directory that must not leak dot-files."""
    path = tmp_path / "outputs"
    path.mkdir()
    yield path
    assert hidden_files(path) == [], "atomic writes left hidden temporary files"


@pytest.fixture
def isolated_workspace(tmp_path, monkeypatch) -> Iterator[Path]:
    """Run the test from an empty temporary cwd so relative paths stay local."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    yield workspace
    assert hidden_files(workspace) == []


@pytest.fixture
def config_factory(tmp_path):
    """Return a factory writing JSON config files into ``tmp_path``.

    ``config_factory({"city": "paris"})`` returns the path of a JSON document;
    callers can override ``name`` to create several independent files in one
    test without touching the repository or the real output directories.
    """
    def write(payload, name: str = "config.json") -> Path:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    return write


@pytest.fixture
def script_workspace(tmp_path, script_runner):
    """Run command-line scripts with ``tmp_path`` as cwd and no dot-files left.

    The runner keeps each invocation in a throwaway directory, so scripts that
    accept relative output paths cannot write into the repository. Atomic-write
    leftovers are asserted away after every call.
    """
    def run(name: str, *args, env=None):
        result = script_runner(name, *args, cwd=tmp_path, env=env)
        assert hidden_files(tmp_path) == []
        return result

    return run


# ---------------------------------------------------------------------------
# Optional numeric backends
# ---------------------------------------------------------------------------

@pytest.fixture
def torch_module():
    """The ``torch`` module, skipping the test when PyTorch is not installed."""
    return pytest.importorskip("torch")


@pytest.fixture
def seeded_torch(torch_module):
    """``torch`` with a fixed manual seed, so model tests are reproducible."""
    torch_module.manual_seed(DEFAULT_SEED)
    return torch_module


def pytest_configure(config):
    """Register the markers used by the suite so warnings stay actionable."""
    config.addinivalue_line(
        "markers",
        "integration: end-to-end smoke tests across several VERDI layers",
    )
    config.addinivalue_line(
        "markers",
        "model: tests that require PyTorch and skip when it is unavailable",
    )


def pytest_report_header(config):
    """Show the shared seed in the pytest header for reproducible bug reports."""
    return f"verdi tests: shared seed={DEFAULT_SEED}; scripts={SCRIPTS}"


# Keep ``Sequence`` importable for fixtures that expose it to type hints.
_ = Sequence
