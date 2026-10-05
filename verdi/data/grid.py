"""Grid construction and point-to-cell assignment.

Section 2.2: each study domain is covered by a regular grid
of Delta x Delta cells (Delta = 100 m by default, ablated over
{50, 75, 100, 150, 200} m). Cell counts are computed from the bounding box.

Geometry arguments are validated before any cell index is computed: extents
and grid spacings must be finite and positive, origins must be finite, grid
dimensions must be positive integers and point coordinates must be finite with
matching shapes. Invalid geometry raises :class:`verdi.errors.DataError`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List, Tuple

import numpy as np
import pandas as pd

from ..config import DELTA_M, STUDY_AREAS
from ..errors import DataError


def _positive_finite(value: object, *, name: str) -> float:
    """Validate a finite, strictly positive real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise DataError(f"{name} must be a real number", field=name, value=value)
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise DataError(
            f"{name} must be finite and positive", field=name, value=value
        )
    return number


def _finite_coordinate(value: object, *, name: str) -> float:
    """Validate a finite real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise DataError(f"{name} must be a real number", field=name, value=value)
    number = float(value)
    if not np.isfinite(number):
        raise DataError(f"{name} must be finite", field=name, value=value)
    return number


def _as_float_array(values: object, *, name: str) -> np.ndarray:
    """Convert point coordinates to a float array, rejecting non-numeric input.

    Numeric strings are rejected before NumPy can coerce them: a list such as
    ``["10.0"]`` is textual input for a coordinate, not a number. Object
    arrays are accepted only when every entry is a real number.
    """
    if isinstance(values, (str, bytes)):
        raise DataError(f"{name} must be numeric", field=name, value=values)
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as error:
        raise DataError(
            f"{name} must contain numeric values",
            field=name,
            value=type(values).__name__,
        ) from error
    if array.dtype.kind == "O":
        for entry in array.ravel():
            if (
                isinstance(entry, (bool, complex, np.bool_, np.complexfloating))
                or not isinstance(entry, (int, float, np.number))
            ):
                raise DataError(
                    f"{name} must contain numeric values",
                    field=name,
                    value=type(entry).__name__,
                )
    elif array.dtype.kind not in "iuf":
        raise DataError(
            f"{name} must contain numeric values",
            field=name,
            value=str(array.dtype),
        )
    try:
        return array.astype(float, copy=False)
    except (TypeError, ValueError) as error:
        raise DataError(
            f"{name} must contain numeric values",
            field=name,
            value=str(array.dtype),
        ) from error


@dataclass(frozen=True)
class Grid:
    """A regular grid over a projected (metre) bounding box."""
    x_min: float
    y_min: float
    n_x: int
    n_y: int
    delta_m: float = DELTA_M

    def __post_init__(self) -> None:
        problems: List[str] = []
        for name in ("x_min", "y_min", "delta_m"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
                problems.append(f"{name} must be a real number, got {value!r}")
            elif not np.isfinite(float(value)):
                problems.append(f"{name} must be finite, got {value!r}")
        for name in ("n_x", "n_y"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                problems.append(f"{name} must be an integer, got {value!r}")
            elif int(value) < 1:
                problems.append(f"{name} must be >= 1, got {value!r}")
        if not problems and float(self.delta_m) <= 0:
            problems.append(f"delta_m must be positive, got {self.delta_m!r}")
        if problems:
            raise DataError.from_problems(problems, header="invalid grid")

    @property
    def n_cells(self) -> int:
        return self.n_x * self.n_y

    def cell_id(self, ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
        """Format integer cell indices as ``"{ix:05d}_{iy:05d}"`` identifiers."""
        ix = np.asarray(ix)
        iy = np.asarray(iy)
        if ix.shape != iy.shape:
            raise DataError(
                "cell indices must have the same shape",
                field="shape",
                value=(ix.shape, iy.shape),
            )
        if ix.ndim != 1:
            raise DataError(
                "cell indices must be one-dimensional",
                field="shape",
                value=ix.shape,
            )
        if not np.issubdtype(ix.dtype, np.integer) or not np.issubdtype(iy.dtype, np.integer):
            raise DataError("cell indices must be integers", field="ix", value=(ix.dtype, iy.dtype))
        if ix.size:
            if (ix < 0).any() or (iy < 0).any():
                raise DataError("cell indices must be non-negative", field="ix",
                                value=(int(ix.min()), int(iy.min())))
            if (ix >= self.n_x).any() or (iy >= self.n_y).any():
                raise DataError(
                    "cell indices outside the grid bounds",
                    field="ix",
                    value=(int(ix.max()), int(iy.max())),
                )
        return np.asarray([f"{i:05d}_{j:05d}" for i, j in zip(ix, iy)], dtype=str)

    def index_of(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Cell indices of projected points; points outside the grid get ``-1``.

        Only coordinates inside the grid are divided by ``delta_m``, so very
        large finite coordinates outside the grid cannot overflow the integer
        conversion.
        """
        x = _as_float_array(x, name="x")
        y = _as_float_array(y, name="y")
        if x.shape != y.shape:
            raise DataError(
                "x and y must have the same shape", field="shape", value=(x.shape, y.shape)
            )
        if x.ndim == 0:
            raise DataError(
                "x and y must be at least one-dimensional", field="shape", value=x.shape
            )
        non_finite = int((~np.isfinite(x)).sum() + (~np.isfinite(y)).sum())
        if non_finite:
            raise DataError(
                "point coordinates must be finite",
                field="x/y",
                value=f"{non_finite} non-finite value(s)",
            )
        try:
            x_max = self.x_min + float(self.n_x) * self.delta_m
            y_max = self.y_min + float(self.n_y) * self.delta_m
        except (OverflowError, ValueError) as error:
            raise DataError(
                "grid extent overflows floating-point range",
                field="grid",
                value=(self.x_min, self.y_min, self.n_x, self.n_y, self.delta_m),
            ) from error
        if not np.isfinite(x_max) or not np.isfinite(y_max):
            raise DataError(
                "grid extent overflows floating-point range",
                field="grid",
                value=(x_max, y_max),
            )
        inside = (x >= self.x_min) & (x < x_max) & (y >= self.y_min) & (y < y_max)
        ix = np.full(x.shape, -1, dtype=int)
        iy = np.full(y.shape, -1, dtype=int)
        if inside.any():
            ix_inside = np.floor((x[inside] - self.x_min) / self.delta_m)
            iy_inside = np.floor((y[inside] - self.y_min) / self.delta_m)
            ix[inside] = np.clip(ix_inside, 0, self.n_x - 1).astype(int)
            iy[inside] = np.clip(iy_inside, 0, self.n_y - 1).astype(int)
        return ix, iy

    def centres(self) -> Iterator[Tuple[str, float, float]]:
        for i in range(self.n_x):
            for j in range(self.n_y):
                yield (
                    f"{i:05d}_{j:05d}",
                    self.x_min + (i + 0.5) * self.delta_m,
                    self.y_min + (j + 0.5) * self.delta_m,
                )


def grid_from_extent(extent_km: Tuple[float, float], delta_m: float = DELTA_M,
                     origin: Tuple[float, float] = (0.0, 0.0)) -> Grid:
    """Grid covering ``extent_km`` at ``delta_m`` resolution.

    ``extent_km`` must hold two finite positive extents and ``origin`` two
    finite projected coordinates; anything else raises :class:`DataError`.
    """
    try:
        extent = tuple(extent_km)
    except TypeError as error:
        raise DataError(
            "extent_km must be a (width_km, height_km) pair", field="extent_km", value=extent_km
        ) from error
    if len(extent) != 2:
        raise DataError(
            "extent_km must hold two values (width_km, height_km)",
            field="extent_km",
            value=extent,
        )
    try:
        origin_pair = tuple(origin)
    except TypeError as error:
        raise DataError(
            "origin must be an (x_m, y_m) pair", field="origin", value=origin
        ) from error
    if len(origin_pair) != 2:
        raise DataError(
            "origin must hold two values (x_m, y_m)", field="origin", value=origin_pair
        )
    width_m = _positive_finite(extent[0], name="extent_km[0]") * 1000.0
    height_m = _positive_finite(extent[1], name="extent_km[1]") * 1000.0
    spacing = _positive_finite(delta_m, name="delta_m")
    x_min = _finite_coordinate(origin_pair[0], name="origin[0]")
    y_min = _finite_coordinate(origin_pair[1], name="origin[1]")
    return Grid(
        x_min=x_min,
        y_min=y_min,
        n_x=int(np.ceil(width_m / spacing)),
        n_y=int(np.ceil(height_m / spacing)),
        delta_m=spacing,
    )


def city_grid(city: str, delta_m: float = DELTA_M) -> Grid:
    """Grid for one of the three study areas, using Table 3 extents."""
    if city not in STUDY_AREAS:
        raise KeyError(f"unknown city {city!r}; expected one of {sorted(STUDY_AREAS)}")
    return grid_from_extent(STUDY_AREAS[city]["extent_km"], delta_m=delta_m)


def assign_points(grid: Grid, x: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """Assign projected points to cells; points outside the grid are dropped.

    Returns a frame with ``grid_id``, ``ix``, ``iy`` indexed like the input.
    ``x`` and ``y`` must be one-dimensional, of equal length and finite.
    """
    if not isinstance(grid, Grid):
        raise DataError(
            "expected a Grid", field="grid", value=type(grid).__name__
        )
    x = _as_float_array(x, name="x")
    y = _as_float_array(y, name="y")
    if x.shape != y.shape:
        raise DataError(
            "x and y must have the same shape", field="shape", value=(x.shape, y.shape)
        )
    if x.ndim != 1:
        raise DataError("x and y must be one-dimensional", field="shape", value=x.shape)
    ix, iy = grid.index_of(x, y)
    inside = (ix >= 0) & (iy >= 0)
    return pd.DataFrame(
        {"grid_id": grid.cell_id(ix[inside], iy[inside]), "ix": ix[inside], "iy": iy[inside]},
        index=np.flatnonzero(inside),
    )


def cell_count_summary(delta_m: float = DELTA_M) -> Dict[str, int]:
    """Total cells per city at ``delta_m`` resolution."""
    spacing = _positive_finite(delta_m, name="delta_m")
    return {city: city_grid(city, spacing).n_cells for city in STUDY_AREAS}
