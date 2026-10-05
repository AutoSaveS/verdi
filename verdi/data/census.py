"""Harmonise the three municipal tree censuses into one tree frame.

Supplementary Table S7 maps each city's fields onto the unified
columns used by the pipeline:

======================  =================  ==================  ==========================
Unified field           NYC                Melbourne           Paris
======================  =================  ==================  ==========================
species (Latin)         ``spc_latin``      ``Scientific Name`` ``GENRE`` + ``ESPECE``
DBH (cm)                ``tree_dbh`` x 2.54  ``Diameter Breast   ``CIRCONFERENCE`` / pi
                        (in -> cm)         Height`` (cm)
health (0-1)            Good 1.0 / Fair     ULE >20 yr 1.0 /    unavailable
                        0.6 / Poor 0.2     10-20 yr 0.6
coordinates             ``lat``, ``lon``   GeoJSON centroid    ``geo_point_2d``
======================  =================  ==================  ==========================

The unit of the Paris circumference is an argument, and unmapped health
classes raise rather than silently becoming NaN. Required source fields are
checked before any column is read, DBH values must be numeric, finite and
non-negative, and the assembled coordinates must lie inside the WGS84 ranges
(latitude in [-90, 90], longitude in [-180, 180]); each problem raises
:class:`verdi.errors.DataError` with the offending field named.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..errors import DataError
from ..labels.r_a import harmonise_health

#: Source field names per city, as in Supplementary Table S7.
FIELD_MAP: Dict[str, Dict[str, Optional[str]]] = {
    "nyc": {
        "species": "spc_latin",
        "dbh": "tree_dbh",
        "dbh_unit": "in",
        "health": "health",
        "lat": "lat",
        "lon": "lon",
    },
    "melbourne": {
        "species": "Scientific Name",
        "dbh": "Diameter Breast Height",
        "dbh_unit": "cm",
        "health": "ULE",
        "lat": None,   # GeoJSON centroid: supplied by the caller
        "lon": None,
        "geometry": "geometry",
    },
    "paris": {
        "species": None,          # GENRE + ESPECE
        "species_parts": ("GENRE", "ESPECE"),
        "dbh": "CIRCONFERENCE",
        "dbh_unit": "circumference",
        "health": None,           # no health field
        "lat": "geo_point_2d_lat",
        "lon": "geo_point_2d_lon",
        "point": "geo_point_2d",
    },
}

INCH_TO_CM = 2.54

#: Valid WGS84 ranges for the assembled coordinates.
COORD_BOUNDS: Dict[str, Tuple[float, float]] = {
    "lon": (-180.0, 180.0),
    "lat": (-90.0, 90.0),
}


def _numeric_series(values: pd.Series, *, name: str, non_negative: bool = True) -> pd.Series:
    """Coerce ``values`` to float, rejecting non-numeric/infinite/negative entries.

    Missing entries stay missing; ``±inf`` and negative measurements raise
    :class:`DataError` naming ``name``.
    """
    series = pd.Series(values)
    boolean = series.map(lambda value: isinstance(value, (bool, np.bool_)))
    if boolean.any():
        raise DataError(
            f"{name} must be numeric, not boolean", field=name, value="boolean"
        )
    cleaned = series.astype(object).where(series.notna(), np.nan)
    converted = pd.to_numeric(cleaned, errors="coerce").astype(float)
    bad = series.notna() & converted.isna()
    if bad.any():
        examples = [str(value) for value in series[bad].unique()[:5]]
        raise DataError(
            f"{name} must be numeric", field=name, value=examples
        )
    array = converted.to_numpy(dtype=float)
    non_finite = np.isinf(array)
    if non_finite.any():
        raise DataError(
            f"{name} must be finite",
            field=name,
            value=f"{int(non_finite.sum())} infinite value(s)",
        )
    if non_negative:
        negative = array < 0
        if negative.any():
            raise DataError(
                f"{name} must be non-negative", field=name, value=float(array[negative][0])
            )
    return converted


def _bounded_coordinate(values: pd.Series, *, name: str) -> pd.Series:
    """Validate a coordinate column lies inside its WGS84 range."""
    converted = _numeric_series(values, name=name, non_negative=False)
    low, high = COORD_BOUNDS[name]
    array = converted.to_numpy(dtype=float)
    outside = (array < low) | (array > high)
    if outside.any():
        raise DataError(
            f"{name} outside the WGS84 range [{low:g}, {high:g}]",
            field=name,
            value=float(array[outside][0]),
        )
    return converted


def to_db_cm(values: pd.Series, unit: str) -> pd.Series:
    """Convert a diameter measurement to centimetres.

    ``unit`` is ``"in"`` or ``"cm"``; anything else raises
    :class:`DataError`. Values must be numeric, finite and non-negative.
    """
    if unit not in {"in", "cm"}:
        raise DataError(
            f"unsupported DBH unit {unit!r}; expected 'in' or 'cm'",
            field="unit",
            value=unit,
        )
    converted = _numeric_series(values, name="dbh")
    if unit == "in":
        return converted * INCH_TO_CM
    return converted


def _coordinates(
    frame: pd.DataFrame,
    city: str,
    spec: Dict[str, Optional[str]],
    geometry_centroids: Optional[pd.DataFrame],
) -> Tuple[pd.Series, pd.Series]:
    """Resolve the ``lat``/``lon`` columns for one city's census records."""
    if spec.get("geometry"):
        if geometry_centroids is None:
            raise DataError(
                f"{city!r} records carry geometry; pass geometry_centroids with 'lat' and 'lon'",
                field="geometry_centroids",
            )
        if not isinstance(geometry_centroids, pd.DataFrame):
            raise DataError(
                "geometry_centroids must be a DataFrame",
                field="geometry_centroids",
                value=type(geometry_centroids).__name__,
            )
        missing = [name for name in ("lat", "lon") if name not in geometry_centroids.columns]
        if missing:
            raise DataError(
                "geometry_centroids must have 'lat' and 'lon' columns",
                field="columns",
                value=missing,
            )
        if len(geometry_centroids) != len(frame):
            raise DataError(
                "geometry_centroids must hold one row per census record",
                field="geometry_centroids",
                value=(len(geometry_centroids), len(frame)),
            )
        lat = pd.Series(
            geometry_centroids["lat"].to_numpy(), index=frame.index, dtype=object
        )
        lon = pd.Series(
            geometry_centroids["lon"].to_numpy(), index=frame.index, dtype=object
        )
        return lat, lon

    point_column = spec.get("point")
    lat_column, lon_column = spec.get("lat"), spec.get("lon")
    if point_column and point_column in frame.columns:
        point = frame[point_column]
        has_dicts = point.map(lambda value: isinstance(value, dict)).any()
        if has_dicts or (frame.empty and point.dtype == object):
            lat = point.map(lambda p: p.get("lat") if isinstance(p, dict) else np.nan)
            lon = point.map(lambda p: p.get("lon") if isinstance(p, dict) else np.nan)
            return lat, lon
        if lat_column in frame.columns and lon_column in frame.columns:
            return frame[lat_column], frame[lon_column]
    elif (
        lat_column and lon_column
        and lat_column in frame.columns and lon_column in frame.columns
    ):
        return frame[lat_column], frame[lon_column]

    missing = [
        column for column in (point_column, lat_column, lon_column)
        if column and column not in frame.columns
    ]
    if missing or not (lat_column and lon_column):
        raise DataError(
            f"census frame for {city!r} is missing coordinate field(s)",
            field="columns",
            value=missing or [name for name in (point_column, lat_column, lon_column) if name],
        )
    return frame[lat_column], frame[lon_column]


def harmonise(
    frame: pd.DataFrame,
    city: str,
    circumference_unit: str = "cm",
    geometry_centroids: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Return a frame with the unified columns ``species``, ``dbh_cm``,
    ``health_grade``, ``health``, ``lat``, ``lon`` and ``city``.

    ``geometry_centroids`` is an optional frame giving ``lat`` and ``lon``
    for the Melbourne GeoJSON records (one row per census record, in order).
    An unknown city or a missing source field raises :class:`DataError`
    before any column is read.
    """
    if city not in FIELD_MAP:
        raise DataError(
            f"unknown city {city!r}; expected one of {sorted(FIELD_MAP)}",
            field="city",
            value=city,
        )
    if not isinstance(frame, pd.DataFrame):
        raise DataError(
            "expected a pandas DataFrame",
            field="frame",
            value=type(frame).__name__,
        )
    if frame.columns.has_duplicates:
        duplicates = sorted({str(name) for name in frame.columns[frame.columns.duplicated()]})
        raise DataError("duplicate column names", field="columns", value=duplicates)
    if circumference_unit not in {"cm", "in"}:
        raise DataError(
            f"unsupported circumference_unit {circumference_unit!r}; expected 'cm' or 'in'",
            field="circumference_unit",
            value=circumference_unit,
        )
    spec = FIELD_MAP[city]

    required: List[str] = [spec["dbh"]]
    if spec.get("species_parts"):
        required.extend(spec["species_parts"])
    else:
        required.append(spec["species"])
    if spec["health"] is not None:
        required.append(spec["health"])
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise DataError(
            f"census frame for {city!r} is missing required field(s): {', '.join(missing)}",
            field="columns",
            value=missing,
            problems=[f"missing field {column!r}" for column in missing],
        )

    if frame.empty:
        out = pd.DataFrame(index=frame.index)
        out["species"] = pd.Series([], index=frame.index, dtype=object)
        out["dbh_cm"] = pd.Series([], index=frame.index, dtype=float)
        out["health_grade"] = pd.Series([], index=frame.index, dtype=object)
        out["health"] = pd.Series([], index=frame.index, dtype=float)
        out["lat"] = pd.Series([], index=frame.index, dtype=float)
        out["lon"] = pd.Series([], index=frame.index, dtype=float)
        out["city"] = pd.Series([], index=frame.index, dtype=object)
        return out

    out = pd.DataFrame(index=frame.index)

    if spec.get("species_parts"):
        genus, epithet = spec["species_parts"]
        species = (
            frame[genus].astype("string").str.strip()
            + " "
            + frame[epithet].astype("string").str.strip()
        ).str.strip()
        out["species"] = species.astype(object)
    else:
        species = frame[spec["species"]].astype("string").str.strip()
        out["species"] = species.astype(object)

    dbh = _numeric_series(frame[spec["dbh"]], name=spec["dbh"])
    unit = spec["dbh_unit"]
    if unit == "circumference":
        out["dbh_cm"] = to_db_cm(dbh / np.pi, circumference_unit)
    else:
        out["dbh_cm"] = to_db_cm(dbh, unit)

    if spec["health"] is None:
        out["health_grade"] = pd.NA
        out["health"] = np.nan
    else:
        out["health_grade"] = frame[spec["health"]]
        out["health"] = harmonise_health(out["health_grade"], city)

    lat, lon = _coordinates(frame, city, spec, geometry_centroids)
    out["lat"] = _bounded_coordinate(lat, name="lat")
    out["lon"] = _bounded_coordinate(lon, name="lon")
    out["city"] = city
    return out


def completeness(frame: pd.DataFrame, columns: Optional[Sequence[str]] = None) -> pd.Series:
    """Share of non-null values per row over ``columns`` (default: all but id).

    Used for the ``< 70 %`` completeness exclusion. Unknown columns raise
    :class:`DataError` instead of a bare ``KeyError``.
    """
    if not isinstance(frame, pd.DataFrame):
        raise DataError(
            "expected a pandas DataFrame",
            field="frame",
            value=type(frame).__name__,
        )
    if frame.columns.has_duplicates:
        duplicates = sorted({str(name) for name in frame.columns[frame.columns.duplicated()]})
        raise DataError("duplicate column names", field="columns", value=duplicates)
    if isinstance(columns, (str, bytes)):
        raise DataError(
            "columns must be a sequence of column names",
            field="columns",
            value=columns,
        )
    if columns is not None:
        try:
            cols = [str(name) for name in columns]
        except TypeError as error:
            raise DataError(
                "columns must be a sequence of column names",
                field="columns",
                value=type(columns).__name__,
            ) from error
    else:
        cols = [name for name in frame.columns if name not in {"grid_id", "city"}]
    if not cols:
        raise DataError("completeness requires at least one column", field="columns")
    duplicates = sorted({name for name in cols if cols.count(name) > 1})
    if duplicates:
        raise DataError(
            "duplicate column names requested", field="columns", value=duplicates
        )
    missing = [name for name in cols if name not in frame.columns]
    if missing:
        raise DataError(
            f"frame is missing column(s): {', '.join(missing)}",
            field="columns",
            value=missing,
        )
    return frame[cols].notna().mean(axis=1)
