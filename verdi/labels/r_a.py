"""R*_A: relative cross-environment condition (Supplementary Section S4.3).

    P_i = 0.4 h_i + 0.4 n_i + 0.2 d_i

for every tree of a species with at least 500 individuals, where ``h`` is the
harmonised census health grade, ``n`` the within-species NDVI percentile and
``d`` the within-species DBH percentile. Grid cells then receive

    R*_A = rank(mean P) / N_s

with multi-species grids averaged by canopy area. Rank, percentile and
eligibility settings are documented on the functions below.

The builder obeys the label contract of :mod:`verdi.labels.contract`: the
result is a float ``R_A`` series in ``[0, 1]`` indexed by ``grid_id``, cells
without an eligible tree are ``NaN``, and a malformed input (missing columns,
unmapped health grades, non-numeric measurements, negative canopy area) raises
:class:`verdi.errors.LabelError` naming what to fix.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..config import HEALTH_GRADES, R_A_MIN_SPECIES_N, R_A_WEIGHTS
from ..errors import LabelError
from .contract import ensure_label_series

#: Columns expected in the per-tree frame.
REQUIRED_COLUMNS = ("grid_id", "species", "health_grade", "ndvi", "dbh_cm")

#: Columns the composite is computed from and their required dtypes.
NUMERIC_COLUMNS = ("ndvi", "dbh_cm")

#: Name of the label series this module builds.
LABEL_NAME = "R_A"


def harmonise_health(grades: pd.Series, city: str) -> pd.Series:
    """Map census health classes to [0, 1] using the field mapping (Supplementary Table S7).

    Paris has no census health field, so ``R*_A`` is unavailable there and no
    substitute weights are used. An unknown city, a city with an empty mapping
    or a grade with no harmonised value raises :class:`LabelError`; the message
    names the grades that still need an entry in ``HEALTH_GRADES``.
    """
    if city not in HEALTH_GRADES:
        raise LabelError(
            f"no health-grade mapping is defined for city {city!r}; known cities "
            f"are {sorted(HEALTH_GRADES)}",
            label=LABEL_NAME,
            value=city,
        )
    mapping: Dict[str, float] = HEALTH_GRADES[city]
    if not mapping:
        raise LabelError(
            f"no census health field is harmonised for {city!r}; R*_A is "
            "unavailable for this city (Supplementary Section S4.3)",
            label=LABEL_NAME,
            value=city,
        )
    if not isinstance(grades, pd.Series):
        raise LabelError(
            f"health grades must be a pandas Series, got {type(grades).__name__}",
            label=LABEL_NAME,
        )
    unknown = sorted(set(grades.dropna().unique()) - set(mapping))
    if unknown:
        raise LabelError(
            f"health grades {unknown} have no harmonised value for "
            f"{city!r}; add them to HEALTH_GRADES",
            label=LABEL_NAME,
            problems=[f"unmapped grades for {city!r}: {unknown}"],
        )
    return grades.map(mapping).astype(float)


def within_species_percentile(values: pd.Series) -> pd.Series:
    """Percentile rank within a species, in (0, 1].

    ``pandas.rank(pct=True)`` with average ties, so a species of n trees
    spans 1/n .. 1.
    """
    return values.rank(pct=True, method="average")


def _check_tree_columns(trees: pd.DataFrame) -> None:
    """Require the per-tree columns and numeric measurements of R*_A."""
    if not isinstance(trees, pd.DataFrame):
        raise LabelError(
            f"the per-tree frame must be a pandas DataFrame, got {type(trees).__name__}",
            label=LABEL_NAME,
        )
    missing = [c for c in REQUIRED_COLUMNS if c not in trees.columns]
    if missing:
        raise LabelError(
            f"per-tree frame is missing {missing}; R*_A needs {list(REQUIRED_COLUMNS)}",
            label=LABEL_NAME,
            problems=[f"missing columns: {missing}"],
        )
    problems: List[str] = []
    for column in NUMERIC_COLUMNS:
        raw = trees[column]
        if not pd.api.types.is_numeric_dtype(raw) or pd.api.types.is_bool_dtype(raw):
            problems.append(f"{column} must be numeric, got dtype {raw.dtype}")
    if problems:
        raise LabelError.from_problems(
            problems, header="R*_A needs numeric tree measurements"
        )


def tree_composite(trees: pd.DataFrame, city: str) -> pd.DataFrame:
    """Add ``health``, ``n_pct``, ``d_pct`` and ``P_i`` to a per-tree frame.

    Only species with at least ``R_A_MIN_SPECIES_N`` individuals are scored;
    trees of smaller species are kept but marked ``eligible=False``. An empty
    frame comes back with the four columns added but no rows, so a city
    without census trees yields no cell rather than an error.
    """
    _check_tree_columns(trees)
    if trees.empty:
        out = trees.copy()
        out["health"] = pd.Series(index=out.index, dtype=float)
        out["eligible"] = pd.Series(index=out.index, dtype=bool)
        out["n_pct"] = pd.Series(index=out.index, dtype=float)
        out["d_pct"] = pd.Series(index=out.index, dtype=float)
        out["P_i"] = pd.Series(index=out.index, dtype=float)
        return out

    out = trees.copy()
    out["health"] = harmonise_health(out["health_grade"], city)

    species_n = out.groupby("species")["species"].transform("size")
    out["eligible"] = species_n >= R_A_MIN_SPECIES_N

    scored = out[out["eligible"]]
    if scored.empty:
        out["n_pct"] = np.nan
        out["d_pct"] = np.nan
        out["P_i"] = np.nan
        return out

    group = scored.groupby("species")
    out.loc[scored.index, "n_pct"] = group["ndvi"].transform(within_species_percentile)
    out.loc[scored.index, "d_pct"] = group["dbh_cm"].transform(within_species_percentile)
    out["P_i"] = (
        R_A_WEIGHTS["health"] * out["health"]
        + R_A_WEIGHTS["ndvi_pct"] * out["n_pct"]
        + R_A_WEIGHTS["dbh_pct"] * out["d_pct"]
    )
    out.loc[~out["eligible"], "P_i"] = np.nan
    return out


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    """Canopy-area-weighted mean; falls back to the plain mean without areas."""
    mask = values.notna()
    if not mask.any():
        return np.nan
    v, w = values[mask], weights[mask]
    if w.isna().any() or float(w.sum()) <= 0.0:
        return float(v.mean())
    return float(np.average(v, weights=w))


def _check_canopy_area(frame: pd.DataFrame, column: str) -> None:
    """Reject a canopy-area column that cannot weight a mean."""
    areas = frame[column]
    if not pd.api.types.is_numeric_dtype(areas) or pd.api.types.is_bool_dtype(areas):
        raise LabelError(
            f"canopy area column {column!r} must be numeric, got dtype {areas.dtype}",
            label=LABEL_NAME,
            value=column,
        )
    negative = areas[areas.notna() & (areas < 0.0)]
    if not negative.empty:
        shown = ", ".join(f"{idx}={val:g}" for idx, val in list(negative.items())[:5])
        raise LabelError(
            f"canopy area column {column!r} has {len(negative)} negative value(s): "
            f"{shown}; areas are areas, so weight them by a non-negative number",
            label=LABEL_NAME,
            value=column,
            problems=[f"negative canopy areas: {len(negative)}"],
        )


def grid_r_a(
    trees: pd.DataFrame,
    city: str,
    canopy_area_col: Optional[str] = "canopy_area_m2",
) -> pd.Series:
    """Compute ``R*_A`` per grid cell.

    Multi-species grids are averaged by canopy area. The
    grid-level rank normalization uses ascending average ranks over the cells
    that receive a value, divided by the number of such cells; cells with no
    eligible tree return NaN.

    ``N_s`` is the number of scored cells and the rank is ascending (higher
    composite condition ranks higher). When ``canopy_area_col`` names a column
    of the frame the cell means are weighted by it, and negative or
    non-numeric areas raise :class:`LabelError`; when the column is absent (or
    ``None``) the plain mean is used, which the returned series makes visible
    as unweighted cell values.
    """
    scored = tree_composite(trees, city)
    area_col = canopy_area_col if canopy_area_col in scored.columns else None
    if area_col is not None:
        _check_canopy_area(scored, area_col)

    def _weights(frame: pd.DataFrame) -> pd.Series:
        if area_col is None:
            return pd.Series(np.nan, index=frame.index)
        return frame[area_col]

    cell_mean_values = {}
    for grid_id, frame in scored.groupby("grid_id", sort=True):
        if frame["species"].nunique() == 1:
            cell_mean_values[grid_id] = _weighted_mean(frame["P_i"], _weights(frame))
            continue
        # Multi-species grids: average the species means by canopy area.
        species_means, species_areas = [], []
        for _, group in frame.groupby("species"):
            species_means.append(_weighted_mean(group["P_i"], _weights(group)))
            species_areas.append(float(group[area_col].sum()) if area_col else np.nan)
        cell_mean_values[grid_id] = _weighted_mean(
            pd.Series(species_means, dtype=float), pd.Series(species_areas, dtype=float)
        )
    cell_mean = pd.Series(cell_mean_values, dtype=float)
    cell_mean.index.name = "grid_id"

    n_s = int(cell_mean.notna().sum())
    if n_s == 0:
        return ensure_label_series(cell_mean.astype(float), name=LABEL_NAME)
    ranks = cell_mean.rank(method="average", ascending=True, na_option="keep")
    return ensure_label_series((ranks / n_s).astype(float), name=LABEL_NAME)
