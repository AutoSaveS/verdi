"""R*_B: short-term NDVI retention around qualifying heat events.

Supplementary Section S4.3. A qualifying heat event is at least three
consecutive days with daily maximum air temperature above the city-specific
95th percentile of the ERA5-Land record for 2018-2023. Retention is computed
from cloud-filtered Sentinel-2 pre/post pairs within 14 days:

    R*_B = 1 - |NDVI_post - NDVI_pre| / max(NDVI_pre, 0.2),  clipped to [0, 1]

Cells without a qualifying event or without a valid image pair are NaN.

The temperature aggregation, percentile base period, window anchor, cloud
filter and multi-event combination are arguments with stated defaults. The
builder obeys the label contract of :mod:`verdi.labels.contract`: the result
is a float ``R_B`` series in ``[0, 1]`` indexed by ``grid_id``, and a
malformed argument (a percentile outside ``(0, 100)``, a non-positive
retention floor, an unknown ``case``, a repeated cell or a pair belonging to a
cell outside ``grid_ids``) raises :class:`verdi.errors.LabelError`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..config import (
    R_B_CLIP,
    R_B_CLOUD_MAX_PCT,
    R_B_EVENT_MIN_DAYS,
    R_B_EVENT_PERCENTILE,
    R_B_NDVI_FLOOR,
    R_B_NDVI_WINDOW_DAYS,
)
from ..errors import LabelError
from .contract import ensure_label_series

#: Name of the label series this module builds.
LABEL_NAME = "R_B"

#: Accepted values of the multi-event combination rule.
CASES = ("mean", "last")


def daily_tmax(temperature: pd.Series, hours_per_day: int = 24) -> pd.Series:
    """Daily maximum of an hourly (or sub-daily) temperature series.

    Intended for ERA5-Land ``2m_temperature`` (t2m, K); the aggregation is a
    calendar-day maximum and assumes one entry per hour.
    """
    if not isinstance(temperature, pd.Series):
        raise LabelError(
            f"temperature must be a pandas Series, got {type(temperature).__name__}",
            label=LABEL_NAME,
        )
    if not isinstance(temperature.index, pd.DatetimeIndex):
        raise TypeError("temperature series must have a DatetimeIndex")
    if not pd.api.types.is_numeric_dtype(temperature) or pd.api.types.is_bool_dtype(temperature):
        raise LabelError(
            f"temperature must be numeric, got dtype {temperature.dtype}",
            label=LABEL_NAME,
        )
    return temperature.astype(float).resample("1D").max().dropna()


def detect_heat_events(
    tmax: pd.Series,
    percentile: float = R_B_EVENT_PERCENTILE,
    min_days: int = R_B_EVENT_MIN_DAYS,
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """Return runs of >= ``min_days`` consecutive days above ``percentile``.

    The percentile is taken over the series passed in: pass a summer-window
    series for a summer percentile, or the full year for an annual one. A
    percentile outside ``(0, 100)`` or a ``min_days`` below one is rejected,
    because either one would make the event definition vacuous.
    """
    if not math.isfinite(float(percentile)) or not 0.0 < float(percentile) < 100.0:
        raise LabelError(
            f"percentile must lie strictly between 0 and 100, got {percentile!r}",
            label=LABEL_NAME,
            value=percentile,
        )
    if isinstance(min_days, bool) or not isinstance(min_days, (int, np.integer)) or min_days < 1:
        raise LabelError(
            f"min_days must be an integer >= 1 (a heat event cannot last "
            f"{min_days!r} days), got {min_days!r}",
            label=LABEL_NAME,
            value=min_days,
        )
    if tmax.empty:
        return []
    threshold = float(np.nanpercentile(tmax.to_numpy(dtype=float), percentile))
    if not math.isfinite(threshold):
        return []
    above = (tmax > threshold).to_numpy()
    days = tmax.index

    events: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    start: Optional[int] = None
    for i, flag in enumerate(above):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= min_days:
                events.append((days[start], days[i - 1]))
            start = None
    if start is not None and len(above) - start >= min_days:
        events.append((days[start], days[-1]))
    return events


def retention(ndvi_pre: float, ndvi_post: float, floor: float = R_B_NDVI_FLOOR) -> float:
    """Supplementary Eq. S17, clipped to [0, 1].

    The absolute value in the numerator means a greening response also
    lowers the value. A missing or non-finite NDVI on either side returns
    ``NaN`` (the pair carries no retention information); a non-positive
    ``floor`` raises :class:`LabelError` because it would divide by zero for a
    near-zero pre-event NDVI.
    """
    if not math.isfinite(float(floor)) or float(floor) <= 0.0:
        raise LabelError(
            f"the retention denominator floor must be a finite number > 0, got {floor!r}",
            label=LABEL_NAME,
            value=floor,
        )
    if not np.isfinite(ndvi_pre) or not np.isfinite(ndvi_post):
        return float("nan")
    raw = 1.0 - abs(float(ndvi_post) - float(ndvi_pre)) / max(float(ndvi_pre), float(floor))
    return float(np.clip(raw, *R_B_CLIP))


@dataclass(frozen=True)
class NdviPair:
    """A pre/post Sentinel-2 pair associated with a heat event.

    ``days_before`` and ``days_after`` measure the distance of the two images
    from the event; a pair that falls outside the window or carries too much
    cloud is filtered by :func:`valid_pair` rather than rejected at
    construction, so a caller can pass a full candidate list. A blank cell
    identifier or a negative cloud percentage, which is never a usable pair,
    raises :class:`LabelError` right away.
    """
    grid_id: str
    event_start: pd.Timestamp
    days_before: int
    days_after: int
    ndvi_pre: float
    ndvi_post: float
    cloud_pct: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.grid_id, str) or not self.grid_id.strip():
            raise LabelError(
                f"a pair must name the grid cell it belongs to, got {self.grid_id!r}",
                label=LABEL_NAME,
                value=self.grid_id,
            )
        if not math.isfinite(float(self.cloud_pct)) or float(self.cloud_pct) < 0.0:
            raise LabelError(
                f"cloud_pct of cell {self.grid_id!r} must be a finite percentage >= 0, "
                f"got {self.cloud_pct!r}",
                label=LABEL_NAME,
                value=self.cloud_pct,
            )


def valid_pair(
    pair: NdviPair,
    window_days: int = R_B_NDVI_WINDOW_DAYS,
    cloud_max_pct: float = R_B_CLOUD_MAX_PCT,
) -> bool:
    """A pair is usable when it is within the window and cloud-free enough.

    The window and cloud ceiling are validated so a negative window or a
    negative ceiling fails loudly instead of silently discarding every pair.
    """
    if isinstance(window_days, bool) or not isinstance(window_days, (int, np.integer)) or window_days < 0:
        raise LabelError(
            f"window_days must be an integer >= 0, got {window_days!r}",
            label=LABEL_NAME,
            value=window_days,
        )
    if not math.isfinite(float(cloud_max_pct)) or float(cloud_max_pct) < 0.0:
        raise LabelError(
            f"cloud_max_pct must be a finite percentage >= 0, got {cloud_max_pct!r}",
            label=LABEL_NAME,
            value=cloud_max_pct,
        )
    return (
        pair.cloud_pct < cloud_max_pct
        and 0 <= pair.days_before <= window_days
        and 0 <= pair.days_after <= window_days
    )


def grid_r_b(
    pairs: Sequence[NdviPair],
    grid_ids: Optional[Sequence[str]] = None,
    case: str = "mean",
) -> pd.Series:
    """Per-cell ``R*_B`` from event/pair records.

    When a cell has several qualifying events, ``case="mean"`` averages the
    per-event retentions, ``"last"`` keeps the most recent event. Cells with
    no usable pair are NaN.

    ``case`` is checked before any pair is read, so a misspelled combination
    rule fails even when no pair is usable. When ``grid_ids`` is supplied, a
    pair for a cell outside it raises :class:`LabelError` instead of being
    dropped silently, and a repeated cell in ``grid_ids`` is rejected too.
    """
    if case not in CASES:
        raise LabelError(
            f"case must be one of {list(CASES)}, got {case!r}",
            label=LABEL_NAME,
            value=case,
        )
    if grid_ids is not None:
        index = pd.Index(list(grid_ids), name="grid_id")
        if index.has_duplicates:
            repeated = list(dict.fromkeys(index[index.duplicated()]))[:5]
            raise LabelError(
                f"grid_ids repeats the cells {repeated}; a cell carries one R*_B value",
                label=LABEL_NAME,
                problems=[f"repeated cells: {repeated}"],
            )
        stray = sorted({pair.grid_id for pair in pairs} - set(index))[:5]
        if stray:
            raise LabelError(
                f"pairs reference cells {stray} that are not in grid_ids; add them "
                "to grid_ids instead of losing those labels",
                label=LABEL_NAME,
                problems=[f"cells outside grid_ids: {stray}"],
            )
    else:
        index = pd.Index(sorted({pair.grid_id for pair in pairs}), name="grid_id")

    rows = []
    for pair in pairs:
        if not valid_pair(pair):
            continue
        rows.append(
            {
                "grid_id": pair.grid_id,
                "event_start": pair.event_start,
                "R_B": retention(pair.ndvi_pre, pair.ndvi_post),
            }
        )
    frame = pd.DataFrame(rows, columns=["grid_id", "event_start", "R_B"])
    if grid_ids is not None:
        index = pd.Index(grid_ids, name="grid_id")
    else:
        index = pd.Index(sorted(set(pairs[i].grid_id for i in range(len(pairs)))), name="grid_id")
    if frame.empty:
        return pd.Series(np.nan, index=index, dtype=float)

    if case == "mean":
        out = frame.groupby("grid_id")["R_B"].mean()
    elif case == "last":
        out = (
            frame.sort_values("event_start")
            .groupby("grid_id")["R_B"]
            .last()
        )
    else:
        raise ValueError("case must be 'mean' or 'last'")
    return out.reindex(index).astype(float)
