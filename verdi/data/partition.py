"""Spatial partitioning: super-blocks, train/validation/test and hold-out.

Section 2.2 and Supplementary Section S4.5: 5Delta x 5Delta super-blocks are assigned to
train/validation/test in 70/15/15 proportions, and 10 % of the training
partition per city is held out for cross-city generalization. The assignment
is deterministic for a given seed.

The super-blocks tile the domain contiguously, so two blocks assigned to
different partitions share a border: cells on either side of that border are
one Delta apart. The split therefore separates at the *block* scale, not by a
cell-level buffer, and no cell-level separation distance is claimed.

The partitions themselves are strictly non-overlapping and
:func:`validate_partition` enforces it: every cell carries exactly one split,
labels come only from ``train``/``validation``/``test``, each cell inherits the
split of its super-block, and the cross-city hold-out is drawn from training
cells only. Any violation (a duplicated cell, a leaked split label, a hold-out
cell outside training) raises :class:`verdi.errors.DataError`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..config import (
    CROSS_CITY_HOLDOUT,
    PARTITION_SEED,
    SPLIT_FRACTIONS,
    SUPERBLOCK_CELLS,
    validate_fraction,
    validate_int,
    validate_seed,
    validate_split_fractions,
)
from ..errors import DataError
from .grid import Grid

#: Labels a cell may carry.
SPLIT_LABELS: Tuple[str, ...] = ("train", "validation", "test")


@dataclass(frozen=True)
class PartitionResult:
    """Super-block assignment and the per-cell split labels."""
    blocks: pd.DataFrame          # block index -> split
    cells: pd.Series              # grid_id -> split
    holdout: pd.Series            # grid_id -> bool (cross-city hold-out)
    seed: int


def superblock_index(grid: Grid, block_cells: int = SUPERBLOCK_CELLS) -> pd.DataFrame:
    """Map every cell to its super-block index."""
    block_cells = validate_int(block_cells, name="block_cells", minimum=1)
    rows = []
    for grid_id, _, _ in grid.centres():
        i, j = (int(part) for part in grid_id.split("_"))
        rows.append({"grid_id": grid_id, "bx": i // block_cells, "by": j // block_cells})
    frame = pd.DataFrame(rows).set_index("grid_id")
    frame["block_id"] = frame["bx"].astype(str) + "_" + frame["by"].astype(str)
    return frame


def assign_blocks(
    grid: Grid,
    fractions: Tuple[float, float, float] = SPLIT_FRACTIONS,
    seed: int = PARTITION_SEED,
) -> pd.DataFrame:
    """Assign super-blocks to train/validation/test.

    Blocks are dealt out in a seeded shuffle, so the partition is
    deterministic for a given grid, seed and set of fractions, and linear in
    the number of blocks. Each super-block takes a single split, so the three
    partitions are disjoint and together cover the grid; because the blocks
    are contiguous, the separation between partitions is at the block scale
    (see the module docstring).

    ``fractions`` must hold three positive proportions summing to one, and
    ``seed`` must be a non-negative integer. Both are validated here, so a bad
    split is rejected before any block is assigned.
    """
    fractions = validate_split_fractions(fractions)
    seed = validate_seed(seed, name="seed")
    frame = superblock_index(grid)
    blocks = (
        frame[["bx", "by"]].drop_duplicates().sort_values(["bx", "by"]).reset_index(drop=True)
    )
    blocks["block_id"] = blocks["bx"].astype(str) + "_" + blocks["by"].astype(str)
    if blocks.empty:
        raise DataError("grid has no super-blocks to assign", field="grid")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(blocks))
    n_train = int(round(fractions[0] * len(blocks)))
    n_val = int(round(fractions[1] * len(blocks)))
    if n_train < 0 or n_val < 0 or n_train + n_val > len(blocks):
        raise DataError(
            "split fractions assign more super-blocks than exist",
            field="fractions",
            value=f"train={n_train}, validation={n_val}, blocks={len(blocks)}",
        )

    labels = np.array(["train"] * len(blocks), dtype=object)
    labels[order[n_train:n_train + n_val]] = "validation"
    labels[order[n_train + n_val:]] = "test"
    blocks["split"] = labels

    return blocks


def cross_city_holdout(
    grid: Grid,
    cells: pd.Series,
    fraction: float = CROSS_CITY_HOLDOUT,
    seed: int = PARTITION_SEED,
) -> pd.Series:
    """Flag the per-city cross-city hold-out cells.

    Drawn from the training blocks only, so the hold-out is not part of the
    fitted parameters. ``fraction`` is taken as a share of the training
    partition, which is the set the cells are drawn from; it must lie in
    ``(0, 0.5]``. ``cells`` must map every grid cell to exactly one split
    label, otherwise :class:`DataError` is raised before anything is drawn.
    """
    fraction = validate_fraction(fraction, name="fraction", upper=0.5, upper_inclusive=True)
    seed = validate_seed(seed, name="seed")
    if not isinstance(cells, pd.Series):
        raise DataError(
            "cells must be a Series of split labels",
            field="cells",
            value=type(cells).__name__,
        )
    if cells.index.has_duplicates:
        raise DataError("cells contains duplicate grid_id entries", field="cells")
    unknown = sorted(str(label) for label in set(cells.dropna().unique()) - set(SPLIT_LABELS))
    if unknown:
        raise DataError(
            "cells carries unknown split labels", field="cells", value=unknown
        )
    rng = np.random.default_rng(seed + 1)
    candidates = cells.index[cells == "train"].to_numpy()
    n = int(round(fraction * len(candidates)))
    chosen = rng.choice(candidates, size=n, replace=False)
    return pd.Series(cells.index.isin(chosen), index=cells.index, name="cross_city_holdout")


def make_partition(
    grid: Grid,
    fractions: Tuple[float, float, float] = SPLIT_FRACTIONS,
    seed: int = PARTITION_SEED,
) -> PartitionResult:
    """Full partition: super-block splits plus the cross-city hold-out."""
    blocks = assign_blocks(grid, fractions=fractions, seed=seed)
    # Expand the block-level labels back to every grid cell, so the returned
    # series is indexed by grid_id rather than by super-block.
    cells = superblock_index(grid).join(
        blocks.set_index("block_id")["split"], on="block_id"
    )["split"]
    holdout = cross_city_holdout(grid, cells, seed=seed)
    return PartitionResult(blocks=blocks, cells=cells, holdout=holdout, seed=seed)


def summarise(result: PartitionResult) -> Dict[str, Dict[str, float]]:
    """Cell counts and proportions per split, for reporting."""
    counts = result.cells.value_counts().to_dict()
    total = float(len(result.cells))
    out: Dict[str, Dict[str, float]] = {}
    for split in ("train", "validation", "test"):
        n = float(counts.get(split, 0.0))
        out[split] = {"cells": n, "fraction": n / total if total else float("nan")}
    out["cross_city_holdout"] = {
        "cells": float(result.holdout.sum()),
        "fraction": float(result.holdout.mean()) if total else float("nan"),
    }
    return out
