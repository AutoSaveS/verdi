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


def _require_grid(grid: object, *, name: str = "grid") -> Grid:
    """Reject anything that is not a :class:`Grid` before touching it."""
    if not isinstance(grid, Grid):
        raise DataError("expected a Grid", field=name, value=type(grid).__name__)
    return grid


@dataclass(frozen=True)
class PartitionResult:
    """Super-block assignment and the per-cell split labels."""
    blocks: pd.DataFrame          # block index -> split
    cells: pd.Series              # grid_id -> split
    holdout: pd.Series            # grid_id -> bool (cross-city hold-out)
    seed: int


def superblock_index(grid: Grid, block_cells: int = SUPERBLOCK_CELLS) -> pd.DataFrame:
    """Map every cell to its super-block index."""
    grid = _require_grid(grid)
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
    n_test = len(blocks) - n_train - n_val
    if n_train < 0 or n_val < 0 or n_train + n_val > len(blocks):
        raise DataError(
            "split fractions assign more super-blocks than exist",
            field="fractions",
            value=f"train={n_train}, validation={n_val}, blocks={len(blocks)}",
        )
    if len(blocks) >= len(SPLIT_LABELS) and min(n_train, n_val, n_test) < 1:
        raise DataError(
            "too few super-blocks to populate train, validation and test",
            field="grid",
            value=(
                f"blocks={len(blocks)}, train={n_train}, "
                f"validation={n_val}, test={n_test}"
            ),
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
    grid = _require_grid(grid)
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
    missing_labels = int(cells.isna().sum())
    if missing_labels:
        raise DataError(
            "cells carries missing split labels",
            field="cells",
            value=f"{missing_labels} missing label(s)",
        )
    rng = np.random.default_rng(seed + 1)
    # Sort candidates by grid id so the draw depends only on the set of
    # training cells, not on the row order of the input Series.
    candidates = np.sort(cells.index[cells == "train"].astype(str).to_numpy())
    n = int(round(fraction * len(candidates)))
    if n == 0:
        return pd.Series(False, index=cells.index, name="cross_city_holdout")
    chosen = rng.choice(candidates, size=n, replace=False)
    return pd.Series(cells.index.astype(str).isin(chosen), index=cells.index,
                     name="cross_city_holdout")


def validate_partition(
    blocks: pd.DataFrame,
    cells: pd.Series,
    holdout: Optional[pd.Series] = None,
    block_of_cell: Optional[pd.Series] = None,
) -> None:
    """Raise :class:`DataError` if the partitions overlap or leak.

    Checks that the block table is well formed (one row per block, labels from
    :data:`SPLIT_LABELS`), that every cell carries exactly one known split,
    that each cell inherits the split of its super-block (when
    ``block_of_cell`` is given) and that no hold-out cell lies outside the
    training partition (when ``holdout`` is given). Every problem found is
    reported in one :class:`DataError`.
    """
    problems: List[str] = []
    if not isinstance(blocks, pd.DataFrame):
        raise DataError(
            "blocks must be a DataFrame",
            field="blocks",
            value=type(blocks).__name__,
        )
    for column in ("block_id", "split"):
        if column not in blocks.columns:
            raise DataError(
                f"blocks must have a {column!r} column",
                field="blocks",
                value=list(blocks.columns),
            )
    if blocks.empty:
        problems.append("blocks is empty")
    if blocks["block_id"].duplicated().any():
        duplicates = blocks.loc[blocks["block_id"].duplicated(keep=False), "block_id"]
        examples = sorted({str(value) for value in duplicates.unique()})[:5]
        problems.append(f"super-blocks assigned more than once: {examples}")
    missing_blocks = int(blocks["split"].isna().sum())
    if missing_blocks:
        problems.append(f"super-blocks with a missing split: {missing_blocks}")
    unknown_blocks = sorted(
        str(label) for label in set(blocks["split"].dropna().unique()) - set(SPLIT_LABELS)
    )
    if unknown_blocks:
        problems.append(f"unknown super-block split labels: {unknown_blocks}")

    if not isinstance(cells, pd.Series):
        problems.append("cells must be a Series of split labels")
    else:
        if cells.index.has_duplicates:
            duplicates = cells.index[cells.index.duplicated(keep=False)]
            examples = sorted({str(value) for value in duplicates.unique()})[:5]
            problems.append(f"cells assigned to more than one row: {examples}")
        missing_cells = int(cells.isna().sum())
        if missing_cells:
            problems.append(f"cells missing a split label: {missing_cells}")
        unknown_cells = sorted(
            str(label) for label in set(cells.dropna().unique()) - set(SPLIT_LABELS)
        )
        if unknown_cells:
            problems.append(f"unknown cell split labels: {unknown_cells}")

        if block_of_cell is not None:
            mapping = pd.Series(block_of_cell)
            missing = cells.index[~cells.index.isin(mapping.index)]
            if len(missing):
                problems.append(
                    f"{len(missing)} cell(s) have no super-block mapping, e.g. "
                    f"{[str(value) for value in missing[:5]]}"
                )
            block_labels = blocks.set_index("block_id")["split"]
            expected = mapping.reindex(cells.index).map(block_labels)
            mismatched = cells.ne(expected) & expected.notna()
            if mismatched.any():
                examples = sorted({str(value) for value in cells[mismatched].unique()})[:5]
                problems.append(
                    f"{int(mismatched.sum())} cell(s) carry a split different from their "
                    f"super-block, e.g. {examples}"
                )
            unassigned = expected.isna()
            if unassigned.any():
                problems.append(
                    f"{int(unassigned.sum())} cell(s) belong to an unassigned super-block"
                )

        if holdout is not None:
            flags = pd.Series(holdout)
            if not flags.index.equals(cells.index):
                problems.append("hold-out flags must be indexed like the cell split")
            else:
                missing_flags = int(flags.isna().sum())
                invalid = sorted({
                    repr(value) for value in flags.dropna().unique()
                    if not isinstance(value, (bool, np.bool_))
                    and not (
                        isinstance(value, (int, np.integer, float, np.floating))
                        and float(value) in (0.0, 1.0)
                    )
                })
                if missing_flags:
                    problems.append(
                        f"hold-out flags contain {missing_flags} missing value(s)"
                    )
                elif invalid:
                    problems.append(
                        f"hold-out flags must be boolean, e.g. {invalid[:5]}"
                    )
                else:
                    leaked = flags.astype(bool) & cells.notna() & cells.ne("train")
                    if leaked.any():
                        examples = sorted({str(value) for value in cells[leaked].unique()})[:5]
                        problems.append(
                            f"{int(leaked.sum())} hold-out cell(s) fall outside the training "
                            f"partition, e.g. {examples}"
                        )

    if problems:
        raise DataError.from_problems(problems, header="invalid partition")


def make_partition(
    grid: Grid,
    fractions: Tuple[float, float, float] = SPLIT_FRACTIONS,
    seed: int = PARTITION_SEED,
) -> PartitionResult:
    """Full partition: super-block splits plus the cross-city hold-out."""
    blocks = assign_blocks(grid, fractions=fractions, seed=seed)
    # Expand the block-level labels back to every grid cell, so the returned
    # series is indexed by grid_id rather than by super-block.
    cell_blocks = superblock_index(grid)
    cells = cell_blocks.join(
        blocks.set_index("block_id")["split"], on="block_id"
    )["split"]
    if cells.isna().any():
        raise DataError(
            f"{int(cells.isna().sum())} cell(s) have no super-block split",
            field="cells",
        )
    holdout = cross_city_holdout(grid, cells, seed=seed)
    validate_partition(blocks, cells, holdout=holdout, block_of_cell=cell_blocks["block_id"])
    return PartitionResult(blocks=blocks, cells=cells, holdout=holdout, seed=seed)


def summarise(result: PartitionResult) -> Dict[str, Dict[str, float]]:
    """Cell counts and proportions per split, for reporting."""
    if not isinstance(result, PartitionResult):
        raise DataError(
            "expected a PartitionResult",
            field="result",
            value=type(result).__name__,
        )
    if not isinstance(result.cells, pd.Series):
        raise DataError(
            "PartitionResult.cells must be a Series",
            field="cells",
            value=type(result.cells).__name__,
        )
    if not isinstance(result.holdout, pd.Series):
        raise DataError(
            "PartitionResult.holdout must be a Series",
            field="holdout",
            value=type(result.holdout).__name__,
        )
    if not result.holdout.index.equals(result.cells.index):
        raise DataError(
            "PartitionResult.holdout must be indexed like cells",
            field="holdout",
        )
    if result.holdout.index.has_duplicates:
        raise DataError(
            "PartitionResult.holdout has duplicate grid ids",
            field="holdout",
        )
    counts = result.cells.value_counts().to_dict()
    total = float(len(result.cells))
    out: Dict[str, Dict[str, float]] = {}
    for split in SPLIT_LABELS:
        n = float(counts.get(split, 0.0))
        out[split] = {"cells": n, "fraction": n / total if total else float("nan")}
    out["cross_city_holdout"] = {
        "cells": float(result.holdout.sum()),
        "fraction": float(result.holdout.mean()) if total else float("nan"),
    }
    return out
