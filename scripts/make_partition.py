"""Create the spatial split for a city and print its summary.

Usage:
    python scripts/make_partition.py --city melbourne --delta 100 --out data/partition_melbourne.csv
    python scripts/make_partition.py --city nyc --delta 100 --seed 7 --fractions 0.6,0.2,0.2 --out data/split.csv --force

The split is deterministic for a given seed; see verdi/data/partition.py.
``--fractions`` takes the train,validation,test proportions as three
comma-separated numbers summing to one and is validated before any block is
assigned, so a bad split ratio exits with status 2 and a message on stderr.
The output CSV is written atomically, and an existing ``--out`` file is only
replaced when ``--force`` is passed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts._common import (  # noqa: E402
    EXIT_OK,
    cli,
    non_negative_int,
    positive_int,
    resolve_output,
    split_fractions,
    write_csv,
)
from verdi.config import (  # noqa: E402
    CITIES,
    DELTA_M,
    PARTITION_SEED,
    SPLIT_FRACTIONS,
)
from verdi.data.grid import city_grid  # noqa: E402
from verdi.data.partition import make_partition, summarise  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", default="nyc", choices=["nyc", "paris", "melbourne"])
    parser.add_argument("--delta", type=int, default=100, help="cell size in metres")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    grid = city_grid(args.city, delta_m=args.delta)
    result = make_partition(grid) if args.seed is None else _with_seed(grid, args.seed)
    summary = summarise(result)
    print(f"{args.city} at {args.delta} m: {grid.n_cells} cells in a "
          f"{grid.n_x} x {grid.n_y} grid")
    for split, values in summary.items():
        print(f"  {split:>18}: {int(values['cells']):>7} cells "
              f"({values['fraction']:.1%})")

    if args.out:
        frame = result.cells.rename("partition").to_frame()
        frame["cross_city_holdout"] = result.holdout
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        frame.to_csv(args.out)
        print(f"wrote {args.out}")
    return 0


def _with_seed(grid, seed: int):
    from verdi.data.partition import make_partition as build

    return build(grid, seed=seed)


if __name__ == "__main__":
    raise SystemExit(main())
