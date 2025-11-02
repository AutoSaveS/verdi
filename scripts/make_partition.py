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

#: Output extensions accepted by ``--out``.
OUTPUT_SUFFIXES = (".csv",)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog="Exit status: 0 on success, 1 on a rejected argument or failed "
               "write, 2 on a malformed command line.",
    )
    parser.add_argument("--city", default="nyc", choices=sorted(CITIES))
    parser.add_argument("--delta", type=positive_int, default=DELTA_M,
                        help="cell size in metres (>= 1)")
    parser.add_argument("--seed", type=non_negative_int, default=PARTITION_SEED,
                        help="seed of the block shuffle")
    parser.add_argument("--fractions", type=split_fractions, default=SPLIT_FRACTIONS,
                        metavar="TRAIN,VAL,TEST",
                        help="split proportions summing to 1, e.g. 0.7,0.15,0.15")
    parser.add_argument("--out", default=None,
                        help="output CSV path for the per-cell partition")
    parser.add_argument("--force", action="store_true",
                        help="overwrite --out when the file already exists")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    out = resolve_output(
        args.out,
        suffixes=OUTPUT_SUFFIXES,
        overwrite=args.force,
    )

    grid = city_grid(args.city, delta_m=args.delta)
    result = make_partition(grid, fractions=args.fractions, seed=args.seed)
    summary = summarise(result)
    print(f"{args.city} at {args.delta} m: {grid.n_cells} cells in a "
          f"{grid.n_x} x {grid.n_y} grid (seed {result.seed})")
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
