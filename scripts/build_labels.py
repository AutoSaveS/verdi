"""Build the three proxy labels on a synthetic city and write the output table.

Usage:
    python scripts/build_labels.py --city nyc --cells 400 --out data/example_nyc.csv
    python scripts/build_labels.py --city nyc --cells 400 --seed 7 --out data/example_nyc.csv --force

The city is simulated, so the numbers validate the plumbing and the label
formulas, not any scientific claim. Replace the synthetic inputs with the
provider data listed in docs/data_sources.md to build the real tables.

The output is deterministic for a given ``--city``, ``--cells`` and
``--seed``, is written atomically (a failure never leaves a partial table),
and an existing ``--out`` file is only replaced when ``--force`` is passed.
Invalid arguments exit with status 2 (argparse) or 1 (validation/writing).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts._common import (  # noqa: E402
    EXIT_OK,
    ScriptError,
    cli,
    non_negative_int,
    positive_int,
    resolve_output,
    write_frame,
)
from verdi.config import (  # noqa: E402
    CITIES,
    validate_choice,
    validate_int,
    validate_seed,
)
from verdi.data.schema import columns  # noqa: E402
from verdi.labels.fusion import combine_availability_weighted  # noqa: E402
from verdi.labels.r_a import grid_r_a  # noqa: E402
from verdi.labels.r_b import NdviPair, grid_r_b  # noqa: E402
from verdi.labels.r_c import grid_r_c  # noqa: E402

#: Output extensions accepted by ``--out``.
OUTPUT_SUFFIXES = (".csv", ".parquet", ".tsv")
#: Label columns reported in the coverage summary.
LABELS = ("R_A", "R_B", "R_C")


def synthetic_census(city: str, cells: int, seed: int = 0) -> pd.DataFrame:
    """A synthetic per-tree census: ten trees per grid cell."""
    city = validate_choice(city, name="city", choices=CITIES)
    cells = validate_int(cells, name="cells", minimum=1)
    seed = validate_seed(seed)

    rng = np.random.default_rng(seed)
    n = cells * 10
    grid_ids = np.repeat([f"g{k:04d}" for k in range(cells)], 10)
    grades = {
        "nyc": ["Good", "Fair", "Poor"],
        "melbourne": [">20yr", "10-20yr"],
        "paris": [],
    }[city]
    return pd.DataFrame(
        {
            "grid_id": grid_ids,
            "species": rng.choice(
                ["Platanus x acerifolia", "Acer platanoides", "Tilia cordata"], n,
                p=[0.7, 0.2, 0.1],
            ),
            "health_grade": rng.choice(grades, n) if grades else None,
            "ndvi": rng.uniform(0.2, 0.85, n),
            "dbh_cm": rng.uniform(8, 70, n),
            "canopy_area_m2": rng.uniform(4, 60, n),
        }
    )


def build_table(city: str, cells: int, seed: int) -> pd.DataFrame:
    """Assemble the schema-ordered label table for one synthetic city."""
    trees = synthetic_census(city, cells, seed)
    rng = np.random.default_rng(seed + 1)
    grid_ids = [f"g{k:04d}" for k in range(cells)]

    # R*_A is unavailable where the census has no health field (Paris).
    if trees["health_grade"].isna().all():
        r_a = pd.Series(np.nan, index=grid_ids)
    else:
        r_a = grid_r_a(trees, city, canopy_area_col="canopy_area_m2")

    # R*_B: one synthetic heat-event pair per cell where a "cloud-free" flag holds.
    pairs = []
    for grid_id in grid_ids:
        if rng.random() < 0.6:
            pre = float(rng.uniform(0.3, 0.8))
            pairs.append(
                NdviPair(
                    grid_id=grid_id,
                    event_start=pd.Timestamp("2021-07-15"),
                    days_before=int(rng.integers(1, 10)),
                    days_after=int(rng.integers(1, 10)),
                    ndvi_pre=pre,
                    ndvi_post=float(np.clip(pre + rng.normal(0, 0.08), 0.05, 1.0)),
                    cloud_pct=float(rng.uniform(0, 30)),
                )
            )
    r_b = grid_r_b(pairs, grid_ids)

    # R*_C: the dominant species of a cell against the species baseline.
    cell_species = trees.groupby("grid_id")["species"].agg(
        lambda values: values.value_counts().idxmax()
    ).reindex(grid_ids)
    cell_ndvi = trees.groupby("grid_id")["ndvi"].mean().reindex(grid_ids)
    cell_ndvi = cell_ndvi.fillna(pd.Series(rng.uniform(0.2, 0.85, len(grid_ids)), index=grid_ids))
    r_c = grid_r_c(cell_ndvi, cell_species.fillna("Platanus x acerifolia"))

    table = pd.DataFrame(
        {
            "grid_id": grid_ids,
            "city": city,
            "R_A": r_a.reindex(grid_ids),
            "R_B": r_b.reindex(grid_ids),
            "R_C": r_c.reindex(grid_ids),
            "dominant_species": cell_species.fillna("Platanus x acerifolia"),
            "tree_count_obs": trees.groupby("grid_id")["ndvi"].size().reindex(grid_ids, fill_value=0),
        }
    )
    labels = table[list(LABELS)]
    table["R_fused"] = combine_availability_weighted(labels)
    for label in LABELS:
        table[f"{label}_available"] = table[label].notna()
    table["cross_city_holdout"] = False
    return table.reindex(columns=columns())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog="Exit status: 0 on success, 1 on a rejected argument or failed "
               "write, 2 on a malformed command line.",
    )
    parser.add_argument("--city", default="nyc", choices=sorted(CITIES))
    parser.add_argument("--cells", type=positive_int, default=400,
                        help="number of synthetic grid cells (>= 1)")
    parser.add_argument("--seed", type=non_negative_int, default=0,
                        help="seed; the same seed reproduces the same table")
    parser.add_argument("--out", default=None,
                        help="output path (.csv, .parquet or .tsv); "
                             "defaults to data/example_<city>.csv")
    parser.add_argument("--force", action="store_true",
                        help="overwrite --out when the file already exists")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    out = resolve_output(
        args.out,
        default=f"data/example_{args.city}.csv",
        suffixes=OUTPUT_SUFFIXES,
        overwrite=args.force,
    )
    if out is None:
        raise ScriptError("no output path resolved for --out")

    table = build_table(args.city, args.cells, args.seed)
    written = write_frame(table, out, overwrite=args.force)
    coverage = {label: f"{table[label].notna().mean():.0%}" for label in LABELS}
    print(f"wrote {written}: {len(table)} cells; label coverage {coverage}")
    print(f"city={args.city} cells={args.cells} seed={args.seed} (deterministic)")
    print("synthetic input: values are for testing the pipeline only")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(cli(main))
