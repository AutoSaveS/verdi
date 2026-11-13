"""Agreement between the proxy labels that follows from their construction alone.

R*_A includes the within-species NDVI percentile and R*_C is computed from
within-species NDVI, so the two labels agree partly by construction. This
script runs the label code on simulated cities to measure that agreement.

Each simulated cell has a latent condition that sets its greenness. The census
health grade of each tree is linked to that condition with strength ``link``:
at ``link = 0`` the health grade carries no information about the tree, so any
agreement between R*_A and R*_C comes from the shared NDVI component. DBH is
independent of condition. Spearman correlations are averaged over seeds.

    python scripts/label_overlap.py --cells 4000 --seeds 5
    python scripts/label_overlap.py --cells 4000 --seeds 5 --out data/overlap.csv
    python scripts/label_overlap.py --figure label_overlap.pdf   # also draw the figure

Seeds run from ``--seed`` to ``--seed + --seeds - 1``, so a run is reproducible
for a given command line. ``--out`` writes the overlap statistics as a CSV and
is written atomically; ``--out`` and ``--figure`` may not name the same file.
``--figure`` needs matplotlib and accepts ``.pdf`` or ``.png``.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts._common import (  # noqa: E402
    EXIT_OK,
    ScriptError,
    atomic_write,
    cli,
    non_negative_int,
    positive_int,
    require_distinct_outputs,
    resolve_output,
    write_csv,
)
from verdi.config import (  # noqa: E402
    HEALTH_GRADES,
    validate_fraction,
    validate_int,
    validate_real,
    validate_seed,
)
from verdi.errors import ConfigError  # noqa: E402
from verdi.labels import grid_r_a, grid_r_c, retention  # noqa: E402

SPECIES = "Platanus x acerifolia"
#: Census health grades, in the order the shares are reported.
GRADES = ("Good", "Fair", "Poor")
#: Grade shares of the baseline scenario (Good/Fair/Poor = 70/22/8 %).
BASE_SHARES: Dict[str, float] = {"Good": 0.70, "Fair": 0.22, "Poor": 0.08}
#: Alternative grade shares probed at link = 0.
ALTERNATIVE_SHARES: Tuple[Dict[str, float], ...] = (
    {"Good": 0.90, "Fair": 0.08, "Poor": 0.02},
    {"Good": 0.50, "Fair": 0.30, "Poor": 0.20},
)
#: Health-condition link strengths reported in the table.
LINKS: Tuple[float, ...] = (0.0, 0.2, 0.4, 0.6)
#: Minimum cells so the single simulated species clears the 500-tree R*_A threshold.
MIN_CELLS = 200
#: Output extensions accepted by --out and --figure.
OUTPUT_SUFFIXES = (".csv",)
FIGURE_SUFFIXES = (".pdf", ".png")
#: Columns of the optional CSV of overlap statistics.
SUMMARY_COLUMNS = (
    "analysis", "link", "grade_shares", "seeds",
    "r_a_vs_r_c_mean", "r_a_vs_r_c_sd",
    "health_vs_r_c_mean", "health_vs_r_c_sd",
    "r_b_vs_r_c_mean", "r_b_vs_r_c_sd",
)


def validate_shares(shares: object) -> Dict[str, float]:
    """Return the grade shares if they cover Good/Fair/Poor and sum to one."""
    if not isinstance(shares, Mapping):
        raise ConfigError(
            f"grade shares must be a mapping, got {type(shares).__name__}",
            field="shares",
            value=shares,
        )
    missing = [grade for grade in GRADES if grade not in shares]
    unexpected = [str(key) for key in shares if key not in GRADES]
    if missing or unexpected:
        raise ConfigError(
            "grade shares must cover exactly Good, Fair and Poor",
            field="shares",
            value={"missing": missing, "unexpected": unexpected},
        )
    values = {
        grade: validate_real(shares[grade], name=f"shares[{grade}]", minimum=0.0, maximum=1.0)
        for grade in GRADES
    }
    total = sum(values.values())
    if abs(total - 1.0) > 1e-6:
        raise ConfigError(
            f"grade shares must sum to 1, got {total:g}",
            field="shares",
            value=values,
        )
    return values


def shares_label(shares: Mapping[str, float]) -> str:
    """Grade shares as ``"Good/Fair/Poor"`` percentages, e.g. ``"70/22/8"``."""
    return "/".join(f"{int(round(100 * shares[grade]))}" for grade in GRADES)


def spearman(left, right) -> float:
    """Spearman rank correlation of two equal-length series, NaN if undefined.

    Computed from average ranks and Pearson's correlation so the script does
    not need SciPy; pairs with a missing or non-finite value are dropped, and
    fewer than three pairs or a constant series give ``NaN``.
    """
    try:
        a = pd.Series(np.asarray(left, dtype=float)).reset_index(drop=True)
        b = pd.Series(np.asarray(right, dtype=float)).reset_index(drop=True)
    except (TypeError, ValueError):
        raise ScriptError("spearman inputs must be numeric sequences") from None
    if len(a) != len(b):
        raise ScriptError(
            f"spearman needs equal-length inputs, got {len(a)} and {len(b)}"
        )
    mask = np.isfinite(a.to_numpy(dtype=float)) & np.isfinite(b.to_numpy(dtype=float))
    if int(mask.sum()) < 3:
        return float("nan")
    value = a[mask].rank(method="average").corr(b[mask].rank(method="average"))
    if value is None or not np.isfinite(value):
        return float("nan")
    return float(value)


def simulate_city(link: float, shares: Mapping[str, float], n_cells: int, seed: int) -> pd.DataFrame:
    """Cell-level R*_A, R*_C and mean census health for one simulated city."""
    link = validate_fraction(
        link, name="link", lower=0.0, upper=1.0, lower_inclusive=True, upper_inclusive=True
    )
    shares = validate_shares(shares)
    n_cells = validate_int(n_cells, name="n_cells", minimum=1)
    seed = validate_seed(seed)

    rng = np.random.default_rng(seed)
    condition = rng.normal(size=n_cells)
    ndvi_cell = 0.55 + 0.08 * condition
    cut_poor, cut_fair = shares["Poor"], shares["Poor"] + shares["Fair"]
    noise_scale = math.sqrt(max(0.0, 1.0 - link ** 2))
    rows = []
    for g in range(n_cells):
        for _ in range(rng.integers(1, 6)):
            latent = link * condition[g] + noise_scale * rng.normal()
            u = 0.5 * (1.0 + math.erf(latent / math.sqrt(2.0)))
            grade = "Poor" if u < cut_poor else ("Fair" if u < cut_fair else "Good")
            rows.append({"grid_id": f"g{g:05d}", "species": SPECIES, "health_grade": grade,
                         "ndvi": ndvi_cell[g] + 0.03 * rng.normal(),
                         "dbh_cm": rng.uniform(10.0, 90.0),
                         "canopy_area_m2": rng.uniform(20.0, 120.0)})
    trees = pd.DataFrame(rows)
    r_a = grid_r_a(trees, "nyc")
    cell_ndvi = trees.groupby("grid_id")["ndvi"].mean()
    r_c = grid_r_c(cell_ndvi, pd.Series(SPECIES, index=cell_ndvi.index))
    health = trees["health_grade"].map(HEALTH_GRADES["nyc"]).groupby(trees["grid_id"]).mean()
    frame = pd.DataFrame({"R_A": r_a, "R_C": r_c, "health": health}).dropna()
    if frame.empty:
        raise ScriptError(
            f"no cell carries R*_A for {n_cells} simulated cells: the species "
            f"stays below the 500-tree threshold (use --cells >= {MIN_CELLS})"
        )
    return frame


def r_b_vs_r_c(n_cells: int, seed: int) -> float:
    """Spearman(R*_B, R*_C) when the heat-event NDVI loss is unrelated to greenness."""
    n_cells = validate_int(n_cells, name="n_cells", minimum=1)
    seed = validate_seed(seed)
    rng = np.random.default_rng(seed)
    pre = 0.55 + 0.08 * rng.normal(size=n_cells)
    loss = np.abs(rng.normal(0.04, 0.03, size=n_cells))
    r_b = np.array([retention(p, p - l) for p, l in zip(pre, loss)])
    r_c = grid_r_c(pd.Series(pre), pd.Series(SPECIES, index=range(n_cells)))
    return spearman(r_b, r_c)


def mean_sd_pair(values) -> Tuple[float, float]:
    """Mean and sample standard deviation of ``values`` as floats."""
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(array))
    sd = float(np.std(array, ddof=1)) if array.size > 1 else float("nan")
    return mean, sd


def mean_sd(values) -> str:
    """Mean and sample standard deviation formatted as ``"0.42 (0.03)"``."""
    mean, sd = mean_sd_pair(values)
    if not np.isfinite(mean):
        return "n/a"
    return f"{mean:.2f} ({sd:.2f})" if np.isfinite(sd) else f"{mean:.2f} (n/a)"


def _load_pyplot():
    """Import matplotlib's Agg pyplot, or fail with an actionable message."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise ScriptError(
            "--figure needs matplotlib; install it or drop --figure"
        ) from None
    return plt


def draw_figure(path: str, example: pd.DataFrame, links, a_stats, h_stats,
                share_range, rb_mean: float) -> str:
    """Two panels: R*_A against R*_C at no link, and correlations against the link."""
    plt = _load_pyplot()

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    blue, green, grey = "#2B6CB0", "#2F855A", "#718096"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.3), gridspec_kw={"width_ratios": [1, 1.25]})

    sample = example.sample(n=min(1500, len(example)), random_state=0)
    ax1.scatter(sample.R_C, sample.R_A, s=3, alpha=0.35, color=blue, linewidths=0)
    rho = spearman(example.R_A, example.R_C)
    ax1.set_xlabel(r"$R^*_C$")
    ax1.set_ylabel(r"$R^*_A$")
    ax1.set_title(r"(a) Health grade unrelated to condition", fontsize=9, loc="left")
    ax1.text(0.04, 0.93, rf"$\rho = {rho:.2f}$", transform=ax1.transAxes, va="top")
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)

    x = np.asarray(links, dtype=float)
    for stats, colour, label in ((a_stats, blue, r"$R^*_A$ vs. $R^*_C$"),
                                 (h_stats, green, r"Census health vs. $R^*_C$")):
        m = np.array([v[0] for v in stats]); sd = np.array([v[1] for v in stats])
        ax2.errorbar(x, m, yerr=sd, color=colour, marker="o", ms=3.5, lw=1.2, capsize=2, label=label)
    ax2.vlines(0.0, share_range[0], share_range[1], color=blue, lw=4, alpha=0.25,
               label="Range over grade shares")
    ax2.axhline(rb_mean, color=grey, lw=0.9, ls="--", label=r"$R^*_B$ vs. $R^*_C$")
    ax2.set_xlabel("Link between census health grade and tree condition")
    ax2.set_ylabel(r"Spearman $\rho$")
    ax2.set_xticks(x)
    ax2.set_xlim(-0.05, x.max() + 0.05)
    ax2.set_ylim(-0.08, 1.0)
    ax2.set_title("(b) Correlation expected from construction", fontsize=9, loc="left")
    ax2.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
    for side in ("top", "right"):
        ax2.spines[side].set_visible(False)

    fig.tight_layout()

    def save(temporary: str) -> str:
        fmt = Path(temporary).suffix.lstrip(".").lower()
        try:
            fig.savefig(temporary, format=fmt, dpi=300, bbox_inches="tight")
        finally:
            plt.close(fig)
        return temporary

    written = atomic_write(path, save)
    print(f"figure written to {written}")
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog="Exit status: 0 on success, 1 on a rejected argument or failed "
               "write, 2 on a malformed command line.",
    )
    parser.add_argument("--cells", type=positive_int, default=4000,
                        help=f"simulated cells per city (>= {MIN_CELLS})")
    parser.add_argument("--seeds", type=positive_int, default=5,
                        help="number of seeds to average over (>= 1)")
    parser.add_argument("--seed", type=non_negative_int, default=0,
                        help="first seed; the run uses --seed .. --seed + --seeds - 1")
    parser.add_argument("--out", default=None,
                        help="optional CSV path for the overlap statistics")
    parser.add_argument("--figure", default=None,
                        help="also draw the figure to this path (.pdf or .png)")
    parser.add_argument("--force", action="store_true",
                        help="overwrite --out or --figure when the file already exists")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cells < MIN_CELLS:
        raise ScriptError(
            f"--cells must be >= {MIN_CELLS} so the simulated species clears the "
            f"500-tree R*_A threshold, got {args.cells}"
        )
    out = resolve_output(args.out, name="--out", suffixes=OUTPUT_SUFFIXES,
                         overwrite=args.force)
    figure = resolve_output(args.figure, name="--figure", suffixes=FIGURE_SUFFIXES,
                            overwrite=args.force)
    require_distinct_outputs([("--out", out), ("--figure", figure)])
    if figure is not None:
        # Fail before the simulations and before --out is written when the
        # optional plotting dependency is missing.
        _load_pyplot()

    seeds = list(range(args.seed, args.seed + args.seeds))
    rows: List[Dict[str, object]] = []

    print("Spearman correlation, mean (SD) over seeds; "
          f"grade shares Good/Fair/Poor = {shares_label(BASE_SHARES)} %")
    print(f"{'health-condition link':>22}  {'R*_A vs R*_C':>14}  {'health vs R*_C':>15}")
    links = LINKS
    a_stats, h_stats, example = [], [], None
    for link in links:
        frames = [simulate_city(link, BASE_SHARES, args.cells, s) for s in seeds]
        if link == 0.0:
            example = frames[0]
        a = [spearman(f.R_A, f.R_C) for f in frames]
        h = [spearman(f.health, f.R_C) for f in frames]
        a_mean, a_sd = mean_sd_pair(a)
        h_mean, h_sd = mean_sd_pair(h)
        a_stats.append((a_mean, a_sd))
        h_stats.append((h_mean, h_sd))
        print(f"{link:>22.1f}  {mean_sd(a):>14}  {mean_sd(h):>15}")
        rows.append({
            "analysis": "link", "link": link, "grade_shares": shares_label(BASE_SHARES),
            "seeds": len(seeds),
            "r_a_vs_r_c_mean": a_mean, "r_a_vs_r_c_sd": a_sd,
            "health_vs_r_c_mean": h_mean, "health_vs_r_c_sd": h_sd,
            "r_b_vs_r_c_mean": float("nan"), "r_b_vs_r_c_sd": float("nan"),
        })

    print("\nR*_A vs R*_C at link = 0 under other grade shares")
    share_means = []
    for shares in ALTERNATIVE_SHARES:
        frames = [simulate_city(0.0, shares, args.cells, s) for s in seeds]
        a = [spearman(f.R_A, f.R_C) for f in frames]
        a_mean, a_sd = mean_sd_pair(a)
        share_means.append(a_mean)
        label = shares_label(shares)
        print(f"  {label} %: {mean_sd(a)}")
        rows.append({
            "analysis": "grade_shares", "link": 0.0, "grade_shares": label,
            "seeds": len(seeds),
            "r_a_vs_r_c_mean": a_mean, "r_a_vs_r_c_sd": a_sd,
            "health_vs_r_c_mean": float("nan"), "health_vs_r_c_sd": float("nan"),
            "r_b_vs_r_c_mean": float("nan"), "r_b_vs_r_c_sd": float("nan"),
        })

    rb = [r_b_vs_r_c(args.cells, s) for s in seeds]
    rb_mean, rb_sd = mean_sd_pair(rb)
    print(f"\nR*_B vs R*_C, loss unrelated to greenness: {mean_sd(rb)}")
    rows.append({
        "analysis": "r_b_vs_r_c", "link": float("nan"),
        "grade_shares": shares_label(BASE_SHARES), "seeds": len(seeds),
        "r_a_vs_r_c_mean": float("nan"), "r_a_vs_r_c_sd": float("nan"),
        "health_vs_r_c_mean": float("nan"), "health_vs_r_c_sd": float("nan"),
        "r_b_vs_r_c_mean": rb_mean, "r_b_vs_r_c_sd": rb_sd,
    })

    a0_mean = a_stats[0][0]
    print(f"\noverlap summary: R*_A vs R*_C at link=0 rho = {a0_mean:.2f}; "
          f"R*_B vs R*_C rho = {rb_mean:.2f}; grade-share range "
          f"{min(share_means):.2f}-{max(share_means):.2f}")

    if out is not None:
        frame = pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS))
        written = write_csv(frame, out, index=False, overwrite=args.force)
        print(f"statistics written to {written}")

    if figure is not None:
        if example is None:
            raise ScriptError("no simulated city available to draw the figure")
        draw_figure(figure, example, links, a_stats, h_stats,
                    (min(share_means), max(share_means)), rb_mean)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(cli(main))
