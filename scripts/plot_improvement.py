"""Probability that AIF-MP improves on each other method, per benchmark.

For every benchmark and both report windows, this computes
P(AIF-MP > X), the probability that a block of AIF-MP scores higher
than an independent block of method X, with stratified-bootstrap 95%
intervals from rliable (Agarwal et al., 2021). The score of a block is
its mean return over the early or final window, exactly as in the
scalar tables: `make_tables.py` supplies the benchmarks, metrics, window
sizes and loader, so the two outputs cannot disagree on protocol.

The comparison needs no pairing: blocks are resampled independently per
method. That keeps comparisons with tree-search methods, whose theta*
draws are not shared with AIF-MP's (tables/pairing.tex), on the same
footing as the message-passing family.

Usage:
    uv run python scripts/plot_improvement.py \\
        --input-dir ../output --output ../figures/improvement.pdf \\
        --json ../output/improvement/improvement.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rliable import library as rly
from rliable import metrics

from make_tables import BENCHMARKS, load_runs

# Repo-root dissertation theme (single source of truth for figure colors).
for _p in [Path(__file__).resolve(), *Path(__file__).resolve().parents]:
    if (_p / "dissertation_theme.py").exists():
        sys.path.insert(0, str(_p))
        break
import dissertation_theme as theme  # noqa: E402

from learningpomdp.experiment.report import _row_nanmean, _window  # noqa: E402

# Methods AIF-MP is compared against, top to bottom. VBP first: it is
# the matched comparison. F-BA-POMCP exists only on the factored
# benchmarks; load_runs warns and the row is left empty elsewhere.
COMPARED = ("vbp", "psrl", "bamcp", "boss", "ids", "factored_bamcp")
ROW_LABELS = {
    "vbp": "VBP",
    "psrl": "PSRL–VBP",
    "bamcp": "BAMCP",
    "boss": "BOSS",
    "ids": "IDS",
    "factored_bamcp": "F-BA-POMCP",
}
WINDOW_COLORS = {"early": theme.THESIS["primary"], "final": theme.PALETTE["muted"]}


def block_scores(run: dict, metric: str, k: int, side: str) -> np.ndarray:
    """Per-block window means, as a (n_blocks, 1) matrix for rliable.

    Blocks whose whole window is NaN (no attainable positive reward) are
    dropped, as in the scalar tables.
    """
    scores = _row_nanmean(_window(np.asarray(run["per_episode"][metric]), k, side))
    return scores[np.isfinite(scores)][:, None]


def compute(input_dir: Path, reps: int, seed: int) -> dict:
    results: dict = {}
    for bench in BENCHMARKS:
        runs = load_runs(input_dir / bench.dirname, ("aif", *COMPARED))
        windows = {"early": bench.n_early, "final": bench.n_final}
        pairs = {}
        for side, k in windows.items():
            aif = block_scores(runs["aif"], bench.metric, k, side)
            for name in COMPARED:
                if name in runs:
                    other = block_scores(runs[name], bench.metric, k, side)
                    pairs[f"{side}:{name}"] = [aif, other]
        point, interval = rly.get_interval_estimates(
            pairs,
            metrics.probability_of_improvement,
            reps=reps,
            random_state=np.random.RandomState(seed),
        )
        results[bench.dirname] = {
            key: {
                "poi": float(point[key]),
                "ci_low": float(np.ravel(interval[key])[0]),
                "ci_high": float(np.ravel(interval[key])[1]),
                "n_aif": int(pairs[key][0].shape[0]),
                "n_other": int(pairs[key][1].shape[0]),
            }
            for key in pairs
        }
    return results


def plot(results: dict, output: Path) -> None:
    theme.apply_rcparams()
    fig, axes = plt.subplots(
        1, len(BENCHMARKS), figsize=(7.0, 2.3), sharey=True,
    )
    rows = np.arange(len(COMPARED))[::-1]
    offset = {"early": 0.14, "final": -0.14}
    for ax, bench in zip(axes, BENCHMARKS):
        ax.axvline(0.5, color=theme.THESIS["light_grey"], lw=1.0, zorder=0)
        for side, dy in offset.items():
            for row, name in zip(rows, COMPARED):
                cell = results[bench.dirname].get(f"{side}:{name}")
                if cell is None:
                    continue
                ax.errorbar(
                    cell["poi"], row + dy,
                    xerr=[[cell["poi"] - cell["ci_low"]], [cell["ci_high"] - cell["poi"]]],
                    fmt="o", ms=3.5, lw=1.2, capsize=0,
                    color=WINDOW_COLORS[side],
                    label=side if (name == COMPARED[0]) else None,
                )
        ax.set_title(bench.label, fontsize=9)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.tick_params(axis="x", labelsize=8)
        ax.set_xlabel(r"$P(\mathrm{AIF\text{-}MP} > X)$", fontsize=8)
    axes[0].set_yticks(rows)
    axes[0].set_yticklabels([ROW_LABELS[n] for n in COMPARED], fontsize=8)
    axes[0].set_ylim(-0.6, len(COMPARED) - 0.4)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, [f"{lab} window" for lab in labels],
        loc="lower center", ncol=2, frameon=False, fontsize=8,
        bbox_to_anchor=(0.5, -0.06),
    )
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("output"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    results = compute(args.input_dir, args.reps, args.seed)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(results, indent=2) + "\n")
    plot(results, args.output)


if __name__ == "__main__":
    main()
