"""Plot the cross-benchmark compute-cost scatter.

One 2x2 figure summarising the wall-clock vs peak GPU-memory trade-off
per planner per benchmark. Each panel:

    x: median planning_time_s per step (across episodes × seeds)
    y: peak JAX device-memory bytes (cumulative, end of run), in MB

Both axes are log-scaled. Planners without ``derived.peak_gpu_bytes_max``
in their JSON (older runs) are skipped with a stderr warning so the
figure can render incrementally as benchmarks are regenerated.

Reads:
    output/{door_code,minigrid_door_code,rock_sample,factored_tiger}/
        <planner>.json

Usage:
    uv run python scripts/plot_compute_cost.py \\
        --output output/compute_cost/figure.pdf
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


# Unified palette across the four benchmarks. Planners not present in a
# given benchmark are simply absent from that panel.
PLANNER_LABELS = {
    "aif": "AIF",
    "vbp": "VBP",
    "psrl": "PSRL",
    "belief_q": "Belief-Q",
    "boss": "BOSS",
    "bamcp": "BAMCP",
    "pomcp": "POMCP",
    "ids": "IDS",
    "factored_bamcp": "Factored BAMCP",
    "oracle": "Oracle",
    "random": "Random",
}
PLANNER_COLORS = {
    "aif": "#1f77b4",
    "vbp": "#ff7f0e",
    "psrl": "#2ca02c",
    "belief_q": "#d62728",
    "boss": "#9467bd",
    "bamcp": "#8c564b",
    "pomcp": "#e377c2",
    "ids": "#17becf",
    "factored_bamcp": "#bcbd22",
    "oracle": "#000000",
    "random": "#7f7f7f",
}
PLANNER_ORDER = (
    "aif", "vbp", "psrl", "belief_q", "boss", "bamcp", "pomcp", "ids",
    "factored_bamcp", "oracle", "random",
)

BENCHMARKS = (
    ("door_code", "Door-Code"),
    ("minigrid_door_code", "MiniGrid Door-Code"),
    ("rock_sample", "RockSample"),
    ("factored_tiger", "Factored Tiger"),
)


def _median_planning_time_per_step(summary: dict) -> float | None:
    """Median planning_time_s per *step* across (seed, episode).

    The runner records total per-episode planning time; divide by n_steps
    to put planners with very different episode lengths on the same axis.
    """
    per = summary.get("per_episode", {})
    if "planning_time_s" not in per or "n_steps" not in per:
        return None
    t = np.asarray(per["planning_time_s"], dtype=float)
    n = np.asarray(per["n_steps"], dtype=float)
    valid = n > 0
    if not valid.any():
        return None
    per_step = t[valid] / n[valid]
    return float(np.median(per_step))


def _peak_gpu_mb(summary: dict) -> float | None:
    derived = summary.get("derived", {})
    if "peak_gpu_bytes_max" not in derived:
        return None
    return float(derived["peak_gpu_bytes_max"]) / (1024 ** 2)


def _load_benchmark(input_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not input_dir.exists():
        return out
    for name in PLANNER_ORDER:
        path = input_dir / f"{name}.json"
        if not path.exists():
            continue
        with path.open() as f:
            out[name] = json.load(f)
    return out


def _plot_panel(ax, runs: dict[str, dict], title: str) -> None:
    drawn = 0
    for name in PLANNER_ORDER:
        if name not in runs:
            continue
        t = _median_planning_time_per_step(runs[name])
        m = _peak_gpu_mb(runs[name])
        if t is None or m is None:
            print(
                f"  skip {title}/{name}: missing planning_time_s or "
                f"peak_gpu_bytes_max",
                file=sys.stderr,
            )
            continue
        # peak_gpu_bytes_max == 0 means CPU-only run (no JAX device memory
        # reported); plot at the y-axis floor so the marker is visible.
        y = max(m, 0.1)
        color = PLANNER_COLORS[name]
        ax.scatter(t, y, color=color, s=60, edgecolors="black", linewidth=0.6, zorder=3)
        ax.annotate(
            PLANNER_LABELS[name], (t, y),
            xytext=(4, 4), textcoords="offset points",
            fontsize=8, color=color,
        )
        drawn += 1
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Median planning time per step (s, log)", fontsize=9)
    ax.set_ylabel("Peak GPU memory (MB, log)", fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.grid(True, which="both", linestyle=":", alpha=0.4)
    if drawn == 0:
        ax.text(
            0.5, 0.5, "no data", ha="center", va="center",
            transform=ax.transAxes, fontsize=10, color="#888888",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root", type=Path, default=Path("output"),
        help="Root directory containing per-benchmark output subdirs.",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Path to write the figure PDF.",
    )
    args = parser.parse_args()

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, (slug, title) in zip(axes.flat, BENCHMARKS):
        runs = _load_benchmark(args.output_root / slug)
        _plot_panel(ax, runs, title)

    fig.suptitle(
        "Compute cost per planner: wall-clock vs peak GPU memory",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
