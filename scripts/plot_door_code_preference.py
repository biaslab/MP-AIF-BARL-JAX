"""Plot the door-code goal-prior preference ablation (AIF only).

Reads output/door_code_preference/succ<S>_fail<F>/aif.json for the
(success_logit, failure_logit) grid in params.door_code_preference and
renders one heatmap per metric:

  1. Early terminal reward (mean over the first --early-window episodes)
  2. Early probe visits (same window)
  3. Final posterior mass on theta_true (last episode)
  4. Median episodes-to-identify (mass >= 0.9), with the fraction of
     seeds that crossed in parentheses; blank = never crossed

The success logit sets how strongly SUCCESS attracts the planner, the
failure logit how strongly FAILURE repels it; the probe/commit boundary
should track their gap. The canonical (4, -4) cell is outlined.

Usage:
    uv run python scripts/plot_door_code_preference.py \\
        --input-dir output/door_code_preference \\
        --output output/door_code_preference/figure.pdf
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

# Repo-root dissertation theme (single source of truth for figure colors).
for _p in [Path(__file__).resolve(), *Path(__file__).resolve().parents]:
    if (_p / "dissertation_theme.py").exists():
        sys.path.insert(0, str(_p))
        break
import dissertation_theme as theme  # noqa: E402

_CELL_RE = re.compile(r"^succ(-?\d+)_fail(-?\d+)$")

# Canonical goal prior (door_code.create_goal defaults); outlined.
_DEFAULT_CELL = (4, -4)


def _discover_cells(input_dir: Path) -> dict[tuple[int, int], Path]:
    """Map (success_logit, failure_logit) -> aif.json path."""
    cells: dict[tuple[int, int], Path] = {}
    for child in input_dir.iterdir():
        m = _CELL_RE.match(child.name)
        if child.is_dir() and m:
            cells[(int(m.group(1)), int(m.group(2)))] = child / "aif.json"
    return cells


def _cell_metrics(summary: dict, early_window: int) -> dict[str, float]:
    reward = np.asarray(summary["per_episode"]["terminal_reward"], dtype=float)
    probes = np.asarray(summary["per_episode"]["probe_visits"], dtype=float)
    mass = np.asarray(
        summary["per_episode"]["posterior_mass_on_true_theta"], dtype=float,
    )
    ident = summary["derived"]["episodes_to_identify"]
    return {
        "early_reward": float(reward[:, :early_window].mean()),
        "early_probes": float(probes[:, :early_window].mean()),
        "final_mass": float(mass[:, -1].mean()),
        "identify_median": (
            float(ident["median"]) if ident["median"] is not None else np.nan
        ),
        "identify_fraction": float(ident["fraction_identified"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot door-code goal-prior preference ablation.",
    )
    parser.add_argument(
        "--input-dir", type=Path, default=Path("output/door_code_preference"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--early-window", type=int, default=5,
        help="number of leading episodes in the early-window means",
    )
    args = parser.parse_args()
    theme.apply_rcparams()

    cells = _discover_cells(args.input_dir)
    if not cells:
        raise FileNotFoundError(
            f"no succ<S>_fail<F> subdirectories under {args.input_dir}; "
            f"run `dvc repro door_code_preference` first"
        )
    succ_values = sorted({s for s, _ in cells})
    fail_values = sorted({f for _, f in cells}, reverse=True)  # mildest on top

    summaries: dict[tuple[int, int], dict] = {}
    for key, path in cells.items():
        if not path.exists():
            raise FileNotFoundError(
                f"missing {path}; run `dvc repro door_code_preference` first"
            )
        with path.open() as f:
            summaries[key] = json.load(f)

    n_rows, n_cols = len(fail_values), len(succ_values)
    grids = {
        name: np.full((n_rows, n_cols), np.nan)
        for name in (
            "early_reward", "early_probes", "final_mass",
            "identify_median", "identify_fraction",
        )
    }
    for (succ, fail), summary in summaries.items():
        i = fail_values.index(fail)
        j = succ_values.index(succ)
        for name, value in _cell_metrics(summary, args.early_window).items():
            grids[name][i, j] = value

    cfg = next(iter(summaries.values()))["config"]
    # Themed ramps: bad -> good diverges terracotta -> teal; the sequential
    # panels ride the teal path ramp (reversed where lower is better).
    seq_cmap = theme.path_cmap()
    panels = [
        ("early_reward", f"Early return (episodes 0-{args.early_window - 1})",
         theme.diverging_cmap(), "{:.2f}"),
        ("early_probes", f"Early probe visits (episodes 0-{args.early_window - 1})",
         seq_cmap, "{:.1f}"),
        ("final_mass", "Final posterior mass on $\\theta^\\star$",
         seq_cmap, "{:.2f}"),
        ("identify_median", "Median episodes to identify (fraction)",
         seq_cmap.reversed(), "{:.1f}"),
    ]

    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.6))
    title = (
        f"Door-code goal-prior preference ablation (AIF) — "
        f"K={cfg['env']['K']}, L={cfg['env']['lock_length']}, "
        f"probe_noise={cfg['env']['probe_noise']}, "
        f"n_seeds={cfg['n_seeds']}, n_episodes={cfg['n_episodes']}"
    )
    fig.suptitle(title, fontsize=11)

    for ax, (name, panel_title, cmap, fmt) in zip(axes, panels):
        grid = grids[name]
        im = ax.imshow(grid, cmap=cmap, aspect="auto")
        for i in range(n_rows):
            for j in range(n_cols):
                if np.isnan(grid[i, j]):
                    label = "--"
                elif name == "identify_median":
                    label = (
                        f"{fmt.format(grid[i, j])}\n"
                        f"({grids['identify_fraction'][i, j]:.2f})"
                    )
                else:
                    label = fmt.format(grid[i, j])
                ax.text(j, i, label, ha="center", va="center", fontsize=9)
        if _DEFAULT_CELL[0] in succ_values and _DEFAULT_CELL[1] in fail_values:
            j = succ_values.index(_DEFAULT_CELL[0])
            i = fail_values.index(_DEFAULT_CELL[1])
            ax.add_patch(mpatches.Rectangle(
                (j - 0.5, i - 0.5), 1, 1,
                fill=False, edgecolor=theme.PALETTE["ink"], lw=2,
            ))
        ax.set_xticks(range(n_cols), [str(s) for s in succ_values])
        ax.set_yticks(range(n_rows), [str(f) for f in fail_values])
        ax.set_xlabel("success logit")
        ax.set_ylabel("failure logit")
        ax.set_title(panel_title, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout(rect=(0, 0, 1, 0.93))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"figure saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
