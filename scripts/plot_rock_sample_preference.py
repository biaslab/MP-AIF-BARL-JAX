"""Plot the RockSample goal-prior preference ablation (AIF only).

Reads output/rock_sample_preference/good<G>_bad<B>/aif.json for the
(good_logit, bad_logit) grid in params.rock_sample_preference and renders
one heatmap per metric:

  1. Early normalised return (mean over the first --early-window episodes)
  2. Early SENSE actions (same window) — information gathering
  3. Early bad-rock samples (same window) — blind commitment, the
     behaviour the asymmetric prior is hand-set to suppress
  4. Final posterior mass on the persistent theta_true (last episode)
  5. Median episodes-to-identify (mass >= 0.9), with the fraction of
     seeds that crossed in parentheses; blank = never crossed

good_logit rewards sampling a good rock, bad_logit penalises sampling a
bad one; the SENSE-before-SAMPLE boundary should track their ratio. The
canonical (2, 4) cell is outlined; the diagonal good == bad cells are the
ones calibrated to the environment's own symmetric +/-sample_reward.

Usage:
    uv run python scripts/plot_rock_sample_preference.py \\
        --input-dir output/rock_sample_preference \\
        --output output/rock_sample_preference/figure.pdf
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

_CELL_RE = re.compile(r"^good(\d+)_bad(\d+)$")

# Canonical goal prior (rock_sample.create_goal defaults); outlined.
_DEFAULT_CELL = (2, 4)


def _discover_cells(input_dir: Path) -> dict[tuple[int, int], Path]:
    """Map (good_logit, bad_logit) -> aif.json path."""
    cells: dict[tuple[int, int], Path] = {}
    for child in input_dir.iterdir():
        m = _CELL_RE.match(child.name)
        if child.is_dir() and m:
            cells[(int(m.group(1)), int(m.group(2)))] = child / "aif.json"
    return cells


def _cell_metrics(summary: dict, early_window: int) -> dict[str, float]:
    ep = summary["per_episode"]
    # reward_normalised is NaN on episodes with no good rocks (nothing to
    # divide by), so use nanmean — same convention as the runner curves.
    reward = np.asarray(ep["reward_normalised"], dtype=float)
    senses = np.asarray(ep["n_senses"], dtype=float)
    bad = np.asarray(ep["n_bad_sampled"], dtype=float)
    mass = np.asarray(ep["posterior_mass_on_persistent_theta"], dtype=float)
    ident = summary["derived"]["episodes_to_identify"]
    return {
        "early_reward": float(np.nanmean(reward[:, :early_window])),
        "early_senses": float(senses[:, :early_window].mean()),
        "early_bad_samples": float(bad[:, :early_window].mean()),
        "final_mass": float(mass[:, -1].mean()),
        "identify_median": (
            float(ident["median"]) if ident["median"] is not None else np.nan
        ),
        "identify_fraction": float(ident["fraction_identified"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot RockSample goal-prior preference ablation.",
    )
    parser.add_argument(
        "--input-dir", type=Path, default=Path("output/rock_sample_preference"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--early-window", type=int, default=3,
        help="number of leading episodes in the early-window means",
    )
    args = parser.parse_args()
    theme.apply_rcparams()

    cells = _discover_cells(args.input_dir)
    if not cells:
        raise FileNotFoundError(
            f"no good<G>_bad<B> subdirectories under {args.input_dir}; "
            f"run `dvc repro rock_sample_preference` first"
        )
    good_values = sorted({g for g, _ in cells})
    bad_values = sorted({b for _, b in cells}, reverse=True)  # mildest on top

    summaries: dict[tuple[int, int], dict] = {}
    for key, path in cells.items():
        if not path.exists():
            raise FileNotFoundError(
                f"missing {path}; run `dvc repro rock_sample_preference` first"
            )
        with path.open() as f:
            summaries[key] = json.load(f)

    n_rows, n_cols = len(bad_values), len(good_values)
    grids = {
        name: np.full((n_rows, n_cols), np.nan)
        for name in (
            "early_reward", "early_senses", "early_bad_samples",
            "final_mass", "identify_median", "identify_fraction",
        )
    }
    for (good, bad), summary in summaries.items():
        i = bad_values.index(bad)
        j = good_values.index(good)
        for name, value in _cell_metrics(summary, args.early_window).items():
            grids[name][i, j] = value

    cfg = next(iter(summaries.values()))["config"]
    # Themed ramps: return diverges terracotta -> teal around zero; the
    # sequential panels ride the teal path ramp (reversed where lower is
    # better).
    seq_cmap = theme.path_cmap()
    window = f"episodes 0-{args.early_window - 1}"
    panels = [
        ("early_reward", f"Early normalised return ({window})",
         theme.diverging_cmap(), "{:.2f}"),
        ("early_senses", f"Early SENSE actions ({window})",
         seq_cmap, "{:.1f}"),
        ("early_bad_samples", f"Early bad-rock samples ({window})",
         seq_cmap.reversed(), "{:.2f}"),
        ("final_mass", "Final posterior mass on persistent $\\theta^\\star$",
         seq_cmap, "{:.2f}"),
        ("identify_median", "Median episodes to identify (fraction)",
         seq_cmap.reversed(), "{:.1f}"),
    ]

    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.6))
    title = (
        f"RockSample goal-prior preference ablation (AIF) — "
        f"K={cfg['env']['K']}, grid={cfg['env']['grid_size']}, "
        f"eta={cfg['env']['sensor_noise_eta']}, "
        f"sample_reward=±{cfg['env']['sample_reward']}, "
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
        if _DEFAULT_CELL[0] in good_values and _DEFAULT_CELL[1] in bad_values:
            j = good_values.index(_DEFAULT_CELL[0])
            i = bad_values.index(_DEFAULT_CELL[1])
            ax.add_patch(mpatches.Rectangle(
                (j - 0.5, i - 0.5), 1, 1,
                fill=False, edgecolor=theme.PALETTE["ink"], lw=2,
            ))
        ax.set_xticks(range(n_cols), [str(g) for g in good_values])
        ax.set_yticks(range(n_rows), [str(b) for b in bad_values])
        ax.set_xlabel("good logit")
        ax.set_ylabel("bad logit")
        ax.set_title(panel_title, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout(rect=(0, 0, 1, 0.93))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"figure saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
