"""Plot the spatial minigrid door-code planner comparison.

Reads output/minigrid_door_code/{aif,vbp,psrl,belief_q,boss,bamcp,
pomcp,oracle,random}.json and produces a single multi-panel figure
(Oracle and Random drawn as dashed bounds):
  - success rate vs episode (mean +/- 90% CI band)
  - posterior mass on true theta vs episode (mean)
  - probe visits per episode vs episode (mean)
  - deaths-vs-truncations bar chart (1 stack per planner)

Usage:
    uv run python scripts/plot_minigrid_door_code.py \\
        --input-dir output/minigrid_door_code \\
        --output output/minigrid_door_code/figure.pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PLANNER_LABELS = {
    "aif": "AIF",
    "vbp": "VBP",
    "psrl": "PSRL",
    "belief_q": "Belief-Q",
    "boss": "BOSS",
    "bamcp": "BAMCP",
    "pomcp": "POMCP (literal)",
    "ids": "IDS",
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
    "oracle": "#000000",
    "random": "#7f7f7f",
}
# Bounds (Oracle / Random) drawn as dashed lines; methods solid.
PLANNER_LINESTYLES = {name: "--" for name in ("oracle", "random")}
PLANNER_ORDER = (
    "aif", "vbp", "psrl", "belief_q", "boss", "bamcp", "pomcp", "ids",
    "oracle", "random",
)


def _load(input_dir: Path) -> dict[str, dict]:
    """Load whichever planner JSONs are present in `input_dir`. Missing
    files are skipped so the same plot script handles full slates and
    small ablations."""
    out = {}
    for name in PLANNER_ORDER:
        path = input_dir / f"{name}.json"
        if not path.exists():
            continue
        with path.open() as f:
            out[name] = json.load(f)
    if not out:
        raise FileNotFoundError(
            f"no planner JSONs found in {input_dir}; run `dvc repro` first"
        )
    return out


def _curve_with_band(
    ax, summary: dict, metric: str, color: str, label: str,
    linestyle: str = "-",
):
    curve = summary["curves"][metric]
    mean = np.array(curve["mean"])
    p05 = np.array(curve["p05"])
    p95 = np.array(curve["p95"])
    eps = np.arange(len(mean))
    ax.plot(eps, mean, color=color, label=label, lw=2, linestyle=linestyle)
    # Bounds: skip the band (Oracle/Random are reference lines, not
    # methods we want to visually crowd against the comparator slate).
    if linestyle == "-":
        ax.fill_between(eps, p05, p95, color=color, alpha=0.15)


def _outcome_counts(summary: dict) -> dict[str, tuple[float, float]]:
    rewards = np.asarray(summary["per_episode"]["terminal_reward"])
    successes = (rewards > 0).sum(axis=1)
    deaths = (rewards < 0).sum(axis=1)
    truncs = (rewards == 0).sum(axis=1)
    return {
        "successes": (float(successes.mean()), float(successes.std())),
        "deaths": (float(deaths.mean()), float(deaths.std())),
        "truncations": (float(truncs.mean()), float(truncs.std())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot minigrid door-code comparison.")
    parser.add_argument(
        "--input-dir", type=Path, default=Path("output/minigrid_door_code"),
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="output figure path (PDF, PNG, or SVG)",
    )
    args = parser.parse_args()

    runs = _load(args.input_dir)
    available = [n for n in PLANNER_ORDER if n in runs]
    cfg = runs[available[0]]["config"]
    n_episodes = cfg["n_episodes"]
    n_seeds = cfg["n_seeds"]
    K = cfg["env"]["K"]
    L = cfg["env"].get("lock_length", 1)
    probe_noise = cfg["env"]["probe_noise"]
    grid_size = cfg["env"]["grid_size"]
    slip_prob = cfg["env"]["slip_prob"]
    learn_on_failure = cfg["learn_on_failure"]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    title = (
        f"MiniGrid door-code: K={K}, L={L}, grid={grid_size}x{grid_size}, "
        f"slip={slip_prob}, probe_noise={probe_noise}, "
        f"max_steps={cfg['max_steps']}, learn_on_failure={learn_on_failure}, "
        f"n_seeds={n_seeds}, n_episodes={n_episodes}"
    )
    fig.suptitle(title, fontsize=10)

    ax_succ, ax_mass, ax_probe, ax_deaths = axes

    for name in available:
        s = runs[name]
        c = PLANNER_COLORS[name]
        lab = PLANNER_LABELS[name]
        ls = PLANNER_LINESTYLES.get(name, "-")
        _curve_with_band(ax_succ, s, "success", c, lab, linestyle=ls)
        _curve_with_band(ax_mass, s, "posterior_mass_on_true_theta", c, lab, linestyle=ls)
        _curve_with_band(ax_probe, s, "probe_visits", c, lab, linestyle=ls)

    ax_succ.set_xlabel("episode within block")
    ax_succ.set_ylabel("success rate")
    ax_succ.set_title("Success rate (mean ± 90% CI)")
    ax_succ.set_ylim(-0.02, 1.02)
    ax_succ.legend(loc="lower right", fontsize=9)
    ax_succ.grid(True, alpha=0.3)

    ax_mass.set_xlabel("episode within block")
    ax_mass.set_ylabel("q(theta_true)")
    ax_mass.set_title("Posterior mass on true theta")
    ax_mass.set_ylim(-0.02, 1.02)
    ax_mass.grid(True, alpha=0.3)

    ax_probe.set_xlabel("episode within block")
    ax_probe.set_ylabel("probe visits / episode")
    ax_probe.set_title("Probe visits per episode")
    ax_probe.grid(True, alpha=0.3)

    deaths_means, deaths_stds = [], []
    truncs_means, truncs_stds = [], []
    labs = []
    for name in available:
        counts = _outcome_counts(runs[name])
        d_m, d_s = counts["deaths"]
        t_m, t_s = counts["truncations"]
        deaths_means.append(d_m)
        deaths_stds.append(d_s)
        truncs_means.append(t_m)
        truncs_stds.append(t_s)
        labs.append(PLANNER_LABELS[name])
    xs = np.arange(len(available))
    width = 0.4
    ax_deaths.bar(xs - width / 2, deaths_means, width, yerr=deaths_stds,
                  color="#d62728", alpha=0.9, capsize=3,
                  label="catastrophes (FAILURE)")
    ax_deaths.bar(xs + width / 2, truncs_means, width, yerr=truncs_stds,
                  color="#7f7f7f", alpha=0.6, capsize=3,
                  label="truncations (no commit)")
    ax_deaths.set_xticks(xs)
    ax_deaths.set_xticklabels(labs)
    ax_deaths.set_ylabel(f"episodes / block of {n_episodes}")
    ax_deaths.set_title("Outcome breakdown per block")
    ax_deaths.legend(loc="upper left", fontsize=9)
    ax_deaths.grid(True, alpha=0.3, axis="y")

    plt.tight_layout(rect=(0, 0, 1, 0.94))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"figure saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
