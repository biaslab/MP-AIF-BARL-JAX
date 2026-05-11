"""Plot the RockSample planner comparison (M4).

Reads output/rock_sample/{aif,vbp,psrl,bamcp,boss,factored_bamcp,oracle,
random}.json and produces a 2×4 figure:

  Top row (performance + epistemic):
    - cumulative reward vs episode (mean ± 90% CI)
    - reward / max_possible (∈ [0,1]; NaN-safe across-seed mean)
    - persistent posterior entropy q(θ_sensor) — across-block curve
    - episodic posterior entropy q(θ_quality) — per-episode end

  Bottom row (action diagnostics + truth mass):
    - mass on the TRUE persistent θ (sensor calibration recovery)
    - good rocks sampled / episode
    - bad  rocks sampled / episode
    - rocks consumed / episode (good + bad combined)

BeliefQ is omitted: its belief feature (per-stage permutation argmax,
``belief_state_q.py:107-132``) is door-code-specific and is deferred
to a follow-up env-agnostic feature redesign.

BAMCP and Factored BA-POMCP curves typically overlap on this env: the
persistent prior factorises across rocks by construction (independent
rocks), so per-factor sampling = flat-marginal sampling
distributionally. This is informative for the paper claim — even
sample-based methods that explicitly exploit factor structure cannot
match exact factor-aware BP.

Usage:
    uv run python scripts/plot_rock_sample.py \\
        --input-dir output/rock_sample \\
        --output output/rock_sample/figure.pdf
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
    "bamcp": "BAMCP",
    "boss": "BOSS",
    "factored_bamcp": "Factored BA-POMCP",
    "ids": "IDS",
    "oracle": "Oracle",
    "random": "Random",
}
PLANNER_COLORS = {
    "aif": "#1f77b4",
    "vbp": "#ff7f0e",
    "psrl": "#2ca02c",
    "bamcp": "#d62728",
    "boss": "#9467bd",
    "factored_bamcp": "#8c564b",
    "ids": "#17becf",
    "oracle": "#000000",
    "random": "#7f7f7f",
}
PLANNER_LINESTYLES = {name: "--" for name in ("oracle", "random")}
PLANNER_ORDER = (
    "aif", "vbp", "psrl", "bamcp", "boss", "factored_bamcp", "ids",
    "oracle", "random",
)


def _load(input_dir: Path) -> dict[str, dict]:
    out = {}
    for name in PLANNER_ORDER:
        path = input_dir / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"missing {path}; run `dvc repro` first")
        with path.open() as f:
            out[name] = json.load(f)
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
    if linestyle == "-":
        ax.fill_between(eps, p05, p95, color=color, alpha=0.15)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot RockSample comparison.")
    parser.add_argument(
        "--input-dir", type=Path, default=Path("output/rock_sample"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    runs = _load(args.input_dir)
    cfg = runs[PLANNER_ORDER[0]]["config"]
    n_episodes = cfg["n_episodes"]
    n_seeds = cfg["n_seeds"]
    env_cfg = cfg["env"]
    K = env_cfg["K"]
    grid_size = env_cfg["grid_size"]
    eta = env_cfg["sensor_noise_eta"]
    max_steps = cfg["max_steps"]

    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    title = (
        f"RockSample: K={K}, grid={grid_size}x{grid_size}, "
        f"sensor_eta={eta}, max_steps={max_steps}, "
        f"n_seeds={n_seeds}, n_episodes={n_episodes}"
    )
    fig.suptitle(title, fontsize=11)

    (ax_reward, ax_norm, ax_persistent, ax_episodic) = axes[0]
    (ax_mass, ax_good, ax_bad, ax_samples) = axes[1]

    for name in PLANNER_ORDER:
        s = runs[name]
        c = PLANNER_COLORS[name]
        lab = PLANNER_LABELS[name]
        ls = PLANNER_LINESTYLES.get(name, "-")
        _curve_with_band(ax_reward, s, "cumulative_reward", c, lab, linestyle=ls)
        _curve_with_band(ax_norm, s, "reward_normalised", c, lab, linestyle=ls)
        _curve_with_band(
            ax_persistent, s, "posterior_entropy_persistent", c, lab,
            linestyle=ls,
        )
        _curve_with_band(
            ax_episodic, s, "posterior_entropy_episodic", c, lab,
            linestyle=ls,
        )
        _curve_with_band(
            ax_mass, s, "posterior_mass_on_persistent_theta", c, lab,
            linestyle=ls,
        )
        _curve_with_band(ax_good, s, "n_good_sampled", c, lab, linestyle=ls)
        _curve_with_band(ax_bad, s, "n_bad_sampled", c, lab, linestyle=ls)
        _curve_with_band(
            ax_samples, s, "n_samples_successful", c, lab, linestyle=ls,
        )

    ax_reward.set_xlabel("episode within block")
    ax_reward.set_ylabel("cumulative reward / episode")
    ax_reward.set_title("Cumulative reward (mean ± 90% CI)")
    ax_reward.legend(loc="lower right", fontsize=9)
    ax_reward.grid(True, alpha=0.3)

    ax_norm.set_xlabel("episode within block")
    ax_norm.set_ylabel("reward / max_possible")
    ax_norm.set_title("Normalised reward (1.0 = optimal play)")
    ax_norm.set_ylim(-0.1, 1.1)
    ax_norm.axhline(1.0, color="black", lw=0.5, ls=":", alpha=0.5)
    ax_norm.grid(True, alpha=0.3)

    ax_persistent.set_xlabel("episode within block")
    ax_persistent.set_ylabel("H(q(θ_sensor))")
    ax_persistent.set_title("Persistent θ entropy (across-block)")
    ax_persistent.grid(True, alpha=0.3)

    ax_episodic.set_xlabel("episode within block")
    ax_episodic.set_ylabel("H(q(θ_quality))")
    ax_episodic.set_title("Episodic θ entropy (per-episode end)")
    ax_episodic.grid(True, alpha=0.3)

    ax_mass.set_xlabel("episode within block")
    ax_mass.set_ylabel("q(θ_sensor = truth)")
    ax_mass.set_title("Mass on TRUE persistent θ")
    ax_mass.set_ylim(-0.05, 1.05)
    ax_mass.axhline(1.0, color="black", lw=0.5, ls=":", alpha=0.5)
    ax_mass.grid(True, alpha=0.3)

    ax_good.set_xlabel("episode within block")
    ax_good.set_ylabel("good rocks sampled / ep")
    ax_good.set_title("Good rocks correctly sampled")
    ax_good.grid(True, alpha=0.3)

    ax_bad.set_xlabel("episode within block")
    ax_bad.set_ylabel("bad rocks sampled / ep")
    ax_bad.set_title("Bad rocks mistakenly sampled")
    ax_bad.grid(True, alpha=0.3)

    ax_samples.set_xlabel("episode within block")
    ax_samples.set_ylabel("rocks consumed / ep")
    ax_samples.set_title("Rocks consumed per episode (good + bad)")
    ax_samples.grid(True, alpha=0.3)

    plt.tight_layout(rect=(0, 0, 1, 0.96))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"figure saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
