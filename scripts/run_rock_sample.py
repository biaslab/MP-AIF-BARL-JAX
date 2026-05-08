"""Run the RockSample BA-POMDP experiment (M4).

m × n protocol from `learningpomdp.experiment.rock_sample_runner`:
m outer-loop seeds (each pinning a freshly sampled block-level θ) × n
episodes per block (with q(θ_sensor) carried, q(θ_quality) re-uniformed).
Per-episode metric arrays plus mean / 5th / 95th percentile curves are
written as JSON.

Wired planners: AIF, VBP, Random, Oracle. Sample-based BA-RL baselines
(PSRL, BAMCP, BOSS, BeliefQ) are not yet adapted to the factored-θ
lifetime split — they will land alongside the M4 sample_persistent_theta
planner adapter.

Example:

    uv run python scripts/run_rock_sample.py \\
        --planner aif --K 2 --grid-size 3 \\
        --n-seeds 8 --n-episodes 10 --max-steps 12 \\
        --output output/rock_sample/aif.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from learningpomdp.experiment.rock_sample_runner import run_outer_loop
from learningpomdp.planning.aif_planner import AIFPlanner
from learningpomdp.planning.oracle_planner import OraclePlanner
from learningpomdp.planning.random_planner import RandomPlanner
from learningpomdp.planning.vbp_planner import VBPPlanner


def _build_planner(args):
    if args.planner == "aif":
        return AIFPlanner(
            n_iterations=args.planner_iterations, damping=args.planner_damping,
        )
    if args.planner == "vbp":
        return VBPPlanner(
            n_iterations=args.planner_iterations, damping=args.planner_damping,
        )
    if args.planner == "oracle":
        return OraclePlanner(VBPPlanner(
            n_iterations=args.planner_iterations, damping=args.planner_damping,
        ))
    if args.planner == "random":
        return RandomPlanner()
    raise ValueError(f"unknown planner: {args.planner}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the RockSample BA-POMDP experiment (M4).",
    )
    parser.add_argument(
        "--planner",
        choices=["aif", "vbp", "oracle", "random"],
        required=True,
    )

    # ---- Environment ----
    parser.add_argument("--K", type=int, default=2,
                        help="number of rocks")
    parser.add_argument("--grid-size", type=int, default=3,
                        help="side length of the square grid")
    parser.add_argument("--d0", type=float, default=None,
                        help="distance half-life for sensor accuracy "
                             "(default grid_size / 2)")
    parser.add_argument("--sensor-noise-eta", type=float, default=0.3,
                        help="multiplicative attenuation for noisy "
                             "sensors (theta_sensor=1)")
    parser.add_argument("--sample-reward", type=float, default=1.0,
                        help="±reward magnitude for a successful SAMPLE")
    parser.add_argument("--layout-seed", type=int, default=0,
                        help="seed for rock-cell placement")

    # ---- Runner ----
    parser.add_argument("--max-steps", type=int, default=12,
                        help="max steps per episode")
    parser.add_argument("--horizon", type=int, default=3,
                        help="model-based planning horizon")
    parser.add_argument("--n-episodes", type=int, default=10,
                        help="episodes per outer-loop seed")
    parser.add_argument("--n-seeds", type=int, default=8,
                        help="number of outer-loop seeds (m)")
    parser.add_argument("--seed", type=int, default=0,
                        help="base RNG seed")
    parser.add_argument("--stochastic", action="store_true",
                        help="sample actions from the planner distribution "
                             "instead of argmax")
    parser.add_argument(
        "--clip-horizon", type=str, choices=["true", "false"], default="false",
        help="cap per-step planning horizon at remaining episode steps",
    )

    # ---- Planner hyperparams (AIF / VBP / Oracle) ----
    parser.add_argument("--planner-iterations", type=int, default=150)
    parser.add_argument("--planner-damping", type=float, default=0.9)

    # ---- Output ----
    parser.add_argument("--output", type=Path, required=True,
                        help="path to write JSON summary")
    args = parser.parse_args()

    env_kwargs = dict(
        K=args.K,
        grid_size=args.grid_size,
        sensor_noise_eta=args.sensor_noise_eta,
        sample_reward=args.sample_reward,
        layout_seed=args.layout_seed,
        max_steps=args.max_steps,
    )
    if args.d0 is not None:
        env_kwargs["d0"] = args.d0

    planner = _build_planner(args)
    clip_horizon = args.clip_horizon == "true"

    print(
        f"planner={args.planner}  K={args.K}  grid_size={args.grid_size}  "
        f"sensor_eta={args.sensor_noise_eta}  max_steps={args.max_steps}  "
        f"horizon={args.horizon}  n_episodes={args.n_episodes}  "
        f"n_seeds={args.n_seeds}  deterministic={not args.stochastic}",
        flush=True,
    )

    result = run_outer_loop(
        env_kwargs=env_kwargs,
        planner=planner,
        n_seeds=args.n_seeds,
        n_episodes=args.n_episodes,
        horizon=args.horizon,
        max_steps=args.max_steps,
        deterministic=not args.stochastic,
        seed=args.seed,
        clip_horizon=clip_horizon,
        progress_desc=args.planner,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary = result.to_summary_dict()
    summary["config"]["planner"] = args.planner
    with args.output.open("w") as f:
        json.dump(summary, f, indent=2)

    cum_curve = summary["curves"]["cumulative_reward"]["mean"]
    sense_curve = summary["curves"]["n_senses"]["mean"]
    sample_curve = summary["curves"]["n_samples_successful"]["mean"]
    persistent_curve = summary["curves"]["posterior_entropy_persistent"]["mean"]
    episodic_curve = summary["curves"]["posterior_entropy_episodic"]["mean"]

    print(f"\nSummary written to {args.output}", flush=True)
    print(f"  cumulative reward (ep 0 -> ep {args.n_episodes - 1}): "
          f"{cum_curve[0]:.2f} -> {cum_curve[-1]:.2f}", flush=True)
    print(f"  senses per ep:                {sense_curve[0]:.1f} -> "
          f"{sense_curve[-1]:.1f}", flush=True)
    print(f"  successful samples per ep:    {sample_curve[0]:.2f} -> "
          f"{sample_curve[-1]:.2f}", flush=True)
    print(f"  persistent posterior entropy: {persistent_curve[0]:.3f} -> "
          f"{persistent_curve[-1]:.3f}", flush=True)
    print(f"  episodic   posterior entropy: {episodic_curve[0]:.3f} -> "
          f"{episodic_curve[-1]:.3f}", flush=True)


if __name__ == "__main__":
    main()
