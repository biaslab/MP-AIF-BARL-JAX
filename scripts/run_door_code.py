"""Run the door-code system-identification experiment.

m x n protocol: m outer-loop seeds, each pinning a freshly sampled
theta_true and running n episodes with q(theta) carried across resets.
Per-episode metric arrays plus mean / 5th / 95th percentile curves are
written as JSON.

Open knobs (see DoorCodeEnv docstring for details). They are not yet
wired through CLI flags — pass them by editing this script when you
want to run an ablation:

    1. `partitions`        : which predicates the probes report.
    2. `correct_door_fn`   : which cell of pi is action-relevant.
    3. `goal`              : preference shape; can be theta-dependent.

The plain m x n run with default partitions and pi(0) is the baseline
the paper reports first; ablations swap one knob at a time.

Example:

    uv run python scripts/run_door_code.py \
        --K 4 --probe-noise 0.2 --max-steps 2 \
        --n-episodes 25 --n-seeds 50 --output /tmp/door_code_K4.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from learningpomdp.experiment.door_code_runner import run_outer_loop
from learningpomdp.planning.aif_planner import AIFPlanner


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the door-code identification experiment (m x n protocol).",
    )
    parser.add_argument("--K", type=int, default=4, help="number of doors / symbols")
    parser.add_argument("--M", type=int, default=None,
                        help="number of probe stations; default = "
                             "len(default_partitions(K))")
    parser.add_argument("--probe-noise", type=float, default=0.2,
                        help="per-probe bit-flip probability in [0, 0.5]")
    parser.add_argument("--max-steps", type=int, default=2,
                        help="max steps per episode (controls how many probes "
                             "the agent can fit before committing to a door)")
    parser.add_argument("--horizon", type=int, default=3,
                        help="AIF planning horizon")
    parser.add_argument("--n-episodes", type=int, default=25,
                        help="episodes per outer-loop seed")
    parser.add_argument("--n-seeds", type=int, default=20,
                        help="number of outer-loop seeds (m)")
    parser.add_argument("--seed", type=int, default=0,
                        help="base RNG seed for theta sampling and env obs")
    parser.add_argument("--stochastic", action="store_true",
                        help="sample actions from AIF distribution instead of argmax")
    parser.add_argument(
        "--no-learn-on-failure", action="store_true",
        help="skip the Bayesian update on the failure transition: the agent "
             "is 'dead' and cannot extract information from a transition it "
             "didn't survive to observe. Probe-derived q(theta) updates from "
             "earlier in the episode are retained.",
    )
    parser.add_argument(
        "--reset-q-on-failure", action="store_true",
        help="lineage-death framing: after a failed episode, q(theta) resets "
             "to uniform for the next episode. The dead agent's knowledge "
             "doesn't pass on. Combined with --no-learn-on-failure this is "
             "the full evolutionary regime.",
    )
    parser.add_argument(
        "--planner-iterations", type=int, default=150,
        help="AIFPlanner iteration count")
    parser.add_argument(
        "--planner-damping", type=float, default=0.9,
        help="AIFPlanner damping coefficient")
    parser.add_argument("--output", type=Path, required=True,
                        help="path to write JSON summary")
    args = parser.parse_args()

    env_kwargs = dict(K=args.K, probe_noise=args.probe_noise)
    if args.M is not None:
        env_kwargs["M"] = args.M

    planner = AIFPlanner(
        n_iterations=args.planner_iterations, damping=args.planner_damping,
    )

    print(
        f"K={args.K}  probe_noise={args.probe_noise}  "
        f"max_steps={args.max_steps}  horizon={args.horizon}  "
        f"n_episodes={args.n_episodes}  n_seeds={args.n_seeds}  "
        f"deterministic={not args.stochastic}"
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
        learn_on_failure=not args.no_learn_on_failure,
        reset_q_on_failure=args.reset_q_on_failure,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary = result.to_summary_dict()
    with args.output.open("w") as f:
        json.dump(summary, f, indent=2)

    success_curve = summary["curves"]["success"]["mean"]
    mass_curve = summary["curves"]["posterior_mass_on_true_theta"]["mean"]
    probe_curve = summary["curves"]["probe_visits"]["mean"]
    print(f"\nSummary written to {args.output}")
    print(f"  success rate (ep 0  -> ep {args.n_episodes - 1}): "
          f"{success_curve[0]:.2f} -> {success_curve[-1]:.2f}")
    print(f"  posterior mass on true theta: "
          f"{mass_curve[0]:.2f} -> {mass_curve[-1]:.2f}")
    print(f"  probe visits per ep:         "
          f"{probe_curve[0]:.2f} -> {probe_curve[-1]:.2f}")


if __name__ == "__main__":
    main()
