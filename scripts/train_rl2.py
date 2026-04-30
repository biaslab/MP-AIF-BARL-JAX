"""Train an RL² agent on the door-code env.

Saves a pickled checkpoint at the requested path containing the trained
params, hyperparameters, and a metrics history. The eval-time CLI
(`scripts/run_door_code.py --planner rl2 --rl2-checkpoint ...`) loads
this file and runs RL² alongside the other planners under the same
m × n protocol.

Example:

    uv run python scripts/train_rl2.py \\
        --K 4 --lock-length 2 --probe-noise 0.2 \\
        --max-steps 4 --n-iterations 200 \\
        --output output/rl2/checkpoint.pkl
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from learningpomdp.environments.door_code import default_partitions
from learningpomdp.training.rl2_trainer import PPOConfig, train


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RL² on the door-code env.")
    # Env
    parser.add_argument("--K", type=int, default=4)
    parser.add_argument("--lock-length", type=int, default=1)
    parser.add_argument("--probe-noise", type=float, default=0.2)
    # PPO / training
    parser.add_argument("--n-iterations", type=int, default=200)
    parser.add_argument("--trials-per-iter", type=int, default=16)
    parser.add_argument("--episodes-per-trial", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    # Output
    parser.add_argument("--output", type=Path, required=True,
                        help="path to write the pickled checkpoint")
    args = parser.parse_args()

    cfg = PPOConfig(
        n_iterations=args.n_iterations,
        trials_per_iter=args.trials_per_iter,
        episodes_per_trial=args.episodes_per_trial,
        max_steps_per_episode=args.max_steps,
        hidden_dim=args.hidden_dim,
        learning_rate=args.learning_rate,
        n_ppo_epochs=args.n_ppo_epochs,
        minibatch_size=args.minibatch_size,
        clip_eps=args.clip_eps,
        value_coef=args.value_coef,
        entropy_coef=args.entropy_coef,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        seed=args.seed,
    )

    env_kwargs = dict(
        K=args.K, probe_noise=args.probe_noise, lock_length=args.lock_length,
    )

    # Need n_actions and obs_dim to size the checkpoint.
    M = len(default_partitions(args.K))
    n_states = args.lock_length + M + 2
    n_actions = M + args.K

    print(
        f"Training RL² on K={args.K} L={args.lock_length} "
        f"probe_noise={args.probe_noise} max_steps={args.max_steps} | "
        f"hidden_dim={args.hidden_dim} lr={args.learning_rate} | "
        f"n_iterations={args.n_iterations} trials_per_iter={args.trials_per_iter} "
        f"episodes_per_trial={args.episodes_per_trial}",
        flush=True,
    )

    params, metrics = train(env_kwargs=env_kwargs, cfg=cfg, progress=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "params": params,
        "n_actions": n_actions,
        "obs_dim": n_states,
        "hidden_dim": args.hidden_dim,
        "env_kwargs": env_kwargs,
        "config": {
            **vars(args),
            "output": str(args.output),
        },
        "metrics": metrics,
    }
    with args.output.open("wb") as f:
        pickle.dump(ckpt, f)

    metrics_path = args.output.with_suffix(".metrics.json")
    with metrics_path.open("w") as f:
        json.dump({k: list(v) for k, v in metrics.items()}, f, indent=2)

    print(
        f"\nCheckpoint -> {args.output}\n"
        f"Metrics    -> {metrics_path}\n"
        f"Final mean trial-return: {metrics['mean_return'][-1]:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
