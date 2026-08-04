"""Exact Bayes-adaptive reference point on a reduced door_code / Factored Tiger.

Runs three arms on the *same* reduced instance, with the same seeds (hence
the same theta_trues) and the same total lookahead, and emits one JSON:

  exact  ExactBAPlanner — memoized expectimax over reachable
         action-observation histories (learningpomdp/planning/exact_ba.py).
         No lookahead knob: it plans to the end of the episode.
  aif    AIFPlanner, wrapped so the exact solver scores every belief AIF-MP
         plans from without changing AIF-MP's trajectory.
  bamcp  BAMCPPlanner, the sampled-model baseline.

Two headline numbers:

  1. normalised-return gap, AIF-MP vs exact — whether AIF-MP captures most
     of the achievable Bayes-adaptive value or a modest fraction of it;
  2. per-decision action-agreement rate between AIF-MP's argmax action and
     the exact optimal action, measured at identical beliefs.

Ties matter for (2): several actions are often exactly optimal (on
door_code every probe station is, since the posterior depends only on the
multiset of probe results). So the reported rate asks whether AIF-MP's
action *is optimal*, not whether it matches a particular tie-break;
``argmax_rate`` is the stricter index-equality number alongside it.

The exact arm is the exact optimum of the *per-episode* problem (see the
Scope section of ``learningpomdp/planning/exact_ba.py``). It is an exact
upper bound on value within an episode from a given belief, which is what
(2) needs, but not a proven bound on block return — an episode-greedy
optimum will not pay a large one-episode cost for information that only
repays across later episodes. Read (1) with that in mind, and read
``mean_cumulative_reward`` alongside it: that is the quantity the solver
maximizes, whereas Factored Tiger's ``reward_normalised`` is a ratio whose
denominator varies by seed.

All three arms are driven with ``clip_horizon=True`` and
``horizon = max_steps``, so the runner's ``min(horizon, max_steps - step)``
hands every planner exactly the number of decisions remaining. That is
what makes the exact arm a lookahead-parity control rather than a
differently-configured planner.

Example:

    uv run python scripts/run_exact_reference.py \\
        --env door_code --K 3 --lock-length 2 --max-steps 6 \\
        --n-seeds 12 --n-episodes 5 \\
        --output output/exact_reference/door_code/reference.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from learningpomdp.environments.door_code import DoorCodeEnv
from learningpomdp.experiment import door_code_runner, factored_tiger_runner
from learningpomdp.experiment.factored_tiger_runner import (
    _build_factored_tiger_reward_table,
)
from learningpomdp.planning.aif_planner import AIFPlanner
from learningpomdp.planning.bamcp_planner import BAMCPPlanner
from learningpomdp.planning.exact_ba import ExactBAPlanner


def _door_code_reward_table(env: DoorCodeEnv) -> np.ndarray:
    """``(n_states, n_actions, n_static)`` expected immediate env reward.

    ``DoorCodeEnv.step`` scores the *arrival* state (+1 SUCCESS, -1 FAILURE,
    0 otherwise), so contract T over its arrival axis. Absorbing rows are
    zeroed: the runner breaks the episode on termination, so no further
    reward accrues from SUCCESS / FAILURE even though they self-loop.

    The Factored Tiger sibling of this helper already exists as
    ``factored_tiger_runner._build_factored_tiger_reward_table``.
    """
    arrival = np.zeros(env.n_states, dtype=np.float64)
    arrival[env.success_state_index] = 1.0
    arrival[env.failure_state_index] = -1.0
    table = np.einsum("nsta,n->sat", env.get_transition_tensor(), arrival)
    table[env.success_state_index] = 0.0
    table[env.failure_state_index] = 0.0
    return table


class _AgreementProbe:
    """AIF-MP acts; the exact solver scores the identical belief.

    Returns AIF-MP's own action distribution untouched, so the measured
    trajectory and return are AIF-MP's. The exact solver is queried purely
    to record, per decision, whether AIF-MP's argmax action is exactly
    optimal and how much exact value it forgoes when it is not.
    """

    def __init__(
        self, aif: AIFPlanner, exact: ExactBAPlanner, tol: float = 1e-9,
    ) -> None:
        self._aif = aif
        self._exact = exact
        self._tol = tol
        self.n_decisions = 0
        self.n_optimal = 0
        self.n_argmax_match = 0
        self.value_regret: list[float] = []

    def prepare_episode(self, q_static: jnp.ndarray, rng) -> None:
        self._exact.prepare_episode(q_static, rng)

    def plan(
        self,
        q_state,
        q_static,
        T,
        B_list,
        goal,
        horizon,
        theta_mask=None,
        theta_spec=None,
        t_factor_spec=None,
        b_factor_specs=None,
        reward_table=None,
    ):
        dist = self._aif.plan(
            q_state, q_static, T, B_list, goal, horizon,
            theta_spec=theta_spec, t_factor_spec=t_factor_spec,
            b_factor_specs=b_factor_specs, theta_mask=theta_mask,
        )
        self._exact.plan(
            q_state, q_static, T, B_list, goal, horizon,
            theta_mask=theta_mask, theta_spec=theta_spec,
            t_factor_spec=t_factor_spec, b_factor_specs=b_factor_specs,
            reward_table=reward_table,
        )
        values = self._exact.last_action_values
        if values is not None:
            action = int(np.argmax(np.asarray(dist)))
            best = float(values.max())
            self.n_decisions += 1
            self.n_optimal += int(float(values[action]) >= best - self._tol)
            self.n_argmax_match += int(action == int(np.argmax(values)))
            self.value_regret.append(best - float(values[action]))
        return dist

    def summary(self) -> dict:
        n = max(self.n_decisions, 1)
        regret = np.asarray(self.value_regret, dtype=np.float64)
        return {
            "n_decisions": self.n_decisions,
            "rate": self.n_optimal / n,
            "argmax_rate": self.n_argmax_match / n,
            "mean_value_regret": float(regret.mean()) if regret.size else 0.0,
            "max_value_regret": float(regret.max()) if regret.size else 0.0,
        }


def _door_code_env_kwargs(args) -> dict:
    return dict(
        K=args.K,
        probe_noise=args.probe_noise,
        lock_length=args.lock_length,
        success_logit=args.success_logit,
        failure_logit=args.failure_logit,
    )


def _factored_tiger_env_kwargs(args) -> dict:
    return dict(
        K=args.K,
        listen_accuracy=args.listen_accuracy,
        open_safe_reward=args.open_safe_reward,
        open_tiger_penalty=args.open_tiger_penalty,
        listen_cost=args.listen_cost,
        good_logit=args.good_logit,
        bad_logit=args.bad_logit,
        max_steps=args.max_steps,
    )


def _run_arm(args, planner, desc):
    """Drive one arm through its benchmark's canonical runner."""
    if args.env == "door_code":
        return door_code_runner.run_outer_loop(
            env_kwargs=_door_code_env_kwargs(args),
            planner=planner,
            n_seeds=args.n_seeds,
            n_episodes=args.n_episodes,
            horizon=args.max_steps,
            max_steps=args.max_steps,
            deterministic=True,
            seed=args.seed,
            learn_on_failure=(args.learn_on_failure == "true"),
            clip_horizon=True,
            progress_desc=desc,
        )
    return factored_tiger_runner.run_outer_loop(
        env_kwargs=_factored_tiger_env_kwargs(args),
        planner=planner,
        n_seeds=args.n_seeds,
        n_episodes=args.n_episodes,
        horizon=args.max_steps,
        max_steps=args.max_steps,
        deterministic=True,
        seed=args.seed,
        clip_horizon=True,
        progress_desc=desc,
        workers=1,
    )


def _normalised_return(env_name: str, result) -> float:
    """Each benchmark's own normalised per-episode return, averaged.

    door_code's ``cumulative_reward`` is already +1 / 0 / -1 per episode, so
    its mean is the normalised return and 1.0 is the ceiling. Factored Tiger
    reuses its runner's ``reward_normalised = cumulative /
    (n_safe · open_safe_reward)``, which is 1.0 when every safe door is
    opened and no tiger door is, but is unbounded below (a tiger open costs
    10x a safe one) and NaN for a θ with no safe door — hence ``nanmean``.
    """
    if env_name == "door_code":
        return float(np.mean(result.cumulative_reward))
    return float(np.nanmean(result.reward_normalised))


def _mean_cumulative_reward(result) -> float:
    """The quantity the exact solver actually maximizes.

    Worth reporting next to the normalised return because Factored Tiger's
    ``reward_normalised`` is a *ratio* whose denominator varies with the
    seed's number of safe doors, so averaging it is not the solver's
    objective. For door_code the two coincide.
    """
    return float(np.mean(result.cumulative_reward))


def _exact_planner(args) -> ExactBAPlanner:
    if args.env == "door_code":
        env = DoorCodeEnv(**_door_code_env_kwargs(args))
        return ExactBAPlanner(
            reward_table=_door_code_reward_table(env),
            terminal_states=(env.success_state_index, env.failure_state_index),
            gamma=args.gamma,
            max_nodes=args.max_nodes,
        )
    # Factored Tiger is bounded-horizon with no absorbing state, and its
    # runner already passes a reward table into plan().
    return ExactBAPlanner(gamma=args.gamma, max_nodes=args.max_nodes)


def _arm_summary(result) -> dict:
    """Runner summary minus the trajectory dump (kept out to bound size)."""
    summary = result.to_summary_dict()
    summary.pop("trajectories", None)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exact Bayes-adaptive reference on a reduced instance.",
    )
    parser.add_argument(
        "--env", choices=["door_code", "factored_tiger"], required=True,
    )

    # ---- Environment (door_code) ----
    parser.add_argument("--K", type=int, default=3,
                        help="doors / symbols (door_code) or doors (tiger)")
    parser.add_argument("--lock-length", type=int, default=2,
                        help="door_code: doors to open in sequence")
    parser.add_argument("--probe-noise", type=float, default=0.2,
                        help="door_code: per-probe bit-flip probability")
    parser.add_argument("--success-logit", type=float, default=4.0,
                        help="door_code AIF goal prior on SUCCESS")
    parser.add_argument("--failure-logit", type=float, default=-4.0,
                        help="door_code AIF goal prior on FAILURE")

    # ---- Environment (factored_tiger) ----
    parser.add_argument("--listen-accuracy", type=float, default=0.85)
    parser.add_argument("--open-safe-reward", type=float, default=10.0)
    parser.add_argument("--open-tiger-penalty", type=float, default=100.0)
    parser.add_argument("--listen-cost", type=float, default=0.0)
    parser.add_argument("--good-logit", type=float, default=2.0,
                        help="factored_tiger AIF goal prior per safe open")
    parser.add_argument("--bad-logit", type=float, default=4.0,
                        help="factored_tiger AIF goal prior per tiger open")

    # ---- Runner ----
    parser.add_argument("--max-steps", type=int, default=6,
                        help="decisions per episode; also the shared "
                             "lookahead of all three arms")
    parser.add_argument("--n-episodes", type=int, default=5)
    parser.add_argument("--n-seeds", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--learn-on-failure", type=str, choices=["true", "false"],
        default="false",
        help="door_code only; matches the canonical benchmark's 'false'",
    )

    # ---- Exact solver ----
    parser.add_argument("--gamma", type=float, default=1.0,
                        help="exact-solver discount; 1.0 optimizes exactly "
                             "the undiscounted return the runners report")
    parser.add_argument("--max-nodes", type=int, default=200_000,
                        help="cap on expanded expectimax nodes per episode; "
                             "exceeding it raises with the count reached")

    # ---- Baseline planner hyperparams ----
    parser.add_argument("--planner-iterations", type=int, default=70)
    parser.add_argument("--planner-damping", type=float, default=0.9)
    parser.add_argument("--bamcp-n-simulations", type=int, default=10000)
    parser.add_argument("--bamcp-ucb-c", type=float, default=1.0)
    parser.add_argument("--bamcp-gamma", type=float, default=0.99)

    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    print(
        f"env={args.env}  K={args.K}  max_steps={args.max_steps}  "
        f"n_seeds={args.n_seeds}  n_episodes={args.n_episodes}  "
        f"gamma={args.gamma}  max_nodes={args.max_nodes}",
        flush=True,
    )

    exact_planner = _exact_planner(args)
    exact_result = _run_arm(args, exact_planner, "exact")

    probe = _AgreementProbe(
        aif=AIFPlanner(
            n_iterations=args.planner_iterations, damping=args.planner_damping,
        ),
        exact=_exact_planner(args),
    )
    aif_result = _run_arm(args, probe, "aif")

    bamcp_result = _run_arm(
        args,
        BAMCPPlanner(
            n_simulations=args.bamcp_n_simulations,
            depth=args.max_steps,
            ucb_c=args.bamcp_ucb_c,
            gamma=args.bamcp_gamma,
            rollout_seed=args.seed,
            resample_theta_per_sim=True,
        ),
        "bamcp",
    )

    arms = {"exact": exact_result, "aif": aif_result, "bamcp": bamcp_result}
    returns = {
        name: _normalised_return(args.env, result) for name, result in arms.items()
    }
    cumulative = {
        name: _mean_cumulative_reward(result) for name, result in arms.items()
    }
    exact_return = returns["exact"]
    gap = {
        "aif_vs_exact": exact_return - returns["aif"],
        "bamcp_vs_exact": exact_return - returns["bamcp"],
    }
    if exact_return != 0.0:
        gap["aif_fraction_of_exact"] = returns["aif"] / exact_return
        gap["bamcp_fraction_of_exact"] = returns["bamcp"] / exact_return

    payload = {
        "config": {
            "env": args.env,
            "env_kwargs": (
                _door_code_env_kwargs(args) if args.env == "door_code"
                else _factored_tiger_env_kwargs(args)
            ),
            "n_seeds": args.n_seeds,
            "n_episodes": args.n_episodes,
            "max_steps": args.max_steps,
            "seed": args.seed,
            "gamma": args.gamma,
            "max_nodes": args.max_nodes,
            "planner_iterations": args.planner_iterations,
            "planner_damping": args.planner_damping,
            "bamcp_n_simulations": args.bamcp_n_simulations,
            "bamcp_depth": args.max_steps,
        },
        "normalised_return": returns,
        "mean_cumulative_reward": cumulative,
        "return_gap": gap,
        "action_agreement": probe.summary(),
        "exact_solver": {
            "max_nodes_expanded": exact_planner.max_nodes_expanded,
            "max_nodes_cap": args.max_nodes,
            "n_plan_calls": exact_planner.n_plan_calls,
            "gamma": args.gamma,
        },
        "arms": {
            "exact": _arm_summary(exact_result),
            "aif": _arm_summary(aif_result),
            "bamcp": _arm_summary(bamcp_result),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(payload, f, indent=2)

    agreement = payload["action_agreement"]
    print(f"\nSummary written to {args.output}", flush=True)
    print(f"  normalised return  exact={returns['exact']:+.4f}  "
          f"aif={returns['aif']:+.4f}  bamcp={returns['bamcp']:+.4f}", flush=True)
    print(f"  return gap         aif-vs-exact={gap['aif_vs_exact']:+.4f}  "
          f"bamcp-vs-exact={gap['bamcp_vs_exact']:+.4f}", flush=True)
    print(f"  mean cumulative    exact={cumulative['exact']:+.4f}  "
          f"aif={cumulative['aif']:+.4f}  bamcp={cumulative['bamcp']:+.4f}",
          flush=True)
    print(f"  action agreement   {agreement['rate']:.3f} over "
          f"{agreement['n_decisions']} decisions "
          f"(strict argmax {agreement['argmax_rate']:.3f})", flush=True)
    print(f"  mean action-value regret vs exact: "
          f"{agreement['mean_value_regret']:.4f} "
          f"(max {agreement['max_value_regret']:.4f})", flush=True)
    print(f"  exact solver       {exact_planner.max_nodes_expanded} nodes "
          f"(cap {args.max_nodes}) over {exact_planner.n_plan_calls} decisions",
          flush=True)


if __name__ == "__main__":
    main()
