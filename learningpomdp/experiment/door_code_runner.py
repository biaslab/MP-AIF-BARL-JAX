"""Persistent-theta multi-episode runner for the door-code env.

Implements the cross-episode identification protocol from M3 of
`door_code_system_id.md` and the m x n evaluation protocol from
"Evaluation Protocol":

- `run_episode`     : single episode with q(theta) initialized from a prior.
- `run_block`       : n episodes with theta pinned, q(theta) carried.
- `run_outer_loop`  : m blocks, each with a fresh theta_true sampled
                      uniformly. Returns aggregated per-episode metrics
                      suitable for paper plots.

q(x) resets to a START-prior one-hot at each episode (the env always
starts at START); q(theta) resets to uniform at the start of each
outer-loop seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import jax.numpy as jnp
import numpy as np
from tqdm import tqdm

from learningpomdp.environments.door_code import DoorCodeEnv
from learningpomdp.inference.state_inference import bayesian_state_update
from learningpomdp.planning.base import Planner


@dataclass(frozen=True)
class EpisodeResult:
    success: bool
    n_steps: int
    actions: tuple[int, ...]
    states_visited: tuple[int, ...]
    probe_visits: int
    final_q_static: np.ndarray
    posterior_mass_on_true_theta: float
    posterior_entropy: float
    terminal_reward: float


@dataclass(frozen=True)
class BlockResult:
    K: int
    theta_true: int
    n_episodes: int
    episodes: tuple[EpisodeResult, ...]


def _start_q_state_for(env: Any) -> jnp.ndarray:
    return jnp.zeros(env.n_states, dtype=jnp.float32).at[env.start_state_index].set(1.0)


def _entropy(p: np.ndarray) -> float:
    safe = p[p > 0]
    return float(-np.sum(safe * np.log(safe)))


def _select_action(
    action_dist: jnp.ndarray,
    deterministic: bool,
    rng: np.random.Generator,
) -> int:
    p = np.asarray(action_dist, dtype=np.float64)
    if deterministic:
        return int(p.argmax())
    p = p / p.sum()
    return int(rng.choice(len(p), p=p))


def run_episode(
    env: DoorCodeEnv,
    planner: Planner,
    q_static_init: jnp.ndarray,
    theta_true: int,
    horizon: int,
    max_steps: int,
    deterministic: bool,
    rng: np.random.Generator,
    learn_on_failure: bool = True,
    clip_horizon: bool = False,
) -> EpisodeResult:
    """Run a single episode with theta pinned and q(theta) initialized.

    Plan-act-filter ordering: at each step the agent plans from current
    beliefs, takes the action, and only then updates beliefs from the
    resulting observation. The very first observation (env.reset) is
    consistent with q_state=onehot(START) and q_static=q_static_init,
    so no t=0 filter call is needed; doing one with action=uniform
    would propagate q_static through T's theta-dependence as if some
    averaged action had been taken, which destroys a sharp q_static.

    Args:
        learn_on_failure: if False, skip the state-inference call on
            steps where the agent ends up in FAILURE (terminal_reward
            negative). The agent is "dead" and cannot extract Bayesian
            information from a transition it didn't survive to observe.
            Probe-derived q(theta) updates from earlier steps are
            retained. Default True (the standard Bayesian filter).
        clip_horizon: if True, the per-step planning horizon is capped
            at the number of steps remaining in the episode
            (max_steps - step). Receding-horizon control: the planner
            never plans past the actual budget, so it can't pick a
            first-action choice that only pays off across an imagined-
            but-unrealizable later commit. Default False (preserves
            backward-compat with prior runs).
    """
    env.reset(theta=theta_true)
    SUCCESS = env.success_state_index

    # Episode-level planner setup (PSRL samples theta from q_static here;
    # OraclePlanner stashes theta_true; AIFPlanner / VBPPlanner do not
    # implement prepare_episode and are untouched).
    if hasattr(planner, "prepare_episode"):
        try:
            planner.prepare_episode(
                q_static_init, rng, theta_true=theta_true,
            )
        except TypeError:
            # Planner's prepare_episode does not accept theta_true
            # (PSRL, BAMCP, BeliefQ, BOSS, ...) — call without it.
            planner.prepare_episode(q_static_init, rng)

    T = jnp.asarray(env.get_transition_tensor(), dtype=jnp.float32)
    B_list = [
        jnp.asarray(B_c, dtype=jnp.float32) for B_c in env.get_observation_tensors()
    ]
    goal = jnp.asarray(env.get_goal(), dtype=jnp.float32)
    registry = env.get_modality_registry()
    theta_mask = registry.theta_dependent_mask
    n_actions = env.n_actions
    probe_state_set = registry.get_modality_by_name("probe").informative_states or frozenset()

    q_state = _start_q_state_for(env)
    q_static = q_static_init

    actions: list[int] = []
    states_visited: list[int] = [env.agent_state]
    probes_visited: set[int] = set()
    terminal_reward = 0.0
    terminated = False

    for step in range(max_steps):
        if clip_horizon:
            effective_horizon = min(horizon, max_steps - step)
        else:
            effective_horizon = horizon
        action_dist = planner.plan(
            q_state, q_static, T, B_list, goal, effective_horizon,
            theta_mask=theta_mask,
        )
        action = _select_action(action_dist, deterministic, rng)

        env_step = env.step(action)
        actions.append(action)
        states_visited.append(env.agent_state)
        if env.agent_state in probe_state_set:
            probes_visited.add(env.agent_state)
        terminal_reward = env_step.reward
        obs = jnp.asarray(env_step.obs, dtype=jnp.float32)

        # Skip the state update if the agent died and learn_on_failure=False.
        # Probe-derived updates from earlier steps in this episode remain.
        if learn_on_failure or env_step.reward >= 0:
            action_onehot = jnp.zeros(n_actions, dtype=jnp.float32).at[action].set(1.0)
            q_state, q_static = bayesian_state_update(
                q_state, q_static, T, B_list, obs, action_onehot, registry=registry,
            )

        # Optional post-step hook for RL agents (e.g. belief-state Q-learning
        # does its TD update here). AIF / VBP / PSRL don't implement it.
        if hasattr(planner, "post_step_update"):
            planner.post_step_update(
                q_state, q_static, env_step.reward, env_step.terminated,
            )

        if env_step.terminated:
            terminated = True
            break

    q_static_np = np.asarray(q_static)
    return EpisodeResult(
        success=(env.agent_state == SUCCESS),
        n_steps=len(actions),
        actions=tuple(actions),
        states_visited=tuple(states_visited),
        probe_visits=len(probes_visited),
        final_q_static=q_static_np.copy(),
        posterior_mass_on_true_theta=float(q_static_np[theta_true]),
        posterior_entropy=_entropy(q_static_np),
        terminal_reward=float(terminal_reward),
    )


def run_block(
    env: DoorCodeEnv,
    planner: Planner,
    theta_true: int,
    n_episodes: int,
    horizon: int = 3,
    max_steps: int = 6,
    deterministic: bool = True,
    seed: int = 0,
    initial_q_static: jnp.ndarray | None = None,
    learn_on_failure: bool = True,
    clip_horizon: bool = False,
) -> BlockResult:
    """Run n_episodes with theta pinned and q(theta) carried across resets.

    Args:
        learn_on_failure: see run_episode docstring (default True).
        clip_horizon: see run_episode docstring (default False).
    """
    rng = np.random.default_rng(seed)
    if initial_q_static is None:
        q_static = jnp.ones(env.n_static, dtype=jnp.float32) / env.n_static
    else:
        q_static = jnp.asarray(initial_q_static, dtype=jnp.float32)

    episodes: list[EpisodeResult] = []
    for _ in range(n_episodes):
        result = run_episode(
            env=env,
            planner=planner,
            q_static_init=q_static,
            theta_true=theta_true,
            horizon=horizon,
            max_steps=max_steps,
            deterministic=deterministic,
            rng=rng,
            learn_on_failure=learn_on_failure,
            clip_horizon=clip_horizon,
        )
        episodes.append(result)
        q_static = jnp.asarray(result.final_q_static, dtype=jnp.float32)

    return BlockResult(
        K=env.K,
        theta_true=theta_true,
        n_episodes=n_episodes,
        episodes=tuple(episodes),
    )


@dataclass(frozen=True)
class OuterLoopResult:
    """Aggregated outcome of m blocks, each with a sampled theta_true.

    Per-episode metric arrays have shape (n_seeds, n_episodes); the
    outer axis is the seed (theta_true) index, the inner axis is
    episode index within the block. These are the arrays the paper
    plots: mean +/- 90% CI across seeds, per episode.

    `blocks` retains the full BlockResult per seed for ad-hoc analysis.
    """

    config: dict[str, Any]
    n_seeds: int
    n_episodes: int
    theta_trues: tuple[int, ...]
    blocks: tuple[BlockResult, ...]
    success: np.ndarray            # (n_seeds, n_episodes) int
    n_steps: np.ndarray            # (n_seeds, n_episodes) int
    probe_visits: np.ndarray       # (n_seeds, n_episodes) int
    posterior_mass_true: np.ndarray  # (n_seeds, n_episodes) float
    posterior_entropy: np.ndarray  # (n_seeds, n_episodes) float
    terminal_reward: np.ndarray    # (n_seeds, n_episodes) float
                                   # +1 success, -1 catastrophic failure,
                                   #  0 truncation (ran out of steps)

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly summary (config + per-episode arrays as
        nested lists, plus aggregate curves with mean and 5/95 percentiles).

        Excludes full final_q_static vectors and per-step state histories
        — those grow O(K! * n_episodes * n_seeds) and are unwieldy for
        paper-scale runs. Re-run the block if you need them.
        """
        per_episode = {
            "success": self.success.tolist(),
            "n_steps": self.n_steps.tolist(),
            "probe_visits": self.probe_visits.tolist(),
            "posterior_mass_on_true_theta": self.posterior_mass_true.tolist(),
            "posterior_entropy": self.posterior_entropy.tolist(),
            "terminal_reward": self.terminal_reward.tolist(),
        }
        curves = {}
        for name, arr in [
            ("success", self.success.astype(float)),
            ("n_steps", self.n_steps.astype(float)),
            ("probe_visits", self.probe_visits.astype(float)),
            ("posterior_mass_on_true_theta", self.posterior_mass_true),
            ("posterior_entropy", self.posterior_entropy),
        ]:
            curves[name] = {
                "mean": arr.mean(axis=0).tolist(),
                "p05": np.percentile(arr, 5, axis=0).tolist(),
                "p95": np.percentile(arr, 95, axis=0).tolist(),
            }
        return {
            "config": self.config,
            "n_seeds": self.n_seeds,
            "n_episodes": self.n_episodes,
            "theta_trues": list(self.theta_trues),
            "per_episode": per_episode,
            "curves": curves,
        }


def _stack_metric(blocks: list[BlockResult], attr: str, dtype) -> np.ndarray:
    return np.array(
        [[getattr(ep, attr) for ep in b.episodes] for b in blocks],
        dtype=dtype,
    )


def run_outer_loop(
    env_kwargs: dict[str, Any],
    planner: Planner,
    n_seeds: int,
    n_episodes: int,
    horizon: int = 3,
    max_steps: int = 2,
    deterministic: bool = True,
    seed: int = 0,
    theta_seeds: list[int] | None = None,
    learn_on_failure: bool = True,
    clip_horizon: bool = False,
    show_progress: bool = True,
    progress_desc: str = "outer-loop",
    env_factory: Callable[[dict[str, Any]], Any] | None = None,
) -> OuterLoopResult:
    """Run m = n_seeds blocks, each with a sampled theta_true and a
    fresh env (independent obs RNG per seed).

    Args:
        env_kwargs: Keyword args passed to env_factory (K, M, probe_noise,
            partitions, ...). `obs_seed` is overridden per outer-seed.
        n_seeds: Number of outer-loop seeds (m).
        n_episodes: Episodes per block (n).
        theta_seeds: Optional explicit list of theta_true values
            (length must match n_seeds). If None, sampled uniformly
            using `seed`.
        learn_on_failure: see run_episode docstring. Default True.
        show_progress: display a tqdm progress bar over outer seeds.
        progress_desc: tqdm bar label.
        env_factory: Callable mapping the per-seed kwargs dict to an env
            instance. Defaults to DoorCodeEnv(**kwargs); pass a different
            factory (e.g. lambda kw: MiniGridDoorCodeEnv(**kw)) to run
            the same protocol against a different env.

    Returns:
        OuterLoopResult with stacked per-episode metrics.
    """
    if env_factory is None:
        env_factory = lambda kw: DoorCodeEnv(**kw)

    rng = np.random.default_rng(seed)
    blocks: list[BlockResult] = []
    theta_trues: list[int] = []

    iterator = range(n_seeds)
    if show_progress:
        iterator = tqdm(iterator, desc=progress_desc, unit="seed")

    cum_success = 0
    cum_deaths = 0
    for s in iterator:
        kwargs = dict(env_kwargs)
        kwargs["obs_seed"] = seed * 10_000 + s
        env = env_factory(kwargs)
        if theta_seeds is not None:
            if len(theta_seeds) != n_seeds:
                raise ValueError(
                    f"theta_seeds length {len(theta_seeds)} != n_seeds {n_seeds}"
                )
            theta_true = int(theta_seeds[s])
        else:
            theta_true = int(rng.integers(0, env.n_static))
        # New trial (new theta_true / new task): reset trial-level
        # planner state. RL² uses this to clear its hidden state between
        # trials; AIF/VBP/PSRL/BeliefQ don't implement it.
        if hasattr(planner, "prepare_trial"):
            planner.prepare_trial(rng)
        block = run_block(
            env, planner, theta_true=theta_true, n_episodes=n_episodes,
            horizon=horizon, max_steps=max_steps, deterministic=deterministic,
            seed=seed * 10_000 + s,
            learn_on_failure=learn_on_failure,
            clip_horizon=clip_horizon,
        )
        blocks.append(block)
        theta_trues.append(theta_true)

        cum_success += sum(1 for ep in block.episodes if ep.success)
        cum_deaths += sum(1 for ep in block.episodes if ep.terminal_reward < 0)
        if show_progress:
            n_seen = (s + 1) * n_episodes
            iterator.set_postfix(
                succ=f"{cum_success / n_seen:.2f}",
                deaths=f"{cum_deaths / (s + 1):.1f}/blk",
            )

    config = {
        "env": env_kwargs,
        "n_seeds": n_seeds,
        "n_episodes": n_episodes,
        "horizon": horizon,
        "max_steps": max_steps,
        "deterministic": deterministic,
        "seed": seed,
        "learn_on_failure": learn_on_failure,
        "clip_horizon": clip_horizon,
    }
    return OuterLoopResult(
        config=config,
        n_seeds=n_seeds,
        n_episodes=n_episodes,
        theta_trues=tuple(theta_trues),
        blocks=tuple(blocks),
        success=_stack_metric(blocks, "success", int),
        n_steps=_stack_metric(blocks, "n_steps", int),
        probe_visits=_stack_metric(blocks, "probe_visits", int),
        posterior_mass_true=_stack_metric(
            blocks, "posterior_mass_on_true_theta", float),
        posterior_entropy=_stack_metric(blocks, "posterior_entropy", float),
        terminal_reward=_stack_metric(blocks, "terminal_reward", float),
    )
