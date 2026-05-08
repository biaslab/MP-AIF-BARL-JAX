"""Per-episode multi-block runner for the RockSample BA-POMDP.

Distinct from the door_code runner because RockSample's contract differs:

- θ has both persistent and episode-reset components (sensor reliability
  vs rock quality). At each episode reset within a block, the
  episode_reset_components of the env's θ are re-sampled uniformly,
  matching the q(θ) reset performed on the agent's posterior.
- Reward is non-sparse: each successful SAMPLE contributes; the metric
  of interest is `cumulative_reward` over the episode, not a terminal
  ±1.
- There is no probe modality and no canonical SUCCESS state. The
  spatial-epistemic metrics here are sense counts and successful sample
  counts, not "probe visits".

Persistent across the block: q(θ_sensor), the env's θ_sensor components.
Per-episode reset: q(θ_quality), the env's θ_quality components.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable

import jax.numpy as jnp
import numpy as np
from tqdm import tqdm

from learningpomdp.environments.rock_sample import (
    RockSampleEnv,
    action_role,
    decode_state,
)
from learningpomdp.factors import ThetaSpec
from learningpomdp.inference.state_inference import (
    bayesian_state_update,
    reset_episode_theta,
)
from learningpomdp.planning.base import Planner


def _entropy(p: np.ndarray) -> float:
    safe = p[p > 0]
    return float(-np.sum(safe * np.log(safe)))


def _start_q_state_for(env: RockSampleEnv) -> jnp.ndarray:
    return jnp.zeros(env.n_states, dtype=jnp.float32).at[env.start_state_index].set(1.0)


def _select_action(
    action_dist: jnp.ndarray, deterministic: bool, rng: np.random.Generator,
) -> int:
    p = np.asarray(action_dist, dtype=np.float64)
    if deterministic:
        return int(p.argmax())
    p = p / p.sum()
    return int(rng.choice(len(p), p=p))


def _call_prepare_episode(
    planner: Planner,
    q_static: jnp.ndarray,
    rng: np.random.Generator,
    theta_true: int,
) -> None:
    """Dispatch on the planner's `prepare_episode` signature — pass
    `theta_true` only to planners that declare it (Oracle); call with
    `(q_static, rng)` otherwise. Explicit signature inspection so
    unexpected TypeErrors from a planner's body are not silently
    swallowed."""
    if not hasattr(planner, "prepare_episode"):
        return
    sig = inspect.signature(planner.prepare_episode)
    if "theta_true" in sig.parameters:
        planner.prepare_episode(q_static, rng, theta_true=theta_true)
    else:
        planner.prepare_episode(q_static, rng)


# --- Per-component posterior summaries --------------------------------------


def _marginalize(q: np.ndarray, keep_axes: tuple[int, ...]) -> np.ndarray:
    """Sum over all axes except `keep_axes`, preserving the order of keep_axes."""
    drop = tuple(i for i in range(q.ndim) if i not in keep_axes)
    if drop:
        q = q.sum(axis=drop)
    # If keep_axes is not in ascending order we need to transpose; the
    # post-sum array has axes in ascending order of keep_axes, so when
    # keep_axes is sorted no transpose is needed. We require the caller
    # to pass keep_axes in ascending order to keep this contract simple.
    return q


def _posterior_summaries(
    q_static: jnp.ndarray,
    theta_spec: ThetaSpec,
    episode_theta_components: tuple[int, ...],
) -> dict[str, float]:
    """Compute joint, persistent-marginal, and episodic-marginal summaries.

    Returns a dict with:
      - posterior_mass_on_episode_theta : full-joint mass at the episode's
            true θ index.
      - posterior_mass_on_persistent_theta : persistent-marginal mass at
            the episode's persistent components of θ.
      - posterior_entropy : H(q(θ)) full joint.
      - posterior_entropy_persistent : H(q(θ_persistent)).
      - posterior_entropy_episodic : H(q(θ_episodic)).
    """
    q = np.asarray(q_static).reshape(theta_spec.component_sizes)
    q_flat = q.reshape(-1)
    ep_flat_idx = int(np.ravel_multi_index(
        episode_theta_components, theta_spec.component_sizes,
    ))

    persistent_axes = tuple(sorted(theta_spec.persistent_components))
    episodic_axes = tuple(sorted(theta_spec.episode_reset_components))

    if persistent_axes:
        q_persistent = _marginalize(q, persistent_axes)
        persistent_components = tuple(
            episode_theta_components[c] for c in persistent_axes
        )
        persistent_sizes = tuple(
            theta_spec.component_sizes[c] for c in persistent_axes
        )
        persistent_idx = int(np.ravel_multi_index(
            persistent_components, persistent_sizes,
        ))
        mass_persistent = float(q_persistent.reshape(-1)[persistent_idx])
        entropy_persistent = _entropy(q_persistent.reshape(-1))
    else:
        mass_persistent = 1.0
        entropy_persistent = 0.0

    if episodic_axes:
        q_episodic = _marginalize(q, episodic_axes)
        entropy_episodic = _entropy(q_episodic.reshape(-1))
    else:
        entropy_episodic = 0.0

    return {
        "posterior_mass_on_episode_theta": float(q_flat[ep_flat_idx]),
        "posterior_mass_on_persistent_theta": mass_persistent,
        "posterior_entropy": _entropy(q_flat),
        "posterior_entropy_persistent": entropy_persistent,
        "posterior_entropy_episodic": entropy_episodic,
    }


# --- Result containers ------------------------------------------------------


@dataclass(frozen=True)
class RockSampleEpisodeResult:
    n_steps: int
    actions: tuple[int, ...]
    states_visited: tuple[int, ...]
    final_q_static: np.ndarray
    cumulative_reward: float
    n_senses: int
    n_samples_successful: int
    episode_theta_true: int
    posterior_mass_on_episode_theta: float
    posterior_mass_on_persistent_theta: float
    posterior_entropy: float
    posterior_entropy_persistent: float
    posterior_entropy_episodic: float


@dataclass(frozen=True)
class RockSampleBlockResult:
    K: int
    grid_size: int
    theta_true: int
    n_episodes: int
    episodes: tuple[RockSampleEpisodeResult, ...]


# --- Single-episode driver --------------------------------------------------


def run_episode(
    env: RockSampleEnv,
    planner: Planner,
    q_static_init: jnp.ndarray,
    episode_theta_true: int,
    horizon: int,
    max_steps: int,
    deterministic: bool,
    rng: np.random.Generator,
    clip_horizon: bool = False,
) -> RockSampleEpisodeResult:
    """Run one RockSample episode with the env's θ pinned to
    `episode_theta_true` and the agent's prior at `q_static_init`.

    Plan-act-filter ordering matches the door_code runner: plan, act,
    update belief from the resulting observation. RockSample has no
    `learn_on_failure` flag because there is no terminal failure state
    — every step contributes to the posterior.
    """
    env.reset(theta=episode_theta_true)
    _call_prepare_episode(planner, q_static_init, rng, episode_theta_true)

    T = jnp.asarray(env.get_transition_tensor(), dtype=jnp.float32)
    B_list = [
        jnp.asarray(B_c, dtype=jnp.float32) for B_c in env.get_observation_tensors()
    ]
    goal = jnp.asarray(env.get_goal(), dtype=jnp.float32)
    registry = env.get_modality_registry()
    theta_mask = registry.theta_dependent_mask
    theta_spec = env.theta_spec
    t_factor_spec = env.t_factor_spec
    b_factor_specs = env.b_factor_specs
    n_actions = env.n_actions
    K = env.K
    n_events = env.layout.n_events

    q_state = _start_q_state_for(env)
    q_static = q_static_init

    actions: list[int] = []
    states_visited: list[int] = [env.agent_state]
    cumulative_reward = 0.0
    n_senses = 0
    n_samples_successful = 0

    for step in range(max_steps):
        if clip_horizon:
            effective_horizon = min(horizon, max_steps - step)
        else:
            effective_horizon = horizon
        action_dist = planner.plan(
            q_state, q_static, T, B_list, goal, effective_horizon,
            theta_mask=theta_mask,
            theta_spec=theta_spec,
            t_factor_spec=t_factor_spec,
            b_factor_specs=b_factor_specs,
        )
        action = _select_action(action_dist, deterministic, rng)

        # Track action role for inner-loop epistemic reporting. Sample
        # success is detected by mask change, not by reward sign (a "good"
        # rock sample and a no-op SAMPLE both have non-negative reward).
        pre_pos, pre_mask, _ = decode_state(env.agent_state, K, n_events)
        role, _ = action_role(action, K)

        env_step = env.step(action)
        actions.append(action)
        states_visited.append(env.agent_state)
        cumulative_reward += env_step.reward

        if role == "sense":
            n_senses += 1
        elif role == "sample":
            _, post_mask, _ = decode_state(env.agent_state, K, n_events)
            if post_mask != pre_mask:
                n_samples_successful += 1

        obs = jnp.asarray(env_step.obs, dtype=jnp.float32)
        action_onehot = jnp.zeros(n_actions, dtype=jnp.float32).at[action].set(1.0)
        q_state, q_static = bayesian_state_update(
            q_state, q_static, T, B_list, obs, action_onehot,
            registry=registry,
            theta_spec=theta_spec,
            t_factor_spec=t_factor_spec,
            b_factor_specs=b_factor_specs,
        )

        if hasattr(planner, "post_step_update"):
            planner.post_step_update(
                q_state, q_static, env_step.reward, env_step.terminated,
            )

    q_static_np = np.asarray(q_static)
    ep_components = tuple(
        int(c) for c in np.unravel_index(
            episode_theta_true, theta_spec.component_sizes,
        )
    )
    summaries = _posterior_summaries(q_static_np, theta_spec, ep_components)

    return RockSampleEpisodeResult(
        n_steps=len(actions),
        actions=tuple(actions),
        states_visited=tuple(states_visited),
        final_q_static=q_static_np.copy(),
        cumulative_reward=float(cumulative_reward),
        n_senses=n_senses,
        n_samples_successful=n_samples_successful,
        episode_theta_true=int(episode_theta_true),
        **summaries,
    )


# --- Block driver -----------------------------------------------------------


def _resample_episode_theta(
    block_components: list[int],
    theta_spec: ThetaSpec,
    rng: np.random.Generator,
) -> int:
    """Re-sample the episode_reset_components of θ; persistent components
    stay at their block-level values. Returns the flat θ index."""
    if not theta_spec.episode_reset_components:
        return int(np.ravel_multi_index(
            tuple(block_components), theta_spec.component_sizes,
        ))
    ep_components = list(block_components)
    for c in theta_spec.episode_reset_components:
        ep_components[c] = int(rng.integers(0, theta_spec.component_sizes[c]))
    return int(np.ravel_multi_index(
        tuple(ep_components), theta_spec.component_sizes,
    ))


def run_block(
    env: RockSampleEnv,
    planner: Planner,
    block_theta_true: int,
    n_episodes: int,
    horizon: int = 3,
    max_steps: int = 30,
    deterministic: bool = True,
    seed: int = 0,
    initial_q_static: jnp.ndarray | None = None,
    clip_horizon: bool = False,
) -> RockSampleBlockResult:
    """Run n_episodes with the block's persistent θ components fixed by
    `block_theta_true`. Within the block:

      - q(θ_quality) is re-uniformed before each episode (M3
        ``reset_episode_theta``).
      - Env θ_quality components are re-sampled uniformly per episode.
      - q(θ_sensor) persists across episodes (the across-block
        epistemic story).
    """
    rng = np.random.default_rng(seed)
    theta_spec = env.theta_spec

    if initial_q_static is None:
        q_static = jnp.ones(env.n_static, dtype=jnp.float32) / env.n_static
    else:
        q_static = jnp.asarray(initial_q_static, dtype=jnp.float32)

    block_components = list(
        int(c) for c in np.unravel_index(block_theta_true, theta_spec.component_sizes)
    )

    episodes: list[RockSampleEpisodeResult] = []
    for _ep_idx in range(n_episodes):
        q_static = reset_episode_theta(q_static, theta_spec)
        ep_theta = _resample_episode_theta(block_components, theta_spec, rng)

        result = run_episode(
            env=env,
            planner=planner,
            q_static_init=q_static,
            episode_theta_true=ep_theta,
            horizon=horizon,
            max_steps=max_steps,
            deterministic=deterministic,
            rng=rng,
            clip_horizon=clip_horizon,
        )
        episodes.append(result)
        q_static = jnp.asarray(result.final_q_static, dtype=jnp.float32)

    return RockSampleBlockResult(
        K=env.K,
        grid_size=env.grid_size,
        theta_true=int(block_theta_true),
        n_episodes=n_episodes,
        episodes=tuple(episodes),
    )


# --- Outer-loop driver ------------------------------------------------------


@dataclass(frozen=True)
class RockSampleOuterLoopResult:
    config: dict[str, Any]
    n_seeds: int
    n_episodes: int
    theta_trues: tuple[int, ...]
    blocks: tuple[RockSampleBlockResult, ...]
    n_steps: np.ndarray
    cumulative_reward: np.ndarray
    n_senses: np.ndarray
    n_samples_successful: np.ndarray
    posterior_mass_on_episode_theta: np.ndarray
    posterior_mass_on_persistent_theta: np.ndarray
    posterior_entropy: np.ndarray
    posterior_entropy_persistent: np.ndarray
    posterior_entropy_episodic: np.ndarray

    def to_summary_dict(self) -> dict[str, Any]:
        per_episode = {
            "n_steps": self.n_steps.tolist(),
            "cumulative_reward": self.cumulative_reward.tolist(),
            "n_senses": self.n_senses.tolist(),
            "n_samples_successful": self.n_samples_successful.tolist(),
            "posterior_mass_on_episode_theta":
                self.posterior_mass_on_episode_theta.tolist(),
            "posterior_mass_on_persistent_theta":
                self.posterior_mass_on_persistent_theta.tolist(),
            "posterior_entropy": self.posterior_entropy.tolist(),
            "posterior_entropy_persistent":
                self.posterior_entropy_persistent.tolist(),
            "posterior_entropy_episodic":
                self.posterior_entropy_episodic.tolist(),
        }
        curves: dict[str, dict[str, list[float]]] = {}
        for name, arr in [
            ("n_steps", self.n_steps.astype(float)),
            ("cumulative_reward", self.cumulative_reward),
            ("n_senses", self.n_senses.astype(float)),
            ("n_samples_successful", self.n_samples_successful.astype(float)),
            ("posterior_mass_on_episode_theta",
                self.posterior_mass_on_episode_theta),
            ("posterior_mass_on_persistent_theta",
                self.posterior_mass_on_persistent_theta),
            ("posterior_entropy", self.posterior_entropy),
            ("posterior_entropy_persistent",
                self.posterior_entropy_persistent),
            ("posterior_entropy_episodic",
                self.posterior_entropy_episodic),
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


def _stack(blocks: list[RockSampleBlockResult], attr: str, dtype) -> np.ndarray:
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
    max_steps: int = 30,
    deterministic: bool = True,
    seed: int = 0,
    theta_seeds: list[int] | None = None,
    clip_horizon: bool = False,
    show_progress: bool = True,
    progress_desc: str = "rock-sample",
    env_factory: Callable[[dict[str, Any]], RockSampleEnv] | None = None,
) -> RockSampleOuterLoopResult:
    """Run n_seeds blocks of n_episodes. Each block samples a fresh
    block-level θ and constructs a fresh env (independent obs RNG per
    seed). The block-level θ defines persistent components for the
    duration of the block; episodic components are re-sampled per
    episode within `run_block`.
    """
    if env_factory is None:
        env_factory = lambda kw: RockSampleEnv(**kw)

    rng = np.random.default_rng(seed)
    blocks: list[RockSampleBlockResult] = []
    theta_trues: list[int] = []

    iterator: Any = range(n_seeds)
    if show_progress:
        iterator = tqdm(iterator, desc=progress_desc, unit="seed")

    cum_reward_sum = 0.0
    cum_episodes = 0
    for s in iterator:
        kwargs = dict(env_kwargs)
        kwargs["obs_seed"] = seed * 10_000 + s
        env = env_factory(kwargs)
        if theta_seeds is not None:
            if len(theta_seeds) != n_seeds:
                raise ValueError(
                    f"theta_seeds length {len(theta_seeds)} != n_seeds {n_seeds}"
                )
            block_theta = int(theta_seeds[s])
        else:
            block_theta = int(rng.integers(0, env.n_static))
        block = run_block(
            env, planner, block_theta_true=block_theta, n_episodes=n_episodes,
            horizon=horizon, max_steps=max_steps, deterministic=deterministic,
            seed=seed * 10_000 + s,
            clip_horizon=clip_horizon,
        )
        blocks.append(block)
        theta_trues.append(block_theta)

        cum_reward_sum += sum(ep.cumulative_reward for ep in block.episodes)
        cum_episodes += n_episodes
        if show_progress:
            iterator.set_postfix(
                avg_rew=f"{cum_reward_sum / max(cum_episodes, 1):.2f}",
            )

    config = {
        "env": env_kwargs,
        "n_seeds": n_seeds,
        "n_episodes": n_episodes,
        "horizon": horizon,
        "max_steps": max_steps,
        "deterministic": deterministic,
        "seed": seed,
        "clip_horizon": clip_horizon,
    }
    return RockSampleOuterLoopResult(
        config=config,
        n_seeds=n_seeds,
        n_episodes=n_episodes,
        theta_trues=tuple(theta_trues),
        blocks=tuple(blocks),
        n_steps=_stack(blocks, "n_steps", int),
        cumulative_reward=_stack(blocks, "cumulative_reward", float),
        n_senses=_stack(blocks, "n_senses", int),
        n_samples_successful=_stack(blocks, "n_samples_successful", int),
        posterior_mass_on_episode_theta=_stack(
            blocks, "posterior_mass_on_episode_theta", float),
        posterior_mass_on_persistent_theta=_stack(
            blocks, "posterior_mass_on_persistent_theta", float),
        posterior_entropy=_stack(blocks, "posterior_entropy", float),
        posterior_entropy_persistent=_stack(
            blocks, "posterior_entropy_persistent", float),
        posterior_entropy_episodic=_stack(
            blocks, "posterior_entropy_episodic", float),
    )
