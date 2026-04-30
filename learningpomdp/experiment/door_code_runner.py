"""Persistent-theta multi-episode runner for the door-code env.

Implements the cross-episode identification protocol from M3 of
`door_code_system_id.md`:

- q(theta) is carried across episode resets within a block.
- q(x) resets to a START-prior one-hot at each episode (since the env
  deterministically starts at START).
- The outer loop over m theta_true seeds is the caller's responsibility;
  this module provides per-block (n episodes, fixed theta) execution and
  per-episode metric capture.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from learningpomdp.environments.door_code import (
    DoorCodeEnv,
    state_indices,
)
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


def _start_q_state(M: int) -> jnp.ndarray:
    layout = state_indices(M)
    return jnp.zeros(M + 3, dtype=jnp.float32).at[layout["START"]].set(1.0)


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
) -> EpisodeResult:
    """Run a single episode with theta pinned and q(theta) initialized.

    q(x) is set to a START-prior one-hot. The first state-inference call
    confirms START via the position channel and leaves q(theta) unchanged
    (position is theta-independent).
    """
    env_step = env.reset(theta=theta_true)
    M = env.M
    layout = state_indices(M)
    SUCCESS = layout["SUCCESS"]

    T = jnp.asarray(env.get_transition_tensor(), dtype=jnp.float32)
    B_list = [
        jnp.asarray(B_c, dtype=jnp.float32) for B_c in env.get_observation_tensors()
    ]
    goal = jnp.asarray(env.get_goal(), dtype=jnp.float32)
    registry = env.get_modality_registry()
    theta_mask = registry.theta_dependent_mask
    n_actions = env.n_actions

    q_state = _start_q_state(M)
    q_static = q_static_init
    obs = jnp.asarray(env_step.obs, dtype=jnp.float32)
    last_action = -1

    actions: list[int] = []
    states_visited: list[int] = [env.agent_state]
    probes_visited: set[int] = set()
    terminal_reward = 0.0

    for _ in range(max_steps):
        if last_action >= 0:
            action_onehot = jnp.zeros(n_actions, dtype=jnp.float32).at[last_action].set(1.0)
        else:
            action_onehot = jnp.ones(n_actions, dtype=jnp.float32) / n_actions

        q_state, q_static = bayesian_state_update(
            q_state, q_static, T, B_list, obs, action_onehot, registry=registry,
        )

        action_dist = planner.plan(
            q_state, q_static, T, B_list, goal, horizon, theta_mask=theta_mask,
        )
        action = _select_action(action_dist, deterministic, rng)
        last_action = action

        env_step = env.step(action)
        actions.append(action)
        states_visited.append(env.agent_state)
        if 1 <= env.agent_state <= M:
            probes_visited.add(env.agent_state)
        terminal_reward = env_step.reward
        obs = jnp.asarray(env_step.obs, dtype=jnp.float32)

        if env_step.terminated:
            break

    if last_action >= 0:
        action_onehot = jnp.zeros(n_actions, dtype=jnp.float32).at[last_action].set(1.0)
        q_state, q_static = bayesian_state_update(
            q_state, q_static, T, B_list, obs, action_onehot, registry=registry,
        )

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
) -> BlockResult:
    """Run n_episodes with theta pinned and q(theta) carried across resets."""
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
        )
        episodes.append(result)
        q_static = jnp.asarray(result.final_q_static, dtype=jnp.float32)

    return BlockResult(
        K=env.K,
        theta_true=theta_true,
        n_episodes=n_episodes,
        episodes=tuple(episodes),
    )
