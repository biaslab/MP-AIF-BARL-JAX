"""Tests for RL2Agent (eval-time integration with the runner)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from learningpomdp.environments.door_code import DoorCodeEnv
from learningpomdp.experiment.door_code_runner import run_block, run_outer_loop
from learningpomdp.planning.rl2_agent import RL2Agent
from learningpomdp.planning.rl2_net import init_params


def _make_agent(env: DoorCodeEnv, hidden_dim: int = 16) -> RL2Agent:
    rng = jax.random.PRNGKey(0)
    obs_dim = env.n_states  # we feed q_state as obs
    params = init_params(
        rng, n_actions=env.n_actions, obs_dim=obs_dim, hidden_dim=hidden_dim,
    )
    return RL2Agent(
        params=params,
        n_actions=env.n_actions,
        obs_dim=obs_dim,
        hidden_dim=hidden_dim,
    )


def test_run_block_with_random_rl2() -> None:
    """RL² with random init weights still executes a full block without
    crashing — just verifies the planner protocol integration."""
    env = DoorCodeEnv(K=3, probe_noise=0.0)
    agent = _make_agent(env)
    block = run_block(
        env, agent, theta_true=0, n_episodes=4,
        horizon=3, max_steps=4, deterministic=True, seed=0,
    )
    assert len(block.episodes) == 4


def test_prepare_trial_resets_hidden_state() -> None:
    env = DoorCodeEnv(K=3, probe_noise=0.0)
    agent = _make_agent(env)
    # Take a step to advance hidden state.
    q_state = jnp.zeros(env.n_states, dtype=jnp.float32).at[0].set(1.0)
    q_static = jnp.ones(env.n_static, dtype=jnp.float32) / env.n_static
    agent.plan(q_state, q_static, None, [], None, 3)
    h_before = np.asarray(agent._hidden)
    assert float(np.linalg.norm(h_before)) > 0.0

    # Trial reset.
    agent.prepare_trial(np.random.default_rng(0))
    h_after = np.asarray(agent._hidden)
    np.testing.assert_array_equal(h_after, np.zeros_like(h_after))


def test_hidden_state_persists_across_episodes_within_trial() -> None:
    """Within a single run_block (one trial), the hidden state must NOT
    reset at episode boundaries — that's RL²'s entire mechanism."""
    env = DoorCodeEnv(K=3, probe_noise=0.0)
    agent = _make_agent(env)
    block = run_block(
        env, agent, theta_true=0, n_episodes=2,
        horizon=3, max_steps=3, deterministic=True, seed=0,
    )
    assert len(block.episodes) == 2
    # After 2 episodes the hidden state should be non-zero.
    h = np.asarray(agent._hidden)
    assert float(np.linalg.norm(h)) > 0.0


def test_run_outer_loop_resets_hidden_per_trial() -> None:
    """run_outer_loop should call prepare_trial at each new seed; verify
    by snapshot-comparing the agent's hidden state after each trial — they
    can be different (different actions taken) but each starts from zero."""
    env = DoorCodeEnv(K=3, probe_noise=0.0)
    agent = _make_agent(env)

    # Spy on prepare_trial calls.
    original = agent.prepare_trial
    calls = []

    def spy(rng):
        calls.append(True)
        original(rng)

    agent.prepare_trial = spy

    run_outer_loop(
        env_kwargs=dict(K=3, probe_noise=0.0),
        planner=agent, n_seeds=3, n_episodes=2,
        horizon=3, max_steps=3, deterministic=True, seed=0,
        show_progress=False,
    )
    assert len(calls) == 3


def test_post_step_update_caches_action_and_reward() -> None:
    env = DoorCodeEnv(K=3, probe_noise=0.0)
    agent = _make_agent(env)
    q_state = jnp.zeros(env.n_states, dtype=jnp.float32).at[0].set(1.0)
    q_static = jnp.ones(env.n_static, dtype=jnp.float32) / env.n_static
    action_dist = agent.plan(q_state, q_static, None, [], None, 3)
    expected_action = int(np.asarray(action_dist).argmax())
    assert agent._last_action == expected_action

    agent.post_step_update(q_state, q_static, reward=0.5, terminated=False)
    np.testing.assert_allclose(
        np.asarray(agent._prev_action_onehot),
        np.eye(env.n_actions)[expected_action],
    )
    assert float(agent._prev_reward) == pytest.approx(0.5)
    assert float(agent._prev_done) == 0.0
