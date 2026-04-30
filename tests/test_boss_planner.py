"""Tests for BOSSPlanner."""

import jax.numpy as jnp
import numpy as np
import pytest

from learningpomdp.environments.door_code import DoorCodeEnv
from learningpomdp.experiment.door_code_runner import run_block, run_outer_loop
from learningpomdp.planning.aif_planner import AIFPlanner
from learningpomdp.planning.boss_planner import BOSSPlanner


@pytest.fixture(scope="module")
def aif() -> AIFPlanner:
    return AIFPlanner()


def test_n_samples_validated(aif: AIFPlanner) -> None:
    with pytest.raises(ValueError):
        BOSSPlanner(aif, n_samples=0)


def test_prepare_episode_samples_correct_count(aif: AIFPlanner) -> None:
    boss = BOSSPlanner(aif, n_samples=4)
    q_static = jnp.ones(6, dtype=jnp.float32) / 6
    rng = np.random.default_rng(0)
    samples = boss.prepare_episode(q_static, rng)
    assert len(samples) == 4
    for s in samples:
        assert 0 <= s < 6


def test_sharp_q_static_samples_only_supported(aif: AIFPlanner) -> None:
    boss = BOSSPlanner(aif, n_samples=10)
    q_static = jnp.zeros(6, dtype=jnp.float32).at[3].set(1.0)
    rng = np.random.default_rng(0)
    samples = boss.prepare_episode(q_static, rng)
    assert all(s == 3 for s in samples)


def test_plan_raises_before_prepare(aif: AIFPlanner) -> None:
    boss = BOSSPlanner(aif, n_samples=2)
    env = DoorCodeEnv(K=3, probe_noise=0.0)
    T = jnp.asarray(env.get_transition_tensor(), dtype=jnp.float32)
    B_list = [jnp.asarray(B, dtype=jnp.float32) for B in env.get_observation_tensors()]
    goal = jnp.asarray(env.get_goal(), dtype=jnp.float32)
    q_state = jnp.zeros(env.n_states, dtype=jnp.float32).at[0].set(1.0)
    q_static = jnp.ones(env.n_static, dtype=jnp.float32) / env.n_static

    with pytest.raises(RuntimeError):
        boss.plan(q_state, q_static, T, B_list, goal, 3,
                  theta_mask=env.get_modality_registry().theta_dependent_mask)


def test_plan_returns_normalized_distribution(aif: AIFPlanner) -> None:
    boss = BOSSPlanner(aif, n_samples=3)
    env = DoorCodeEnv(K=3, probe_noise=0.0)
    T = jnp.asarray(env.get_transition_tensor(), dtype=jnp.float32)
    B_list = [jnp.asarray(B, dtype=jnp.float32) for B in env.get_observation_tensors()]
    goal = jnp.asarray(env.get_goal(), dtype=jnp.float32)
    q_state = jnp.zeros(env.n_states, dtype=jnp.float32).at[0].set(1.0)
    q_static = jnp.ones(env.n_static, dtype=jnp.float32) / env.n_static

    rng = np.random.default_rng(0)
    boss.prepare_episode(q_static, rng)
    dist = np.asarray(boss.plan(
        q_state, q_static, T, B_list, goal, 3,
        theta_mask=env.get_modality_registry().theta_dependent_mask,
    ))
    assert dist.shape == (env.n_actions,)
    np.testing.assert_allclose(dist.sum(), 1.0, atol=1e-5)
    assert (dist >= 0).all()


def test_n_samples_1_matches_psrl_when_seeded(aif: AIFPlanner) -> None:
    """With n_samples=1 BOSS reduces to PSRL: same sampled theta -> same plan."""
    from learningpomdp.planning.psrl_planner import PSRLPlanner

    env = DoorCodeEnv(K=3, probe_noise=0.0)
    T = jnp.asarray(env.get_transition_tensor(), dtype=jnp.float32)
    B_list = [jnp.asarray(B, dtype=jnp.float32) for B in env.get_observation_tensors()]
    goal = jnp.asarray(env.get_goal(), dtype=jnp.float32)
    q_state = jnp.zeros(env.n_states, dtype=jnp.float32).at[0].set(1.0)
    q_static = jnp.ones(env.n_static, dtype=jnp.float32) / env.n_static
    theta_mask = env.get_modality_registry().theta_dependent_mask

    boss = BOSSPlanner(aif, n_samples=1)
    psrl = PSRLPlanner(aif)
    rng_b = np.random.default_rng(42)
    rng_p = np.random.default_rng(42)
    boss.prepare_episode(q_static, rng_b)
    psrl.prepare_episode(q_static, rng_p)
    # Same seed -> same sampled theta.
    assert boss.current_samples == [psrl.current_sample]

    boss_dist = np.asarray(
        boss.plan(q_state, q_static, T, B_list, goal, 3, theta_mask=theta_mask)
    )
    psrl_dist = np.asarray(
        psrl.plan(q_state, q_static, T, B_list, goal, 3, theta_mask=theta_mask)
    )
    np.testing.assert_allclose(boss_dist, psrl_dist, atol=1e-6)


def test_run_block_with_boss(aif: AIFPlanner) -> None:
    env = DoorCodeEnv(K=3, probe_noise=0.0)
    boss = BOSSPlanner(aif, n_samples=4)
    block = run_block(
        env, boss, theta_true=0, n_episodes=4,
        horizon=3, max_steps=4, deterministic=True, seed=0,
    )
    assert len(block.episodes) == 4


def test_run_outer_loop_with_boss(aif: AIFPlanner) -> None:
    boss = BOSSPlanner(aif, n_samples=4)
    result = run_outer_loop(
        env_kwargs=dict(K=3, probe_noise=0.0),
        planner=boss, n_seeds=3, n_episodes=4,
        horizon=3, max_steps=4, deterministic=True, seed=0,
        show_progress=False,
    )
    assert result.success.shape == (3, 4)
