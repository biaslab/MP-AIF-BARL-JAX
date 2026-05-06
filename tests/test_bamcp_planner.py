"""Tests for BAMCPPlanner (and its literal-POMCP ablation flag)."""

import jax.numpy as jnp
import numpy as np
import pytest

from learningpomdp.environments.door_code import DoorCodeEnv
from learningpomdp.experiment.door_code_runner import run_block, run_outer_loop
from learningpomdp.planning.bamcp_planner import BAMCPPlanner


def test_plan_returns_normalized_distribution() -> None:
    env = DoorCodeEnv(K=3, probe_noise=0.0)
    bamcp = BAMCPPlanner(n_simulations=32, depth=4, rollout_seed=0)
    T = jnp.asarray(env.get_transition_tensor(), dtype=jnp.float32)
    B_list = [jnp.asarray(B, dtype=jnp.float32) for B in env.get_observation_tensors()]
    goal = jnp.asarray(env.get_goal(), dtype=jnp.float32)
    q_state = jnp.zeros(env.n_states, dtype=jnp.float32).at[0].set(1.0)
    q_static = jnp.ones(env.n_static, dtype=jnp.float32) / env.n_static

    dist = np.asarray(bamcp.plan(
        q_state, q_static, T, B_list, goal, horizon=4,
        theta_mask=env.get_modality_registry().theta_dependent_mask,
    ))
    assert dist.shape == (env.n_actions,)
    np.testing.assert_allclose(dist.sum(), 1.0, atol=1e-5)
    assert (dist >= 0).all()


def test_plan_with_sharp_theta_picks_correct_door_K3() -> None:
    """When q(theta) is sharp, BAMCP's tree search should converge to
    OPEN_DOOR_pi(0) given enough simulations."""
    env = DoorCodeEnv(K=3, probe_noise=0.0, lock_length=1)
    bamcp = BAMCPPlanner(n_simulations=512, depth=4, rollout_seed=0)
    T = jnp.asarray(env.get_transition_tensor(), dtype=jnp.float32)
    B_list = [jnp.asarray(B, dtype=jnp.float32) for B in env.get_observation_tensors()]
    goal = jnp.asarray(env.get_goal(), dtype=jnp.float32)
    theta_mask = env.get_modality_registry().theta_dependent_mask

    # Test for two different sharp thetas.
    for theta_idx in [0, 4]:
        perm = env.theta_permutation if env.theta == theta_idx else None
        env.reset(theta=theta_idx)
        correct = env.correct_door
        q_state = jnp.zeros(env.n_states, dtype=jnp.float32).at[env._START].set(1.0)
        q_static = jnp.zeros(env.n_static, dtype=jnp.float32).at[theta_idx].set(1.0)
        dist = np.asarray(bamcp.plan(
            q_state, q_static, T, B_list, goal, horizon=4, theta_mask=theta_mask,
        ))
        # The argmax should be OPEN_DOOR_correct = M + correct_door.
        best_action = int(dist.argmax())
        assert best_action == env.M + correct, (
            f"theta={theta_idx}: expected OPEN_DOOR_{correct} "
            f"(action {env.M + correct}), got {best_action}; dist={dist}"
        )


def test_run_block_with_bamcp() -> None:
    env = DoorCodeEnv(K=3, probe_noise=0.0)
    bamcp = BAMCPPlanner(n_simulations=64, depth=4, rollout_seed=0)
    block = run_block(
        env, bamcp, theta_true=0, n_episodes=4,
        horizon=4, max_steps=4, deterministic=True, seed=0,
    )
    assert len(block.episodes) == 4


def test_run_outer_loop_with_bamcp() -> None:
    bamcp = BAMCPPlanner(n_simulations=64, depth=4, rollout_seed=0)
    result = run_outer_loop(
        env_kwargs=dict(K=3, probe_noise=0.0),
        planner=bamcp, n_seeds=2, n_episodes=3,
        horizon=4, max_steps=4, deterministic=True, seed=0,
        show_progress=False,
    )
    assert result.success.shape == (2, 3)


def test_resample_flag_changes_behaviour_under_diffuse_prior() -> None:
    """Literal-POMCP (resample_theta_per_sim=False) and BAMCP
    (=True) must produce measurably different visit-count distributions
    under a diffuse prior with non-trivial probe noise — otherwise the
    flag is a no-op. With seed-matched RNGs the per-sim resample draws
    K!*n_simulations theta values, while the literal variant draws 1
    plus per-step probe outcomes; the resulting trees diverge.
    """
    env = DoorCodeEnv(K=3, probe_noise=0.2)
    T = jnp.asarray(env.get_transition_tensor(), dtype=jnp.float32)
    B_list = [jnp.asarray(B, dtype=jnp.float32) for B in env.get_observation_tensors()]
    goal = jnp.asarray(env.get_goal(), dtype=jnp.float32)
    theta_mask = env.get_modality_registry().theta_dependent_mask
    q_state = jnp.zeros(env.n_states, dtype=jnp.float32).at[env._START].set(1.0)
    q_static = jnp.ones(env.n_static, dtype=jnp.float32) / env.n_static

    bamcp = BAMCPPlanner(
        n_simulations=128, depth=4, rollout_seed=0,
        resample_theta_per_sim=True,
    )
    literal = BAMCPPlanner(
        n_simulations=128, depth=4, rollout_seed=0,
        resample_theta_per_sim=False,
    )

    bamcp_dist = np.asarray(bamcp.plan(
        q_state, q_static, T, B_list, goal, horizon=4, theta_mask=theta_mask,
    ))
    literal_dist = np.asarray(literal.plan(
        q_state, q_static, T, B_list, goal, horizon=4, theta_mask=theta_mask,
    ))
    # Different sampling regimes -> different action visit distributions.
    assert not np.allclose(bamcp_dist, literal_dist, atol=1e-3), (
        f"resample flag had no effect: bamcp={bamcp_dist}, "
        f"literal={literal_dist}"
    )
