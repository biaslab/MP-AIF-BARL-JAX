"""M2 gate: single-episode AIF planning on the door-code env.

The AIF planner already factorizes x and theta via the 4D tensor
convention; no augmented-state utilities are needed. These tests check
the behavioral gate from M2 of door_code_system_id.md:

- With q(theta) sharp on the true theta, AIF opens the correct door
  directly (no probe).
- With q(theta) uniform, AIF visits a probe before opening any door.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from learningpomdp.environments.door_code import (
    DoorCodeEnv,
    enumerate_permutations,
    state_indices,
)
from learningpomdp.planning.aif_planner import AIFPlanner


def _planner_inputs(env: DoorCodeEnv):
    T = jnp.asarray(env.get_transition_tensor(), dtype=jnp.float32)
    B_list = [jnp.asarray(B_c, dtype=jnp.float32) for B_c in env.get_observation_tensors()]
    goal = jnp.asarray(env.get_goal(), dtype=jnp.float32)
    theta_mask = env.get_modality_registry().theta_dependent_mask
    return T, B_list, goal, theta_mask


def _q_state_at_start(env: DoorCodeEnv) -> jnp.ndarray:
    layout = state_indices(env.K)
    q_state = jnp.zeros(env.n_states, dtype=jnp.float32).at[layout["START"]].set(1.0)
    return q_state


@pytest.mark.parametrize("K", [3])
def test_aif_picks_correct_door_under_sharp_prior(K: int) -> None:
    """If q(theta) is concentrated on the true theta, AIF should open the
    correct door from START — no probing needed."""
    env = DoorCodeEnv(K=K)
    T, B_list, goal, theta_mask = _planner_inputs(env)
    planner = AIFPlanner()
    horizon = 3

    perms = enumerate_permutations(K)

    for theta_idx in range(env.n_static):
        correct_door = perms[theta_idx][0]
        correct_action = K + correct_door

        q_state = _q_state_at_start(env)
        q_static = jnp.zeros(env.n_static, dtype=jnp.float32).at[theta_idx].set(1.0)

        action_dist = planner.plan(
            q_state, q_static, T, B_list, goal, horizon, theta_mask=theta_mask
        )
        action_dist = np.asarray(action_dist)

        best = int(action_dist.argmax())
        assert best == correct_action, (
            f"theta={theta_idx} (perm={perms[theta_idx]}): expected "
            f"OPEN_DOOR_{correct_door} (action {correct_action}), "
            f"got action {best}; dist={action_dist}"
        )


@pytest.mark.parametrize("K", [3])
def test_aif_prefers_probe_under_uniform_prior(K: int) -> None:
    """With uniform q(theta), AIF should put more mass on probe actions
    than door actions — committing to any door is 1/K-success, but probing
    first lets the agent commit deterministically afterward."""
    env = DoorCodeEnv(K=K)
    T, B_list, goal, theta_mask = _planner_inputs(env)
    planner = AIFPlanner()
    horizon = 3

    q_state = _q_state_at_start(env)
    q_static = jnp.ones(env.n_static, dtype=jnp.float32) / env.n_static

    action_dist = planner.plan(
        q_state, q_static, T, B_list, goal, horizon, theta_mask=theta_mask
    )
    action_dist = np.asarray(action_dist)

    probe_mass = action_dist[:K].sum()
    door_mass = action_dist[K:].sum()

    assert probe_mass > door_mass, (
        f"Expected probe_mass > door_mass under uniform q(theta); "
        f"got probe_mass={probe_mass:.4f}, door_mass={door_mass:.4f}, "
        f"dist={action_dist}"
    )

    # Stronger: the argmax action is a probe (0..K-1)
    best = int(action_dist.argmax())
    assert best < K, (
        f"Expected argmax action to be a probe (< {K}); got {best}; "
        f"dist={action_dist}"
    )


def test_aif_action_dist_is_normalized_K3() -> None:
    """Sanity: planner output is a valid probability distribution."""
    env = DoorCodeEnv(K=3)
    T, B_list, goal, theta_mask = _planner_inputs(env)
    planner = AIFPlanner()

    q_state = _q_state_at_start(env)
    q_static = jnp.ones(env.n_static, dtype=jnp.float32) / env.n_static
    action_dist = planner.plan(q_state, q_static, T, B_list, goal, 3, theta_mask=theta_mask)
    action_dist = np.asarray(action_dist)

    assert action_dist.shape == (env.n_actions,)
    np.testing.assert_allclose(action_dist.sum(), 1.0, atol=1e-5)
    assert (action_dist >= 0).all()
