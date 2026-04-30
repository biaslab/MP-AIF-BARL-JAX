"""Tests for the door-code POMDP environment (M1 of door_code_system_id.md).

Coverage:
- Tensor shapes and normalization
- Permutation enumeration
- Theta persistence across an episode
- Probe channel reveals pi_theta(i) at PROBE_i, neutral elsewhere
- Outcome channel reports SUCCESS/FAILURE at terminal states
- Opening pi_theta(0) yields SUCCESS; any other door yields FAILURE
- Terminal states are absorbing
- Modality registry has the expected (position, probe, outcome) layout
- Environment protocol conformance
"""

import itertools
import math

import numpy as np
import pytest

from learningpomdp.environments.base import Environment
from learningpomdp.environments.door_code import (
    DoorCodeEnv,
    OUTCOME_FAILURE,
    OUTCOME_NEUTRAL,
    OUTCOME_SUCCESS,
    action_indices,
    create_goal,
    create_modality_registry,
    create_observation_tensors,
    create_transition_tensor,
    enumerate_permutations,
    n_actions_for_K,
    n_states_for_K,
    n_static_for_K,
    state_indices,
)


# ---------- Static helpers ----------

@pytest.mark.parametrize("K", [2, 3, 4, 5])
def test_n_static_is_factorial(K: int) -> None:
    assert n_static_for_K(K) == math.factorial(K)


@pytest.mark.parametrize("K", [2, 3, 4])
def test_enumerate_permutations(K: int) -> None:
    perms = enumerate_permutations(K)
    assert len(perms) == math.factorial(K)
    assert set(perms) == set(itertools.permutations(range(K)))
    # Distinct
    assert len(set(perms)) == len(perms)


@pytest.mark.parametrize("K", [3, 4])
def test_layout_indices_distinct(K: int) -> None:
    layout = state_indices(K)
    assert len(layout) == K + 3
    assert len(set(layout.values())) == len(layout)
    assert layout["START"] == 0
    assert layout["SUCCESS"] == K + 1
    assert layout["FAILURE"] == K + 2
    for i in range(K):
        assert layout[f"PROBE_{i}"] == 1 + i


@pytest.mark.parametrize("K", [3, 4])
def test_action_indices(K: int) -> None:
    actions = action_indices(K)
    assert len(actions) == 2 * K
    for i in range(K):
        assert actions[f"VISIT_PROBE_{i}"] == i
        assert actions[f"OPEN_DOOR_{i}"] == K + i


# ---------- Tensor shapes & normalization ----------

@pytest.mark.parametrize("K", [3, 4])
def test_tensor_shapes(K: int) -> None:
    n_states = n_states_for_K(K)
    n_actions = n_actions_for_K(K)
    n_static = n_static_for_K(K)

    T = create_transition_tensor(K)
    assert T.shape == (n_states, n_states, n_static, n_actions)

    B_list = create_observation_tensors(K)
    assert len(B_list) == 3
    B_pos, B_probe, B_outcome = B_list
    assert B_pos.shape == (n_states, n_states)
    assert B_probe.shape == (K + 1, n_states, n_static)
    assert B_outcome.shape == (3, n_states)

    goal = create_goal(K)
    assert goal.shape == (n_states, n_static)


@pytest.mark.parametrize("K", [3, 4])
def test_T_normalized(K: int) -> None:
    T = create_transition_tensor(K)
    sums = T.sum(axis=0)  # (n_states_old, n_static, n_actions)
    np.testing.assert_allclose(sums, 1.0, atol=1e-8)


@pytest.mark.parametrize("K", [3, 4])
def test_B_normalized(K: int) -> None:
    B_pos, B_probe, B_outcome = create_observation_tensors(K)
    np.testing.assert_allclose(B_pos.sum(axis=0), 1.0, atol=1e-8)
    np.testing.assert_allclose(B_probe.sum(axis=0), 1.0, atol=1e-8)
    np.testing.assert_allclose(B_outcome.sum(axis=0), 1.0, atol=1e-8)


@pytest.mark.parametrize("K", [3, 4])
def test_goal_normalized_per_theta(K: int) -> None:
    goal = create_goal(K)
    np.testing.assert_allclose(goal.sum(axis=0), 1.0, atol=1e-8)


@pytest.mark.parametrize("K", [3, 4])
def test_goal_prefers_success(K: int) -> None:
    goal = create_goal(K)
    layout = state_indices(K)
    SUCCESS = layout["SUCCESS"]
    FAILURE = layout["FAILURE"]
    for theta_idx in range(n_static_for_K(K)):
        assert goal[SUCCESS, theta_idx] > goal[FAILURE, theta_idx]
        for s in range(n_states_for_K(K)):
            if s != SUCCESS:
                assert goal[SUCCESS, theta_idx] >= goal[s, theta_idx]


# ---------- Env API & rollout dynamics ----------

def test_reset_starts_at_start_state() -> None:
    env = DoorCodeEnv(K=3)
    result = env.reset(seed=0)
    assert env.agent_state == state_indices(3)["START"]
    assert not result.terminated
    assert result.reward == 0.0


def test_reset_pins_theta() -> None:
    env = DoorCodeEnv(K=3)
    for theta_idx in range(env.n_static):
        env.reset(seed=0, theta=theta_idx)
        assert env.theta == theta_idx
        assert env.theta_permutation == enumerate_permutations(3)[theta_idx]


def test_reset_random_theta_in_range() -> None:
    env = DoorCodeEnv(K=3)
    seen = set()
    for seed in range(50):
        env.reset(seed=seed)
        seen.add(env.theta)
        assert 0 <= env.theta < env.n_static
    # 50 draws over 6 thetas should hit at least 2 distinct values.
    assert len(seen) >= 2


def test_invalid_theta_rejected() -> None:
    env = DoorCodeEnv(K=3)
    with pytest.raises(ValueError):
        env.reset(theta=-1)
    with pytest.raises(ValueError):
        env.reset(theta=env.n_static)


def test_invalid_action_rejected() -> None:
    env = DoorCodeEnv(K=3)
    env.reset(seed=0, theta=0)
    with pytest.raises(ValueError):
        env.step(-1)
    with pytest.raises(ValueError):
        env.step(env.n_actions)


def test_K_too_small_rejected() -> None:
    with pytest.raises(ValueError):
        DoorCodeEnv(K=1)


def test_visit_probe_is_theta_independent() -> None:
    """VISIT_PROBE_i deterministically goes to PROBE_i for every theta."""
    K = 3
    env = DoorCodeEnv(K=K)
    layout = state_indices(K)
    for theta_idx in range(env.n_static):
        for probe_idx in range(K):
            env.reset(seed=0, theta=theta_idx)
            env.step(probe_idx)
            assert env.agent_state == layout[f"PROBE_{probe_idx}"]


def test_theta_persists_across_steps() -> None:
    env = DoorCodeEnv(K=3)
    env.reset(seed=42, theta=3)
    initial_theta = env.theta
    initial_perm = env.theta_permutation
    for _ in range(5):
        env.step(0)
        assert env.theta == initial_theta
        assert env.theta_permutation == initial_perm


# ---------- Probe channel ----------

def test_probe_reveals_correct_symbol_for_all_K3() -> None:
    """At PROBE_i, probe channel emits pi_theta(i) for every theta and i."""
    K = 3
    env = DoorCodeEnv(K=K)
    for theta_idx in range(env.n_static):
        for probe_idx in range(K):
            env.reset(seed=0, theta=theta_idx)
            result = env.step(probe_idx)  # VISIT_PROBE_{probe_idx}
            probe_obs = result.obs_per_channel["probe"]
            expected = env.theta_permutation[probe_idx]
            assert int(probe_obs.argmax()) == expected, (
                f"K={K}, theta={theta_idx}, probe={probe_idx}: "
                f"expected pi({probe_idx})={expected}, "
                f"got {int(probe_obs.argmax())}"
            )


def test_probe_neutral_at_start() -> None:
    K = 3
    env = DoorCodeEnv(K=K)
    result = env.reset(seed=0, theta=0)
    probe_obs = result.obs_per_channel["probe"]
    assert int(probe_obs.argmax()) == K  # neutral index


def test_probe_neutral_after_terminal() -> None:
    K = 3
    env = DoorCodeEnv(K=K)
    env.reset(seed=0, theta=0)
    correct = env.correct_door
    result = env.step(K + correct)
    probe_obs = result.obs_per_channel["probe"]
    assert int(probe_obs.argmax()) == K  # neutral


# ---------- Outcome channel ----------

def test_outcome_neutral_at_non_terminal() -> None:
    K = 3
    env = DoorCodeEnv(K=K)
    result = env.reset(seed=0, theta=0)
    assert int(result.obs_per_channel["outcome"].argmax()) == OUTCOME_NEUTRAL
    result = env.step(0)  # VISIT_PROBE_0
    assert int(result.obs_per_channel["outcome"].argmax()) == OUTCOME_NEUTRAL


def test_correct_door_yields_success_for_all_theta() -> None:
    """Opening pi_theta(0) goes to SUCCESS; any other door goes to FAILURE."""
    K = 3
    env = DoorCodeEnv(K=K)
    layout = state_indices(K)
    for theta_idx in range(env.n_static):
        env.reset(seed=0, theta=theta_idx)
        correct = env.correct_door
        for door in range(K):
            env.reset(seed=0, theta=theta_idx)
            result = env.step(K + door)
            assert result.terminated
            if door == correct:
                assert result.reward == 1.0
                assert env.agent_state == layout["SUCCESS"]
                assert int(result.obs_per_channel["outcome"].argmax()) == OUTCOME_SUCCESS
            else:
                assert result.reward == -1.0
                assert env.agent_state == layout["FAILURE"]
                assert int(result.obs_per_channel["outcome"].argmax()) == OUTCOME_FAILURE


def test_door_action_works_from_probe_state_too() -> None:
    """OPEN_DOOR_i is valid from PROBE_j as well as from START."""
    K = 3
    env = DoorCodeEnv(K=K)
    env.reset(seed=0, theta=0)
    env.step(0)  # VISIT_PROBE_0
    correct = env.correct_door
    result = env.step(K + correct)
    assert result.terminated
    assert result.reward == 1.0


# ---------- Terminal absorbing ----------

def test_terminal_states_absorbing() -> None:
    K = 3
    env = DoorCodeEnv(K=K)
    env.reset(seed=0, theta=0)
    correct = env.correct_door
    env.step(K + correct)
    success_state = env.agent_state
    for a in range(env.n_actions):
        env.step(a)
        assert env.agent_state == success_state


# ---------- Modality registry ----------

def test_modality_registry_structure() -> None:
    K = 3
    registry = create_modality_registry(K)
    assert registry.n_channels == 3
    assert [m.name for m in registry.modalities] == ["position", "probe", "outcome"]
    assert registry.theta_dependent_mask == [False, True, False]
    assert registry.channel_sizes == [n_states_for_K(K), K + 1, 3]
    probe_modality = registry.get_modality_by_name("probe")
    expected_probe_states = frozenset(state_indices(K)[f"PROBE_{i}"] for i in range(K))
    assert probe_modality.informative_states == expected_probe_states


def test_observation_vector_layout_matches_registry() -> None:
    K = 3
    env = DoorCodeEnv(K=K)
    registry = env.get_modality_registry()
    result = env.reset(seed=0, theta=0)
    assert result.obs.shape == (registry.total_obs_dim,)
    # Reconstruct concatenation from per-channel obs
    expected = np.concatenate([
        result.obs_per_channel["position"],
        result.obs_per_channel["probe"],
        result.obs_per_channel["outcome"],
    ])
    np.testing.assert_array_equal(result.obs, expected)


# ---------- Protocol conformance ----------

def test_implements_environment_protocol() -> None:
    env = DoorCodeEnv(K=3)
    assert isinstance(env, Environment)


def test_attributes_match_K() -> None:
    env = DoorCodeEnv(K=4)
    assert env.n_states == 4 + 3
    assert env.n_actions == 2 * 4
    assert env.n_static == math.factorial(4)
