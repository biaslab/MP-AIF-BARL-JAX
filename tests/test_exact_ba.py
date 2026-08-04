"""Tests for the exact Bayes-adaptive expectimax reference."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from learningpomdp.environments.door_code import DoorCodeEnv
from learningpomdp.experiment.door_code_runner import run_outer_loop
from learningpomdp.factors import FactorSpec, ThetaSpec
from learningpomdp.planning.exact_ba import (
    ExactBAPlanner,
    NodeCapExceeded,
    solve_exact,
)


# --- Fixtures / builders ----------------------------------------------------


def _uninformative_kwargs(n_states: int, n_actions: int, n_theta: int) -> dict:
    """Single-state-observation model: T self-loops, one flat θ component."""
    T = np.zeros((n_states, n_states, n_actions))
    T[0, 0, :] = 1.0
    return dict(
        T=jnp.asarray(T, dtype=jnp.float32),
        B_list=[jnp.asarray(np.eye(n_states), dtype=jnp.float32)],
        theta_spec=ThetaSpec(component_sizes=(n_theta,)),
        t_factor_spec=FactorSpec(theta_components=()),
        b_factor_specs=(FactorSpec(theta_components=()),),
    )


def _mdp_kwargs(T_sa: np.ndarray) -> dict:
    """Fully observed MDP: identity observation channel, singleton θ."""
    n_states = T_sa.shape[0]
    return dict(
        T=jnp.asarray(T_sa, dtype=jnp.float32),
        B_list=[jnp.asarray(np.eye(n_states), dtype=jnp.float32)],
        theta_spec=ThetaSpec(component_sizes=(1,)),
        t_factor_spec=FactorSpec(theta_components=()),
        b_factor_specs=(FactorSpec(theta_components=()),),
    )


def _door_code_reward_table(env: DoorCodeEnv) -> np.ndarray:
    arrival = np.zeros(env.n_states)
    arrival[env.success_state_index] = 1.0
    arrival[env.failure_state_index] = -1.0
    table = np.einsum("nsta,n->sat", env.get_transition_tensor(), arrival)
    table[env.success_state_index] = 0.0
    table[env.failure_state_index] = 0.0
    return table


def _door_code_setup(K: int = 3, lock_length: int = 1, probe_noise: float = 0.2):
    env = DoorCodeEnv(K=K, lock_length=lock_length, probe_noise=probe_noise)
    kwargs = dict(
        T=jnp.asarray(env.get_transition_tensor(), dtype=jnp.float32),
        B_list=[
            jnp.asarray(B_c, dtype=jnp.float32)
            for B_c in env.get_observation_tensors()
        ],
        theta_spec=env.theta_spec,
        t_factor_spec=env.t_factor_spec,
        b_factor_specs=env.b_factor_specs,
        reward_table=_door_code_reward_table(env),
        terminal_states=(env.success_state_index, env.failure_state_index),
    )
    q_state = jnp.zeros(env.n_states, dtype=jnp.float32).at[
        env.start_state_index
    ].set(1.0)
    q_static = jnp.ones(env.n_static, dtype=jnp.float32) / env.n_static
    return env, kwargs, q_state, q_static


# --- 1-step values against hand computation ---------------------------------


def test_one_step_value_matches_hand_computation():
    """Single-state Tiger decision: LISTEN 0, OPEN 0.5·10 + 0.5·(-100)."""
    kwargs = _uninformative_kwargs(n_states=1, n_actions=2, n_theta=2)
    reward_table = np.zeros((1, 2, 2))
    reward_table[0, 1, 0] = -100.0  # OPEN a tiger door
    reward_table[0, 1, 1] = 10.0    # OPEN a safe door

    solution = solve_exact(
        jnp.ones(1, dtype=jnp.float32),
        jnp.ones(2, dtype=jnp.float32) / 2.0,
        remaining=1,
        reward_table=reward_table,
        **kwargs,
    )

    assert solution.n_nodes == 1
    np.testing.assert_allclose(solution.action_values, [0.0, -45.0], atol=1e-6)
    assert solution.value == pytest.approx(0.0, abs=1e-6)


def test_one_step_door_code_value_matches_hand_computation():
    """From START under a uniform permutation prior, a blind OPEN on K=3
    is right for 2 of 6 permutations: 1/3 · (+1) + 2/3 · (-1) = -1/3.
    Probing is free, so the 1-step optimum is 0."""
    env, kwargs, q_state, q_static = _door_code_setup(K=3, lock_length=1)

    solution = solve_exact(q_state, q_static, remaining=1, **kwargs)

    values = solution.action_values
    np.testing.assert_allclose(values[: env.M], 0.0, atol=1e-6)
    np.testing.assert_allclose(values[env.M:], -1.0 / 3.0, atol=1e-6)
    assert solution.value == pytest.approx(0.0, abs=1e-6)


# --- Fully observed instance against plain value iteration ------------------


def test_fully_observed_matches_value_iteration():
    """With an identity observation channel and a singleton θ the problem is
    an MDP, so the expectimax must reproduce backward induction exactly."""
    n_states, n_actions = 3, 2
    rng = np.random.default_rng(7)
    T_sa = rng.random((n_states, n_states, n_actions))
    T_sa /= T_sa.sum(axis=0, keepdims=True)
    reward = rng.normal(size=(n_states, n_actions))

    kwargs = _mdp_kwargs(T_sa)
    reward_table = reward.reshape(n_states, n_actions, 1)

    values = np.zeros(n_states)
    for horizon in range(1, 5):
        q_values = reward + np.einsum("nsa,n->sa", T_sa, values)
        values = q_values.max(axis=1)
        for state in range(n_states):
            q_state = jnp.zeros(n_states, dtype=jnp.float32).at[state].set(1.0)
            solution = solve_exact(
                q_state,
                jnp.ones(1, dtype=jnp.float32),
                remaining=horizon,
                reward_table=reward_table,
                **kwargs,
            )
            assert solution.value == pytest.approx(values[state], abs=1e-4), (
                f"horizon={horizon} state={state}"
            )
            np.testing.assert_allclose(
                solution.action_values, q_values[state], atol=1e-4,
            )


# --- Memoization is value-preserving ---------------------------------------


def test_memoized_matches_uncached_recursion():
    """The belief-keyed memo must only collapse nodes, never change values."""
    _env, kwargs, q_state, q_static = _door_code_setup(K=3, lock_length=1)

    cached = solve_exact(q_state, q_static, remaining=3, memoize=True, **kwargs)
    uncached = solve_exact(q_state, q_static, remaining=3, memoize=False, **kwargs)

    assert cached.value == pytest.approx(uncached.value, abs=1e-9)
    np.testing.assert_allclose(
        cached.action_values, uncached.action_values, atol=1e-9,
    )
    # The collapse is the whole point: order-permuted probe histories share a
    # posterior, so the cached recursion must expand strictly fewer nodes.
    assert cached.n_nodes < uncached.n_nodes


# --- Cost guard -------------------------------------------------------------


def test_node_cap_raises_with_the_count():
    _env, kwargs, q_state, q_static = _door_code_setup(K=3, lock_length=1)

    with pytest.raises(NodeCapExceeded) as excinfo:
        solve_exact(q_state, q_static, remaining=4, max_nodes=5, **kwargs)

    message = str(excinfo.value)
    assert "expanded 6 nodes" in message
    assert "max_nodes=5" in message


# --- Planner protocol / runner integration ---------------------------------


def test_planner_returns_onehot_at_an_optimal_action():
    env, kwargs, q_state, q_static = _door_code_setup(K=3, lock_length=2)
    planner = ExactBAPlanner(
        reward_table=kwargs["reward_table"],
        terminal_states=kwargs["terminal_states"],
    )

    dist = planner.plan(
        q_state, q_static, kwargs["T"], kwargs["B_list"], env.get_goal(),
        horizon=3,
        theta_spec=kwargs["theta_spec"],
        t_factor_spec=kwargs["t_factor_spec"],
        b_factor_specs=kwargs["b_factor_specs"],
    )

    dist = np.asarray(dist)
    assert dist.shape == (env.n_actions,)
    assert dist.sum() == pytest.approx(1.0)
    values = planner.last_action_values
    assert values[int(dist.argmax())] == pytest.approx(values.max())
    assert planner.max_nodes_expanded > 0


def test_reward_table_is_required():
    env, kwargs, q_state, q_static = _door_code_setup(K=3, lock_length=1)
    planner = ExactBAPlanner()

    with pytest.raises(ValueError, match="env reward table"):
        planner.plan(
            q_state, q_static, kwargs["T"], kwargs["B_list"], env.get_goal(),
            horizon=2,
            theta_spec=kwargs["theta_spec"],
            t_factor_spec=kwargs["t_factor_spec"],
            b_factor_specs=kwargs["b_factor_specs"],
        )


def test_drives_the_factored_tiger_runner():
    """The Factored Tiger runner supplies the reward table through plan()
    and filters kwargs by the planner's declared signature, so plan() must
    declare `reward_table` to receive one at all."""
    from learningpomdp.experiment.factored_tiger_runner import (
        run_outer_loop as run_tiger,
    )

    planner = ExactBAPlanner()
    result = run_tiger(
        env_kwargs=dict(K=2, listen_accuracy=0.85, max_steps=4),
        planner=planner,
        n_seeds=2,
        n_episodes=2,
        horizon=4,
        max_steps=4,
        deterministic=True,
        seed=0,
        clip_horizon=True,
        show_progress=False,
        workers=1,
    )

    assert result.cumulative_reward.shape == (2, 2)
    assert planner.n_plan_calls > 0
    # Never opens a tiger door: at a uniform θ_k the exact value of OPEN is
    # 0.5 * 10 - 0.5 * 100 < 0, so the optimum listens until confident.
    assert result.n_tiger_opens.sum() == 0


def test_within_episode_decisions_are_memo_hits():
    """After the first decision of an episode the whole reachable tree is
    already expanded, so every later decision must add zero nodes. This only
    holds if the runner's belief is bit-for-bit a node of that tree — it is
    the shared-filter protocol, asserted."""
    max_steps = 4
    env_kwargs = dict(K=3, lock_length=2, probe_noise=0.2)
    env = DoorCodeEnv(**env_kwargs)
    per_episode: list[list[int]] = []

    class _Tracked(ExactBAPlanner):
        def prepare_episode(self, q_static, rng):
            per_episode.append([])
            super().prepare_episode(q_static, rng)

        def plan(self, *args, **kwargs):
            out = super().plan(*args, **kwargs)
            per_episode[-1].append(self._solver.n_nodes)
            return out

    planner = _Tracked(
        reward_table=_door_code_reward_table(env),
        terminal_states=(env.success_state_index, env.failure_state_index),
    )
    run_outer_loop(
        env_kwargs=env_kwargs,
        planner=planner,
        n_seeds=1,
        n_episodes=2,
        horizon=max_steps,
        max_steps=max_steps,
        deterministic=True,
        seed=0,
        learn_on_failure=False,
        clip_horizon=True,
        show_progress=False,
    )

    assert len(per_episode) == 2
    for counts in per_episode:
        assert len(counts) >= 2, f"episode too short to test: {counts}"
        # The running total is monotone, so any growth after the first
        # decision is a memo miss.
        assert set(counts) == {counts[0]}, f"memo missed mid-episode: {counts}"


def test_drives_the_door_code_runner():
    """The reference must be a drop-in for the shared-filter runner: with
    clip_horizon and horizon == max_steps, `horizon` is the remaining
    budget, which is what the solver consumes."""
    max_steps = 4
    env_kwargs = dict(K=3, lock_length=2, probe_noise=0.2)
    env = DoorCodeEnv(**env_kwargs)
    planner = ExactBAPlanner(
        reward_table=_door_code_reward_table(env),
        terminal_states=(env.success_state_index, env.failure_state_index),
    )

    result = run_outer_loop(
        env_kwargs=env_kwargs,
        planner=planner,
        n_seeds=2,
        n_episodes=2,
        horizon=max_steps,
        max_steps=max_steps,
        deterministic=True,
        seed=0,
        learn_on_failure=False,
        clip_horizon=True,
        show_progress=False,
    )

    assert result.cumulative_reward.shape == (2, 2)
    assert planner.n_plan_calls > 0
    assert planner.max_nodes_expanded > 0
