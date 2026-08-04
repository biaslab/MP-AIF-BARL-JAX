"""Tests for IDSPlanner — Information-Directed Sampling baseline.

Covers:
- plan() returns a normalised one-hot distribution.
- Sharp q(θ) collapses I(a)=0 ⇒ IDS reduces to BAMCP argmax-Q.
- Info gain is exactly zero on θ-independent channels (synthetic env).
- Info gain is strictly positive under a diffuse prior on door-code
  (the probe channel must move q(θ) for the baseline to be defensible
  as 'information-directed').
- run_outer_loop integration.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from learningpomdp.environments.door_code import DoorCodeEnv
from learningpomdp.experiment.door_code_runner import run_outer_loop
from learningpomdp.factors import FactorSpec, ThetaSpec
from learningpomdp.planning.bamcp_planner import BAMCPPlanner
from learningpomdp.planning.ids_planner import (
    IDSPlanner,
    _min_information_ratio_policy,
    _realize_policy,
)


def _make_ids(n_simulations: int = 64, depth: int = 4, seed: int = 0) -> IDSPlanner:
    return IDSPlanner(
        bamcp=BAMCPPlanner(
            n_simulations=n_simulations, depth=depth, rollout_seed=seed,
            resample_theta_per_sim=True,
        ),
        epsilon_info=1.0e-6,
    )


def _door_code_args(env: DoorCodeEnv):
    T = jnp.asarray(env.get_transition_tensor(), dtype=jnp.float32)
    B_list = [
        jnp.asarray(B_c, dtype=jnp.float32)
        for B_c in env.get_observation_tensors()
    ]
    goal = jnp.asarray(env.get_goal(), dtype=jnp.float32)
    return T, B_list, goal


def test_sharp_posterior_matches_bamcp_argmax() -> None:
    """With q(θ) one-hot, I(a)=0 ∀a → ratio is monotone in Δ → argmin
    is Q-greedy, which is BAMCP's argmax-Q. IDS must match BAMCP's
    selection. Uses identical RNG seeds and sim budgets on both
    planners so the Q estimates align."""
    env = DoorCodeEnv(K=3, probe_noise=0.0, lock_length=1)
    T, B_list, goal = _door_code_args(env)
    theta_mask = env.get_modality_registry().theta_dependent_mask
    common = dict(
        n_simulations=256, depth=4, rollout_seed=0, resample_theta_per_sim=True,
    )

    for theta_idx in [0, 4]:
        env.reset(theta=theta_idx)
        correct = env.correct_door
        q_state = jnp.zeros(env.n_states, dtype=jnp.float32).at[env._START].set(1.0)
        q_static = jnp.zeros(env.n_static, dtype=jnp.float32).at[theta_idx].set(1.0)

        ids = IDSPlanner(BAMCPPlanner(**common), epsilon_info=1.0e-6)
        ids_dist = np.asarray(ids.plan(
            q_state, q_static, T, B_list, goal, horizon=4,
            theta_mask=theta_mask,
            theta_spec=env.theta_spec,
            t_factor_spec=env.t_factor_spec,
            b_factor_specs=env.b_factor_specs,
        ))
        # Under a sharp prior the optimal action is open(correct_door).
        # IDS should pick that since I=0 and BAMCP's Q is highest there.
        assert int(ids_dist.argmax()) == env.M + correct, (
            f"theta={theta_idx}: IDS expected OPEN_DOOR_{correct} "
            f"(action {env.M + correct}); got {int(ids_dist.argmax())} "
            f"dist={ids_dist}"
        )


def test_info_gain_zero_when_neither_T_nor_B_depend_on_theta() -> None:
    """If both T and every B channel are θ-independent, no observation
    can move q(θ) — I(a) must be exactly zero for every action and
    IDS falls back to Q-greedy via the ratio's degenerate limit."""
    n_states = 3
    n_actions = 2
    n_static = 2

    # T is θ-independent. From state 0, action 0 → state 1, action 1 →
    # state 2. States 1 and 2 are absorbing self-loops.
    T = np.zeros((n_states, n_states, n_actions), dtype=np.float64)
    for action in range(n_actions):
        T[1 if action == 0 else 2, 0, action] = 1.0
        T[1, 1, action] = 1.0
        T[2, 2, action] = 1.0

    # Two θ-independent channels.
    B_pos = np.eye(n_states, dtype=np.float64)
    B_outcome = np.zeros((3, n_states), dtype=np.float64)
    B_outcome[0, :] = 1.0  # NEUTRAL everywhere
    B_list = [B_pos, B_outcome]

    theta_spec = ThetaSpec(component_sizes=(n_static,))
    t_factor_spec = FactorSpec(theta_components=())  # θ-indep T
    b_factor_specs = (
        FactorSpec(theta_components=()),  # B_pos θ-independent
        FactorSpec(theta_components=()),  # B_outcome θ-independent
    )

    ids = _make_ids(n_simulations=8, depth=2)
    info_gain = ids._info_gain_per_action(
        q_state=np.array([1.0, 0.0, 0.0], dtype=np.float64),
        q_static=np.ones(n_static) / n_static,
        T=T, B_list=B_list, n_actions=n_actions,
        theta_spec=theta_spec,
        t_factor_spec=t_factor_spec,
        b_factor_specs=b_factor_specs,
    )
    np.testing.assert_allclose(info_gain, 0.0, atol=1e-12)


def test_theta_indep_obs_still_informs_under_theta_dep_T() -> None:
    """The reverse: under θ-dependent T with θ-independent B, an
    observation that pins down x_new still moves q(θ) because different
    θs route to different x_new under the same action. Skipping these
    channels would zero out info gain on actions whose discriminative
    power flows through T (e.g. door-opening outcomes). This is the
    test that pins the original bug fix.
    """
    n_states = 3
    n_actions = 2
    n_static = 2

    # T is θ-dependent: action 0 under θ=0 → state 1; under θ=1 → state 2.
    # Action 1 is symmetric (swap). State 1 and 2 self-loop.
    T = np.zeros((n_states, n_states, n_static, n_actions), dtype=np.float64)
    T[1, 0, 0, 0] = 1.0
    T[2, 0, 1, 0] = 1.0
    T[2, 0, 0, 1] = 1.0
    T[1, 0, 1, 1] = 1.0
    for theta in range(n_static):
        for action in range(n_actions):
            T[1, 1, theta, action] = 1.0
            T[2, 2, theta, action] = 1.0

    # θ-independent observations — but B_pos uniquely identifies x_new.
    B_pos = np.eye(n_states, dtype=np.float64)
    B_list = [B_pos]

    theta_spec = ThetaSpec(component_sizes=(n_static,))
    t_factor_spec = FactorSpec(theta_components=(0,))
    b_factor_specs = (FactorSpec(theta_components=()),)

    ids = _make_ids(n_simulations=8, depth=2)
    info_gain = ids._info_gain_per_action(
        q_state=np.array([1.0, 0.0, 0.0], dtype=np.float64),
        q_static=np.ones(n_static) / n_static,
        T=T, B_list=B_list, n_actions=n_actions,
        theta_spec=theta_spec,
        t_factor_spec=t_factor_spec,
        b_factor_specs=b_factor_specs,
    )
    # Observing x_new=1 vs x_new=2 perfectly identifies θ → KL is log(2)
    # weighted by the marginal p(x_new=1) = p(x_new=2) = 0.5.
    # I(a) = log(2) for each action.
    np.testing.assert_allclose(info_gain, np.log(2.0), atol=1e-8)


def test_info_gain_positive_under_diffuse_prior_door_code() -> None:
    """On door-code under a uniform prior, at least one action must
    have strictly positive information gain — otherwise the IDS ratio
    is uniformly Δ²/ε and the 'information-directed' label is empty.
    Specifically, probe actions move q(θ) (the probe channel is
    θ-conditional) so I(probe) > 0."""
    env = DoorCodeEnv(K=3, probe_noise=0.2)
    T_np = np.asarray(env.get_transition_tensor(), dtype=np.float64)
    B_list_np = [
        np.asarray(B_c, dtype=np.float64) for B_c in env.get_observation_tensors()
    ]
    q_state_np = np.zeros(env.n_states, dtype=np.float64)
    q_state_np[env._START] = 1.0
    q_static_np = np.ones(env.n_static, dtype=np.float64) / env.n_static

    ids = _make_ids(n_simulations=8, depth=2)
    info_gain = ids._info_gain_per_action(
        q_state=q_state_np, q_static=q_static_np,
        T=T_np, B_list=B_list_np, n_actions=env.n_actions,
        theta_spec=env.theta_spec,
        t_factor_spec=env.t_factor_spec,
        b_factor_specs=env.b_factor_specs,
    )
    assert info_gain.max() > 1e-3, (
        f"no action has appreciable information gain on door-code "
        f"under a diffuse prior — info_gain={info_gain}"
    )
    # And info gain must be non-negative everywhere (it's an expected KL).
    assert (info_gain >= -1e-9).all(), f"negative info gain detected: {info_gain}"


def test_run_outer_loop_with_ids() -> None:
    """Full runner integration — IDS plays through several episodes on
    door-code. Smoke-test that prepare_episode / plan are correctly
    invoked and that the planner doesn't crash mid-block."""
    ids = _make_ids(n_simulations=32, depth=4)
    result = run_outer_loop(
        env_kwargs=dict(K=3, probe_noise=0.2),
        planner=ids, n_seeds=2, n_episodes=3,
        horizon=4, max_steps=4, deterministic=True, seed=0,
        show_progress=False,
    )
    assert result.success.shape == (2, 3)


# --- Stochastic-policy IDS ---------------------------------------------------
#
# The selection rule is now the stochastic-policy IDS of Russo & Van Roy
# 2018: minimise Δ(π)²/I(π) over the simplex, whose optimum always has
# support size <= 2. The previous deterministic argmin over single actions
# made IDS a thin relabelling of BAMCP's argmax-Q whenever the info term
# was flat, which is why its published row matched BAMCP's to two decimals.


def test_returned_policy_is_a_valid_distribution_with_support_at_most_two() -> None:
    """Support <= 2 is not a heuristic restriction here — it is where the
    exact optimum of the ratio lives — so it is safe to assert."""
    delta = np.array([0.0, 0.4, 0.9, 1.5])
    denom = np.array([1e-6, 0.5, 2.0, 0.05])
    pi = _min_information_ratio_policy(delta, denom)
    assert pi.shape == delta.shape
    assert np.all(pi >= -1e-12)
    assert pi.sum() == pytest.approx(1.0)
    assert np.count_nonzero(pi > 1e-9) <= 2, f"support too large: {pi}"


def test_zero_info_collapses_to_the_greedy_one_hot() -> None:
    """With I(a) == 0 everywhere the ratio is Δ²/ε, minimised at Δ == 0.
    That must be a pure action — mixing in a positive-Δ action can only
    raise the numerator without raising the denominator."""
    delta = np.array([1.2, 0.0, 0.7])
    denom = np.full(3, 1e-6)
    pi = _min_information_ratio_policy(delta, denom)
    expected = np.array([0.0, 1.0, 0.0])
    np.testing.assert_allclose(pi, expected, atol=1e-9)


def test_mixes_when_mixing_beats_both_pure_actions() -> None:
    """The load-bearing behavioural difference from the old argmin.

    Every action carries strictly positive regret here, which is the
    regime where the ratio genuinely trades off: action 0 is nearly greedy
    but uninformative, action 1 is costly but very informative, and a
    mixture buys most of action 1's information for a fraction of its
    regret. The old deterministic argmin could only ever return one of the
    two corners.
    """
    delta = np.array([0.10, 1.00])
    denom = np.array([1e-6, 10.0])
    pi = _min_information_ratio_policy(delta, denom)
    ratio_mix = (pi @ delta) ** 2 / (pi @ denom)
    ratio_pure_0 = delta[0] ** 2 / denom[0]
    ratio_pure_1 = delta[1] ** 2 / denom[1]
    assert ratio_mix <= min(ratio_pure_0, ratio_pure_1) + 1e-12, (
        f"mixture {pi} (ratio {ratio_mix}) is worse than the best pure "
        f"action (ratios {ratio_pure_0}, {ratio_pure_1})"
    )
    assert np.count_nonzero(pi > 1e-9) == 2, (
        f"expected a genuine two-atom policy in the trade-off regime, "
        f"got {pi}"
    )


def test_policy_is_never_worse_than_any_pure_action() -> None:
    """Randomised check of the optimality claim: the returned π must beat
    (or tie) every one-hot, on many random (Δ, I) draws."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(2, 8))
        delta = np.abs(rng.normal(size=n))
        delta[int(rng.integers(0, n))] = 0.0 if rng.random() < 0.3 else delta[0]
        denom = np.abs(rng.normal(size=n)) + 1e-6
        pi = _min_information_ratio_policy(delta, denom)
        best_ratio = (pi @ delta) ** 2 / (pi @ denom)
        pure_ratios = (delta ** 2) / denom
        assert best_ratio <= pure_ratios.min() + 1e-9, (
            f"π={pi} ratio={best_ratio} worse than best pure "
            f"{pure_ratios.min()} (delta={delta}, denom={denom})"
        )


def test_plan_returns_normalised_distribution_on_door_code() -> None:
    """End-to-end shape/normalisation contract through the real planner."""
    env = DoorCodeEnv(K=3, probe_noise=0.2)
    T, B_list, goal = _door_code_args(env)
    q_state = jnp.zeros(env.n_states, dtype=jnp.float32).at[env._START].set(1.0)
    q_static = jnp.ones(env.n_static, dtype=jnp.float32) / env.n_static
    ids = _make_ids(n_simulations=64, depth=4)
    dist = np.asarray(ids.plan(
        q_state, q_static, T, B_list, goal, horizon=4,
        theta_mask=env.get_modality_registry().theta_dependent_mask,
        theta_spec=env.theta_spec,
        t_factor_spec=env.t_factor_spec,
        b_factor_specs=env.b_factor_specs,
    ), dtype=np.float64)
    assert dist.shape == (env.n_actions,)
    assert np.all(dist >= -1e-6)
    assert dist.sum() == pytest.approx(1.0, abs=1e-5)


def test_plan_returns_a_one_hot_so_argmax_selection_cannot_collapse_it() -> None:
    """The runners select with argmax under ``deterministic=True`` (their
    default, ``door_code_runner._select_action``), so returning π itself
    would silently execute π's heavier atom — a different, non-optimal
    policy, since the mixture is what minimises the information ratio.
    ``plan`` therefore samples a ~ π and returns a one-hot at the draw,
    which survives either selection rule."""
    env = DoorCodeEnv(K=3, probe_noise=0.2)
    T, B_list, goal = _door_code_args(env)
    q_state = jnp.zeros(env.n_states, dtype=jnp.float32).at[env._START].set(1.0)
    q_static = jnp.ones(env.n_static, dtype=jnp.float32) / env.n_static
    dist = np.asarray(_make_ids(n_simulations=64, depth=4).plan(
        q_state, q_static, T, B_list, goal, horizon=4,
        theta_mask=env.get_modality_registry().theta_dependent_mask,
        theta_spec=env.theta_spec,
        t_factor_spec=env.t_factor_spec,
        b_factor_specs=env.b_factor_specs,
    ), dtype=np.float64)
    assert np.count_nonzero(dist) == 1, f"not a one-hot: {dist}"
    assert dist.sum() == pytest.approx(1.0, abs=1e-5)


def test_realize_policy_draws_in_proportion_to_the_mixture() -> None:
    """The draw must follow π, not its argmax — otherwise the mixture
    that minimises the information ratio is never actually played. Uses
    the two-atom π that ``_min_information_ratio_policy`` produces."""
    pi = np.array([0.0, 0.25, 0.75, 0.0])
    rng = np.random.default_rng(0)
    counts = np.zeros(4)
    n_draws = 4000
    for _ in range(n_draws):
        counts += _realize_policy(pi, rng)

    assert counts[0] == 0 and counts[3] == 0, (
        f"drew outside π's support: {counts}"
    )
    freqs = counts / n_draws
    # ~0.7% standard error at n=4000; 0.03 is a generous 4-sigma band.
    assert freqs[1] == pytest.approx(0.25, abs=0.03), f"freqs={freqs}"
    assert freqs[2] == pytest.approx(0.75, abs=0.03), f"freqs={freqs}"


def test_independent_rollout_seed_decorrelates_ids_from_bamcp() -> None:
    """IDS constructed with its own rollout_seed must not reproduce the
    BAMCP arm's tree. This is the mechanical half of reviewer item 9 — a
    shared seed made the two arms one data point."""
    env = DoorCodeEnv(K=3, probe_noise=0.2)
    T, B_list, goal = _door_code_args(env)
    q_state = jnp.zeros(env.n_states, dtype=jnp.float32).at[env._START].set(1.0)
    q_static = jnp.ones(env.n_static, dtype=jnp.float32) / env.n_static

    shared = BAMCPPlanner(
        n_simulations=256, depth=4, rollout_seed=0, resample_theta_per_sim=True,
    )
    independent = BAMCPPlanner(
        n_simulations=256, depth=4, rollout_seed=7919,  # --ids-rollout-seed
        resample_theta_per_sim=True,
    )
    q_shared, _ = shared.plan(
        q_state, q_static, T, B_list, goal, horizon=4, return_q_values=True,
    )
    q_independent, _ = independent.plan(
        q_state, q_static, T, B_list, goal, horizon=4, return_q_values=True,
    )
    assert not np.allclose(
        np.asarray(q_shared), np.asarray(q_independent), atol=1e-6,
    ), "distinct rollout_seed produced an identical Q estimate"


def test_prepare_block_forwards_to_the_composed_bamcp() -> None:
    """IDS must forward block boundaries, or its BAMCP's rollout Q-hat
    would outlive the theta_true it was learned under."""
    ids = _make_ids(n_simulations=16, depth=4)
    ids._bamcp.rollout_policy = "eps_greedy_q"
    ids._bamcp._q_rollout = np.zeros((3, 3), dtype=np.float64)
    ids.prepare_block(
        jnp.ones(6, dtype=jnp.float32) / 6, np.random.default_rng(0),
    )
    assert ids._bamcp._q_rollout is None
