"""M3 gate: persistent-theta multi-episode runner on the door-code env.

Gate from door_code_system_id.md:
- Posterior entropy H[q(theta)] drops across episodes within a block.
- Success rate rises across episodes.
- Probe-visit rate per episode falls after identification.

For K=3 with a deterministic argmax AIFPlanner, the empirical pattern is:
  ep 0: probe(PROBE_0) -> probe(PROBE_1) -> open correct door
        (3 steps, 2 probes, success, q(theta) collapses fully)
  ep 1+: open correct door directly (1 step, 0 probes, success)

This holds for every one of the 6 permutations in S_3.
"""

import math

import numpy as np
import pytest

from learningpomdp.environments.door_code import DoorCodeEnv
from learningpomdp.experiment.door_code_runner import (
    BlockResult,
    EpisodeResult,
    run_block,
    run_episode,
)
from learningpomdp.planning.aif_planner import AIFPlanner


@pytest.fixture(scope="module")
def planner() -> AIFPlanner:
    return AIFPlanner()


@pytest.mark.parametrize("theta_true", list(range(math.factorial(3))))
def test_block_identifies_and_solves_K3(theta_true: int, planner: AIFPlanner) -> None:
    """For every theta in S_3, an 8-episode block fully identifies and
    solves from episode 1 onward."""
    env = DoorCodeEnv(K=3)
    block = run_block(
        env, planner, theta_true=theta_true, n_episodes=8,
        horizon=3, max_steps=6, deterministic=True, seed=0,
    )

    assert block.theta_true == theta_true
    assert block.K == 3
    assert len(block.episodes) == 8

    ep0 = block.episodes[0]
    later = block.episodes[1:]

    # Episode 0: succeeds, probes at least one station, fully identifies.
    assert ep0.success
    assert ep0.probe_visits >= 1
    assert ep0.posterior_mass_on_true_theta == pytest.approx(1.0, abs=1e-3), (
        f"theta={theta_true}: q(theta_true) at end of ep 0 was "
        f"{ep0.posterior_mass_on_true_theta}, expected ~1.0"
    )
    assert ep0.posterior_entropy < 0.05

    # Episodes 1+: 1-step direct door opens, no probing, full success.
    for i, ep in enumerate(later, start=1):
        assert ep.success, f"ep {i}: expected success"
        assert ep.n_steps == 1, f"ep {i}: expected 1 step, got {ep.n_steps}"
        assert ep.probe_visits == 0, (
            f"ep {i}: expected 0 probes, got {ep.probe_visits}"
        )
        assert ep.posterior_mass_on_true_theta == pytest.approx(1.0, abs=1e-3)
        assert ep.posterior_entropy < 0.05


@pytest.mark.parametrize("theta_true", [0, 3])
def test_posterior_entropy_drops_across_episodes(
    theta_true: int, planner: AIFPlanner
) -> None:
    """Entropy at end of episode 0 is well below the uniform prior; later
    episodes preserve the sharp posterior."""
    env = DoorCodeEnv(K=3)
    initial_entropy = math.log(math.factorial(3))  # log(6) ≈ 1.79

    block = run_block(
        env, planner, theta_true=theta_true, n_episodes=4,
        horizon=3, max_steps=6, deterministic=True, seed=0,
    )

    assert block.episodes[0].posterior_entropy < initial_entropy * 0.5
    for ep in block.episodes[1:]:
        assert ep.posterior_entropy <= block.episodes[0].posterior_entropy + 1e-6


def test_q_static_persists_across_resets(planner: AIFPlanner) -> None:
    """The block runner must carry q_static into the next episode; the
    second episode's behavior reflects ep-0 identification."""
    env = DoorCodeEnv(K=3)
    block = run_block(
        env, planner, theta_true=2, n_episodes=2,
        horizon=3, max_steps=6, deterministic=True, seed=0,
    )
    ep0_final = block.episodes[0].final_q_static
    # If q_static were reset, ep1 would start uniform and would probe again.
    # We assert ep1 took zero probes — only possible if q_static carried over.
    assert block.episodes[1].probe_visits == 0
    assert block.episodes[1].n_steps == 1
    # And the posterior is unchanged (terminal trajectory adds no info).
    np.testing.assert_allclose(
        block.episodes[1].final_q_static, ep0_final, atol=1e-3
    )


def test_run_episode_with_pinned_q_static(planner: AIFPlanner) -> None:
    """run_episode with q_static sharp on the wrong theta opens the wrong
    door — a sanity check that q_static is genuinely consumed."""
    import jax.numpy as jnp
    env = DoorCodeEnv(K=3)
    theta_true = 0           # perm = (0,1,2), correct door = 0
    theta_decoy = 4          # perm = (2,0,1), correct door = 2
    q_static_decoy = jnp.zeros(env.n_static, dtype=jnp.float32).at[theta_decoy].set(1.0)
    rng = np.random.default_rng(0)

    result = run_episode(
        env=env, planner=planner, q_static_init=q_static_decoy,
        theta_true=theta_true, horizon=3, max_steps=6,
        deterministic=True, rng=rng,
    )

    # The agent believes theta_decoy and so opens door 2 (correct under
    # decoy, wrong under truth) — should fail.
    assert not result.success
    assert result.terminal_reward == -1.0


def test_episode_result_is_pickleable_json_friendly(planner: AIFPlanner) -> None:
    """final_q_static must be a numpy array (for JSON serialization later)."""
    env = DoorCodeEnv(K=3)
    block = run_block(
        env, planner, theta_true=0, n_episodes=1,
        horizon=3, max_steps=6, deterministic=True, seed=0,
    )
    ep = block.episodes[0]
    assert isinstance(ep.final_q_static, np.ndarray)
    assert ep.final_q_static.shape == (env.n_static,)
    np.testing.assert_allclose(ep.final_q_static.sum(), 1.0, atol=1e-5)
