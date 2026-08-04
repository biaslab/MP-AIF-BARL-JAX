"""Convergence diagnostics for the AIF-MP damped fixed-point iteration.

The planner runs a fixed `n_iterations` at fixed damping with no stopping
criterion, and nothing was reported about whether that reaches a fixed
point. `AIFPlanner.plan(..., return_residuals=True)` exposes the
per-iteration max |Δ log channel| so the question is answerable.

The load-bearing test here is the bit-identity one: the diagnostic must
be free, i.e. the default `return_residuals=False` path must produce
exactly the bits the planner produced before the instrumentation existed.

The measured behaviour, which these tests pin: the residual peaks at
iteration 2 and then **plateaus at a nonzero value** — it does not decay
toward zero at any iteration count tried (up to 140). So the tests assert
that the trace *settles*, not that it converges; asserting monotone decay
to zero would be asserting something false.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from learningpomdp.environments.door_code import DoorCodeEnv, state_indices
from learningpomdp.planning.aif_planner import AIFPlanner
from learningpomdp.planning.bp_core import log_channel_residual
from learningpomdp.planning.messages import LOG_ZERO

# The paper's canonical message-passing cell (params.yaml planner.{iterations,
# damping}); every case here uses it unless it is the axis under test.
CANONICAL_ITERATIONS = 70
CANONICAL_DAMPING = 0.9


def _instance(K: int = 3, lock_length: int = 2):
    """A small door_code instance plus everything plan() needs."""
    env = DoorCodeEnv(K=K, lock_length=lock_length, probe_noise=0.2)
    T = jnp.asarray(env.get_transition_tensor(), dtype=jnp.float32)
    B_list = [
        jnp.asarray(B_c, dtype=jnp.float32)
        for B_c in env.get_observation_tensors()
    ]
    goal = jnp.asarray(env.get_goal(), dtype=jnp.float32)
    layout = state_indices(env.M, lock_length)
    q_state = (
        jnp.zeros(env.n_states, dtype=jnp.float32).at[layout["START"]].set(1.0)
    )
    q_static = jnp.ones(env.n_static, dtype=jnp.float32) / env.n_static
    kwargs = dict(
        theta_spec=env.theta_spec,
        t_factor_spec=env.t_factor_spec,
        b_factor_specs=env.b_factor_specs,
        theta_mask=env.get_modality_registry().theta_dependent_mask,
    )
    return env, (q_state, q_static, T, B_list, goal), kwargs


@pytest.mark.parametrize("K,lock_length,horizon", [(3, 2, 3), (4, 2, 4)])
def test_return_residuals_false_is_bit_identical(K, lock_length, horizon):
    """The canonical path is numerically untouched by the instrumentation.

    Bit-exact, not approximate: `return_residuals=False` must trace the
    same program, so any drift here means the diagnostic leaked into the
    planning arithmetic.
    """
    _, args, kwargs = _instance(K, lock_length)
    planner = AIFPlanner(
        n_iterations=CANONICAL_ITERATIONS, damping=CANONICAL_DAMPING,
    )

    plain = planner.plan(*args, horizon, **kwargs)
    instrumented, _ = planner.plan(
        *args, horizon, return_residuals=True, **kwargs,
    )

    assert not isinstance(plain, tuple), (
        "return_residuals=False must return a bare action distribution"
    )
    np.testing.assert_array_equal(np.asarray(plain), np.asarray(instrumented))


def test_residual_trace_shape_and_domain():
    """One finite, non-negative residual per iteration."""
    _, args, kwargs = _instance()
    for n_iterations in (5, 20, CANONICAL_ITERATIONS):
        planner = AIFPlanner(
            n_iterations=n_iterations, damping=CANONICAL_DAMPING,
        )
        _, residuals = planner.plan(
            *args, 3, return_residuals=True, **kwargs,
        )
        residuals = np.asarray(residuals)
        assert residuals.shape == (n_iterations,)
        assert np.all(np.isfinite(residuals))
        assert np.all(residuals >= 0.0)


def test_residual_trace_settles_but_does_not_vanish():
    """The trace flattens out well before the canonical 70 iterations.

    It flattens to a *nonzero* plateau: the damped iteration stops
    changing its step size without ever reaching a fixed point. Both
    halves of that are asserted, since the second half is the finding.
    """
    _, args, kwargs = _instance()
    planner = AIFPlanner(
        n_iterations=CANONICAL_ITERATIONS, damping=CANONICAL_DAMPING,
    )
    _, residuals = planner.plan(*args, 3, return_residuals=True, **kwargs)
    residuals = np.asarray(residuals)

    # Settled: over the last third, successive residuals agree to float32
    # noise, so more iterations would not change the picture.
    tail = residuals[2 * CANONICAL_ITERATIONS // 3:]
    assert np.abs(np.diff(tail)).max() < 1e-3

    # Never decays: the plateau sits far above any convergence tolerance.
    assert tail.min() > 1.0, (
        f"expected a nonzero residual plateau, got tail min {tail.min():.3e}"
    )
    # And it is a plateau below the early peak, not a divergence.
    assert tail.max() <= residuals.max()


def test_argmax_action_is_stable_across_iteration_count():
    """The *decision* is insensitive to the iteration count even though the
    fixed point is not reached — the reason the fixed 70 has gone unnoticed.

    The action *distribution* keeps drifting (mass on the argmax rises
    monotonically with iteration count), so this is a statement about
    argmax control only, which is what the runners use.
    """
    _, args, kwargs = _instance()
    dists = {
        n: np.asarray(
            AIFPlanner(n_iterations=n, damping=CANONICAL_DAMPING).plan(
                *args, 3, **kwargs,
            )
        )
        for n in (10, 20, 40, CANONICAL_ITERATIONS, 140)
    }
    argmaxes = {n: int(d.argmax()) for n, d in dists.items()}
    assert len(set(argmaxes.values())) == 1, (
        f"argmax action changed with iteration count: {argmaxes}"
    )
    # Not yet converged in distribution: peak mass still moving at 70->140.
    assert dists[140].max() > dists[CANONICAL_ITERATIONS].max()


def test_log_channel_residual_masks_structural_zeros():
    """LOG_ZERO entries carry no convergence signal and must be excluded,
    or a single structural zero would pin the residual at ~1e12."""
    log_old = jnp.array([LOG_ZERO, -1.0, -2.0])
    log_new = jnp.array([-3.0, -1.5, -2.0])
    # Entry 0 is LOG_ZERO in `log_old`, so only entries 1 and 2 count.
    assert float(log_channel_residual(log_old, log_new)) == pytest.approx(0.5)


def test_log_channel_residual_is_zero_at_a_fixed_point():
    log_r = jnp.array([[-0.5, -1.0], [-2.0, -0.25]])
    assert float(log_channel_residual(log_r, log_r)) == 0.0
