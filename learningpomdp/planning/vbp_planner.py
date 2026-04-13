"""VBP channel planner — cross-entropy planning with action channel.

Standard Bethe BP with a single action entropy correction reparameterized
into the dynamics kernel via one action channel r(u|x) per timestep.
Theta is inferred via cavity messages.

Modified kernel: kappa_t(x_old, x_new, theta, u) = T(x_old, x_new, theta, u) * r_t(u|x_old)
Observation kernel: raw B (unmodified).

Supports both state preferences C(x, theta) and observation preferences C_obs(y)
via the Goal abstraction.

Ported from MinigridMP-AIF-JAX/inference/vbp_channel.py (dense path only).
"""

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.special import logsumexp
from functools import partial

from .goal import Goal, is_goal_object
from .messages import safe_log
from .bp_core import (
    damp_log_channel,
    compute_log_reduced,
    forward_pass,
    backward_pass,
    compute_theta_cavities_extended,
    compute_obs_to_x_msgs,
    compute_obs_to_theta_msgs,
    compute_obs_pref_to_x_msgs,
    compute_dyn_to_theta_msgs,
    compute_dyn_region_beliefs,
)


def _compute_dyn_kernels_vbp(log_T_kernel, log_r_ux):
    """VBP dynamics kernels: channel enters numerator.

    kernel[t] = log_T_kernel + log_r_ux[t, :, None, None, :]
    """
    return log_T_kernel[None] + log_r_ux[:, :, None, None, :]


def _compute_pair_marginal(log_dyn_regions):
    """Pair marginal q(x_old, u) by marginalizing over x_new and theta."""
    return logsumexp(log_dyn_regions, axis=(2, 3))


def _compute_action_channel(log_pair_marginal):
    """Action channel r(u|x) = q_pair(x, u) / q(x)."""
    return log_pair_marginal - logsumexp(log_pair_marginal, axis=2, keepdims=True)


def _compute_terminal_goal(log_C, log_theta_posterior):
    """Compute terminal backward init by marginalizing C(x, theta) over theta.

    Args:
        log_C: (n_states, n_static) log preference
        log_theta_posterior: (n_static,) log theta belief

    Returns:
        (n_states,) log-normalized terminal goal
    """
    terms = log_C + log_theta_posterior[None, :]
    log_goal = logsumexp(terms, axis=1)
    return log_goal - logsumexp(log_goal)


@partial(jax.jit, static_argnums=(5, 6))
def _vbp_planning(q_current_state, q_static_state, transition_tensor,
                  observation_tensor, goal, horizon, n_iterations, damping=1.0):
    """Core VBP planning loop (JIT-compiled).

    Returns:
        action_dist: (n_actions,) probability distribution over first action
    """
    n_states = q_current_state.shape[0]
    n_static = q_static_state.shape[0]
    n_actions = transition_tensor.shape[3]
    n_fov = observation_tensor.shape[0]
    n_obs_types = observation_tensor.shape[1]
    has_pref = goal.ndim == 2

    log_action_prior = jnp.full(n_actions, -jnp.log(n_actions))

    log_T = safe_log(transition_tensor)            # (x_new, x_old, theta, u)
    log_T_kernel = log_T.transpose(1, 0, 2, 3)    # (x_old, x_new, theta, u)
    log_B_flat = safe_log(observation_tensor)
    log_q0 = safe_log(q_current_state)
    log_prior_theta = safe_log(q_static_state)

    if has_pref:
        log_C = safe_log(goal)                     # (n_states, n_static)
    else:
        log_C = None

    # Tile obs tensor over time (raw B, no obs channels)
    log_B_tiled = jnp.broadcast_to(
        log_B_flat[None], (horizon + 1, n_fov, n_obs_types, n_states, n_static)
    )

    # Initialize messages
    log_dyn_to_theta = jnp.zeros((horizon, n_static))
    log_obs_to_theta = jnp.zeros((horizon + 1, n_fov, n_static))  # per-channel
    q_u_init = jnp.zeros((horizon, n_actions))
    log_r_ux_init = jnp.full((horizon, n_states, n_actions), -jnp.log(n_actions))

    if has_pref:
        def body_fn(i, carry):
            log_dyn_to_theta, log_obs_to_theta, _, log_r_ux = carry

            # 2-way theta cavities (no pref factors in the graph)
            log_cavity_dyn, log_cavity_obs = compute_theta_cavities_extended(
                log_prior_theta, log_dyn_to_theta, log_obs_to_theta
            )

            log_dyn_kernels = _compute_dyn_kernels_vbp(log_T_kernel, log_r_ux)
            log_reduced_per_t = compute_log_reduced(log_dyn_kernels, log_cavity_dyn)

            # obs->x only (no pref at intermediate timesteps)
            log_obs_to_x = compute_obs_to_x_msgs(log_B_tiled, log_cavity_obs)

            # Terminal goal from C marginalized over current theta posterior
            # Sum over both time and channels for obs messages
            log_theta_post = log_prior_theta + log_dyn_to_theta.sum(0) + log_obs_to_theta.sum((0, 1))
            log_theta_post = log_theta_post - logsumexp(log_theta_post)
            log_goal = _compute_terminal_goal(log_C, log_theta_post)

            log_fwd_msgs = forward_pass(
                log_reduced_per_t, log_q0, log_action_prior, log_obs_to_x, horizon
            )
            log_bwd_msgs, q_u = backward_pass(
                log_reduced_per_t, log_fwd_msgs, log_goal, log_action_prior,
                log_obs_to_x, horizon
            )

            new_log_dyn_to_theta = compute_dyn_to_theta_msgs(
                log_dyn_kernels, log_fwd_msgs, log_bwd_msgs, log_obs_to_x,
                log_action_prior, horizon)

            new_log_obs_to_theta = compute_obs_to_theta_msgs(
                log_B_tiled, log_fwd_msgs, log_bwd_msgs, log_obs_to_x
            )

            log_dyn_regions = compute_dyn_region_beliefs(
                log_dyn_kernels, log_fwd_msgs, log_bwd_msgs, log_obs_to_x,
                log_cavity_dyn, log_action_prior)
            log_pair = _compute_pair_marginal(log_dyn_regions)
            raw_log_r_ux = _compute_action_channel(log_pair)
            new_log_r_ux = damp_log_channel(
                log_r_ux, raw_log_r_ux, damping, cond_axis=2)

            return (new_log_dyn_to_theta, new_log_obs_to_theta, q_u, new_log_r_ux)

        result = lax.fori_loop(
            0, n_iterations, body_fn,
            (log_dyn_to_theta, log_obs_to_theta, q_u_init, log_r_ux_init)
        )
        _, _, q_u, _ = result
    else:
        log_goal = safe_log(goal)

        def body_fn(i, carry):
            log_dyn_to_theta, log_obs_to_theta, _, log_r_ux = carry

            log_cavity_dyn, log_cavity_obs = compute_theta_cavities_extended(
                log_prior_theta, log_dyn_to_theta, log_obs_to_theta
            )

            log_dyn_kernels = _compute_dyn_kernels_vbp(log_T_kernel, log_r_ux)
            log_reduced_per_t = compute_log_reduced(log_dyn_kernels, log_cavity_dyn)

            log_obs_to_x = compute_obs_to_x_msgs(log_B_tiled, log_cavity_obs)

            log_fwd_msgs = forward_pass(
                log_reduced_per_t, log_q0, log_action_prior, log_obs_to_x, horizon
            )
            log_bwd_msgs, q_u = backward_pass(
                log_reduced_per_t, log_fwd_msgs, log_goal, log_action_prior,
                log_obs_to_x, horizon
            )

            new_log_dyn_to_theta = compute_dyn_to_theta_msgs(
                log_dyn_kernels, log_fwd_msgs, log_bwd_msgs, log_obs_to_x,
                log_action_prior, horizon)

            new_log_obs_to_theta = compute_obs_to_theta_msgs(
                log_B_tiled, log_fwd_msgs, log_bwd_msgs, log_obs_to_x
            )

            log_dyn_regions = compute_dyn_region_beliefs(
                log_dyn_kernels, log_fwd_msgs, log_bwd_msgs, log_obs_to_x,
                log_cavity_dyn, log_action_prior)
            log_pair = _compute_pair_marginal(log_dyn_regions)
            raw_log_r_ux = _compute_action_channel(log_pair)
            new_log_r_ux = damp_log_channel(
                log_r_ux, raw_log_r_ux, damping, cond_axis=2)

            return (new_log_dyn_to_theta, new_log_obs_to_theta, q_u, new_log_r_ux)

        result = lax.fori_loop(
            0, n_iterations, body_fn,
            (log_dyn_to_theta, log_obs_to_theta, q_u_init, log_r_ux_init)
        )
        _, _, q_u, _ = result

    action_dist = q_u[0]
    action_dist = action_dist / (action_dist.sum() + 1e-10)
    return action_dist


class VBPPlanner:
    """Cross-entropy planner via VBP with action channel reparameterization.

    Uses standard Bethe BP with action entropy correction. Theta is inferred
    via cavity messages. No epistemic terms — exploits known model structure.

    Supports both state preferences C(x, theta) and observation preferences
    C_obs(y) via the Goal abstraction.
    """

    def __init__(self, n_iterations: int = 16, damping: float = 1.0) -> None:
        self._n_iterations = n_iterations
        self._damping = damping

    def plan(
        self,
        q_state: jnp.ndarray,
        q_static: jnp.ndarray,
        T: jnp.ndarray,
        B: jnp.ndarray,
        goal: jnp.ndarray | Goal,
        horizon: int,
    ) -> jnp.ndarray:
        """Plan action given current beliefs and goal.

        Args:
            q_state: (n_states,) current state belief.
            q_static: (n_static,) current theta belief.
            T: Transition tensor.
            B: Observation tensor.
            goal: Either a raw goal array (1D or 2D) or a Goal object
                  with C_state and/or C_obs preferences.
            horizon: Planning horizon.

        Returns:
            (n_actions,) action distribution.
        """
        # Convert Goal object to raw goal array
        if is_goal_object(goal):
            goal_array = self._resolve_goal(goal, B, q_static)
        else:
            goal_array = goal

        return _vbp_planning(
            q_state, q_static, T, B, goal_array,
            horizon, self._n_iterations, self._damping,
        )

    def _resolve_goal(
        self,
        goal: Goal,
        B: jnp.ndarray,
        q_static: jnp.ndarray,
    ) -> jnp.ndarray:
        """Convert Goal object to raw goal array for JIT-compiled planner.

        Combines state preferences and observation preferences into a single
        state-space goal tensor.
        """
        n_states = B.shape[2]
        log_B = safe_log(B)
        log_theta = safe_log(q_static)

        # Start with zeros or C_state
        if goal.C_state is not None:
            goal_array = goal.C_state
        else:
            # Obs-only: start with uniform state preference
            if goal.C_obs is not None:
                goal_array = jnp.zeros(n_states)
            else:
                raise ValueError("Goal must have C_state or C_obs")

        # Add observation preference contribution
        if goal.C_obs is not None:
            log_obs_pref = compute_obs_pref_to_x_msgs(goal.C_obs, log_B, log_theta)
            if goal_array.ndim == 1:
                # 1D state goal: add obs pref directly
                goal_array = safe_log(goal_array) + log_obs_pref
                goal_array = jnp.exp(goal_array - logsumexp(goal_array))
            else:
                # 2D state goal: broadcast obs pref across theta
                log_C = safe_log(goal_array)
                combined = log_C + log_obs_pref[:, None]
                goal_array = jnp.exp(combined - logsumexp(combined, axis=0, keepdims=True))

        return goal_array
