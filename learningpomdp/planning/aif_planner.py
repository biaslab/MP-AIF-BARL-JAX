"""Active Inference planner — VBP action channels + dyn channels + obs channels.

Combines three channel reparameterizations for explore+exploit behaviour:
- VBP action channel: r(u|x) enters dynamics kernel in NUMERATOR
- Dyn channel: r(x'|x,u) enters dynamics kernel in DENOMINATOR
- Obs channel: obs kernels use r(y|x,theta) and r(y|x,theta)/r(y|x)

Theta uses prior directly (no cavity messages). Obs channels can be
precomputed outside the planning loop for efficiency.

Supports both state preferences C(x, theta) and observation preferences
C_obs(y) via the Goal abstraction.

Ported from MinigridMP-AIF-JAX/inference/active_inference.py (dense path only).
"""

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.special import logsumexp
from functools import partial

from .goal import Goal, is_goal_object
from .messages import LOG_ZERO, safe_log, safe_log_div
from .bp_core import (
    damp_log_channel,
    forward_pass,
    backward_pass,
    compute_obs_to_x_msgs,
    compute_obs_pref_to_x_msgs,
)


def _precompute_obs_channels(log_B_flat, log_prior_theta, n_iterations, damping=1.0):
    """Converge obs channels independently and compute obs->x message.

    Obs channel updates depend only on B, prior_theta, and damping — not on
    fwd/bwd messages — so they converge identically for all timesteps.

    Returns:
        log_obs_to_x: (S,) message from obs factors to x (same for all t)
    """
    F, C, S, n_static = log_B_flat.shape
    log_prior = log_prior_theta

    log_obs_ch = jnp.full((F, C, S, n_static), -jnp.log(C))
    log_marg_obs_ch = jnp.full((F, C, S), -jnp.log(C))

    def body(i, carry):
        log_obs_ch, log_marg_obs_ch = carry

        log_obs_kernels = (log_B_flat + log_obs_ch
                           + safe_log_div(log_obs_ch,
                                          log_marg_obs_ch[:, :, :, None]))

        raw_log_obs_ch = log_obs_kernels - logsumexp(
            log_obs_kernels, axis=1, keepdims=True)

        kernel_with_prior = log_obs_kernels + log_prior[None, None, None, :]
        theta_marg = logsumexp(kernel_with_prior, axis=3)
        raw_log_marg_obs_ch = theta_marg - logsumexp(
            theta_marg, axis=1, keepdims=True)

        new_log_obs_ch = damp_log_channel(
            log_obs_ch, raw_log_obs_ch, damping, cond_axis=1)
        new_log_marg_obs_ch = damp_log_channel(
            log_marg_obs_ch, raw_log_marg_obs_ch, damping, cond_axis=1)

        return new_log_obs_ch, new_log_marg_obs_ch

    log_obs_ch, log_marg_obs_ch = lax.fori_loop(
        0, n_iterations, body, (log_obs_ch, log_marg_obs_ch))

    # Compute obs->x from converged channels
    log_obs_kernels = (log_B_flat + log_obs_ch
                       + safe_log_div(log_obs_ch,
                                      log_marg_obs_ch[:, :, :, None]))
    terms = log_obs_kernels + log_prior[None, None, None, :]
    log_per_k = logsumexp(terms, axis=(1, 3))  # (F, S)
    log_obs_to_x = log_per_k.sum(axis=0)       # (S,)
    log_obs_to_x = log_obs_to_x - logsumexp(log_obs_to_x)
    return log_obs_to_x


def _compute_terminal_goal(log_C, log_theta):
    """Compute terminal backward init by marginalizing C(x, theta) over theta."""
    terms = log_C + log_theta[None, :]
    log_goal = logsumexp(terms, axis=1)
    return log_goal - logsumexp(log_goal)


@partial(jax.jit, static_argnums=(5, 6))
def _aif_planning_precomp(q_current_state, q_static_state, transition_tensor,
                           observation_tensor, goal, horizon, n_iterations,
                           damping=0.25):
    """AIF planning with precomputed obs channels (JIT-compiled).

    Returns:
        action_dist: (n_actions,) probability distribution over first action
    """
    n_states = q_current_state.shape[0]
    n_static = q_static_state.shape[0]
    n_actions = transition_tensor.shape[3]
    has_pref = goal.ndim == 2

    log_action_prior = jnp.full(n_actions, -jnp.log(n_actions))

    log_q0 = safe_log(q_current_state)
    log_prior_theta = safe_log(q_static_state)

    if has_pref:
        log_C = safe_log(goal)
        # Terminal goal: marginalize C over theta prior
        log_goal = _compute_terminal_goal(log_C, log_prior_theta)
    else:
        log_goal = safe_log(goal)

    # Precompute theta-marginalized dynamics base
    log_T = safe_log(transition_tensor)
    log_T_kernel = log_T.transpose(1, 0, 2, 3)
    log_base = logsumexp(
        log_T_kernel + log_prior_theta[None, None, :, None], axis=2
    )  # (x_old, x_new, u)

    # Precompute obs->x message (no pref — obs only)
    log_B_flat = safe_log(observation_tensor)
    log_obs_to_x_single = _precompute_obs_channels(
        log_B_flat, log_prior_theta, n_iterations, damping)

    log_local_to_x = jnp.broadcast_to(
        log_obs_to_x_single[None, :], (horizon + 1, n_states))

    # Initialize carry
    q_u_init = jnp.zeros((horizon, n_actions))
    log_fwd_prev_init = jnp.zeros((horizon + 1, n_states))
    log_bwd_prev_init = jnp.zeros((horizon + 1, n_states))
    log_r_ux_init = jnp.full((horizon, n_states, n_actions), -jnp.log(n_actions))
    log_dyn_channels_init = jnp.full(
        (horizon, n_states, n_states, n_actions), -jnp.log(n_states))

    def body_fn(i, carry):
        _, log_r_ux, log_dyn_channels, log_fwd_prev, log_bwd_prev = carry

        # 4D base with channel adjustment
        dyn_valid = log_dyn_channels > LOG_ZERO / 2
        neg_dyn_ch = jnp.where(dyn_valid, -log_dyn_channels, 0.0)
        base_4d = log_base[None] + neg_dyn_ch + log_r_ux[:, :, None, :]
        base_4d = jnp.where(dyn_valid, base_4d, LOG_ZERO)

        log_reduced_per_t = base_4d.transpose(0, 2, 1, 3)

        # Forward pass
        log_fwd_msgs = forward_pass(
            log_reduced_per_t, log_q0, log_action_prior, log_local_to_x, horizon,
            log_prev_fwd=log_fwd_prev, msg_damping=damping
        )

        # Backward pass
        log_bwd_msgs, q_u = backward_pass(
            log_reduced_per_t, log_fwd_msgs, log_goal, log_action_prior,
            log_local_to_x, horizon,
            log_prev_bwd=log_bwd_prev, msg_damping=damping
        )

        # Dyn channels + action channels from theta-marginalized region
        fwd_local = log_fwd_msgs[:-1] + log_local_to_x[:-1]
        bwd_local = log_bwd_msgs[1:] + log_local_to_x[1:]
        log_theta_marg = (base_4d
                          + fwd_local[:, :, None, None]
                          + bwd_local[:, None, :, None]
                          + log_action_prior[None, None, None, :])
        raw_log_dyn_channels = log_theta_marg - logsumexp(
            log_theta_marg, axis=2, keepdims=True)
        log_pair = logsumexp(log_theta_marg, axis=2)
        raw_log_r_ux = log_pair - logsumexp(log_pair, axis=2, keepdims=True)

        new_log_r_ux = damp_log_channel(
            log_r_ux, raw_log_r_ux, damping, cond_axis=2)
        new_log_dyn_channels = damp_log_channel(
            log_dyn_channels, raw_log_dyn_channels, damping, cond_axis=2)

        return (q_u, new_log_r_ux, new_log_dyn_channels,
                log_fwd_msgs, log_bwd_msgs)

    result = lax.fori_loop(
        0, n_iterations, body_fn,
        (q_u_init, log_r_ux_init, log_dyn_channels_init,
         log_fwd_prev_init, log_bwd_prev_init)
    )
    q_u, _, _, _, _ = result

    action_dist = q_u[0]
    action_dist = action_dist / (action_dist.sum() + 1e-10)
    return action_dist


@partial(jax.jit, static_argnums=(5, 6))
def _aif_planning_dense(q_current_state, q_static_state, transition_tensor,
                         observation_tensor, goal, horizon, n_iterations,
                         damping=0.25):
    """AIF planning with obs channels in carry (JIT-compiled).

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

    log_q0 = safe_log(q_current_state)
    log_prior_theta = safe_log(q_static_state)

    if has_pref:
        log_C = safe_log(goal)
        log_goal = _compute_terminal_goal(log_C, log_prior_theta)
    else:
        log_goal = safe_log(goal)

    log_T = safe_log(transition_tensor)
    log_T_kernel = log_T.transpose(1, 0, 2, 3)
    log_base = logsumexp(
        log_T_kernel + log_prior_theta[None, None, :, None], axis=2
    )

    log_B_flat = safe_log(observation_tensor)
    # Per-channel cavity: same prior for all channels (AIF uses prior, not cavity)
    log_prior_obs = jnp.broadcast_to(
        log_prior_theta[None, None, :], (horizon + 1, n_fov, n_static))

    q_u_init = jnp.zeros((horizon, n_actions))
    log_fwd_prev_init = jnp.zeros((horizon + 1, n_states))
    log_bwd_prev_init = jnp.zeros((horizon + 1, n_states))
    log_r_ux_init = jnp.full((horizon, n_states, n_actions), -jnp.log(n_actions))
    log_dyn_channels_init = jnp.full(
        (horizon, n_states, n_states, n_actions), -jnp.log(n_states))
    log_obs_channels_init = jnp.full(
        (horizon + 1, n_fov, n_obs_types, n_states, n_static), -jnp.log(n_obs_types))
    log_marg_obs_channels_init = jnp.full(
        (horizon + 1, n_fov, n_obs_types, n_states), -jnp.log(n_obs_types))

    def body_fn(i, carry):
        (_, log_r_ux, log_dyn_channels, log_obs_channels, log_marg_obs_channels,
         log_fwd_prev, log_bwd_prev) = carry

        dyn_valid = log_dyn_channels > LOG_ZERO / 2
        neg_dyn_ch = jnp.where(dyn_valid, -log_dyn_channels, 0.0)
        base_4d = log_base[None] + neg_dyn_ch + log_r_ux[:, :, None, :]
        base_4d = jnp.where(dyn_valid, base_4d, LOG_ZERO)
        log_reduced_per_t = base_4d.transpose(0, 2, 1, 3)

        log_obs_kernels = (log_B_flat[None] + log_obs_channels
                           + safe_log_div(log_obs_channels,
                                          log_marg_obs_channels[:, :, :, :, None]))

        # obs->x only (no pref at intermediate timesteps)
        log_obs_to_x = compute_obs_to_x_msgs(log_obs_kernels, log_prior_obs)

        log_fwd_msgs = forward_pass(
            log_reduced_per_t, log_q0, log_action_prior, log_obs_to_x, horizon,
            log_prev_fwd=log_fwd_prev, msg_damping=damping
        )
        log_bwd_msgs, q_u = backward_pass(
            log_reduced_per_t, log_fwd_msgs, log_goal, log_action_prior,
            log_obs_to_x, horizon,
            log_prev_bwd=log_bwd_prev, msg_damping=damping
        )

        fwd_local = log_fwd_msgs[:-1] + log_obs_to_x[:-1]
        bwd_local = log_bwd_msgs[1:] + log_obs_to_x[1:]
        log_theta_marg = (base_4d
                          + fwd_local[:, :, None, None]
                          + bwd_local[:, None, :, None]
                          + log_action_prior[None, None, None, :])
        raw_log_dyn_channels = log_theta_marg - logsumexp(
            log_theta_marg, axis=2, keepdims=True)
        log_pair = logsumexp(log_theta_marg, axis=2)
        raw_log_r_ux = log_pair - logsumexp(log_pair, axis=2, keepdims=True)

        new_log_r_ux = damp_log_channel(
            log_r_ux, raw_log_r_ux, damping, cond_axis=2)
        new_log_dyn_channels = damp_log_channel(
            log_dyn_channels, raw_log_dyn_channels, damping, cond_axis=2)

        raw_log_obs_ch = log_obs_kernels - logsumexp(
            log_obs_kernels, axis=2, keepdims=True)
        # log_prior_obs is (T+1, n_fov, n_static), broadcast to (T+1, n_fov, 1, 1, n_static)
        kernel_with_prior = log_obs_kernels + log_prior_obs[:, :, None, None, :]
        theta_marg_obs = logsumexp(kernel_with_prior, axis=4)
        raw_log_marg_obs_ch = theta_marg_obs - logsumexp(
            theta_marg_obs, axis=2, keepdims=True)

        new_log_obs_ch = damp_log_channel(
            log_obs_channels, raw_log_obs_ch, damping, cond_axis=2)
        new_log_marg_obs_ch = damp_log_channel(
            log_marg_obs_channels, raw_log_marg_obs_ch, damping, cond_axis=2)

        return (q_u, new_log_r_ux, new_log_dyn_channels, new_log_obs_ch,
                new_log_marg_obs_ch, log_fwd_msgs, log_bwd_msgs)

    result = lax.fori_loop(
        0, n_iterations, body_fn,
        (q_u_init, log_r_ux_init, log_dyn_channels_init, log_obs_channels_init,
         log_marg_obs_channels_init, log_fwd_prev_init, log_bwd_prev_init)
    )
    q_u = result[0]

    action_dist = q_u[0]
    action_dist = action_dist / (action_dist.sum() + 1e-10)
    return action_dist


class AIFPlanner:
    """Active Inference planner with four channel reparameterizations.

    Combines cross-entropy planning (VBP action channel) with epistemic
    corrections (dynamics channel + observation channels) for explore+exploit
    behaviour.

    Supports both state preferences C(x, theta) and observation preferences
    C_obs(y) via the Goal abstraction.
    """

    def __init__(self, n_iterations: int = 16, damping: float = 0.25,
                 precompute_obs: bool = True) -> None:
        self._n_iterations = n_iterations
        self._damping = damping
        self._precompute_obs = precompute_obs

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

        if self._precompute_obs:
            return _aif_planning_precomp(
                q_state, q_static, T, B, goal_array,
                horizon, self._n_iterations, self._damping,
            )
        else:
            return _aif_planning_dense(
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
