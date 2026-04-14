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


def _precompute_obs_channels(log_B_list, log_prior_theta, theta_mask, n_iterations, damping=1.0):
    """Converge obs channels independently and compute obs->x message.

    Obs channel updates depend only on B, prior_theta, and damping — not on
    fwd/bwd messages — so they converge identically for all timesteps.

    Args:
        log_B_list: List of per-channel log observation tensors.
        log_prior_theta: (n_static,) log prior on theta.
        theta_mask: Per-channel flag indicating theta-dependence (static tuple).
        n_iterations: Number of iterations for channel convergence (static).
        damping: Damping factor.

    Returns:
        log_obs_to_x: (n_states,) message from obs factors to x (same for all t)
    """
    n_states = log_B_list[0].shape[1]
    log_obs_to_x = jnp.zeros(n_states)

    for c, log_B_c in enumerate(log_B_list):
        if theta_mask[c]:
            # Theta-dependent: (n_obs, n_states, n_static)
            n_obs, _, n_static = log_B_c.shape
            log_obs_ch_init = jnp.full((n_obs, n_states, n_static), -jnp.log(n_obs))
            log_marg_obs_ch_init = jnp.full((n_obs, n_states), -jnp.log(n_obs))

            def body_theta_dep(_, carry):
                log_obs_ch, log_marg_obs_ch = carry
                log_obs_kernels = (log_B_c + log_obs_ch
                                   + safe_log_div(log_obs_ch, log_marg_obs_ch[:, :, None]))
                raw_log_obs_ch = log_obs_kernels - logsumexp(
                    log_obs_kernels, axis=0, keepdims=True)

                kernel_with_prior = log_obs_kernels + log_prior_theta[None, None, :]
                theta_marg = logsumexp(kernel_with_prior, axis=2)
                raw_log_marg_obs_ch = theta_marg - logsumexp(theta_marg, axis=0, keepdims=True)

                new_log_obs_ch = damp_log_channel(log_obs_ch, raw_log_obs_ch, damping, cond_axis=0)
                new_log_marg_obs_ch = damp_log_channel(log_marg_obs_ch, raw_log_marg_obs_ch, damping, cond_axis=0)
                return (new_log_obs_ch, new_log_marg_obs_ch)

            log_obs_ch, log_marg_obs_ch = lax.fori_loop(
                0, n_iterations, body_theta_dep, (log_obs_ch_init, log_marg_obs_ch_init))

            # Compute obs->x contribution
            log_obs_kernels = (log_B_c + log_obs_ch
                               + safe_log_div(log_obs_ch, log_marg_obs_ch[:, :, None]))
            terms = log_obs_kernels + log_prior_theta[None, None, :]
            log_per_c = logsumexp(terms, axis=(0, 2))  # (n_states,)
        else:
            # Theta-independent: (n_obs, n_states)
            n_obs, _ = log_B_c.shape
            log_obs_ch_init = jnp.full((n_obs, n_states), -jnp.log(n_obs))

            def body_theta_indep(_, log_obs_ch):
                log_obs_kernels = log_B_c + log_obs_ch
                raw_log_obs_ch = log_obs_kernels - logsumexp(
                    log_obs_kernels, axis=0, keepdims=True)
                return damp_log_channel(log_obs_ch, raw_log_obs_ch, damping, cond_axis=0)

            log_obs_ch = lax.fori_loop(0, n_iterations, body_theta_indep, log_obs_ch_init)

            # Compute obs->x contribution
            log_obs_kernels = log_B_c + log_obs_ch
            log_per_c = logsumexp(log_obs_kernels, axis=0)  # (n_states,)

        log_obs_to_x = log_obs_to_x + log_per_c

    log_obs_to_x = log_obs_to_x - logsumexp(log_obs_to_x)
    return log_obs_to_x


def _compute_terminal_goal(log_C, log_theta):
    """Compute terminal backward init by marginalizing C(x, theta) over theta."""
    terms = log_C + log_theta[None, :]
    log_goal = logsumexp(terms, axis=1)
    return log_goal - logsumexp(log_goal)


@partial(jax.jit, static_argnums=(5, 6, 7))
def _aif_planning_precomp(q_current_state, q_static_state, transition_tensor,
                           B_list, goal, horizon, n_iterations, theta_mask,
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
        log_goal = _compute_terminal_goal(log_C, log_prior_theta)
    else:
        log_goal = safe_log(goal)

    log_T = safe_log(transition_tensor)
    log_T_kernel = log_T.transpose(1, 0, 2, 3)
    log_base = logsumexp(
        log_T_kernel + log_prior_theta[None, None, :, None], axis=2
    )

    # Precompute obs->x message
    log_B_list = [safe_log(B_c) for B_c in B_list]
    log_obs_to_x_single = _precompute_obs_channels(
        log_B_list, log_prior_theta, theta_mask, n_iterations, damping)

    log_local_to_x = jnp.broadcast_to(
        log_obs_to_x_single[None, :], (horizon + 1, n_states))

    # Initialize
    q_u = jnp.zeros((horizon, n_actions))
    log_fwd_prev = jnp.zeros((horizon + 1, n_states))
    log_bwd_prev = jnp.zeros((horizon + 1, n_states))
    log_r_ux = jnp.full((horizon, n_states, n_actions), -jnp.log(n_actions))
    log_dyn_channels = jnp.full(
        (horizon, n_states, n_states, n_actions), -jnp.log(n_states))

    def body_fn(_, carry):
        q_u, log_fwd_prev, log_bwd_prev, log_r_ux, log_dyn_channels = carry

        dyn_valid = log_dyn_channels > LOG_ZERO / 2
        neg_dyn_ch = jnp.where(dyn_valid, -log_dyn_channels, 0.0)
        base_4d = log_base[None] + neg_dyn_ch + log_r_ux[:, :, None, :]
        base_4d = jnp.where(dyn_valid, base_4d, LOG_ZERO)

        log_reduced_per_t = base_4d.transpose(0, 2, 1, 3)

        log_fwd_msgs = forward_pass(
            log_reduced_per_t, log_q0, log_action_prior, log_local_to_x, horizon,
            log_prev_fwd=log_fwd_prev, msg_damping=damping
        )
        log_bwd_msgs, q_u_new = backward_pass(
            log_reduced_per_t, log_fwd_msgs, log_goal, log_action_prior,
            log_local_to_x, horizon,
            log_prev_bwd=log_bwd_prev, msg_damping=damping
        )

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

        new_log_r_ux = damp_log_channel(log_r_ux, raw_log_r_ux, damping, cond_axis=2)
        new_log_dyn_channels = damp_log_channel(
            log_dyn_channels, raw_log_dyn_channels, damping, cond_axis=2)

        return (q_u_new, log_fwd_msgs, log_bwd_msgs, new_log_r_ux, new_log_dyn_channels)

    init_carry = (q_u, log_fwd_prev, log_bwd_prev, log_r_ux, log_dyn_channels)
    q_u, _, _, _, _ = lax.fori_loop(0, n_iterations, body_fn, init_carry)

    action_dist = q_u[0]
    action_dist = action_dist / (action_dist.sum() + 1e-10)
    return action_dist


def _aif_planning_dense(q_current_state, q_static_state, transition_tensor,
                         B_list, goal, horizon, n_iterations, theta_mask,
                         damping=0.25):
    """AIF planning with obs channels in carry.

    Note: This is currently implemented identically to precomp for simplicity.
    A full implementation would maintain per-channel obs channels.

    Returns:
        action_dist: (n_actions,) probability distribution over first action
    """
    # For now, delegate to precomp version
    return _aif_planning_precomp(
        q_current_state, q_static_state, transition_tensor,
        B_list, goal, horizon, n_iterations, theta_mask, damping
    )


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
        B_list: list[jnp.ndarray],
        goal: jnp.ndarray | Goal,
        horizon: int,
        theta_mask: list[bool] | None = None,
    ) -> jnp.ndarray:
        """Plan action given current beliefs and goal.

        Args:
            q_state: (n_states,) current state belief.
            q_static: (n_static,) current theta belief.
            T: Transition tensor.
            B_list: List of per-channel observation tensors.
            goal: Either a raw goal array (1D or 2D) or a Goal object
                  with C_state and/or C_obs preferences.
            horizon: Planning horizon.
            theta_mask: Per-channel flag indicating theta-dependence.
                If None, inferred from tensor dimensions.

        Returns:
            (n_actions,) action distribution.
        """
        if theta_mask is None:
            theta_mask = tuple(B_c.ndim == 3 for B_c in B_list)
        else:
            theta_mask = tuple(theta_mask)

        # Convert Goal object to raw goal array
        if is_goal_object(goal):
            goal_array = self._resolve_goal(goal, B_list, q_static, theta_mask)
        else:
            goal_array = goal

        if self._precompute_obs:
            return _aif_planning_precomp(
                q_state, q_static, T, B_list, goal_array,
                horizon, self._n_iterations, theta_mask, self._damping,
            )
        else:
            return _aif_planning_dense(
                q_state, q_static, T, B_list, goal_array,
                horizon, self._n_iterations, theta_mask, self._damping,
            )

    def _resolve_goal(
        self,
        goal: Goal,
        B_list: list[jnp.ndarray],
        q_static: jnp.ndarray,
        theta_mask: list[bool],
    ) -> jnp.ndarray:
        """Convert Goal object to raw goal array.

        Combines state preferences and observation preferences into a single
        state-space goal tensor.
        """
        n_states = B_list[0].shape[1]
        log_B_list = [safe_log(B_c) for B_c in B_list]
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
            log_obs_pref = compute_obs_pref_to_x_msgs(goal.C_obs, log_B_list, log_theta, theta_mask)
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
