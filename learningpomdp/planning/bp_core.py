"""Shared belief propagation infrastructure for planning.

Ported from MinigridMP-AIF-JAX/inference/region_extended_loopy_bp.py.
All internal computation is in log-space.
"""

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.special import logsumexp

from .messages import LOG_ZERO


# =============================================================================
# Channel damping
# =============================================================================


def damp_log_channel(log_old, log_new, damping, cond_axis):
    """Geometric damping of log-space channels.

    damped = (1-alpha)*log_old + alpha*log_new

    damping=1.0 -> use new channels (no damping)
    damping=0.5 -> geometric mean in probability space
    """
    damped = (1.0 - damping) * log_old + damping * log_new

    valid = (log_old > LOG_ZERO / 2) | (log_new > LOG_ZERO / 2)
    damped = jnp.where(valid, damped, LOG_ZERO)

    normalizer = logsumexp(damped, axis=cond_axis, keepdims=True)
    return jnp.where(valid, damped - normalizer, LOG_ZERO)


# =============================================================================
# Reduced tensors
# =============================================================================


def compute_log_reduced(log_kernels, log_cavity):
    """Compute per-timestep reduced tensors from dynamics kernels (log-space).

    reduced[t](x_new, x_old, u) = sum_theta kernel_t(x_old, x_new, theta, u) * cavity[t](theta)

    Args:
        log_kernels: (T, x_old, x_new, theta, u) log dynamics kernels
        log_cavity: (T, n_static) log per-timestep cavity beliefs on theta

    Returns:
        (T, x_new, x_old, u) per-timestep log reduced tensors
    """
    terms = log_kernels + log_cavity[:, None, None, :, None]
    result = logsumexp(terms, axis=3)  # (T, x_old, x_new, u)
    return result.transpose(0, 2, 1, 3)  # (T, x_new, x_old, u)


# =============================================================================
# Forward/backward passes
# =============================================================================


def forward_pass(log_reduced_per_t, log_q_x0, log_action_prior, log_obs_to_x,
                 horizon, log_prev_fwd=None, msg_damping=1.0):
    """Forward pass with obs->x message injection (log-space).

    Args:
        log_reduced_per_t: (T, x_new, x_old, u)
        log_q_x0: (n_states,) log initial state belief
        log_action_prior: (n_actions,) log prior over actions
        log_obs_to_x: (T+1, n_states) log messages from obs factors to x
        horizon: T
        log_prev_fwd: (T+1, n_states) previous iteration's fwd messages (optional)
        msg_damping: float, inertial damping weight (1.0 = no damping)

    Returns:
        log_fwd_msgs: (T+1, n_states) log forward messages
    """
    n_states = log_q_x0.shape[0]
    log_fwd = jnp.zeros((horizon + 1, n_states))
    log_fwd = log_fwd.at[0].set(log_q_x0)

    def body_fn(t, log_fwd):
        log_x_msg = log_fwd[t] + log_obs_to_x[t]
        terms = (log_reduced_per_t[t]
                 + log_x_msg[None, :, None]
                 + log_action_prior[None, None, :])
        log_q_next = logsumexp(terms, axis=(1, 2))
        log_q_next = log_q_next - logsumexp(log_q_next)
        if log_prev_fwd is not None:
            log_q_next = (1.0 - msg_damping) * log_prev_fwd[t + 1] + msg_damping * log_q_next
            log_q_next = log_q_next - logsumexp(log_q_next)
        return log_fwd.at[t + 1].set(log_q_next)

    return lax.fori_loop(0, horizon, body_fn, log_fwd)


def backward_pass(log_reduced_per_t, log_fwd_msgs, log_goal, log_action_prior,
                  log_obs_to_x, horizon, log_prev_bwd=None, msg_damping=1.0):
    """Backward pass with obs->x message injection (log-space).

    Returns:
        log_bwd_msgs: (T+1, n_states) log backward messages
        q_u: (T, n_actions) action marginals (probability space)
    """
    n_states = log_goal.shape[0]
    n_actions = log_action_prior.shape[0]
    log_bwd = jnp.zeros((horizon + 1, n_states))
    log_bwd = log_bwd.at[horizon].set(log_goal)
    q_u = jnp.zeros((horizon, n_actions))

    def body_fn(carry, t):
        log_bwd, q_u = carry
        log_bwd_t1 = log_bwd[t + 1] + log_obs_to_x[t + 1]

        # Action marginal
        log_fwd_t = log_fwd_msgs[t] + log_obs_to_x[t]
        terms = (log_reduced_per_t[t]
                 + log_bwd_t1[:, None, None]
                 + log_fwd_t[None, :, None])
        log_msg_to_u = logsumexp(terms, axis=(0, 1))
        q_u_t = jax.nn.softmax(log_msg_to_u + log_action_prior)
        q_u = q_u.at[t].set(q_u_t)

        # Backward message to x_t
        terms_bwd = (log_reduced_per_t[t]
                     + log_bwd_t1[:, None, None]
                     + log_action_prior[None, None, :])
        log_bwd_t = logsumexp(terms_bwd, axis=(0, 2))
        log_bwd_t = log_bwd_t - logsumexp(log_bwd_t)
        if log_prev_bwd is not None:
            log_bwd_t = (1.0 - msg_damping) * log_prev_bwd[t] + msg_damping * log_bwd_t
            log_bwd_t = log_bwd_t - logsumexp(log_bwd_t)
        log_bwd = log_bwd.at[t].set(log_bwd_t)

        return (log_bwd, q_u), None

    (log_bwd, q_u), _ = lax.scan(
        body_fn, (log_bwd, q_u), jnp.arange(horizon - 1, -1, -1)
    )

    return log_bwd, q_u


# =============================================================================
# Messages to/from theta
# =============================================================================


def compute_dyn_to_theta_msgs(log_dyn_kernels, log_fwd_msgs, log_bwd_msgs,
                               log_obs_to_x, log_action_prior, horizon):
    """Compute messages from each dynamics factor to theta (log-space).

    Args:
        log_dyn_kernels: (T, x_old, x_new, theta, u)
        log_fwd_msgs: (T+1, n_states)
        log_bwd_msgs: (T+1, n_states)
        log_obs_to_x: (T+1, n_states)
        log_action_prior: (n_actions,)
        horizon: T

    Returns:
        log_dyn_to_theta: (T, n_static) log-space messages
    """
    log_fwd_t = (log_fwd_msgs[:-1] + log_obs_to_x[:-1])[:, :, None, None, None]
    log_bwd_t1 = (log_bwd_msgs[1:] + log_obs_to_x[1:])[:, None, :, None, None]

    terms = (log_dyn_kernels
             + log_fwd_t
             + log_bwd_t1
             + log_action_prior[None, None, None, None, :])
    return logsumexp(terms, axis=(1, 2, 4))


def compute_obs_to_x_msgs(log_obs_kernels, log_cavity_obs, theta_mask=None):
    """Compute messages from observation factors to x variables (log-space).

    Args:
        log_obs_kernels: List of per-channel kernels:
          - Theta-independent: (T+1, n_obs, n_states)
          - Theta-dependent: (T+1, n_obs, n_states, n_static)
        log_cavity_obs: (T+1, n_channels, n_static) per-channel cavity beliefs
        theta_mask: Per-channel flag indicating theta-dependence.

    Returns:
        log_obs_to_x: (T+1, n_states) log-normalized messages (product over channels)
    """
    if theta_mask is None:
        # Infer from kernel dimensions
        theta_mask = [k.ndim == 4 for k in log_obs_kernels]

    T_plus_1 = log_obs_kernels[0].shape[0]
    n_states = log_obs_kernels[0].shape[2]
    log_obs_to_x = jnp.zeros((T_plus_1, n_states))

    for c, log_k_c in enumerate(log_obs_kernels):
        if theta_mask[c]:
            # Theta-dependent: (T+1, n_obs, n_states, n_static)
            # log_cavity_obs[:, c]: (T+1, n_static)
            terms = log_k_c + log_cavity_obs[:, c, None, None, :]  # (T+1, n_obs, n_states, n_static)
            log_per_c = logsumexp(terms, axis=(1, 3))  # (T+1, n_states)
        else:
            # Theta-independent: (T+1, n_obs, n_states)
            log_per_c = logsumexp(log_k_c, axis=1)  # (T+1, n_states)

        log_obs_to_x = log_obs_to_x + log_per_c

    log_obs_to_x = log_obs_to_x - logsumexp(log_obs_to_x, axis=1, keepdims=True)
    return log_obs_to_x


def compute_obs_to_theta_msgs(log_obs_kernels, log_fwd_msgs, log_bwd_msgs,
                               log_obs_to_x, log_extra_to_x=None,
                               theta_dependent_mask=None, n_static=None):
    """Compute per-channel messages from observation factors to theta (log-space).

    When log_extra_to_x is provided (e.g. pref_to_x), it is included in the
    x belief so that the cavity correctly includes all non-obs messages.

    Theta-independent channels (where mask is False) return uniform messages,
    since they carry no information about theta.

    Args:
        log_obs_kernels: List of per-channel kernels:
          - Theta-independent: (T+1, n_obs, n_states)
          - Theta-dependent: (T+1, n_obs, n_states, n_static)
        log_fwd_msgs: (T+1, n_states)
        log_bwd_msgs: (T+1, n_states)
        log_obs_to_x: (T+1, n_states)
        log_extra_to_x: Optional (T+1, n_states) extra messages
        theta_dependent_mask: Per-channel flag indicating theta-dependence.
            If None, inferred from kernel dimensions.
        n_static: Number of theta values. Required when all modalities are
            theta-independent; otherwise inferred from kernel shapes.

    Returns:
        log_obs_to_theta: (T+1, n_channels, n_static) per-channel log-space messages
    """
    if theta_dependent_mask is None:
        theta_dependent_mask = [k.ndim == 4 for k in log_obs_kernels]

    T_plus_1 = log_obs_kernels[0].shape[0]
    n_channels = len(log_obs_kernels)
    # Infer n_static from first theta-dependent channel, or use provided value
    if n_static is None:
        n_static = 1
        for c, is_theta_dep in enumerate(theta_dependent_mask):
            if is_theta_dep:
                n_static = log_obs_kernels[c].shape[3]
                break

    log_x_belief = log_fwd_msgs + log_bwd_msgs
    if log_extra_to_x is not None:
        log_x_belief = log_x_belief + log_extra_to_x

    log_per_k = jnp.zeros((T_plus_1, n_channels, n_static))

    for c, log_k_c in enumerate(log_obs_kernels):
        if theta_dependent_mask[c]:
            # Theta-dependent: (T+1, n_obs, n_states, n_static)
            # log_x_belief: (T+1, n_states)
            terms = log_k_c + log_x_belief[:, None, :, None]  # (T+1, n_obs, n_states, n_static)
            log_msg_c = logsumexp(terms, axis=(1, 2))  # (T+1, n_static)
        else:
            # Theta-independent: uniform (uninformative) message
            log_msg_c = jnp.zeros((T_plus_1, n_static))

        log_per_k = log_per_k.at[:, c, :].set(log_msg_c)

    return log_per_k


def compute_obs_pref_to_x_msgs(log_C_obs, log_B_list, log_theta_belief, theta_mask):
    """Compute state-space message from observation preferences.

    For observation preference C_obs(y) in channel k, the backward message is:
        p(x) propto sum_{y,theta} C_obs(y) * B(y|x,theta) * q(theta)

    This enables "prefer observing y_reward = positive" style goals.

    Args:
        log_C_obs: Dict mapping channel index to (n_obs,) log-preferences.
        log_B_list: List of per-channel log observation tensors:
          - Theta-independent: (n_obs, n_states)
          - Theta-dependent: (n_obs, n_states, n_static)
        log_theta_belief: (n_static,) log theta belief.
        theta_mask: Per-channel flag indicating theta-dependence.

    Returns:
        log_msg: (n_states,) log-normalized message to state variable.
    """
    n_states = log_B_list[0].shape[1]
    log_msg = jnp.zeros(n_states)

    for ch, log_c in log_C_obs.items():
        log_B_ch = log_B_list[ch]

        if theta_mask[ch]:
            # Theta-dependent: (n_obs, n_states, n_static)
            # terms[o, x, theta] = log_c[o] + log_B[o, x, theta] + log_theta[theta]
            terms = (log_c[:, None, None]
                     + log_B_ch
                     + log_theta_belief[None, None, :])
            # Sum over obs types and theta
            log_msg = log_msg + logsumexp(terms, axis=(0, 2))
        else:
            # Theta-independent: (n_obs, n_states)
            # terms[o, x] = log_c[o] + log_B[o, x]
            terms = log_c[:, None] + log_B_ch
            # Sum over obs types
            log_msg = log_msg + logsumexp(terms, axis=0)

    return log_msg - logsumexp(log_msg)


def compute_pref_to_x_msgs(log_C, log_cavity_pref):
    """Compute messages from preference factors to x variables (log-space).

    Args:
        log_C: (n_states, n_static) log preference factor C(x, theta)
        log_cavity_pref: (T+1, n_static) log cavity beliefs for pref factors

    Returns:
        log_pref_to_x: (T+1, n_states) log-normalized messages
    """
    terms = log_C[None, :, :] + log_cavity_pref[:, None, :]  # (T+1, n_states, n_static)
    log_pref_to_x = logsumexp(terms, axis=2)  # (T+1, n_states)
    return log_pref_to_x - logsumexp(log_pref_to_x, axis=1, keepdims=True)


def compute_pref_to_theta_msgs(log_C, log_fwd_msgs, log_bwd_msgs, log_obs_to_x):
    """Compute messages from preference factors to theta (log-space).

    The x belief for pref->theta at time t is fwd[t]*bwd[t]*obs_to_x[t],
    which excludes pref_to_x[t] (correct cavity).

    Returns:
        log_pref_to_theta: (T+1, n_static) log-space messages
    """
    log_x_belief = log_fwd_msgs + log_bwd_msgs + log_obs_to_x  # (T+1, n_states)
    terms = log_C[None, :, :] + log_x_belief[:, :, None]  # (T+1, n_states, n_static)
    return logsumexp(terms, axis=1)  # (T+1, n_static)


# =============================================================================
# Theta cavities
# =============================================================================


def compute_theta_cavities_extended(log_prior, log_dyn_to_theta, log_obs_to_theta,
                                     log_pref_to_theta=None):
    """Compute cavity messages for theta via forward-backward prefix sums.

    For obs cavities, each channel gets its own cavity that excludes only its
    own message, not all observation messages at that timestep. This is correct
    loopy BP semantics for multiple observation factors connected to theta.

    Args:
        log_prior: (n_static,) log prior on theta
        log_dyn_to_theta: (T, n_static) dynamics-to-theta messages
        log_obs_to_theta: (T+1, n_fov, n_static) per-channel obs-to-theta messages
        log_pref_to_theta: (T+1, n_static) optional pref-to-theta messages

    Returns:
        log_cavity_dyn: (T, n_static)
        log_cavity_obs: (T+1, n_fov, n_static) per-channel cavities
        log_cavity_pref: (T+1, n_static) only when log_pref_to_theta provided
    """
    T_plus_1, n_fov, n_static = log_obs_to_theta.shape
    zeros = jnp.zeros((1, n_static))

    # Total messages (sum over time AND channels for obs)
    total_dyn = log_dyn_to_theta.sum(axis=0)  # (n_static,)
    total_obs = log_obs_to_theta.sum(axis=(0, 1))  # (n_static,) — all channels, all timesteps
    total_pref = log_pref_to_theta.sum(axis=0) if log_pref_to_theta is not None else jnp.zeros(n_static)

    # Dyn cavities: exclude dyn[t], include ALL obs + all pref
    base_dyn = log_prior + total_obs + total_pref
    dyn_fwd = jnp.concatenate([zeros, jnp.cumsum(log_dyn_to_theta, axis=0)[:-1]]) + base_dyn
    dyn_bwd = jnp.concatenate([jnp.cumsum(log_dyn_to_theta[::-1], axis=0)[::-1][1:], zeros])
    log_cavity_dyn = dyn_fwd + dyn_bwd
    log_cavity_dyn = log_cavity_dyn - logsumexp(log_cavity_dyn, axis=1, keepdims=True)

    # Obs cavities: exclude obs[t,k], include all dyn + all pref + obs[t,k' != k] + obs[other t]
    # = (prior + total_dyn + total_pref + total_obs) - obs[t,k]
    # = base_obs_full - obs[t,k]
    base_obs_full = log_prior + total_dyn + total_pref + total_obs  # (n_static,)
    log_cavity_obs = base_obs_full[None, None, :] - log_obs_to_theta  # (T+1, n_fov, n_static)
    log_cavity_obs = log_cavity_obs - logsumexp(log_cavity_obs, axis=2, keepdims=True)

    if log_pref_to_theta is None:
        return log_cavity_dyn, log_cavity_obs

    # Pref cavities: exclude pref[t], include all dyn + all obs
    base_pref = log_prior + total_dyn + total_obs
    pref_fwd = jnp.concatenate([zeros, jnp.cumsum(log_pref_to_theta, axis=0)[:-1]]) + base_pref
    pref_bwd = jnp.concatenate([jnp.cumsum(log_pref_to_theta[::-1], axis=0)[::-1][1:], zeros])
    log_cavity_pref = pref_fwd + pref_bwd
    log_cavity_pref = log_cavity_pref - logsumexp(log_cavity_pref, axis=1, keepdims=True)

    return log_cavity_dyn, log_cavity_obs, log_cavity_pref


# =============================================================================
# Region beliefs
# =============================================================================


def compute_dyn_region_beliefs(log_dyn_kernels, log_fwd_msgs, log_bwd_msgs,
                                log_obs_to_x, log_cavity_dyn, log_action_prior):
    """Compute region beliefs for dynamics factors (unnormalized log-space).

    Returns:
        (T, x_old, x_new, theta, u) unnormalized log beliefs
    """
    log_fwd_t = (log_fwd_msgs[:-1] + log_obs_to_x[:-1])[:, :, None, None, None]
    log_bwd_t1 = (log_bwd_msgs[1:] + log_obs_to_x[1:])[:, None, :, None, None]

    return (log_dyn_kernels
            + log_fwd_t
            + log_bwd_t1
            + log_cavity_dyn[:, None, None, :, None]
            + log_action_prior[None, None, None, None, :])
