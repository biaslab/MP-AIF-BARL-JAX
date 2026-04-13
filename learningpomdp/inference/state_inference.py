"""Bayesian state inference for POMDPs.

Implements single-step Bayesian filtering: predict via transition model,
then update with observation likelihood. Maintains joint posterior over
hidden state x and static configuration theta.

Reference: MinigridMP-AIF-JAX/agents/frozen_lake_agent.py _infer_state()
"""

import jax.numpy as jnp
from jax import nn

EPSILON = 1e-12


def bayesian_state_update(
    q_state: jnp.ndarray,
    q_static: jnp.ndarray,
    T: jnp.ndarray,
    B: jnp.ndarray,
    obs: jnp.ndarray,
    action_onehot: jnp.ndarray,
    obs_channel_sizes: list[int] | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Single-step Bayesian state and theta update.

    1. Predict x_new from x_old via transition.
    2. Compute observation likelihood.
    3. Form joint posterior and marginalize.

    Args:
        q_state: (n_states,) prior belief over hidden state.
        q_static: (n_static,) belief over static configuration theta.
        T: (n_states_new, n_states_old, n_static, n_actions) transition tensor.
        B: (n_channels, n_obs_types, n_states, n_static) observation tensor.
        obs: Observation vector — concatenation of per-channel observations.
        action_onehot: (n_actions,) one-hot encoding of previous action.
        obs_channel_sizes: List of observation sizes per channel. If None,
            assumed to be [n_states, 2] (location + cue for T-Maze).

    Returns:
        q_state_new: (n_states,) posterior over hidden state.
        q_static_new: (n_static,) posterior over theta.
    """
    n_states = q_state.shape[0]
    n_channels = B.shape[0]

    # 1. Predict: P(x_new) = sum_{x_old, theta, a} T * q(x_old) * q(theta) * a
    predicted = jnp.einsum(
        "ijkl,j,k,l->i",
        T, q_state, q_static, action_onehot,
    )
    predicted = predicted / (predicted.sum() + EPSILON)

    # 2. Observation log-likelihood per channel
    # Parse observation vector into per-channel pieces
    if obs_channel_sizes is None:
        obs_channel_sizes = [n_states, 2]

    log_likelihood = jnp.zeros((n_states, q_static.shape[0]))

    offset = 0
    for c in range(n_channels):
        size = obs_channel_sizes[c]
        obs_c = obs[offset:offset + size]
        # B[c] has shape (n_obs_types, n_states, n_static)
        # obs_c has shape (size,) — may be one-hot or probabilistic
        # log P(obs_c | x, theta) = sum_o obs_c[o] * log B[c, o, x, theta]
        log_B_c = jnp.log(B[c, :size, :, :] + EPSILON)  # (size, n_states, n_static)
        log_lik_c = jnp.einsum("o,oxs->xs", obs_c, log_B_c)
        log_likelihood = log_likelihood + log_lik_c
        offset += size

    # 3. Joint posterior: P(x, theta | obs) proportional to lik * prior
    log_joint = (
        log_likelihood
        + jnp.log(predicted + EPSILON)[:, None]
        + jnp.log(q_static + EPSILON)[None, :]
    )

    # Marginalize
    log_q_x = jnp.logaddexp.reduce(log_joint, axis=1)
    q_state_new = nn.softmax(log_q_x)

    log_q_theta = jnp.logaddexp.reduce(log_joint, axis=0)
    q_static_new = nn.softmax(log_q_theta)

    return q_state_new, q_static_new
