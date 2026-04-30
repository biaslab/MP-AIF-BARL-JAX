"""Bayesian state inference for POMDPs.

Implements single-step Bayesian filtering: predict via transition model,
then update with observation likelihood. Maintains joint posterior over
hidden state x and static configuration theta.

Supports theta-aware inference: observation channels marked as theta-independent
(e.g., position) contribute to state inference but not to theta inference.

Reference: MinigridMP-AIF-JAX/agents/frozen_lake_agent.py _infer_state()
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
from jax import nn

if TYPE_CHECKING:
    from learningpomdp.observations import ModalityRegistry

EPSILON = 1e-12


def bayesian_state_update(
    q_state: jnp.ndarray,
    q_static: jnp.ndarray,
    T: jnp.ndarray,
    B_list: list[jnp.ndarray],
    obs: jnp.ndarray,
    action_onehot: jnp.ndarray,
    registry: ModalityRegistry | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Single-step Bayesian state and theta update.

    1. Predict x_new from x_old via transition.
    2. Compute observation likelihood per channel.
    3. Form joint posterior and marginalize.

    Theta-aware inference: when registry is provided, channels marked as
    theta-INDEPENDENT contribute only to state inference, not theta inference.
    This prevents uninformative channels (like position) from spuriously
    affecting theta beliefs.

    Args:
        q_state: (n_states,) prior belief over hidden state.
        q_static: (n_static,) belief over static configuration theta.
        T: (n_states_new, n_states_old, n_static, n_actions) transition tensor.
        B_list: List of observation tensors per modality.
            - Theta-independent: (n_obs, n_states)
            - Theta-dependent: (n_obs, n_states, n_static)
        obs: Observation vector — concatenation of per-channel observations.
        action_onehot: (n_actions,) one-hot encoding of previous action.
        registry: Optional modality registry for theta-aware inference.
            When provided, uses registry.theta_dependent_mask.

    Returns:
        q_state_new: (n_states,) posterior over hidden state.
        q_static_new: (n_static,) posterior over theta.
    """
    n_states = q_state.shape[0]
    n_static = q_static.shape[0]
    n_channels = len(B_list)

    # Extract theta mask from registry or infer from tensor shapes
    if registry is not None:
        theta_mask = registry.theta_dependent_mask
    else:
        # Infer from tensor dimensions: 3D = theta-dependent, 2D = theta-independent
        theta_mask = [B_c.ndim == 3 for B_c in B_list]

    # 1. Predict joint q(x_new, theta | obs_<t, action):
    #    q(x_new, theta) propto q(theta) * sum_{x_old} T(x_new|x_old,theta,a) q(x_old)
    #    Marginalizing T over theta first (the previous formulation) loses
    #    theta information when T itself is theta-dependent (e.g., door-code's
    #    door-outcome transitions); the joint must be kept until the
    #    observation likelihood is folded in.
    predicted_state_per_theta = jnp.einsum(
        "ijkl,j,l->ik",
        T, q_state, action_onehot,
    )  # (n_states_new, n_static)
    predicted_joint = predicted_state_per_theta * q_static[None, :]
    predicted_joint = predicted_joint / (predicted_joint.sum() + EPSILON)

    # 2. Observation log-likelihood per channel
    log_lik_joint = jnp.zeros((n_states, n_static))

    offset = 0
    for c, B_c in enumerate(B_list):
        n_obs = B_c.shape[0]
        obs_c = obs[offset:offset + n_obs]
        log_B_c = jnp.log(B_c + EPSILON)

        if theta_mask[c]:
            # Theta-dependent: B_c is (n_obs, n_states, n_static)
            log_lik_c = jnp.einsum("o,osx->sx", obs_c, log_B_c)  # (n_states, n_static)
            log_lik_joint = log_lik_joint + log_lik_c
        else:
            # Theta-independent: B_c is (n_obs, n_states)
            log_lik_x = jnp.einsum("o,os->s", obs_c, log_B_c)  # (n_states,)
            # Broadcast to joint (doesn't affect theta)
            log_lik_joint = log_lik_joint + log_lik_x[:, None]

        offset += n_obs

    # 3. Joint posterior: q(x, theta | obs) propto B(obs | x, theta) * q(x, theta | obs_<t)
    log_joint = log_lik_joint + jnp.log(predicted_joint + EPSILON)

    # Marginalize
    log_q_x = jnp.logaddexp.reduce(log_joint, axis=1)
    q_state_new = nn.softmax(log_q_x)

    log_q_theta = jnp.logaddexp.reduce(log_joint, axis=0)
    q_static_new = nn.softmax(log_q_theta)

    return q_state_new, q_static_new
