"""Bayesian state inference for POMDPs.

Implements single-step Bayesian filtering: predict via transition model,
then update with observation likelihood. Maintains joint posterior over
hidden state x and (possibly factored) static configuration θ.

Supports theta-aware inference: observation channels marked as
theta-independent (e.g., position) contribute to state inference but not
to theta inference.

Spec-aware: ThetaSpec / FactorSpecs are required. The filter materializes
a rank-(1 + n_components) joint posterior of shape
(n_states, *component_sizes) internally and returns the θ marginal at
that same rank. For the M1/M2 single-component case
(component_sizes=(n_static,) and all factors seeing component 0 or none),
this collapses to a rank-2 joint and a rank-1 θ marginal — the legacy
shapes — and produces byte-identical math.

Reference: MinigridMP-AIF-JAX/agents/frozen_lake_agent.py _infer_state()
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import jax.numpy as jnp
from jax import nn
from jax.scipy.special import logsumexp

from learningpomdp.factors import FactorSpec, ThetaSpec, align_to_full_components

if TYPE_CHECKING:
    from learningpomdp.observations import ModalityRegistry

EPSILON = 1e-12


def reset_episode_theta(
    q_static: jnp.ndarray, theta_spec: ThetaSpec
) -> jnp.ndarray:
    """Re-uniform the per-episode component axes of q(θ).

    Marginalizes out the components listed in
    `theta_spec.episode_reset_components` (preserving any joint distribution
    over the persistent components) and restores a uniform prior on those
    axes. Used between episodes inside a block: the persistent posterior
    carries over, the per-episode prior resets to flat.

    Identity when `episode_reset_components` is empty.
    """
    axes = tuple(theta_spec.episode_reset_components)
    if not axes:
        return q_static
    q = q_static.reshape(theta_spec.component_sizes)
    q_marg = q.sum(axis=axes, keepdims=True)
    uniform_factor = math.prod(theta_spec.component_sizes[i] for i in axes)
    return jnp.broadcast_to(q_marg / uniform_factor, q.shape)


def bayesian_state_update(
    q_state: jnp.ndarray,
    q_static: jnp.ndarray,
    T: jnp.ndarray,
    B_list: list[jnp.ndarray],
    obs: jnp.ndarray,
    action_onehot: jnp.ndarray,
    theta_spec: ThetaSpec,
    t_factor_spec: FactorSpec,
    b_factor_specs: tuple[FactorSpec, ...],
    registry: "ModalityRegistry | None" = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Single-step Bayesian state and theta update.

    1. Predict x_new from x_old via transition.
    2. Compute observation likelihood per channel.
    3. Form joint posterior and marginalize.

    Args:
        q_state: (n_states,) prior belief over hidden state.
        q_static: prior belief over θ. Either rank-1 flat shape
            (n_static,) or rank-(n_components) shape
            (*theta_spec.component_sizes,); reshaped internally either way.
        T: Transition tensor with θ axes laid out per `t_factor_spec`.
            Single-component default: (n_states_new, n_states_old, n_static, n_actions).
        B_list: Per-modality observation tensors. Each is shaped
            (n_obs, n_states, *b_factor_spec.shape_for(θ)) or
            (n_obs, n_states) when θ-independent.
        obs: Observation vector — concatenation of per-channel obs.
        action_onehot: (n_actions,) one-hot encoding of previous action.
        theta_spec: Required θ-space spec.
        t_factor_spec: Required FactorSpec for T.
        b_factor_specs: Required per-channel FactorSpecs.
        registry: Optional modality registry (informational only).

    Returns:
        q_state_new: (n_states,) posterior over hidden state.
        q_static_new: rank-(n_components) posterior over θ shaped
            (*theta_spec.component_sizes,). Single-component envs get
            (n_static,) — flat.
    """
    n_states = q_state.shape[0]

    # 1. Predict joint q(x_new, θ | obs_<t, action) under factored prior:
    #    q(x_new, θ) ∝ q(θ) · sum_{x_old} T(x_new|x_old, θ_components_T, u) · q(x_old)
    # T shape: (n_states_new, n_states_old, *t_factor_spec.shape_for(θ), n_actions).
    # Contract last axis (n_actions) with action_onehot:
    T_action = jnp.tensordot(T, action_onehot, axes=([T.ndim - 1], [0]))
    # T_action shape: (n_states_new, n_states_old, *t_factor_spec.shape_for(θ))
    # Contract axis 1 (n_states_old) with q_state:
    predicted_state_per_theta = jnp.tensordot(T_action, q_state, axes=([1], [0]))
    # predicted_state_per_theta shape: (n_states_new, *t_factor_spec.shape_for(θ))

    # Broadcast onto the full (*component_sizes) θ-axes layout:
    predicted_aligned = align_to_full_components(
        predicted_state_per_theta, t_factor_spec, theta_spec, leading_axes=1
    )
    # predicted_aligned shape: (n_states_new, *all_components_or_1)

    # Form joint with the factored θ prior:
    # q_static may arrive flat (n_static,) or already factored
    # (*component_sizes,); reshape works either way.
    q_static_factored = q_static.reshape(theta_spec.component_sizes)
    predicted_joint = predicted_aligned * q_static_factored[None]
    # predicted_joint shape: (n_states_new, *theta_spec.component_sizes)
    predicted_joint = predicted_joint / (predicted_joint.sum() + EPSILON)

    # 2. Observation log-likelihood per channel — accumulate onto the full
    # joint shape via broadcasted alignment.
    log_lik_joint = jnp.zeros((n_states,) + theta_spec.component_sizes)

    offset = 0
    for c, B_c in enumerate(B_list):
        n_obs = B_c.shape[0]
        obs_c = obs[offset:offset + n_obs]
        log_B_c = jnp.log(B_c + EPSILON)
        b_spec = b_factor_specs[c]

        if b_spec.is_theta_independent:
            # log_B_c shape: (n_obs, n_states); contract obs.
            log_lik_x = jnp.tensordot(obs_c, log_B_c, axes=([0], [0]))
            # Broadcast across θ axes: insert size-1 for every component.
            log_lik_aligned = log_lik_x.reshape(
                (n_states,) + (1,) * theta_spec.n_components
            )
        else:
            # log_B_c shape: (n_obs, n_states, *b_spec.shape_for(θ)); contract obs.
            log_lik_x_b = jnp.tensordot(obs_c, log_B_c, axes=([0], [0]))
            # log_lik_x_b shape: (n_states, *b_spec.shape_for(θ))
            log_lik_aligned = align_to_full_components(
                log_lik_x_b, b_spec, theta_spec, leading_axes=1
            )

        log_lik_joint = log_lik_joint + log_lik_aligned
        offset += n_obs

    # 3. Joint posterior: q(x, θ | obs) ∝ B(obs|x,θ) · q(x, θ | obs_<t)
    log_joint = log_lik_joint + jnp.log(predicted_joint + EPSILON)

    # Marginalize.
    theta_axes = tuple(range(1, 1 + theta_spec.n_components))
    log_q_x = logsumexp(log_joint, axis=theta_axes)
    q_state_new = nn.softmax(log_q_x)

    log_q_theta = logsumexp(log_joint, axis=0)  # (*component_sizes,)
    # Joint softmax over all θ axes — done via flat softmax then reshape
    # to preserve the math byte-for-byte vs the legacy flat path.
    q_static_new = nn.softmax(log_q_theta.reshape(-1)).reshape(
        theta_spec.component_sizes
    )

    return q_state_new, q_static_new
