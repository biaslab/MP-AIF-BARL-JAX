"""Tests for the ThetaSpec.episode_reset_components extension and the
``reset_episode_theta`` helper. Covers M3 lifetime annotation + M4
per-episode posterior reset semantics."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from learningpomdp.factors import ThetaSpec
from learningpomdp.inference.state_inference import reset_episode_theta


# --- ThetaSpec validation ---------------------------------------------------


def test_default_episode_reset_components_is_empty():
    spec = ThetaSpec(component_sizes=(6,))
    assert spec.episode_reset_components == ()
    assert spec.persistent_components == (0,)


def test_episode_reset_components_persistent_complement():
    spec = ThetaSpec(
        component_sizes=(2, 2, 2, 2),
        episode_reset_components=(0, 1),
    )
    assert spec.persistent_components == (2, 3)


def test_episode_reset_components_rejects_out_of_range():
    with pytest.raises(ValueError):
        ThetaSpec(component_sizes=(2, 2), episode_reset_components=(2,))


def test_episode_reset_components_rejects_duplicates():
    with pytest.raises(ValueError):
        ThetaSpec(component_sizes=(2, 2, 2), episode_reset_components=(0, 0))


# --- reset_episode_theta ----------------------------------------------------


def test_reset_is_identity_when_no_episode_components():
    spec = ThetaSpec(component_sizes=(6,))
    q = jnp.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
    out = reset_episode_theta(q, spec)
    assert jnp.allclose(out, q)


def test_reset_uniforms_a_single_episodic_component():
    spec = ThetaSpec(
        component_sizes=(2, 2),
        episode_reset_components=(0,),
    )
    # q(θ_0, θ_1): 4 entries, axis 0 = episodic, axis 1 = persistent
    q = jnp.array([[0.4, 0.1],
                   [0.3, 0.2]])
    out = reset_episode_theta(q, spec)
    # After reset, axis 0 should be uniform conditional on axis 1.
    # axis 1 marginal: [0.7, 0.3] preserved.
    # Conditional q(θ_0 | θ_1) should be uniform = 0.5.
    expected = jnp.array([[0.35, 0.15],
                          [0.35, 0.15]])
    assert jnp.allclose(out, expected, atol=1e-6)


def test_reset_preserves_persistent_marginal():
    spec = ThetaSpec(
        component_sizes=(2, 2, 2, 2),
        episode_reset_components=(0, 1),
    )
    rng = np.random.default_rng(0)
    q_flat = rng.dirichlet(np.ones(16))
    q = jnp.asarray(q_flat.reshape(2, 2, 2, 2))
    out = reset_episode_theta(q, spec)
    # Persistent marginal (axes 2, 3) should be unchanged.
    persistent_in = q.sum(axis=(0, 1))
    persistent_out = out.sum(axis=(0, 1))
    assert jnp.allclose(persistent_in, persistent_out, atol=1e-6)


def test_reset_makes_episodic_marginal_uniform():
    spec = ThetaSpec(
        component_sizes=(2, 2, 2, 2),
        episode_reset_components=(0, 1),
    )
    rng = np.random.default_rng(7)
    q = jnp.asarray(rng.dirichlet(np.ones(16)).reshape(2, 2, 2, 2))
    out = reset_episode_theta(q, spec)
    # Episodic marginal should be uniform = 1/4.
    episodic = out.sum(axis=(2, 3))
    assert jnp.allclose(episodic, jnp.full((2, 2), 0.25), atol=1e-6)


def test_reset_normalization_preserved():
    spec = ThetaSpec(
        component_sizes=(2, 2, 2, 2),
        episode_reset_components=(0, 1),
    )
    rng = np.random.default_rng(13)
    q = jnp.asarray(rng.dirichlet(np.ones(16)).reshape(2, 2, 2, 2))
    out = reset_episode_theta(q, spec)
    assert jnp.allclose(out.sum(), 1.0, atol=1e-6)


def test_reset_accepts_flat_input():
    """Sanity: q passed as flat (n_static,) is reshaped internally."""
    spec = ThetaSpec(
        component_sizes=(2, 2),
        episode_reset_components=(0,),
    )
    q_factored = jnp.array([[0.4, 0.1],
                            [0.3, 0.2]])
    q_flat = q_factored.reshape(-1)
    out = reset_episode_theta(q_flat, spec)
    expected = jnp.array([[0.35, 0.15],
                          [0.35, 0.15]])
    # Output has the spec's factored shape.
    assert out.shape == (2, 2)
    assert jnp.allclose(out, expected, atol=1e-6)
