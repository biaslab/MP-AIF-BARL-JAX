"""Tests for RL2Net (architecture-level only)."""

import jax
import jax.numpy as jnp

from learningpomdp.planning.rl2_net import RL2Net, init_params, initial_hidden


def test_init_params_shapes() -> None:
    rng = jax.random.PRNGKey(0)
    params = init_params(rng, n_actions=9, obs_dim=11, hidden_dim=32)
    # Just check params is non-empty and structured.
    assert "params" in params
    leaves = jax.tree.leaves(params)
    assert all(jnp.isfinite(p).all() for p in leaves)


def test_forward_unbatched_shapes() -> None:
    rng = jax.random.PRNGKey(0)
    n_actions = 9
    obs_dim = 11
    hidden_dim = 32
    params = init_params(rng, n_actions=n_actions, obs_dim=obs_dim, hidden_dim=hidden_dim)
    net = RL2Net(n_actions=n_actions, hidden_dim=hidden_dim)

    obs = jnp.zeros(obs_dim, dtype=jnp.float32)
    prev_action = jnp.zeros(n_actions, dtype=jnp.float32)
    prev_reward = jnp.float32(0.0)
    prev_done = jnp.float32(0.0)
    hidden = initial_hidden(hidden_dim)

    logits, value, new_hidden = net.apply(
        params, obs, prev_action, prev_reward, prev_done, hidden,
    )
    assert logits.shape == (n_actions,)
    assert value.shape == ()
    assert new_hidden.shape == (hidden_dim,)


def test_forward_batched_shapes() -> None:
    rng = jax.random.PRNGKey(0)
    n_actions = 9
    obs_dim = 11
    hidden_dim = 32
    params = init_params(rng, n_actions=n_actions, obs_dim=obs_dim, hidden_dim=hidden_dim)
    net = RL2Net(n_actions=n_actions, hidden_dim=hidden_dim)

    B = 5
    obs = jnp.zeros((B, obs_dim), dtype=jnp.float32)
    prev_action = jnp.zeros((B, n_actions), dtype=jnp.float32)
    prev_reward = jnp.zeros(B, dtype=jnp.float32)
    prev_done = jnp.zeros(B, dtype=jnp.float32)
    hidden = jnp.zeros((B, hidden_dim), dtype=jnp.float32)

    logits, value, new_hidden = net.apply(
        params, obs, prev_action, prev_reward, prev_done, hidden,
    )
    assert logits.shape == (B, n_actions)
    assert value.shape == (B,)
    assert new_hidden.shape == (B, hidden_dim)


def test_hidden_state_advances() -> None:
    """After one GRU step the hidden state should change (with non-zero input)."""
    rng = jax.random.PRNGKey(0)
    n_actions = 9
    obs_dim = 11
    hidden_dim = 32
    params = init_params(rng, n_actions=n_actions, obs_dim=obs_dim, hidden_dim=hidden_dim)
    net = RL2Net(n_actions=n_actions, hidden_dim=hidden_dim)

    obs = jax.random.normal(rng, (obs_dim,))
    prev_action = jnp.zeros(n_actions, dtype=jnp.float32).at[0].set(1.0)
    prev_reward = jnp.float32(0.5)
    prev_done = jnp.float32(0.0)
    hidden = initial_hidden(hidden_dim)

    _, _, new_hidden = net.apply(
        params, obs, prev_action, prev_reward, prev_done, hidden,
    )
    # Hidden moved away from zero.
    assert float(jnp.linalg.norm(new_hidden)) > 0.0
