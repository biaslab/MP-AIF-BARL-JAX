"""RL² recurrent policy + value network.

Standard RL² recipe (Duan et al. 2017): a recurrent policy whose input
at each step is the augmented tuple (obs_t, prev_action_onehot,
prev_reward, prev_done). The hidden state h_t encodes implicit belief
over the task (theta) accumulated across episodes within a trial.

Architecture:
- A single linear "embedding" of the augmented input.
- A GRU cell that updates h_t -> h_{t+1}.
- A linear head on h_{t+1} for action logits.
- A linear head on h_{t+1} for the scalar value V(s).

Hidden state persists across episodes within a trial; reset at the
start of each new trial (new theta_true).
"""

from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp


class RL2Net(nn.Module):
    """RL² policy+value network.

    Args:
        n_actions: discrete action space cardinality.
        hidden_dim: GRU hidden state width (also embedding width).
    """

    n_actions: int
    hidden_dim: int = 64

    @nn.compact
    def __call__(
        self,
        obs: jnp.ndarray,                  # (batch, obs_dim) or (obs_dim,)
        prev_action_onehot: jnp.ndarray,    # (batch, n_actions) or (n_actions,)
        prev_reward: jnp.ndarray,           # (batch,) or scalar
        prev_done: jnp.ndarray,             # (batch,) or scalar
        hidden: jnp.ndarray,                # (batch, hidden_dim) or (hidden_dim,)
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Returns (action_logits, value, new_hidden).

        Shapes match the leading "batch" axis of the inputs (or scalar
        when no batch axis is present).
        """
        # Augmented input: concat(obs, prev_action, prev_reward, prev_done).
        prev_reward = jnp.atleast_1d(prev_reward)
        prev_done = jnp.atleast_1d(prev_done)
        if obs.ndim == 1:
            x = jnp.concatenate([obs, prev_action_onehot, prev_reward, prev_done])
        else:
            x = jnp.concatenate(
                [obs, prev_action_onehot, prev_reward[:, None], prev_done[:, None]],
                axis=-1,
            )

        # Embed.
        x = nn.Dense(self.hidden_dim, name="embed")(x)
        x = nn.tanh(x)

        # GRU step.
        gru = nn.GRUCell(features=self.hidden_dim, name="gru")
        new_hidden, _ = gru(hidden, x)

        # Heads.
        action_logits = nn.Dense(self.n_actions, name="policy_head")(new_hidden)
        value = nn.Dense(1, name="value_head")(new_hidden).squeeze(-1)

        return action_logits, value, new_hidden


def initial_hidden(hidden_dim: int, batch_shape: tuple = ()) -> jnp.ndarray:
    """Zero hidden state of the requested shape."""
    return jnp.zeros(batch_shape + (hidden_dim,), dtype=jnp.float32)


def init_params(
    rng: jax.Array,
    n_actions: int,
    obs_dim: int,
    hidden_dim: int = 64,
) -> dict:
    """Initialize network parameters with dummy inputs of the right shape."""
    net = RL2Net(n_actions=n_actions, hidden_dim=hidden_dim)
    obs = jnp.zeros(obs_dim, dtype=jnp.float32)
    prev_action = jnp.zeros(n_actions, dtype=jnp.float32)
    prev_reward = jnp.float32(0.0)
    prev_done = jnp.float32(0.0)
    hidden = initial_hidden(hidden_dim)
    return net.init(rng, obs, prev_action, prev_reward, prev_done, hidden)
