"""RL² agent — eval-time wrapper around a trained RL2Net.

Implements the duck-typed planner interface used by door_code_runner:
- prepare_trial(rng): reset hidden state, prev_action, prev_reward at the
  start of a new outer-loop seed (new task / theta_true). The hidden
  state is what RL² uses as its implicit belief over theta — it must
  persist *within* a trial but reset *across* trials.
- prepare_episode(q_static, rng): no-op for RL². The hidden state
  carries over across episodes within a trial (that's the whole point).
- plan(q_state, q_static, T, B_list, goal, horizon, theta_mask): compute
  the next action distribution by running one GRU step. Updates the
  cached hidden state.
- post_step_update(q_state, q_static, action, reward, terminated):
  receives the action that was actually taken plus the reward; caches
  them for the next plan() call's input.

RL² is model-free: it ignores T, B_list, goal. The "observation" it
sees is `q_state` (the agent's belief over the env state — already a
one-hot at terminals; concentrated near the true state in our
deterministic env). For door-code this is effectively the position
one-hot the env emits.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from learningpomdp.planning.rl2_net import RL2Net, initial_hidden


class RL2Agent:
    """Eval-time RL² wrapper around a trained Flax param dict."""

    def __init__(
        self,
        params: dict,
        n_actions: int,
        obs_dim: int,
        hidden_dim: int = 64,
        rng_seed: int = 0,
    ) -> None:
        self._params = params
        self.n_actions = n_actions
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self._net = RL2Net(n_actions=n_actions, hidden_dim=hidden_dim)
        self._rng = np.random.default_rng(rng_seed)

        # Per-trial state (reset by prepare_trial).
        self._hidden = initial_hidden(hidden_dim)
        self._prev_action_onehot = jnp.zeros(n_actions, dtype=jnp.float32)
        self._prev_reward = jnp.float32(0.0)
        self._prev_done = jnp.float32(0.0)

        # Action that this plan() call selected (cached so post_step_update
        # can update prev_action without the runner having to pass it).
        self._last_action: int | None = None

    @classmethod
    def from_checkpoint(
        cls, path: Path | str, rng_seed: int = 0,
    ) -> "RL2Agent":
        with open(path, "rb") as f:
            ckpt = pickle.load(f)
        return cls(
            params=ckpt["params"],
            n_actions=int(ckpt["n_actions"]),
            obs_dim=int(ckpt["obs_dim"]),
            hidden_dim=int(ckpt["hidden_dim"]),
            rng_seed=rng_seed,
        )

    # ----- runner hooks -----

    def prepare_trial(self, rng: np.random.Generator) -> None:
        """Reset hidden state and prev-action/reward at the start of a new
        outer-loop seed (new task)."""
        self._hidden = initial_hidden(self.hidden_dim)
        self._prev_action_onehot = jnp.zeros(self.n_actions, dtype=jnp.float32)
        self._prev_reward = jnp.float32(0.0)
        self._prev_done = jnp.float32(0.0)
        self._last_action = None

    def prepare_episode(
        self, q_static: jnp.ndarray, rng: np.random.Generator,
    ) -> None:
        # RL² explicitly does NOT reset hidden state at episode boundaries
        # within a trial — that's how meta-learning across episodes happens.
        # We do bump the prev_done flag so the agent can see "previous
        # episode terminated".
        self._prev_done = jnp.float32(1.0)

    def plan(
        self,
        q_state: jnp.ndarray,
        q_static: jnp.ndarray,
        T: jnp.ndarray,
        B_list: list,
        goal: jnp.ndarray,
        horizon: int,
        theta_mask=None,
    ) -> jnp.ndarray:
        # RL² treats q_state as the observation vector. (For our env this
        # is effectively the position one-hot since q_state collapses
        # quickly under deterministic transitions.)
        obs = jnp.asarray(q_state, dtype=jnp.float32)

        action_logits, _value, new_hidden = self._net.apply(
            self._params, obs, self._prev_action_onehot,
            self._prev_reward, self._prev_done, self._hidden,
        )
        # Cache the new hidden state — it advances with this plan() call.
        self._hidden = new_hidden
        # Reset prev_done after consuming it for this step.
        self._prev_done = jnp.float32(0.0)

        action_dist = jax.nn.softmax(action_logits)
        action_dist = jnp.asarray(action_dist, dtype=jnp.float32)
        # Cache the chosen action via argmax so post_step_update can use it.
        # The runner's _select_action will pick the same argmax when
        # deterministic=True (the standard eval mode); under stochastic
        # sampling there's a tiny inconsistency we accept here.
        self._last_action = int(np.asarray(action_dist).argmax())
        return action_dist

    def post_step_update(
        self,
        q_state_new: jnp.ndarray,
        q_static_new: jnp.ndarray,
        reward: float,
        terminated: bool,
    ) -> None:
        # Update prev_action / prev_reward for the next plan() call.
        if self._last_action is None:
            return
        self._prev_action_onehot = jnp.zeros(
            self.n_actions, dtype=jnp.float32,
        ).at[self._last_action].set(1.0)
        self._prev_reward = jnp.float32(reward)
        self._prev_done = jnp.float32(1.0 if terminated else 0.0)
