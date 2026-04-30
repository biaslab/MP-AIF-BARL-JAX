"""Tabular Bayes-adaptive Q-learning baseline.

A standard belief-state RL competitor: Q-table over a coarse summary
of (physical state, agent's belief over theta), updated via temporal-
difference learning with epsilon-greedy exploration. State inference
and q(theta) tracking remain in the runner — this learner only consumes
the belief and emits actions.

Belief feature (low-cardinality so the Q-table is genuinely tabular):
- physical state index (n_states = M + 3)
- MAP pi(0) under q(theta), i.e., argmax over doors d of
  sum_{theta : pi_theta(0) = d} q(theta)  (K values; argmax-tie-broken)
- entropy bin: 0=low (H < log K!/3), 1=medium, 2=high

Total Q-table size: n_states * K * 3 * (M+K). For K=4, M=5: 8*4*3*9 = 864.

Implements the same duck-typed hook interface as PSRLPlanner so the
existing runner (door_code_runner.run_episode) drives it without code
changes:

- prepare_episode(q_static, rng): clears pending TD update.
- plan(...): returns a one-hot action distribution; the runner's
  argmax-when-deterministic action selector recovers the chosen
  action.
- post_step_update(q_state_new, q_static_new, reward, terminated):
  applies the TD update.
"""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np

from learningpomdp.environments.door_code import enumerate_permutations


N_ENTROPY_BINS = 3


class BeliefStateQLearner:
    """Tabular Q-learning over a discretized belief feature.

    Args:
        K: number of doors / symbols.
        M: number of probe stations.
        lr: TD learning rate.
        epsilon: exploration probability for epsilon-greedy.
        gamma: discount factor.
        rng_seed: seed for the learner's exploration RNG (independent
            of the runner's action-sampling RNG so this learner stays
            reproducible regardless of how the runner is configured).
    """

    def __init__(
        self,
        K: int,
        M: int,
        L: int = 1,
        lr: float = 0.1,
        epsilon: float = 0.2,
        gamma: float = 0.99,
        rng_seed: int = 0,
    ) -> None:
        self.K = K
        self.M = M
        self.L = L
        self.n_states = L + M + 2
        self.n_actions = M + K
        self.n_static = math.factorial(K)
        self.lr = lr
        self.epsilon = epsilon
        self.gamma = gamma

        self._perms = enumerate_permutations(K)
        # pi(0) value for each theta_idx — used to compute MAP pi(0).
        self._pi0_for_theta = np.array([p[0] for p in self._perms], dtype=np.int32)
        self._max_entropy = math.log(self.n_static)

        self.Q = np.zeros(
            (self.n_states, K, N_ENTROPY_BINS, self.n_actions),
            dtype=np.float64,
        )
        self._rng = np.random.default_rng(rng_seed)
        self._pending: tuple | None = None  # (state, map_pi0, ent_bin, action)

    # ----- belief feature -----

    def _belief_feature(
        self, x_idx: int, q_static: np.ndarray,
    ) -> tuple[int, int, int]:
        # MAP pi(0): probability mass per door, argmax breaks ties by lowest index.
        p_pi0 = np.zeros(self.K, dtype=np.float64)
        for d in range(self.K):
            mask = self._pi0_for_theta == d
            p_pi0[d] = q_static[mask].sum()
        map_pi0 = int(p_pi0.argmax())

        # Entropy bin.
        safe = q_static[q_static > 0]
        h = float(-np.sum(safe * np.log(safe))) if safe.size > 0 else 0.0
        frac = h / self._max_entropy
        if frac < 1.0 / 3.0:
            ent_bin = 0
        elif frac < 2.0 / 3.0:
            ent_bin = 1
        else:
            ent_bin = 2
        return (x_idx, map_pi0, ent_bin)

    # ----- runner hooks -----

    def prepare_episode(
        self,
        q_static: jnp.ndarray,
        rng: np.random.Generator,
    ) -> None:
        # Reset the pending TD step at the episode boundary so we don't
        # carry a stale (s, a) over a reset.
        self._pending = None

    def plan(
        self,
        q_state: jnp.ndarray,
        q_static: jnp.ndarray,
        T: jnp.ndarray,
        B_list: list,
        goal,
        horizon: int,
        theta_mask=None,
    ) -> jnp.ndarray:
        x_idx = int(np.asarray(q_state).argmax())
        q_static_np = np.asarray(q_static, dtype=np.float64)
        feature = self._belief_feature(x_idx, q_static_np)

        if self._rng.random() < self.epsilon:
            action = int(self._rng.integers(0, self.n_actions))
        else:
            action = int(np.argmax(self.Q[feature]))

        self._pending = feature + (action,)

        action_dist = np.zeros(self.n_actions, dtype=np.float32)
        action_dist[action] = 1.0
        return jnp.asarray(action_dist)

    def post_step_update(
        self,
        q_state_new: jnp.ndarray,
        q_static_new: jnp.ndarray,
        reward: float,
        terminated: bool,
    ) -> None:
        if self._pending is None:
            return
        x_idx_new = int(np.asarray(q_state_new).argmax())
        q_static_np_new = np.asarray(q_static_new, dtype=np.float64)
        next_feature = self._belief_feature(x_idx_new, q_static_np_new)
        max_next_q = 0.0 if terminated else float(self.Q[next_feature].max())
        target = float(reward) + self.gamma * max_next_q
        prev_q = float(self.Q[self._pending])
        self.Q[self._pending] = prev_q + self.lr * (target - prev_q)
        # Clear the pending step; runner calls prepare_episode at the
        # next episode boundary, but if it doesn't (single-episode
        # runs), this also keeps state clean.
        self._pending = None
