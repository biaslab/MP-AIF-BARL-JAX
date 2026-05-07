"""BAMCP / BA-POMCP — sample-based Bayes-Adaptive tree search.

Guez, Silver & Dayan 2012 (BAMCP); Katt, Oliehoek & Amato 2017
(BA-POMCP). Online Monte-Carlo tree search where each simulation
samples theta ~ q(theta) at the root and forward-simulates with that
fixed theta in the rollout. For our parametric BA-POMDP the only
persistent latent is theta and the inner state x is well-localised
by q_state, so the BAMCP and BA-POMCP recipes coincide.

Specialised for the BA-POMDP setting:

- The "particle filter" at the root is replaced by the agent's exact
  q(theta) (we have closed-form posterior because the env transitions
  / observations are tabular).
- Each simulation samples a theta ~ q(theta) (BAMCP root resample),
  then forward-simulates the env using the known T(x'|x,theta,u) and
  B(y|x,theta).
- UCB1 picks actions during tree expansion; depth-limited random
  rollouts evaluate leaves.
- Returns are propagated up the tree; after `n_simulations` rollouts
  the root action with the highest visit count is returned.

Same generative model and online setting as AIF/PSRL/VBP/BeliefQ. No
pre-training. Direct sample-based competitor to AIF.

Literal-POMCP ablation: with `resample_theta_per_sim=False`, theta is
sampled once per `plan()` call and reused across all simulations.
This drops the BAMCP-specific theta-aware root resample while keeping
the same MCTS machinery — it isolates the contribution of the
theta-aware sampling step from the contribution of tree search alone.

Notes:
- Successors are sampled from T(.|x, theta, a). For envs with one-hot T
  (door_code) this collapses to argmax; for envs with stochastic T
  (minigrid_door_code with slip_prob>0) this is required for correct
  rollouts.
- The tree history key uses the *view-index* emitted by B_position, not
  the latent next_state. door_code has identity B_position so view ==
  state and behavior is unchanged; minigrid has many-to-one B_position
  so siblings sharing a view collapse to the same branch (matching what
  the agent actually observes).
- The reward signal is the same SUCCESS=+1 / FAILURE=-1 / NEUTRAL=0 we
  already use.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np


@dataclass
class _Node:
    """Tree node keyed by (action, observation) history.

    For a discrete observation space, children are stored by (action,
    obs_idx) pairs.
    """

    visit_count: int = 0
    total_value: float = 0.0
    action_visits: dict[int, int] = field(default_factory=dict)
    action_values: dict[int, float] = field(default_factory=dict)
    # children[(action, obs_idx)] = child Node
    children: dict[tuple[int, int], "_Node"] = field(default_factory=dict)

    @property
    def mean_value(self) -> float:
        return self.total_value / max(self.visit_count, 1)

    def action_mean(self, a: int) -> float:
        n = self.action_visits.get(a, 0)
        if n == 0:
            return 0.0
        return self.action_values[a] / n

    def ucb_score(self, a: int, c: float) -> float:
        n_a = self.action_visits.get(a, 0)
        if n_a == 0:
            return float("inf")
        return self.action_mean(a) + c * math.sqrt(
            math.log(max(self.visit_count, 1)) / n_a
        )


class BAMCPPlanner:
    """Online MCTS for the parametric BA-POMDP.

    Args:
        n_simulations: simulations per call to plan() (root tree budget).
        depth: maximum tree+rollout depth (caps both expansion and
            rollout horizon).
        ucb_c: UCB1 exploration constant.
        gamma: discount factor for returns.
        rollout_seed: RNG seed for theta-sampling and probe noise during
            rollouts.
        resample_theta_per_sim: if True (default; BAMCP/BA-POMCP), sample
            theta ~ q(theta) at the start of every simulation. If False
            (literal-POMCP ablation), sample theta once per plan() call
            and reuse across all simulations — same MCTS machinery, no
            theta-aware root resample.
    """

    def __init__(
        self,
        n_simulations: int = 256,
        depth: int = 6,
        ucb_c: float = 1.0,
        gamma: float = 0.99,
        rollout_seed: int = 0,
        resample_theta_per_sim: bool = True,
    ) -> None:
        self.n_simulations = n_simulations
        self.depth = depth
        self.ucb_c = ucb_c
        self.gamma = gamma
        self.resample_theta_per_sim = resample_theta_per_sim
        self._rng = np.random.default_rng(rollout_seed)

    # ----- runner hooks (BAMCP is stateless across episodes) -----

    def prepare_episode(
        self, q_static: jnp.ndarray, rng: np.random.Generator,
    ) -> None:
        # No persistent state between episodes; each plan() call builds
        # a fresh tree.
        pass

    # ----- internal: forward-simulate one (state, action, theta) step ----

    @staticmethod
    def _step(
        state: int, theta: int, action: int,
        T: np.ndarray, B_position: np.ndarray,
        B_probe: np.ndarray, B_outcome: np.ndarray,
        probe_state_set: set[int], rng: np.random.Generator,
    ) -> tuple[int, int, float]:
        """Take one env step in the rollout. Returns (next_state,
        obs_idx, reward). obs_idx packs (view_idx, probe_obs,
        outcome_obs) where view_idx is what B_position emits for the
        sampled next_state — distinct latent states that share a view
        share a tree branch (correct under partial observability).
        """
        next_state_dist = T[:, state, theta, action]
        # Sample successor from T. For one-hot T this is argmax-equivalent;
        # for stochastic T (slip_prob>0) we need the actual sample.
        next_state = int(rng.choice(next_state_dist.shape[0], p=next_state_dist))

        # Probe channel: theta-conditional at probe states
        if next_state in probe_state_set:
            probe_dist = B_probe[:, next_state, theta]
            probe_obs = int(rng.choice(len(probe_dist), p=probe_dist))
        else:
            probe_obs = -1  # neutral, not observation-discriminating

        # Outcome channel: theta-independent
        outcome_dist = B_outcome[:, next_state]
        outcome_obs = int(np.argmax(outcome_dist))

        # Reward from the env's terminal map: outcome=1 -> +1, outcome=2 -> -1
        if outcome_obs == 1:
            reward = 1.0
        elif outcome_obs == 2:
            reward = -1.0
        else:
            reward = 0.0

        # Pack (view_idx, probe_obs, outcome_obs) into a single int for
        # the tree key. probe_obs in {-1,0,1} maps to {0,1,2}; outcome in
        # {0,1,2}. view_idx is the position-channel observation: identity
        # in door_code (so view_idx == next_state), many-to-one in
        # minigrid (so aliased states share a branch — what the agent
        # actually observes).
        view_idx = int(np.argmax(B_position[:, next_state]))
        probe_key = probe_obs + 1 if probe_obs >= 0 else 0
        obs_idx = view_idx * 9 + probe_key * 3 + outcome_obs
        return next_state, obs_idx, reward

    # ----- main planning -----

    def plan(
        self,
        q_state: jnp.ndarray,
        q_static: jnp.ndarray,
        T: jnp.ndarray,
        B_list: list,
        goal,
        horizon: int,
        theta_mask=None,
        theta_spec=None,
        t_factor_spec=None,
        b_factor_specs=None,
    ) -> jnp.ndarray:
        # Convert to numpy for fast Python-loop access.
        T_np = np.asarray(T, dtype=np.float64)
        B_position = np.asarray(B_list[0], dtype=np.float64)  # (n_views, n_states)
        B_probe = np.asarray(B_list[1], dtype=np.float64)  # (3, n_states, K!)
        B_outcome = np.asarray(B_list[2], dtype=np.float64)  # (3, n_states)
        q_state_np = np.asarray(q_state, dtype=np.float64)
        # q_static may be flat (n_static,) or rank-K (*component_sizes,);
        # BAMCP indexes θ as a flat int, so flatten here.
        q_static_np = np.asarray(q_static, dtype=np.float64).reshape(-1)
        # Renormalize to guard against float32 -> float64 sum drift; the
        # runner hands us jnp.float32 arrays, and rng.choice's tolerance
        # (~1.49e-8) is tighter than the worst-case round-trip error
        # (e.g. 0.9+0.1 in float32 -> 0.99999998 in float64).
        q_static_np = q_static_np / q_static_np.sum()
        q_state_np = q_state_np / q_state_np.sum()
        T_np = T_np / T_np.sum(axis=0, keepdims=True)
        B_probe = B_probe / B_probe.sum(axis=0, keepdims=True)

        n_states = q_state_np.shape[0]
        n_actions = T_np.shape[3]
        n_static = q_static_np.shape[0]

        # Probe states from B_probe: any state whose B_probe column varies
        # with theta is a probe station. Cheap detection: states where
        # B_probe[NEUTRAL=2, :, :] < 1.0 for some theta.
        probe_state_set = {
            s for s in range(T_np.shape[0])
            if not np.allclose(B_probe[2, s, :], 1.0)
        }

        # Effective depth bounded by both `self.depth` and `horizon`.
        max_depth = min(self.depth, max(horizon, 1))

        # Literal-POMCP: sample theta and root state once per plan() call.
        # Default BAMCP: resample both at the start of every simulation.
        theta_fixed = (
            None
            if self.resample_theta_per_sim
            else int(self._rng.choice(n_static, p=q_static_np))
        )
        root_state_fixed = (
            None
            if self.resample_theta_per_sim
            else int(self._rng.choice(n_states, p=q_state_np))
        )

        root = _Node()
        # Run simulations.
        for _ in range(self.n_simulations):
            if self.resample_theta_per_sim:
                theta = int(self._rng.choice(n_static, p=q_static_np))
                root_state = int(self._rng.choice(n_states, p=q_state_np))
            else:
                theta = theta_fixed
                root_state = root_state_fixed
            self._simulate(
                root, root_state, theta, max_depth,
                T_np, B_position, B_probe, B_outcome,
                probe_state_set, n_actions,
            )

        # Action distribution from visit counts.
        visits = np.zeros(n_actions, dtype=np.float64)
        for a, n in root.action_visits.items():
            visits[a] = float(n)
        if visits.sum() > 0:
            dist = visits / visits.sum()
        else:
            dist = np.ones(n_actions) / n_actions
        return jnp.asarray(dist, dtype=jnp.float32)

    def _simulate(
        self,
        node: _Node,
        state: int,
        theta: int,
        depth: int,
        T: np.ndarray,
        B_position: np.ndarray,
        B_probe: np.ndarray,
        B_outcome: np.ndarray,
        probe_state_set: set[int],
        n_actions: int,
    ) -> float:
        if depth <= 0:
            return 0.0

        # UCB1 over actions: pick the unvisited action first; otherwise
        # the action maximizing UCB.
        unvisited = [a for a in range(n_actions) if a not in node.action_visits]
        if unvisited:
            action = int(self._rng.choice(unvisited))
        else:
            action = max(range(n_actions), key=lambda a: node.ucb_score(a, self.ucb_c))

        next_state, obs_idx, reward = self._step(
            state, theta, action, T, B_position, B_probe, B_outcome,
            probe_state_set, self._rng,
        )

        # Terminal check: outcome observation 1 (success) or 2 (failure).
        outcome = obs_idx % 3
        if outcome == 1 or outcome == 2:
            value = reward
        else:
            child_key = (action, obs_idx)
            if child_key not in node.children:
                node.children[child_key] = _Node()
                # Random rollout from leaf (a la POMCP).
                rollout_value = self._rollout(
                    next_state, theta, depth - 1,
                    T, B_position, B_probe, B_outcome,
                    probe_state_set, n_actions,
                )
                value = reward + self.gamma * rollout_value
                # Bookkeeping for the new child? POMCP bookkeeps only the
                # path up to (and including) the new leaf; the rollout
                # itself doesn't expand the tree.
            else:
                child = node.children[child_key]
                future_value = self._simulate(
                    child, next_state, theta, depth - 1,
                    T, B_position, B_probe, B_outcome,
                    probe_state_set, n_actions,
                )
                value = reward + self.gamma * future_value

        # Update statistics for (node, action).
        node.visit_count += 1
        node.total_value += value
        node.action_visits[action] = node.action_visits.get(action, 0) + 1
        node.action_values[action] = node.action_values.get(action, 0.0) + value
        return value

    def _rollout(
        self,
        state: int,
        theta: int,
        depth: int,
        T: np.ndarray,
        B_position: np.ndarray,
        B_probe: np.ndarray,
        B_outcome: np.ndarray,
        probe_state_set: set[int],
        n_actions: int,
    ) -> float:
        """Random-action rollout to depth-`depth`."""
        total = 0.0
        gamma_t = 1.0
        for _ in range(depth):
            action = int(self._rng.integers(0, n_actions))
            next_state, obs_idx, reward = self._step(
                state, theta, action, T, B_position, B_probe, B_outcome,
                probe_state_set, self._rng,
            )
            total += gamma_t * reward
            outcome = obs_idx % 3
            if outcome == 1 or outcome == 2:
                return total
            state = next_state
            gamma_t *= self.gamma
        return total
