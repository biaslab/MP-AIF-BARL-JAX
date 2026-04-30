"""Door-code POMDP for system identification experiments.

Discrete environment with a persistent permutation parameter theta. The
agent must enter the correct door, but which door is correct depends on
the hidden code. Probe stations reveal partial information about the
permutation; multiple probes are typically needed to fully identify it.

State space (n_states = K + 3):
    0          : START
    1..K       : PROBE_0..PROBE_{K-1}
    K+1        : SUCCESS  (absorbing)
    K+2        : FAILURE  (absorbing)

Action space (n_actions = 2*K):
    0..K-1     : VISIT_PROBE_i  (move to PROBE_i)
    K..2K-1    : OPEN_DOOR_i    (terminate; SUCCESS iff i = pi_theta(0))

Theta: theta_idx in [0, K!) indexes a permutation pi in S_K
       (lexicographic order). The correct door for theta is pi(0).

Modalities:
    position : theta-INDEPENDENT, identity emission, cardinality K+3
    probe    : theta-CONDITIONAL at PROBE_i states; emits pi_theta(i),
               neutral elsewhere; cardinality K+1
    outcome  : theta-INDEPENDENT given state (SUCCESS / FAILURE / NEUTRAL
               are deterministic functions of the state since terminal
               states are distinct); cardinality 3

Tensor conventions (4D, matching MinigridMP-AIF-JAX):
    T          : (n_states, n_states, K!, 2K)
    B_position : (K+3, K+3)        theta-independent
    B_probe    : (K+1, K+3, K!)    theta-dependent
    B_outcome  : (3, K+3)          theta-independent

T is theta-dependent: VISIT_PROBE actions are identical across theta,
but OPEN_DOOR_i goes to SUCCESS or FAILURE depending on whether i
equals pi_theta(0).
"""

from __future__ import annotations

import itertools
import math
import random as pyrandom

import numpy as np

from learningpomdp.environments.base import StepResult
from learningpomdp.observations import (
    ModalityRegistry,
    ObservationModality,
    ThetaDependence,
)


# Outcome observation indices
OUTCOME_NEUTRAL = 0
OUTCOME_SUCCESS = 1
OUTCOME_FAILURE = 2
N_OUTCOME_OBS = 3


def n_states_for_K(K: int) -> int:
    return K + 3


def n_actions_for_K(K: int) -> int:
    return 2 * K


def n_static_for_K(K: int) -> int:
    return math.factorial(K)


def enumerate_permutations(K: int) -> list[tuple[int, ...]]:
    """Lexicographic enumeration of permutations of range(K)."""
    return [tuple(p) for p in itertools.permutations(range(K))]


def _layout(K: int) -> dict[str, int]:
    """Public state-index layout, used by tests and external callers."""
    return {
        "START": 0,
        **{f"PROBE_{i}": 1 + i for i in range(K)},
        "SUCCESS": 1 + K,
        "FAILURE": 2 + K,
    }


def state_indices(K: int) -> dict[str, int]:
    """Mapping from state name to state index for a given K."""
    return _layout(K)


def action_indices(K: int) -> dict[str, int]:
    """Mapping from action name to action index for a given K."""
    return {
        **{f"VISIT_PROBE_{i}": i for i in range(K)},
        **{f"OPEN_DOOR_{i}": K + i for i in range(K)},
    }


def create_transition_tensor(K: int) -> np.ndarray:
    """Build T with shape (n_states, n_states, n_static, n_actions).

    T[s_new, s_old, theta, a] = 1 iff (s_old, theta, a) -> s_new under
    the deterministic dynamics. Probabilities sum to 1 over s_new.
    """
    n_states = n_states_for_K(K)
    n_actions = n_actions_for_K(K)
    n_static = n_static_for_K(K)
    perms = enumerate_permutations(K)
    layout = _layout(K)

    START = layout["START"]
    SUCCESS = layout["SUCCESS"]
    FAILURE = layout["FAILURE"]
    PROBE = [layout[f"PROBE_{i}"] for i in range(K)]
    non_terminal = [START] + PROBE

    T = np.zeros((n_states, n_states, n_static, n_actions))

    for theta_idx, perm in enumerate(perms):
        correct_door = perm[0]

        for s_old in non_terminal:
            for i in range(K):
                T[PROBE[i], s_old, theta_idx, i] = 1.0

            for i in range(K):
                door_action = K + i
                target = SUCCESS if i == correct_door else FAILURE
                T[target, s_old, theta_idx, door_action] = 1.0

        for a in range(n_actions):
            T[SUCCESS, SUCCESS, theta_idx, a] = 1.0
            T[FAILURE, FAILURE, theta_idx, a] = 1.0

    return T


def create_observation_tensors(K: int) -> list[np.ndarray]:
    """Build [B_position, B_probe, B_outcome] for given K.

    Shapes:
      B_position : (K+3, K+3)        theta-independent
      B_probe    : (K+1, K+3, K!)    theta-dependent
      B_outcome  : (3, K+3)          theta-independent
    """
    n_states = n_states_for_K(K)
    n_static = n_static_for_K(K)
    perms = enumerate_permutations(K)
    layout = _layout(K)

    PROBE = [layout[f"PROBE_{i}"] for i in range(K)]
    PROBE_SET = set(PROBE)
    SUCCESS = layout["SUCCESS"]
    FAILURE = layout["FAILURE"]

    B_position = np.eye(n_states)

    n_probe_obs = K + 1
    NEUTRAL_PROBE = K
    B_probe = np.zeros((n_probe_obs, n_states, n_static))
    for theta_idx, perm in enumerate(perms):
        for i in range(K):
            B_probe[perm[i], PROBE[i], theta_idx] = 1.0
        for s in range(n_states):
            if s not in PROBE_SET:
                B_probe[NEUTRAL_PROBE, s, theta_idx] = 1.0

    B_outcome = np.zeros((N_OUTCOME_OBS, n_states))
    for s in range(n_states):
        if s == SUCCESS:
            B_outcome[OUTCOME_SUCCESS, s] = 1.0
        elif s == FAILURE:
            B_outcome[OUTCOME_FAILURE, s] = 1.0
        else:
            B_outcome[OUTCOME_NEUTRAL, s] = 1.0

    return [B_position, B_probe, B_outcome]


def create_goal(
    K: int,
    success_logit: float = 4.0,
    failure_logit: float = -4.0,
) -> np.ndarray:
    """Soft state-preference goal with shape (n_states, n_static).

    SUCCESS is preferred and FAILURE is dispreferred under every theta;
    other states are neutral. Returned as a per-theta probability over
    states (column-wise softmax).
    """
    n_states = n_states_for_K(K)
    n_static = n_static_for_K(K)
    layout = _layout(K)

    logits = np.zeros((n_states, n_static))
    logits[layout["SUCCESS"], :] = success_logit
    logits[layout["FAILURE"], :] = failure_logit

    exp_logits = np.exp(logits - logits.max(axis=0, keepdims=True))
    return exp_logits / exp_logits.sum(axis=0, keepdims=True)


def create_modality_registry(K: int) -> ModalityRegistry:
    """Three-channel registry: position (INDEP), probe (CONDITIONAL),
    outcome (INDEP).
    """
    layout = _layout(K)
    probe_states = frozenset(layout[f"PROBE_{i}"] for i in range(K))

    return ModalityRegistry(modalities=(
        ObservationModality(
            name="position",
            cardinality=n_states_for_K(K),
            theta_dependence=ThetaDependence.INDEPENDENT,
        ),
        ObservationModality(
            name="probe",
            cardinality=K + 1,
            theta_dependence=ThetaDependence.CONDITIONAL,
            informative_states=probe_states,
        ),
        ObservationModality(
            name="outcome",
            cardinality=N_OUTCOME_OBS,
            theta_dependence=ThetaDependence.INDEPENDENT,
        ),
    ))


class DoorCodeEnv:
    """Discrete door-code POMDP with a persistent permutation theta.

    Use `reset(theta=...)` to pin theta across episodes when running
    the cross-episode identification protocol; the env itself does not
    persist theta automatically because per-episode reset is the
    canonical interface.
    """

    def __init__(self, K: int = 3) -> None:
        if K < 2:
            raise ValueError(f"K must be >= 2, got {K}")
        self.K = K
        self.n_states = n_states_for_K(K)
        self.n_actions = n_actions_for_K(K)
        self.n_static = n_static_for_K(K)

        self._layout = _layout(K)
        self._START = self._layout["START"]
        self._SUCCESS = self._layout["SUCCESS"]
        self._FAILURE = self._layout["FAILURE"]
        self._PROBE = [self._layout[f"PROBE_{i}"] for i in range(K)]
        self._terminals = {self._SUCCESS, self._FAILURE}

        self._perms = enumerate_permutations(K)

        self._T = create_transition_tensor(K)
        self._B_list = create_observation_tensors(K)
        self._goal = create_goal(K)
        self._registry = create_modality_registry(K)

        self._agent_state: int = self._START
        self._theta: int = 0

    def reset(
        self,
        seed: int | None = None,
        theta: int | None = None,
    ) -> StepResult:
        """Reset the environment.

        If `theta` is provided, the env is initialized to that theta
        index; otherwise theta is sampled uniformly. The agent always
        starts at START.
        """
        rng = pyrandom.Random(seed)
        if theta is None:
            self._theta = rng.randint(0, self.n_static - 1)
        else:
            if not 0 <= theta < self.n_static:
                raise ValueError(
                    f"theta must be in [0, {self.n_static}), got {theta}"
                )
            self._theta = theta
        self._agent_state = self._START
        obs, obs_per_channel = self._make_obs()
        return StepResult(
            obs=obs,
            reward=0.0,
            terminated=False,
            truncated=False,
            obs_per_channel=obs_per_channel,
        )

    def step(self, action: int) -> StepResult:
        if not 0 <= action < self.n_actions:
            raise ValueError(
                f"action must be in [0, {self.n_actions}), got {action}"
            )

        next_dist = self._T[:, self._agent_state, self._theta, action]
        next_state = int(np.argmax(next_dist))
        self._agent_state = next_state

        terminated = next_state in self._terminals
        if next_state == self._SUCCESS:
            reward = 1.0
        elif next_state == self._FAILURE:
            reward = -1.0
        else:
            reward = 0.0

        obs, obs_per_channel = self._make_obs()
        return StepResult(
            obs=obs,
            reward=reward,
            terminated=terminated,
            truncated=False,
            obs_per_channel=obs_per_channel,
        )

    def get_transition_tensor(self) -> np.ndarray:
        return self._T

    def get_observation_tensors(self) -> list[np.ndarray]:
        return self._B_list

    def get_goal(self) -> np.ndarray:
        return self._goal

    def get_modality_registry(self) -> ModalityRegistry:
        return self._registry

    @property
    def theta(self) -> int:
        return self._theta

    @property
    def theta_permutation(self) -> tuple[int, ...]:
        return self._perms[self._theta]

    @property
    def correct_door(self) -> int:
        return self._perms[self._theta][0]

    @property
    def agent_state(self) -> int:
        return self._agent_state

    def _make_obs(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        position = np.zeros(self.n_states)
        position[self._agent_state] = 1.0

        probe = np.zeros(self.K + 1)
        if self._agent_state in self._PROBE:
            probe_idx = self._PROBE.index(self._agent_state)
            symbol = self._perms[self._theta][probe_idx]
            probe[symbol] = 1.0
        else:
            probe[self.K] = 1.0

        outcome = np.zeros(N_OUTCOME_OBS)
        if self._agent_state == self._SUCCESS:
            outcome[OUTCOME_SUCCESS] = 1.0
        elif self._agent_state == self._FAILURE:
            outcome[OUTCOME_FAILURE] = 1.0
        else:
            outcome[OUTCOME_NEUTRAL] = 1.0

        obs = np.concatenate([position, probe, outcome])
        obs_per_channel = {
            "position": position,
            "probe": probe,
            "outcome": outcome,
        }
        return obs, obs_per_channel
