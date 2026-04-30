"""Door-code POMDP for system identification experiments.

Discrete environment with a persistent permutation parameter theta. The
agent must enter the correct door, but which door is correct depends on
the hidden code. Probe stations reveal partial, optionally noisy
information about the permutation; many probes across many episodes are
typically needed to identify theta.

Probes are **binary partitions** of the permutation space S_K. Each
probe station PROBE_i implements a fixed predicate p_i: S_K -> {0, 1}
and emits the bit p_i(theta), optionally flipped with probability
probe_noise. M partition probes are designed so the M-bit codeword
uniquely identifies every theta in S_K (so full identification is
achievable with enough visits), but each individual visit only carries
~1 - H(probe_noise) bits.

State space (n_states = M + 3):
    0          : START
    1..M       : PROBE_0..PROBE_{M-1}
    M+1        : SUCCESS  (absorbing)
    M+2        : FAILURE  (absorbing)

Action space (n_actions = M + K):
    0..M-1     : VISIT_PROBE_i  (move to PROBE_i)
    M..M+K-1   : OPEN_DOOR_i    (terminate; SUCCESS iff i = pi_theta(0))

Theta: theta_idx in [0, K!) indexes a permutation pi in S_K
       (lexicographic order). The correct door for theta is pi(0).

Modalities:
    position : theta-INDEPENDENT, identity emission, cardinality M+3
    probe    : theta-CONDITIONAL at PROBE_i states; cardinality 3
               (bit_0, bit_1, neutral)
    outcome  : theta-INDEPENDENT given state; cardinality 3

Tensor conventions (4D, matching MinigridMP-AIF-JAX):
    T          : (M+3, M+3, K!, M+K)         theta-dependent (door slice)
    B_position : (M+3, M+3)                  theta-independent
    B_probe    : (3, M+3, K!)                theta-dependent at probe states
    B_outcome  : (3, M+3)                    theta-independent
"""

from __future__ import annotations

import itertools
import math
from typing import Callable

import numpy as np

from learningpomdp.environments.base import StepResult
from learningpomdp.observations import (
    ModalityRegistry,
    ObservationModality,
    ThetaDependence,
)


# Probe observation indices
PROBE_BIT_0 = 0
PROBE_BIT_1 = 1
PROBE_NEUTRAL = 2
N_PROBE_OBS = 3

# Outcome observation indices
OUTCOME_NEUTRAL = 0
OUTCOME_SUCCESS = 1
OUTCOME_FAILURE = 2
N_OUTCOME_OBS = 3


# --- Permutations and parity ------------------------------------------------

def enumerate_permutations(K: int) -> list[tuple[int, ...]]:
    """Lexicographic enumeration of permutations of range(K)."""
    return [tuple(p) for p in itertools.permutations(range(K))]


def permutation_parity(perm: tuple[int, ...]) -> int:
    """Return 0 for even permutations, 1 for odd. Uses cycle decomposition."""
    n = len(perm)
    visited = [False] * n
    transposition_count = 0
    for i in range(n):
        if visited[i]:
            continue
        j = i
        cycle_len = 0
        while not visited[j]:
            visited[j] = True
            j = perm[j]
            cycle_len += 1
        transposition_count += cycle_len - 1
    return transposition_count % 2


# --- Partition predicates ---------------------------------------------------

def default_partitions(K: int) -> list[Callable[[tuple[int, ...]], int]]:
    """Default binary partition predicates that uniquely identify S_K.

    For each K in {3, 4, 5}, M is chosen so the M-bit codeword
    distinguishes every permutation. Each predicate is balanced or
    near-balanced, and predicates are roughly orthogonal (so visits
    accumulate independent bits of information).
    """
    if K == 3:
        # M=3, 6 perms, 8 codewords (2 unused). Codewords are unique.
        return [
            lambda p: int(p[0] < 2),
            lambda p: int(p[0] % 2 == 0),
            permutation_parity,
        ]
    if K == 4:
        # M=5, 24 perms, 32 codewords.
        return [
            lambda p: int(p[0] < 2),
            lambda p: int(p[0] % 2 == 0),
            lambda p: int(p[1] < 2),
            lambda p: int(p[1] % 2 == 0),
            permutation_parity,
        ]
    if K == 5:
        # M=7, 120 perms, 128 codewords. Human-readable partitions on
        # individual cells don't suffice (knowing pi(0), pi(1) leaves 6
        # candidates; parity narrows to 3 — still not unique). Fall back
        # to bits of the lexicographic rank, which is unique by
        # construction.
        rank_lookup = {p: i for i, p in enumerate(enumerate_permutations(K))}
        return [
            (lambda p, b=b: (rank_lookup[p] >> b) & 1) for b in range(7)
        ]
    raise NotImplementedError(
        f"No default partitions for K={K}; supply partitions explicitly."
    )


def build_partition_table(
    K: int,
    partitions: list[Callable[[tuple[int, ...]], int]],
) -> np.ndarray:
    """Return a (M, K!) int array where row i is the bit for partition i."""
    perms = enumerate_permutations(K)
    M = len(partitions)
    table = np.zeros((M, len(perms)), dtype=np.int32)
    for i, predicate in enumerate(partitions):
        for j, perm in enumerate(perms):
            bit = int(predicate(perm))
            if bit not in (0, 1):
                raise ValueError(
                    f"Partition {i} returned {bit} for perm {perm}; must be 0 or 1."
                )
            table[i, j] = bit
    return table


def partitions_uniquely_identify(table: np.ndarray) -> bool:
    """Check that every column of the partition table is distinct."""
    M, n_perms = table.shape
    seen = set()
    for j in range(n_perms):
        codeword = tuple(table[:, j].tolist())
        if codeword in seen:
            return False
        seen.add(codeword)
    return True


# --- Layout helpers ---------------------------------------------------------

def n_states_for(M: int) -> int:
    return M + 3


def n_actions_for(M: int, K: int) -> int:
    return M + K


def n_static_for_K(K: int) -> int:
    return math.factorial(K)


def state_indices(M: int) -> dict[str, int]:
    return {
        "START": 0,
        **{f"PROBE_{i}": 1 + i for i in range(M)},
        "SUCCESS": 1 + M,
        "FAILURE": 2 + M,
    }


def action_indices(M: int, K: int) -> dict[str, int]:
    return {
        **{f"VISIT_PROBE_{i}": i for i in range(M)},
        **{f"OPEN_DOOR_{i}": M + i for i in range(K)},
    }


# --- Tensor builders --------------------------------------------------------

def default_correct_door(perm: tuple[int, ...]) -> int:
    """Default 'correct door' rule for the door-code task: pi(0).

    Open knob (see DoorCodeEnv docstring): swap this for any function
    of the permutation to make different cells of pi action-relevant.
    """
    return perm[0]


def create_transition_tensor(
    K: int,
    M: int,
    correct_door_fn=default_correct_door,
) -> np.ndarray:
    """T with shape (n_states, n_states, K!, M+K)."""
    n_states = n_states_for(M)
    n_actions = n_actions_for(M, K)
    n_static = n_static_for_K(K)
    perms = enumerate_permutations(K)
    layout = state_indices(M)

    START = layout["START"]
    SUCCESS = layout["SUCCESS"]
    FAILURE = layout["FAILURE"]
    PROBE = [layout[f"PROBE_{i}"] for i in range(M)]
    non_terminal = [START] + PROBE

    T = np.zeros((n_states, n_states, n_static, n_actions))

    for theta_idx, perm in enumerate(perms):
        correct_door = correct_door_fn(perm)
        if not 0 <= correct_door < K:
            raise ValueError(
                f"correct_door_fn({perm}) returned {correct_door}; "
                f"must be in [0, {K})."
            )

        for s_old in non_terminal:
            for i in range(M):
                T[PROBE[i], s_old, theta_idx, i] = 1.0
            for i in range(K):
                door_action = M + i
                target = SUCCESS if i == correct_door else FAILURE
                T[target, s_old, theta_idx, door_action] = 1.0

        for a in range(n_actions):
            T[SUCCESS, SUCCESS, theta_idx, a] = 1.0
            T[FAILURE, FAILURE, theta_idx, a] = 1.0

    return T


def create_observation_tensors(
    K: int,
    partition_table: np.ndarray,
    probe_noise: float = 0.0,
) -> list[np.ndarray]:
    """Build [B_position, B_probe, B_outcome].

    Shapes:
      B_position : (M+3, M+3)        theta-independent
      B_probe    : (3, M+3, K!)      theta-dependent at PROBE_i states
      B_outcome  : (3, M+3)          theta-independent
    """
    if not 0.0 <= probe_noise <= 0.5:
        raise ValueError(
            f"probe_noise must be in [0, 0.5]; got {probe_noise}. "
            "Values > 0.5 are equivalent to 1 - probe_noise with a "
            "flipped predicate (and worse than 0.5)."
        )
    M, n_static = partition_table.shape
    n_states = n_states_for(M)
    layout = state_indices(M)

    PROBE = [layout[f"PROBE_{i}"] for i in range(M)]
    PROBE_SET = set(PROBE)
    SUCCESS = layout["SUCCESS"]
    FAILURE = layout["FAILURE"]

    B_position = np.eye(n_states)

    B_probe = np.zeros((N_PROBE_OBS, n_states, n_static))
    p_correct = 1.0 - probe_noise
    p_flipped = probe_noise
    for theta_idx in range(n_static):
        for i in range(M):
            true_bit = int(partition_table[i, theta_idx])
            B_probe[true_bit, PROBE[i], theta_idx] = p_correct
            B_probe[1 - true_bit, PROBE[i], theta_idx] = p_flipped
            # Neutral never emitted at probe stations.
        for s in range(n_states):
            if s not in PROBE_SET:
                B_probe[PROBE_NEUTRAL, s, theta_idx] = 1.0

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
    M: int,
    success_logit: float = 4.0,
    failure_logit: float = -4.0,
) -> np.ndarray:
    """(n_states, n_static) softmax preference: SUCCESS preferred, FAILURE not."""
    n_states = n_states_for(M)
    n_static = n_static_for_K(K)
    layout = state_indices(M)

    logits = np.zeros((n_states, n_static))
    logits[layout["SUCCESS"], :] = success_logit
    logits[layout["FAILURE"], :] = failure_logit

    exp_logits = np.exp(logits - logits.max(axis=0, keepdims=True))
    return exp_logits / exp_logits.sum(axis=0, keepdims=True)


def create_modality_registry(K: int, M: int) -> ModalityRegistry:
    """Three-channel registry: position (INDEP), probe (CONDITIONAL),
    outcome (INDEP)."""
    layout = state_indices(M)
    probe_states = frozenset(layout[f"PROBE_{i}"] for i in range(M))
    return ModalityRegistry(modalities=(
        ObservationModality(
            name="position",
            cardinality=n_states_for(M),
            theta_dependence=ThetaDependence.INDEPENDENT,
        ),
        ObservationModality(
            name="probe",
            cardinality=N_PROBE_OBS,
            theta_dependence=ThetaDependence.CONDITIONAL,
            informative_states=probe_states,
        ),
        ObservationModality(
            name="outcome",
            cardinality=N_OUTCOME_OBS,
            theta_dependence=ThetaDependence.INDEPENDENT,
        ),
    ))


# --- Environment class ------------------------------------------------------

class DoorCodeEnv:
    """Discrete door-code POMDP with a persistent permutation theta and
    binary-partition probes (optionally noisy).

    Open knobs (see `door_code_system_id.md` "M5: Focused Experiment
    Suite" and the per-paper ablation list):
    - `partitions`: which predicates the probe stations report. The
      default for K in {3, 4, 5} uniquely identifies S_K. Custom
      predicates can spread information about pi(0) across more (or
      fewer) probe bits.
    - `correct_door_fn`: which cell of pi the agent must open (default
      pi(0)). Swap to e.g. `lambda p: p[K-1]` to make a different cell
      action-relevant, or to a more complex function so multiple probes
      must agree before the door choice is determined.
    - `goal`: the (n_states, n_static) preference. Default prefers
      SUCCESS uniformly across theta. Override to make goals theta-
      dependent (e.g., a richer reward depending on more cells of pi)
      so full identification — not just identifying pi(0) — is
      necessary for optimal action.

    Future variants kept open by these knobs include "open the doors in
    pi-order" tasks (multi-step success) and "preparation states"
    (so even with full theta knowledge the optimal trajectory is not
    one step). They are NOT implemented in the env class itself; build
    them by composing the existing layout with extended state/action
    spaces.

    Args:
        K: number of doors / symbols (>= 2).
        M: number of probe stations. Defaults to len(default_partitions(K)).
        probe_noise: per-probe bit-flip probability in [0, 0.5].
        partitions: optional list of M predicates, one per probe.
            If None, uses default_partitions(K).
        correct_door_fn: optional callable (perm) -> int specifying the
            "correct door" for each permutation. Default: pi(0).
        goal: optional override for the goal preference tensor with
            shape (n_states, n_static). If None, uses create_goal.
        obs_seed: seed for the env's stochastic-emission RNG. None means
            non-reproducible; an int makes emissions reproducible across
            runs with the same actions.
    """

    def __init__(
        self,
        K: int = 4,
        M: int | None = None,
        probe_noise: float = 0.0,
        partitions: list[Callable[[tuple[int, ...]], int]] | None = None,
        correct_door_fn: Callable[[tuple[int, ...]], int] | None = None,
        goal: np.ndarray | None = None,
        obs_seed: int | None = 0,
    ) -> None:
        if K < 2:
            raise ValueError(f"K must be >= 2, got {K}")

        if partitions is None:
            partitions = default_partitions(K)
        if M is None:
            M = len(partitions)
        if len(partitions) != M:
            raise ValueError(
                f"partitions has {len(partitions)} entries but M={M}."
            )
        if correct_door_fn is None:
            correct_door_fn = default_correct_door

        self.K = K
        self.M = M
        self.probe_noise = probe_noise
        self.n_states = n_states_for(M)
        self.n_actions = n_actions_for(M, K)
        self.n_static = n_static_for_K(K)
        self._correct_door_fn = correct_door_fn

        self._layout = state_indices(M)
        self._START = self._layout["START"]
        self._SUCCESS = self._layout["SUCCESS"]
        self._FAILURE = self._layout["FAILURE"]
        self._PROBE = [self._layout[f"PROBE_{i}"] for i in range(M)]
        self._terminals = {self._SUCCESS, self._FAILURE}

        self._perms = enumerate_permutations(K)
        self._partition_table = build_partition_table(K, partitions)
        self._unique_codewords = partitions_uniquely_identify(self._partition_table)

        self._T = create_transition_tensor(K, M, correct_door_fn=correct_door_fn)
        self._B_list = create_observation_tensors(
            K, self._partition_table, probe_noise=probe_noise,
        )
        if goal is None:
            self._goal = create_goal(K, M)
        else:
            expected_shape = (self.n_states, self.n_static)
            if goal.shape != expected_shape:
                raise ValueError(
                    f"goal shape {goal.shape} != expected {expected_shape}"
                )
            self._goal = np.asarray(goal)
        self._registry = create_modality_registry(K, M)

        self._rng = np.random.default_rng(obs_seed)
        self._agent_state: int = self._START
        self._theta: int = 0

    def reset(
        self,
        seed: int | None = None,
        theta: int | None = None,
    ) -> StepResult:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if theta is None:
            self._theta = int(self._rng.integers(0, self.n_static))
        else:
            if not 0 <= theta < self.n_static:
                raise ValueError(
                    f"theta must be in [0, {self.n_static}), got {theta}"
                )
            self._theta = theta
        self._agent_state = self._START
        obs, obs_per_channel = self._make_obs()
        return StepResult(
            obs=obs, reward=0.0, terminated=False, truncated=False,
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
            obs=obs, reward=reward, terminated=terminated, truncated=False,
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

    def get_partition_table(self) -> np.ndarray:
        return self._partition_table

    @property
    def theta(self) -> int:
        return self._theta

    @property
    def theta_permutation(self) -> tuple[int, ...]:
        return self._perms[self._theta]

    @property
    def correct_door(self) -> int:
        return self._correct_door_fn(self._perms[self._theta])

    @property
    def agent_state(self) -> int:
        return self._agent_state

    @property
    def partitions_uniquely_identify_theta(self) -> bool:
        return self._unique_codewords

    def _make_obs(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        position = np.zeros(self.n_states)
        position[self._agent_state] = 1.0

        probe = np.zeros(N_PROBE_OBS)
        if self._agent_state in self._PROBE:
            probe_idx = self._PROBE.index(self._agent_state)
            true_bit = int(self._partition_table[probe_idx, self._theta])
            if self.probe_noise > 0:
                flipped = self._rng.random() < self.probe_noise
            else:
                flipped = False
            emitted_bit = (1 - true_bit) if flipped else true_bit
            probe[emitted_bit] = 1.0
        else:
            probe[PROBE_NEUTRAL] = 1.0

        outcome = np.zeros(N_OUTCOME_OBS)
        if self._agent_state == self._SUCCESS:
            outcome[OUTCOME_SUCCESS] = 1.0
        elif self._agent_state == self._FAILURE:
            outcome[OUTCOME_FAILURE] = 1.0
        else:
            outcome[OUTCOME_NEUTRAL] = 1.0

        obs = np.concatenate([position, probe, outcome])
        obs_per_channel = {
            "position": position, "probe": probe, "outcome": outcome,
        }
        return obs, obs_per_channel
