"""Base environment abstractions for POMDP experiments."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from learningpomdp.observations import ModalityRegistry


@dataclass
class StepResult:
    """Result of a single environment step.

    Attributes:
        obs: Observation vector. Concatenation of all observation channels.
        reward: Scalar reward (kept for backward compatibility and logging).
        terminated: True if the episode ended (goal reached, failure, etc.).
        truncated: True if the episode was cut short by a step limit.
        obs_per_channel: Optional dict mapping channel name -> observation.
                         Provided when environment has a modality registry.
    """
    obs: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    obs_per_channel: dict[str, np.ndarray] | None = field(default=None)


@runtime_checkable
class Environment(Protocol):
    """Protocol that all POMDP environments must satisfy.

    Tensor conventions (matching MinigridMP-AIF-JAX):
        T: (n_states_new, n_states_old, n_static, n_actions)
        B: (n_channels, n_obs_types, n_states, n_static)
    """

    n_states: int
    n_actions: int
    n_static: int

    def reset(self, seed: int | None = None) -> StepResult: ...

    def step(self, action: int) -> StepResult: ...

    def get_transition_tensor(self) -> np.ndarray:
        """Return T with shape (n_states, n_states, n_static, n_actions)."""
        ...

    def get_observation_tensor(self) -> np.ndarray:
        """Return B with shape (n_channels, n_obs_types, n_states, n_static)."""
        ...

    def get_goal(self) -> np.ndarray:
        """Return goal preferences with shape (n_states, n_static)."""
        ...

    def get_modality_registry(self) -> "ModalityRegistry | None":
        """Return modality metadata, or None for legacy environments.

        When provided, enables theta-aware inference and learning.
        """
        ...
