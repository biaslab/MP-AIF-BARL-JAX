"""Base environment abstractions for POMDP experiments."""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass
class StepResult:
    """Result of a single environment step.

    Attributes:
        obs: Observation vector. Concatenation of all observation channels.
        reward: Scalar reward.
        terminated: True if the episode ended (goal reached, failure, etc.).
        truncated: True if the episode was cut short by a step limit.
    """
    obs: np.ndarray
    reward: float
    terminated: bool
    truncated: bool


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
