"""Goal/preference abstractions for Active Inference planning.

Supports two preference modes:
1. State preferences: C(x) or C(x, theta) - "prefer being in state x"
2. Observation preferences: C_obs(y) - "prefer observing y in modality k"

Both modes can be combined, and both integrate with BP planning via
terminal messages in the backward pass.
"""

from dataclasses import dataclass
from enum import Enum, auto

import jax.numpy as jnp


class GoalType(Enum):
    """Type of goal specification."""
    STATE = auto()       # C_state only: prefer being in state(s)
    OBSERVATION = auto() # C_obs present: prefer observing certain outcomes


@dataclass(frozen=True)
class Goal:
    """Unified goal supporting state and/or observation preferences.

    Usage patterns:
        1. State-only (1D): Goal(C_state=jnp.array([...]))
           Shape (n_states,) - theta-independent state preferences.

        2. State-only (2D): Goal(C_state=jnp.array([[...]]))
           Shape (n_states, n_static) - state preferences per theta.

        3. Observation-only: Goal(C_obs={channel: jnp.array([...])})
           Dict mapping channel index to (n_obs,) log-preferences.

        4. Combined: Goal(C_state=..., C_obs=...)
           Both state and observation preferences active.

    All preference tensors should be in log-space (unnormalized log-probs).
    The planner will normalize as needed.

    Attributes:
        C_state: State preferences. Shape (n_states,) or (n_states, n_static).
                 None if using observation preferences only.
        C_obs: Observation preferences. Dict mapping channel index to
               (n_obs_types,) array of log-preferences.
               None if using state preferences only.
    """
    C_state: jnp.ndarray | None = None
    C_obs: dict[int, jnp.ndarray] | None = None

    def __post_init__(self) -> None:
        if self.C_state is None and self.C_obs is None:
            raise ValueError("Goal must have at least C_state or C_obs")

        if self.C_state is not None:
            if self.C_state.ndim not in (1, 2):
                raise ValueError(
                    f"C_state must be 1D or 2D, got shape {self.C_state.shape}"
                )

        if self.C_obs is not None:
            for ch, pref in self.C_obs.items():
                if not isinstance(ch, int):
                    raise ValueError(f"C_obs keys must be int, got {type(ch)}")
                if pref.ndim != 1:
                    raise ValueError(
                        f"C_obs[{ch}] must be 1D, got shape {pref.shape}"
                    )

    @property
    def goal_type(self) -> GoalType:
        """Determine the goal type based on which preferences are set."""
        if self.C_state is not None and self.C_obs is None:
            return GoalType.STATE
        return GoalType.OBSERVATION  # C_obs present (possibly with C_state)

    @property
    def has_theta_dependency(self) -> bool:
        """Whether state preferences vary with theta."""
        return self.C_state is not None and self.C_state.ndim == 2

    @property
    def has_observation_preferences(self) -> bool:
        """Whether observation preferences are specified."""
        return self.C_obs is not None and len(self.C_obs) > 0

    @property
    def n_states(self) -> int | None:
        """Number of states (from C_state shape), or None if obs-only."""
        if self.C_state is None:
            return None
        return self.C_state.shape[0]

    @property
    def n_static(self) -> int | None:
        """Number of theta values (from 2D C_state), or None if 1D/obs-only."""
        if self.C_state is None or self.C_state.ndim == 1:
            return None
        return self.C_state.shape[1]

    @classmethod
    def from_state_preferences(
        cls,
        C_state: jnp.ndarray,
    ) -> "Goal":
        """Create a state-only goal from a preference array."""
        return cls(C_state=C_state)

    @classmethod
    def from_observation_preferences(
        cls,
        C_obs: dict[int, jnp.ndarray],
    ) -> "Goal":
        """Create an observation-only goal from channel preferences."""
        return cls(C_obs=C_obs)


def is_goal_object(goal: jnp.ndarray | Goal) -> bool:
    """Check if goal is a Goal object vs legacy array."""
    return isinstance(goal, Goal)


def unwrap_legacy_goal(goal: jnp.ndarray | Goal) -> jnp.ndarray | None:
    """Extract C_state from goal, handling both legacy arrays and Goal objects.

    Returns:
        State preference array, or None if goal is obs-only Goal.
    """
    if isinstance(goal, Goal):
        return goal.C_state
    return goal  # Legacy array
