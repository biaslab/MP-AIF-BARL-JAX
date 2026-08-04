"""Persistent-oracle baseline — knows θ_persistent, still infers θ_episodic.

`OraclePlanner` collapses q(θ) onto the *full* truth, episodic components
included, so on RockSample it is handed the rock qualities for free and
SENSE actions become worthless to it. That makes it a very loose upper
bound: the gap between it and AIF-MP mixes two unrelated things — the
residual episodic uncertainty no planner can avoid, and AIF-MP's own
suboptimality. This planner splits that gap. It pins only the persistent
components (RockSample's sensor-reliability pattern) to the truth and
leaves the episodic ones (rock qualities) to be inferred from
observations exactly as the agent does, so SENSE still pays off.

Mechanically this is `PSRLPlanner`'s persistent-only path with the
*sampling* step replaced by the truth: instead of drawing
θ̃_persistent ~ q(θ_persistent) once per episode, we take
θ_persistent = θ_true_persistent, and `plan()` reconditions the *live*
within-episode posterior on it at every step, yielding
q(θ_episodic | θ_true_persistent) for the inner solve.

Wraps a `VBPPlanner`, matching `OraclePlanner`'s choice, so the
Oracle / Persistent-Oracle / AIF-MP comparison is apples-to-apples.

**Only meaningful on rock_sample.** It is the one benchmark with both
persistent and episodic θ components. factored_tiger's θ is purely
persistent, and door_code / minigrid have a single persistent component,
so on all three "persistent-only" is the same as the full Oracle and
this planner is redundant — do not add it to their slates.

Runner contract: at episode start the runner calls
`prepare_episode(q_static, rng, theta_true=..., theta_spec=...)`; both
runners already dispatch those two kwargs off the signature.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import jax.numpy as jnp
import numpy as np

from learningpomdp.inference.state_inference import _condition_on_persistent
from learningpomdp.planning.base import Planner

if TYPE_CHECKING:
    from learningpomdp.factors import ThetaSpec


class PersistentOraclePlanner:
    """Plans against q(θ_episodic | θ_true_persistent).

    Args:
        base_planner: model-based planner used for the inner solve. VBP
            is the canonical choice (as for `OraclePlanner`).
    """

    def __init__(self, base_planner: Planner) -> None:
        self._base = base_planner
        # Persistent-axis values of θ_true, in axis order — what
        # `_condition_on_persistent` expects. None until prepare_episode.
        self._persistent_idx_tuple: Optional[tuple[int, ...]] = None

    def prepare_episode(
        self,
        q_static: jnp.ndarray,
        rng: np.random.Generator,
        theta_true: int | None = None,
        theta_spec: "Optional[ThetaSpec]" = None,
    ) -> None:
        if theta_true is None or theta_spec is None:
            raise RuntimeError(
                "PersistentOraclePlanner.prepare_episode requires both "
                "theta_true and theta_spec; the runner must pass them as "
                "kwargs (got theta_true="
                f"{theta_true!r}, theta_spec={theta_spec!r})."
            )
        components = theta_spec.unravel(int(theta_true))
        self._persistent_idx_tuple = tuple(
            components[k] for k in theta_spec.persistent_components
        )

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
        if self._persistent_idx_tuple is None:
            raise RuntimeError(
                "PersistentOraclePlanner.prepare_episode() must be called "
                "before plan()."
            )
        if theta_spec is None:
            raise RuntimeError(
                "PersistentOraclePlanner.plan() requires theta_spec."
            )
        q = jnp.asarray(q_static).reshape(theta_spec.component_sizes)
        q_cond, _ = _condition_on_persistent(
            q, self._persistent_idx_tuple, theta_spec,
        )
        return self._base.plan(
            q_state, q_cond.astype(jnp.float32), T, B_list, goal, horizon,
            theta_mask=theta_mask,
            theta_spec=theta_spec,
            t_factor_spec=t_factor_spec,
            b_factor_specs=b_factor_specs,
        )
