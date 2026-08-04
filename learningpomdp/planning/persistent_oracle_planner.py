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

**The inner solver matters here, unlike for the full Oracle.** With all
of θ known the inner solve needs no information-seeking at all, so
`OraclePlanner`'s VBP base is effectively optimal. A *persistent* oracle
still has to earn the episodic components, so its score is as much a
statement about how well the base planner explores as about the
information it was handed. Measured at `K=2, grid_size=3, horizon=5`
(2 seeds x 2 episodes, mean normalized return):

    Oracle (VBP)              1.00
    persistent oracle (AIF)   0.75
    VBP                       0.50
    persistent oracle (VBP)   0.38
    AIF-MP                    0.25

The VBP-based persistent oracle scores *below plain VBP*, which knows
strictly less — it over-senses (4-5 SENSE per episode vs the full
Oracle's 0-1) and burns the step budget. So it is a useful diagnostic of
the base planner but **not** an upper bound on anything. The AIF-based
one does sit between AIF-MP and the full Oracle, and is the variant that
splits the headroom gap, since it differs from AIF-MP in exactly one
respect: it is handed θ_persistent. `scripts/run_rock_sample.py` wires
both (`persistent_oracle`, `persistent_oracle_aif`).

A second instance size reproduces the ordering independently — at
`K=3, grid_size=4, horizon=8, max_steps=20` the mean cumulative rewards
are Oracle 1.50 > persistent(AIF) 1.25 > AIF-MP 1.00 >
persistent(VBP) 0.25 — so this is not an artifact of one config.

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
            mirrors `OraclePlanner`; AIF is the variant that bounds
            AIF-MP. See the module docstring — the choice changes the
            number substantially.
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
