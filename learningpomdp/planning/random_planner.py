"""Random baseline — uniform action selection.

Lower-bound planner for the M1 ablation: makes no use of the model,
the belief, or the goal. The mean episode return under RandomPlanner
is the floor any informed method must clear. Stays inside the
inference-only-planner constraint by virtue of being a degenerate
inference (uniform posterior over actions).

Stateless across episodes; no hooks. `n_actions` is read from
`T.shape[-1]` so the planner is env-agnostic and reusable on the
spatial (M2) and factorized-theta (M3) envs without changes.
"""

from __future__ import annotations

import jax.numpy as jnp


class RandomPlanner:
    """Returns the uniform action distribution at every step."""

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
        n_actions = T.shape[-1]
        return jnp.ones(n_actions, dtype=jnp.float32) / n_actions
