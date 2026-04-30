"""BOSS — Best of Sampled Set.

Asmuth, Li, Littman, Nouri, Wingate 2009. Bayesian RL via optimism in the
face of uncertainty: sample K MDPs from the posterior, plan greedily on
an "optimistic union" of the sampled set.

This implementation specializes to the BAMDP setting where uncertainty
is over a single static parameter theta:

1. At episode start, sample n_samples thetas from q(theta).
2. For each sample, plan under that theta as if it were known
   (sharp prior on theta_k), using a base model-based planner
   (AIFPlanner by default — VBPPlanner also works).
3. Combine the K action distributions optimistically: pick the action
   distribution that has the highest mass on its argmax (i.e., "if any
   sampled theta is highly confident in some action, take that
   action"). Concretely we use max-over-samples per action then
   renormalize, so any action that is best under at least one sampled
   theta gets to compete.

n_samples=1 reduces exactly to PSRL. n_samples=K is BOSS-K. Larger
n_samples = more optimism / exploration.

Same generative model and online setting as AIF/PSRL/VBP/BeliefQ.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from learningpomdp.planning.base import Planner


class BOSSPlanner:
    """Sample K thetas per episode, plan with each, optimistically combine.

    Args:
        base_planner: any model-based Planner (AIFPlanner / VBPPlanner).
            Called once per sampled theta, with q_static collapsed to a
            one-hot on the sample.
        n_samples: number of theta samples per episode. Default 4.
    """

    def __init__(self, base_planner: Planner, n_samples: int = 4) -> None:
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")
        self._base = base_planner
        self.n_samples = n_samples
        self._sampled_thetas: list[int] | None = None

    @property
    def current_samples(self) -> list[int] | None:
        return None if self._sampled_thetas is None else list(self._sampled_thetas)

    def prepare_episode(
        self, q_static: jnp.ndarray, rng: np.random.Generator,
    ) -> list[int]:
        """Sample n_samples thetas ~ q_static. Returns the sampled list
        for inspection / logging."""
        p = np.asarray(q_static, dtype=np.float64)
        s = p.sum()
        if s <= 0:
            raise ValueError("q_static is not a valid distribution (sum <= 0).")
        p = p / s
        self._sampled_thetas = [
            int(rng.choice(len(p), p=p)) for _ in range(self.n_samples)
        ]
        return list(self._sampled_thetas)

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
        if self._sampled_thetas is None:
            raise RuntimeError(
                "BOSSPlanner.prepare_episode() must be called before plan()."
            )
        n_static = q_static.shape[0]

        # Plan under each sampled theta with a sharp prior, collect dists.
        per_sample_dists: list[np.ndarray] = []
        for theta_k in self._sampled_thetas:
            sharp = jnp.zeros(n_static, dtype=jnp.float32).at[theta_k].set(1.0)
            dist = self._base.plan(
                q_state, sharp, T, B_list, goal, horizon, theta_mask=theta_mask,
            )
            per_sample_dists.append(np.asarray(dist, dtype=np.float64))

        # Optimistic combination: max-per-action across the K samples.
        stacked = np.stack(per_sample_dists, axis=0)  # (K, n_actions)
        opt_dist = stacked.max(axis=0)
        # Renormalize.
        s = opt_dist.sum()
        if s > 0:
            opt_dist = opt_dist / s
        else:
            opt_dist = np.ones_like(opt_dist) / len(opt_dist)
        return jnp.asarray(opt_dist, dtype=jnp.float32)
