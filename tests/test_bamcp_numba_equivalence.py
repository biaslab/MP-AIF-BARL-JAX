"""Statistical equivalence: Numba BAMCP/Factored-BAMCP/BOSS match the
NumPy reference on K=2 RockSample within 3 standard errors over 32
seeds.

RNG paths diverge (Numba uses ``np.random``, the NumPy path uses
``np.random.Generator``), so bit-identical output is impossible.
Monte-Carlo means must agree.
"""

from __future__ import annotations

import numpy as np
import pytest

from learningpomdp.experiment.rock_sample_runner import run_outer_loop
from learningpomdp.planning.bamcp_planner import BAMCPPlanner
from learningpomdp.planning.boss_planner import BOSSPlanner


SMALL_CONFIG = dict(
    env_kwargs=dict(K=2, grid_size=3, layout_seed=0, max_steps=8),
    n_seeds=32,
    n_episodes=4,
    horizon=3,
    max_steps=8,
    show_progress=False,
)
N_SE_TOLERANCE = 3.0


def _build_planner(use_numba: bool, factored: bool = False) -> BAMCPPlanner:
    return BAMCPPlanner(
        n_simulations=64, depth=4, ucb_c=1.0, gamma=0.99,
        rollout_seed=0, factored_root_sample=factored,
        use_numba=use_numba,
    )


def _assert_means_match(
    res_np, res_nb, metric: str, tol_se: float = N_SE_TOLERANCE,
) -> None:
    last_np = getattr(res_np, metric)[:, -1]
    last_nb = getattr(res_nb, metric)[:, -1]
    diff = abs(last_np.mean() - last_nb.mean())
    pooled_se = float(np.sqrt(last_np.var(ddof=1) / len(last_np)
                              + last_nb.var(ddof=1) / len(last_nb)))
    msg = (
        f"{metric}: numpy={last_np.mean():.4f} numba={last_nb.mean():.4f} "
        f"diff={diff:.4f} pooled_SE={pooled_se:.4f} (tol={tol_se} SE)"
    )
    # Allow a small floor on pooled_se to avoid trivially-strict gates
    # when both runs collapse to identical values (both 0).
    floor_se = 0.05
    threshold = tol_se * max(pooled_se, floor_se)
    assert diff <= threshold, msg


def test_bamcp_numba_matches_numpy_in_distribution():
    res_np = run_outer_loop(planner=_build_planner(False), seed=0, **SMALL_CONFIG)
    res_nb = run_outer_loop(planner=_build_planner(True), seed=0, **SMALL_CONFIG)
    for metric in (
        "cumulative_reward",
        "posterior_entropy_persistent",
        "posterior_entropy_episodic",
        "n_senses",
    ):
        _assert_means_match(res_np, res_nb, metric)


def test_factored_bamcp_numba_matches_numpy_in_distribution():
    res_np = run_outer_loop(
        planner=_build_planner(False, factored=True), seed=0, **SMALL_CONFIG,
    )
    res_nb = run_outer_loop(
        planner=_build_planner(True, factored=True), seed=0, **SMALL_CONFIG,
    )
    for metric in (
        "cumulative_reward",
        "posterior_entropy_persistent",
        "posterior_entropy_episodic",
    ):
        _assert_means_match(res_np, res_nb, metric)


def _build_boss(use_numba: bool) -> BOSSPlanner:
    return BOSSPlanner(
        n_samples=2, n_simulations=64, depth=4, ucb_c=1.0, gamma=0.99,
        rollout_seed=0, use_numba=use_numba,
    )


def test_boss_numba_matches_numpy_in_distribution():
    res_np = run_outer_loop(planner=_build_boss(False), seed=0, **SMALL_CONFIG)
    res_nb = run_outer_loop(planner=_build_boss(True), seed=0, **SMALL_CONFIG)
    for metric in (
        "cumulative_reward",
        "posterior_entropy_persistent",
        "posterior_entropy_episodic",
    ):
        _assert_means_match(res_np, res_nb, metric)
