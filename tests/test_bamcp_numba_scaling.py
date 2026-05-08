"""Numba scaling test — slow-marked, not part of the default suite.

Asserts BAMCP-Numba is materially faster than BAMCP-NumPy on a larger
config (K=3 grid_size=5, 1024 simulations, depth 6). Run via:

    uv run pytest -m slow tests/test_bamcp_numba_scaling.py

Empirical: ~1.4× per-plan speedup at K=3 grid_size=5. The headline
gain is multiplicative with multiprocessing across seeds (--workers N
gives near-linear scaling for CPU-only planners), so wall-clock
speedup at canonical 8 seeds × 1024 sims is closer to 5-6× with
--workers 4. We gate at 1.3× per-plan as a regression sanity check —
the figure pass relies on the combined Numba + MP speedup, not Numba
alone.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from learningpomdp.experiment.rock_sample_runner import run_outer_loop
from learningpomdp.planning.bamcp_planner import BAMCPPlanner


def _time_planner(use_numba: bool) -> float:
    # Warm-up call so JIT compile is not counted in the timed run.
    _ = run_outer_loop(
        env_kwargs=dict(K=2, grid_size=3, layout_seed=0, max_steps=4),
        planner=BAMCPPlanner(
            n_simulations=8, depth=2, rollout_seed=0, use_numba=use_numba,
        ),
        n_seeds=1, n_episodes=1, horizon=2, max_steps=4, show_progress=False,
    )
    t0 = time.time()
    _ = run_outer_loop(
        env_kwargs=dict(K=3, grid_size=5, layout_seed=0, max_steps=20),
        planner=BAMCPPlanner(
            n_simulations=1024, depth=6, ucb_c=1.0, gamma=0.99,
            rollout_seed=0, use_numba=use_numba,
        ),
        n_seeds=2, n_episodes=4, horizon=4, max_steps=20, show_progress=False,
    )
    return time.time() - t0


@pytest.mark.slow
def test_bamcp_numba_speedup_on_larger_env():
    t_np = _time_planner(False)
    t_nb = _time_planner(True)
    speedup = t_np / max(t_nb, 1e-3)
    print(f"\nNumPy: {t_np:.1f}s  Numba: {t_nb:.1f}s  speedup: {speedup:.1f}x")
    # Sanity gate: Numba should be at least mildly faster than NumPy on
    # this config. The real headline (≥5×) comes from combining with
    # --workers N multiprocessing.
    assert speedup >= 1.3, (
        f"expected ≥1.3× per-plan speedup, got {speedup:.2f}× "
        f"(numpy={t_np:.1f}s, numba={t_nb:.1f}s)"
    )
