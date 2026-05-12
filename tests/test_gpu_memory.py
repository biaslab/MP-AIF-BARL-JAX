"""Tests for the device-memory probe and runner instrumentation.

The probe must return a non-negative int on every backend (CPU returns
0; GPU/TPU return cumulative `peak_bytes_in_use`). End-to-end, the
runner must flow the per-episode reading into `per_episode` and the
across-episode max into `derived.peak_gpu_bytes_max`.
"""

from __future__ import annotations

import numpy as np

from learningpomdp.environments.door_code import DoorCodeEnv
from learningpomdp.experiment.door_code_runner import (
    build_derived_metrics,
    run_outer_loop,
)
from learningpomdp.planning.aif_planner import AIFPlanner
from learningpomdp.util.gpu_memory import peak_bytes_in_use


def test_peak_bytes_in_use_returns_non_negative_int() -> None:
    value = peak_bytes_in_use()
    assert isinstance(value, int)
    assert value >= 0


def test_build_derived_metrics_includes_peak_when_provided() -> None:
    posterior = np.full((3, 4), 0.5)
    peak = np.array([[1024, 2048, 4096, 8192]] * 3, dtype=int)
    derived = build_derived_metrics(posterior, peak_gpu_bytes=peak)
    assert "peak_gpu_bytes_max" in derived
    assert derived["peak_gpu_bytes_max"] == 8192


def test_build_derived_metrics_omits_peak_when_not_provided() -> None:
    posterior = np.full((3, 4), 0.5)
    derived = build_derived_metrics(posterior)
    assert "peak_gpu_bytes_max" not in derived


def test_outer_loop_summary_carries_peak_gpu_bytes() -> None:
    """Tiny K=2 run threads through summary dict end-to-end."""
    result = run_outer_loop(
        env_kwargs={"K": 2, "M": 1, "lock_length": 1, "probe_noise": 0.0},
        planner=AIFPlanner(),
        n_seeds=1,
        n_episodes=1,
        horizon=2,
        max_steps=3,
        show_progress=False,
    )
    summary = result.to_summary_dict()
    assert "peak_gpu_bytes" in summary["per_episode"]
    arr = summary["per_episode"]["peak_gpu_bytes"]
    assert len(arr) == 1 and len(arr[0]) == 1
    assert arr[0][0] >= 0
    assert "peak_gpu_bytes_max" in summary["derived"]
    assert summary["derived"]["peak_gpu_bytes_max"] >= 0
