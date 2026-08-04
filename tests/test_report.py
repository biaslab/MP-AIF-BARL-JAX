"""Window metrics, censored identification, and the table emitter.

Three groups:

  * `learningpomdp/experiment/report.py` window metrics on synthetic
    arrays with hand-computed answers, including the NaN handling that
    `reward_normalised` forces.
  * the right-censored identification fields added to
    `episodes_to_identify` — edge cases mirroring
    `tests/test_derived_metrics.py` (all cross / none cross / mixed /
    threshold respected), plus the guarantee that no pre-existing field
    changed.
  * `scripts/make_tables.py` end-to-end on a synthetic `output/` tree,
    and — when a real `output/` is present — a golden check that the
    emitted numbers still match the values published in the paper. That
    last test is the drift detector: the published tables were
    hand-typed, so nothing else in the repo would notice them going
    stale.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from learningpomdp.experiment.door_code_runner import episodes_to_identify
from learningpomdp.experiment.report import (
    final_episode_mean_ci,
    mean_ci,
    paired_window_difference,
    per_decision_planning_time,
    theta_pairing,
    window_mean_ci,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# scripts/ is not a package; put it on the path so the golden test can
# call the emitter's row builder directly instead of parsing LaTeX back.
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import make_tables  # noqa: E402


# ---------------------------------------------------------------- window metrics


def test_mean_ci_hand_computed() -> None:
    # mean 3, sample std 1 over 5 points -> SEM = 1/sqrt(5).
    mean, ci = mean_ci([2.0, 2.0, 3.0, 4.0, 4.0])
    assert mean == pytest.approx(3.0)
    assert ci == pytest.approx(1.96 * 1.0 / math.sqrt(5))


def test_mean_ci_single_finite_value_has_no_width() -> None:
    mean, ci = mean_ci([7.0, np.nan, np.nan])
    assert mean == pytest.approx(7.0)
    assert ci == 0.0


def test_mean_ci_all_nan_is_nan() -> None:
    mean, ci = mean_ci([np.nan, np.nan])
    assert math.isnan(mean) and math.isnan(ci)


def test_window_mean_ci_picks_the_right_episodes() -> None:
    # 3 seeds x 4 episodes. Early window k=2 -> per-seed means
    # (0, 10, 20); final window k=2 -> (1, 11, 21).
    arr = np.array([
        [0.0, 0.0, 1.0, 1.0],
        [10.0, 10.0, 11.0, 11.0],
        [20.0, 20.0, 21.0, 21.0],
    ])
    early, early_ci = window_mean_ci(arr, 2, "early")
    final, final_ci = window_mean_ci(arr, 2, "final")
    assert early == pytest.approx(10.0)
    assert final == pytest.approx(11.0)
    # Same spread in both windows: std([0,10,20], ddof=1) = 10.
    expected = 1.96 * 10.0 / math.sqrt(3)
    assert early_ci == pytest.approx(expected)
    assert final_ci == pytest.approx(expected)


def test_window_mean_ci_is_per_seed_not_pooled() -> None:
    # Two blocks, flat at 0 and at 2. Both conventions give mean 1, but
    # pooling the four cells as if they were independent shrinks the
    # interval (n = 4, sample std 1.1547 -> 1.13) relative to aggregating
    # the two block-level means (n = 2, sample std sqrt(2) -> 1.96).
    arr = np.array([[0.0, 0.0], [2.0, 2.0]])
    mean, ci = window_mean_ci(arr, 2, "early")
    assert mean == pytest.approx(1.0)
    assert ci == pytest.approx(1.96 * math.sqrt(2) / math.sqrt(2))
    pooled = mean_ci(arr.reshape(-1))
    assert pooled[0] == pytest.approx(1.0)
    assert pooled[1] < ci


def test_window_mean_ci_skips_nan_cells_but_keeps_the_block() -> None:
    # reward_normalised is NaN when no positive reward was obtainable.
    # Seed 0's window is [4, NaN] -> block mean 4; seed 1 is all NaN and
    # drops out entirely, leaving a single finite block.
    arr = np.array([[4.0, np.nan], [np.nan, np.nan]])
    mean, ci = window_mean_ci(arr, 2, "early")
    assert mean == pytest.approx(4.0)
    assert ci == 0.0


def test_window_mean_ci_rejects_bad_side() -> None:
    with pytest.raises(ValueError):
        window_mean_ci(np.zeros((2, 2)), 1, "middle")


def test_final_episode_mean_ci_uses_the_last_column() -> None:
    arr = np.array([[0.0, 0.5], [0.0, 0.7]])
    mean, _ = final_episode_mean_ci(arr)
    assert mean == pytest.approx(0.6)


def test_per_decision_planning_time_divides_by_steps() -> None:
    # planning_time_s is an episode total: 10 s over 5 steps and 20 s
    # over 5 steps -> 30/10 = 3 s per decision.
    value = per_decision_planning_time([[10.0, 20.0]], [[5, 5]])
    assert value == pytest.approx(3.0)


def test_per_decision_planning_time_ignores_zero_step_episodes() -> None:
    value = per_decision_planning_time([[10.0, 99.0]], [[5, 0]])
    assert value == pytest.approx(2.0)


# ---------------------------------------------------------------- pairing


def test_theta_pairing_identical_sequences() -> None:
    out = theta_pairing([1, 2, 3], [1, 2, 3])
    assert out == {"n_compared": 3, "n_shared_theta": 3, "paired": True}


def test_theta_pairing_partial_overlap_is_unpaired() -> None:
    out = theta_pairing([1, 2, 3], [1, 9, 3])
    assert out["n_shared_theta"] == 2
    assert out["paired"] is False


def test_paired_window_difference_hand_computed() -> None:
    a = np.array([[3.0, 3.0], [5.0, 5.0]])
    b = np.array([[1.0, 1.0], [2.0, 2.0]])
    mean, ci = paired_window_difference(a, b, 2, "early")
    # Per-seed differences 2 and 3 -> mean 2.5, sample std 1/sqrt(2).
    assert mean == pytest.approx(2.5)
    assert ci == pytest.approx(1.96 * (1.0 / math.sqrt(2)) / math.sqrt(2))


def test_paired_window_difference_rejects_mismatched_seed_counts() -> None:
    with pytest.raises(ValueError):
        paired_window_difference(np.zeros((2, 2)), np.zeros((3, 2)), 1, "early")


# ------------------------------------------------- censored identification


def test_censored_fields_when_every_seed_crosses() -> None:
    out = episodes_to_identify(np.ones((4, 5)))
    assert out["fraction_identified_by_episode"] == [1.0, 1.0, 1.0, 1.0, 1.0]
    assert out["censored_median"] == 0.0
    assert out["censored_p25"] == 0.0
    assert out["censored_p75"] == 0.0


def test_censored_fields_when_no_seed_crosses() -> None:
    out = episodes_to_identify(np.full((3, 5), 0.5))
    assert out["fraction_identified_by_episode"] == [0.0] * 5
    # Every quantile lies beyond the budget, so all three are censored.
    assert out["censored_median"] is None
    assert out["censored_p25"] is None
    assert out["censored_p75"] is None


def test_censored_median_exceeds_the_conditional_median_when_mixed() -> None:
    # 4 seeds: crossings at 0, 1 and never (x2). Conditional median over
    # the two crossers is 0.5; only 50% of all blocks ever cross, so the
    # censored median is 1 and the censored p75 is beyond the budget.
    posterior = np.array([
        [0.95, 0.95, 0.95],
        [0.10, 0.95, 0.95],
        [0.10, 0.10, 0.10],
        [0.10, 0.10, 0.10],
    ])
    out = episodes_to_identify(posterior)
    assert out["median"] == 0.5
    assert out["fraction_identified"] == 0.5
    assert out["fraction_identified_by_episode"] == [0.25, 0.5, 0.5]
    assert out["censored_p25"] == 0.0
    assert out["censored_median"] == 1.0
    assert out["censored_p75"] is None


def test_censored_fields_respect_the_threshold() -> None:
    posterior = np.array([[0.5, 0.7, 0.85]])
    out = episodes_to_identify(posterior, threshold=0.8)
    assert out["fraction_identified_by_episode"] == [0.0, 0.0, 1.0]
    assert out["censored_median"] == 2.0
    out_high = episodes_to_identify(posterior, threshold=0.9)
    assert out_high["fraction_identified_by_episode"] == [0.0, 0.0, 0.0]
    assert out_high["censored_median"] is None


def test_existing_identification_fields_are_unchanged() -> None:
    # The figures and the ablation plots read these; adding the censored
    # fields must not perturb them.
    posterior = np.array([
        [0.5, 0.95, 0.95, 0.95],
        [0.5, 0.5, 0.5, 0.95],
        [0.1, 0.1, 0.1, 0.1],
    ])
    out = episodes_to_identify(posterior)
    assert out["per_seed"] == [1, 3, None]
    assert out["median"] == 2.0
    assert out["p25"] == 1.5
    assert out["p75"] == 2.5
    assert out["fraction_identified"] == pytest.approx(2 / 3)
    assert out["n_episodes_budget"] == 4
    assert out["threshold"] == 0.9


def test_survival_curve_is_monotone_and_ends_at_the_crossing_fraction() -> None:
    rng = np.random.default_rng(0)
    posterior = rng.uniform(0.0, 1.0, size=(20, 8))
    out = episodes_to_identify(posterior)
    curve = out["fraction_identified_by_episode"]
    assert len(curve) == 8
    assert all(b >= a for a, b in zip(curve, curve[1:]))
    assert curve[-1] == pytest.approx(out["fraction_identified"])


# ---------------------------------------------------------------- emitter


def _synthetic_run(
    n_seeds: int, n_episodes: int, metric: str, mass_key: str, value: float,
) -> dict:
    per_episode = {
        metric: [[value] * n_episodes for _ in range(n_seeds)],
        mass_key: [[0.95] * n_episodes for _ in range(n_seeds)],
        "planning_time_s": [[2.0] * n_episodes for _ in range(n_seeds)],
        "n_steps": [[4] * n_episodes for _ in range(n_seeds)],
    }
    return {
        "config": {"n_seeds": n_seeds},
        "n_seeds": n_seeds,
        "n_episodes": n_episodes,
        "theta_trues": list(range(n_seeds)),
        "per_episode": per_episode,
        "curves": {},
        "derived": {},
    }


def _write_synthetic_output(root: Path) -> None:
    specs = [
        ("door_code", "cumulative_reward", "posterior_mass_on_true_theta", 25),
        ("minigrid_door_code", "cumulative_reward",
         "posterior_mass_on_true_theta", 10),
        ("factored_tiger", "reward_normalised",
         "posterior_mass_on_persistent_theta", 5),
        ("rock_sample", "reward_normalised",
         "posterior_mass_on_persistent_theta", 10),
    ]
    for i, (dirname, metric, mass_key, n_episodes) in enumerate(specs):
        env_dir = root / dirname
        env_dir.mkdir(parents=True)
        for j, planner in enumerate(["aif", "psrl", "bamcp", "oracle", "vbp"]):
            run = _synthetic_run(6, n_episodes, metric, mass_key,
                                 0.1 * (i + 1) + 0.01 * j)
            (env_dir / f"{planner}.json").write_text(json.dumps(run))


def _run_emitter(input_dir: Path, output_dir: Path) -> dict[str, str]:
    subprocess.run(
        ["uv", "run", "python", "scripts/make_tables.py",
         "--input-dir", str(input_dir), "--output-dir", str(output_dir)],
        check=True, capture_output=True, cwd=REPO_ROOT,
    )
    return {p.name: p.read_text() for p in sorted(output_dir.glob("*.tex"))}


def test_emitter_runs_and_skips_absent_planners(tmp_path: Path) -> None:
    root = tmp_path / "output"
    _write_synthetic_output(root)
    tables = _run_emitter(root, tmp_path / "tables")

    assert set(tables) >= {
        "scalars_door_code.tex", "scalars_minigrid_door_code.tex",
        "scalars_factored_tiger.tex", "scalars_rock_sample.tex",
        "timing.tex", "deferred_baselines.tex", "pairing.tex",
    }
    # No simscaling sweep on disk -> the table is skipped, not faked.
    assert "simscaling.tex" not in tables
    for name, text in tables.items():
        assert text.count(r"\begin{tabular}") == text.count(r"\end{tabular}")
        assert r"\toprule" in text and r"\bottomrule" in text
    # Absent planners (BOSS, IDS, ...) must not appear as rows.
    assert "BOSS" not in tables["scalars_door_code.tex"]
    # Oracle is emitted, as a reference bound (reviewer item 5).
    assert "Oracle" in tables["scalars_door_code.tex"]
    assert "Reference bounds" in tables["scalars_door_code.tex"]
    # planning_time_s / n_steps = 2.0 / 4 = 0.50 s per decision.
    assert "0.50" in tables["timing.tex"]


def test_emitter_fails_loudly_on_an_empty_output_tree(tmp_path: Path) -> None:
    (tmp_path / "output").mkdir()
    with pytest.raises(subprocess.CalledProcessError):
        _run_emitter(tmp_path / "output", tmp_path / "tables")


# Values as published in the paper's Tables 1-4 and 8, transcribed from
# sections/{evaluation,appendix}.tex. Keyed by benchmark -> planner ->
# (early, early CI, final, final CI, final mass, mass CI, crossing
# fraction). The identification *median* is deliberately absent: this PR
# replaces the conditional median with a right-censored one, so it is
# expected to differ and the change is documented in the PR body.
PUBLISHED_SCALARS = {
    "door_code": {
        "aif": (0.47, 0.09, 0.80, 0.12, 0.87, 0.06, 0.88),
        "psrl": (-0.94, 0.04, 0.80, 0.11, 0.48, 0.02, 0.00),
        "bamcp": (0.00, 0.00, 0.00, 0.00, 0.99, 0.01, 0.99),
        "boss": (0.00, 0.00, 0.00, 0.00, 0.96, 0.03, 0.93),
        "ids": (0.00, 0.00, 0.00, 0.00, 0.99, 0.01, 0.99),
        "vbp": (-0.16, 0.05, -0.48, 0.13, 0.16, 0.06, 0.09),
        "belief_q": (-1.00, 0.00, -0.64, 0.02, 0.15, 0.02, 0.00),
        "pomcp": (0.00, 0.00, 0.00, 0.00, 1.00, 0.00, 1.00),
    },
    "minigrid_door_code": {
        "aif": (0.36, 0.07, 0.42, 0.08, 1.00, 0.00, 1.00),
        "psrl": (-0.05, 0.12, 0.51, 0.12, 0.92, 0.05, 0.92),
        "bamcp": (0.00, 0.00, 0.00, 0.00, 0.43, 0.06, 0.16),
        "boss": (0.00, 0.00, 0.00, 0.00, 0.45, 0.06, 0.16),
        "ids": (0.00, 0.00, 0.00, 0.00, 0.44, 0.06, 0.16),
        "vbp": (-0.66, 0.13, -0.54, 0.16, 0.37, 0.07, 0.25),
        "belief_q": (-0.11, 0.03, -0.05, 0.03, 0.59, 0.06, 0.32),
        "pomcp": (0.00, 0.00, 0.00, 0.00, 0.50, 0.06, 0.22),
    },
    "factored_tiger": {
        "aif": (0.72, 0.17, 1.00, 0.01, 0.97, 0.02, 0.99),
        "psrl": (-3.83, 0.89, -0.06, 0.35, 0.94, 0.03, 0.88),
        "bamcp": (0.21, 0.28, 0.97, 0.04, 0.99, 0.01, 0.99),
        "boss": (-3.73, 0.82, 0.91, 0.07, 1.00, 0.00, 1.00),
        "ids": (0.21, 0.28, 0.97, 0.04, 0.99, 0.01, 0.99),
        "factored_bamcp": (0.21, 0.19, 0.98, 0.02, 1.00, 0.00, 1.00),
        "vbp": (-0.02, 0.23, 0.34, 0.08, 0.20, 0.06, 0.10),
    },
    "rock_sample": {
        "aif": (0.55, 0.08, 0.63, 0.10, 1.00, 0.00, 1.00),
        "psrl": (0.11, 0.07, 0.10, 0.07, 0.13, 0.01, 0.00),
        "bamcp": (0.42, 0.08, 0.30, 0.12, 0.62, 0.08, 0.20),
        "boss": (-0.31, 0.15, -0.28, 0.17, 0.18, 0.03, 0.00),
        "ids": (0.43, 0.08, 0.41, 0.10, 0.67, 0.08, 0.32),
        "factored_bamcp": (0.38, 0.08, 0.42, 0.11, 0.57, 0.09, 0.20),
        "vbp": (0.08, 0.07, 0.15, 0.11, 0.15, 0.02, 0.00),
    },
}

# The published cells are rounded to two decimals, so a value can sit up
# to half a display unit from its printed form. Real drift is an order of
# magnitude larger than this.
_DISPLAY_TOL = 6e-3

# Table 7, seconds per decision.
PUBLISHED_TIMING = {
    "door_code": {
        "aif": 0.04, "vbp": 0.05, "psrl": 0.06, "oracle": 0.06,
        "bamcp": 1.77, "pomcp": 1.45, "boss": 2.12, "ids": 1.85,
    },
    "minigrid_door_code": {
        "aif": 0.22, "vbp": 0.36, "psrl": 0.36, "oracle": 0.34,
        "bamcp": 4.17, "pomcp": 3.92, "boss": 4.62, "ids": 4.22,
    },
    "factored_tiger": {
        "aif": 0.39, "vbp": 0.25, "psrl": 0.25, "oracle": 0.25,
        "bamcp": 0.63, "boss": 0.86, "factored_bamcp": 0.63, "ids": 25.6,
    },
    "rock_sample": {
        "aif": 2.90, "vbp": 1.77, "psrl": 1.77, "oracle": 1.77,
        "bamcp": 0.42, "boss": 0.79, "factored_bamcp": 0.42, "ids": 46.6,
    },
}


def _canonical_output() -> Path | None:
    """The canonical output/ tree, or None when it is not on this machine.

    output/ is gitignored and multi-GB, so it is absent in CI and in fresh
    worktrees. The golden check runs wherever it *is* present, which is
    where the paper's numbers are produced.
    """
    root = REPO_ROOT / "output"
    return root if (root / "door_code" / "aif.json").exists() else None


requires_output = pytest.mark.skipif(
    _canonical_output() is None,
    reason="canonical output/ not present (gitignored); nothing to check",
)


@requires_output
@pytest.mark.parametrize("dirname", sorted(PUBLISHED_SCALARS))
def test_published_scalars_reproduce(dirname: str) -> None:
    """Drift detector: the paper's hand-typed scalars vs the emitter.

    A mismatch here does not necessarily mean the emitter is wrong — it
    means the published number no longer matches output/, which is exactly
    the condition nothing in this repo could previously detect.
    """
    bench = next(b for b in make_tables.BENCHMARKS if b.dirname == dirname)
    root = _canonical_output()
    for planner, expected in PUBLISHED_SCALARS[dirname].items():
        path = root / dirname / f"{planner}.json"
        # Skipping an absent arm would silently turn this row's check into a
        # no-op, which is the failure mode the drift detector exists to
        # prevent. Every planner with a published row must be on disk.
        assert path.exists(), (
            f"no {path}, so the published {dirname}/{planner} row cannot be "
            f"checked; drop it from PUBLISHED_SCALARS or restore the run"
        )
        row = make_tables.scalar_row(json.loads(path.read_text()), bench)
        got = (
            row["early"], row["early_ci"],
            row["final"], row["final_ci"],
            row["mass"], row["mass_ci"],
            row["eti"]["fraction_identified"],
        )
        assert got == pytest.approx(expected, abs=_DISPLAY_TOL), (
            f"{dirname}/{planner}: published {expected}, computed "
            f"{tuple(round(v, 4) for v in got)}"
        )


@requires_output
@pytest.mark.parametrize("dirname", sorted(PUBLISHED_TIMING))
def test_published_timing_reproduces(dirname: str) -> None:
    root = _canonical_output()
    for planner, expected in PUBLISHED_TIMING[dirname].items():
        path = root / dirname / f"{planner}.json"
        assert path.exists(), (
            f"no {path}, so the published {dirname}/{planner} timing cell "
            f"cannot be checked; drop it from PUBLISHED_TIMING or restore "
            f"the run"
        )
        run = json.loads(path.read_text())
        got = per_decision_planning_time(
            run["per_episode"]["planning_time_s"],
            run["per_episode"]["n_steps"],
        )
        # The published cells carry 2 decimals below 10 and 1 above.
        tol = 0.05 if expected >= 10 else 5e-3
        assert got == pytest.approx(expected, abs=tol), (
            f"{dirname}/{planner}: published {expected}, computed {got:.4f}"
        )
