"""Numerical guards on the goal-prior preference sweep grids.

Every (good_logit, bad_logit) cell in ``rock_sample_preference`` and
``factored_tiger_preference`` must produce a goal prior the planners can
actually read: they take ``log C`` through ``messages.safe_log``, which
clamps at ``log(max(C, SAFE_LOG_FLOOR))``, so a cell whose smallest entry
sits at or under that floor silently flattens the preference over the
states beneath it — e.g. Factored Tiger at K=6 with bad_logit=20 cannot
distinguish 4 tigers opened from 6.

The grids are read from ``params.yaml`` on purpose: adding a value to a
sweep axis has to fail here rather than after the GPU hours are spent.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest
import yaml

from learningpomdp.environments.base import SAFE_LOG_FLOOR
from learningpomdp.environments.factored_tiger import (
    create_goal as factored_tiger_goal,
)
from learningpomdp.environments.rock_sample import (
    create_goal as rock_sample_goal,
    sample_layout,
)

# Headroom demanded on top of the clamp floor. The swept cells sit far
# above it (the tightest, Factored Tiger (1, 10) at K=6, is ~6.7e-28);
# two decades of margin keeps a cell from creeping onto the floor via a
# K bump without anyone noticing.
FLOOR_MARGIN = 100.0

PARAMS = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "params.yaml").read_text()
)


def _cells(block: str) -> list[tuple[float, float]]:
    """Every swept (good_logit, bad_logit) pair, either shape of sweep:
    an enumerated cross (``cells``) or a full grid (``*_logits`` axes)."""
    grid = PARAMS[block]
    if "cells" in grid:
        return [(c["good"], c["bad"]) for c in grid["cells"].values()]
    return list(itertools.product(grid["good_logits"], grid["bad_logits"]))


def _assert_clears_floor(goal: np.ndarray, label: str) -> None:
    # float32 is what the runners cast the goal to before planning.
    min_entry = float(goal.astype(np.float32).min())
    assert min_entry > FLOOR_MARGIN * SAFE_LOG_FLOOR, (
        f"{label}: min goal entry {min_entry:.3e} does not clear the "
        f"float32 safe_log floor {SAFE_LOG_FLOOR:.0e} by {FLOOR_MARGIN:g}x"
    )


@pytest.mark.parametrize("good,bad", _cells("factored_tiger_preference"))
def test_factored_tiger_preference_cell_clears_safe_log_floor(good, bad):
    goal = factored_tiger_goal(
        PARAMS["factored_tiger"]["env"]["K"],
        good_logit=float(good),
        bad_logit=float(bad),
    )
    _assert_clears_floor(goal, f"factored_tiger (good={good}, bad={bad})")


@pytest.mark.parametrize("good,bad", _cells("rock_sample_preference"))
def test_rock_sample_preference_cell_clears_safe_log_floor(good, bad):
    env_params = PARAMS["rock_sample"]["env"]
    layout = sample_layout(
        grid_size=env_params["grid_size"],
        K=env_params["K"],
        seed=env_params["layout_seed"],
    )
    goal = rock_sample_goal(
        layout, good_logit=float(good), bad_logit=float(bad),
    )
    _assert_clears_floor(goal, f"rock_sample (good={good}, bad={bad})")


def test_factored_tiger_goal_rejects_truncating_logits():
    # The regression this pins: (2, 20) at K=6 put 2002 / 53248 entries
    # under the clamp, 91 of them exactly 0.0 in float32.
    with pytest.raises(ValueError, match="safe_log floor"):
        factored_tiger_goal(6, good_logit=2.0, bad_logit=20.0)
