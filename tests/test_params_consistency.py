"""Guards on params.yaml that no runtime test can catch.

`bamcp_depth` bounds the TOTAL simulated lookahead of one MCTS simulation
(tree descent plus leaf rollout — see BAMCPPlanner's docstring), so it is
the tree-search family's counterpart to AIF-MP's `runner.horizon`. Before
this was matched, AIF-MP planned 8 / 25 / 15 / 10 steps ahead while every
tree-search baseline got 6 / 15 / 6 / 6, which confounded the central
comparison in AIF-MP's favour by construction.

Nothing in the planner code can detect that: the depth is just a number
it is handed. So the invariant lives here, as a test over the config
itself, and a future edit that silently unmatches them fails the suite.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml


PARAMS_PATH = Path(__file__).resolve().parents[1] / "params.yaml"

# (params key path to the benchmark block, human name). door_code is at
# the top level; the other three are nested under their own key.
BENCHMARKS = [
    ((), "door_code"),
    (("minigrid",), "minigrid_door_code"),
    (("rock_sample",), "rock_sample"),
    (("factored_tiger",), "factored_tiger"),
]


def _load() -> dict:
    with PARAMS_PATH.open() as f:
        return yaml.safe_load(f)


def _block(params: dict, path: tuple[str, ...]) -> dict:
    node = params
    for key in path:
        node = node[key]
    return node


@pytest.mark.parametrize("path, name", BENCHMARKS)
def test_bamcp_depth_matches_planning_horizon(path, name) -> None:
    """Tree-search lookahead == AIF-MP lookahead on every benchmark."""
    block = _block(_load(), path)
    horizon = block["runner"]["horizon"]
    depth = block["planner"]["bamcp_depth"]
    assert depth == horizon, (
        f"{name}: planner.bamcp_depth ({depth}) != runner.horizon "
        f"({horizon}). bamcp_depth bounds total tree+rollout lookahead, so "
        f"an inequality hands one planner family more lookahead than the "
        f"other and reopens the confound this invariant exists to close."
    )


@pytest.mark.parametrize("path, name", BENCHMARKS)
def test_ids_bamcp_depth_matches_planning_horizon(path, name) -> None:
    """IDS runs its own BAMCP instance, so it needs the same parity."""
    block = _block(_load(), path)
    horizon = block["runner"]["horizon"]
    depth = block["planner"]["ids_bamcp_depth"]
    assert depth == horizon, (
        f"{name}: planner.ids_bamcp_depth ({depth}) != runner.horizon "
        f"({horizon})."
    )


@pytest.mark.parametrize("path, name", BENCHMARKS)
def test_ids_rollout_seed_differs_from_runner_seed(path, name) -> None:
    """IDS's Monte-Carlo noise must be independent of the BAMCP arm's.

    The BAMCP arm seeds its rollouts from runner.seed. If IDS did too, its
    tree would be the *same* tree and its reported row would be BAMCP's
    row relabelled — which is precisely the reviewer's objection that IDS
    carries no independent evidential weight.
    """
    block = _block(_load(), path)
    assert block["planner"]["ids_rollout_seed"] != block["runner"]["seed"], (
        f"{name}: ids_rollout_seed equals runner.seed, so IDS and BAMCP "
        f"share a rollout RNG stream and IDS is not an independent arm."
    )


def test_depth_sweeps_straddle_the_matched_depth() -> None:
    """A depth-sensitivity sweep that never crosses the canonical depth
    cannot show whether the matched choice is load-bearing."""
    params = _load()
    cases = [
        ("door_code_depth", params["runner"]["horizon"]),
        ("rock_sample_depth", params["rock_sample"]["runner"]["horizon"]),
    ]
    for block_name, horizon in cases:
        sweep = params[block_name]["depth_sweep"]
        assert min(sweep) < horizon, (
            f"{block_name}.depth_sweep has no cell below the canonical "
            f"depth {horizon}: {sweep}"
        )
        assert max(sweep) > horizon, (
            f"{block_name}.depth_sweep has no cell above the canonical "
            f"depth {horizon}: {sweep}"
        )


def test_rollout_ablation_covers_both_policies() -> None:
    """The rollout ablation is only decisive if it runs the shipped
    default alongside the corrected policy."""
    policies = _load()["door_code_rollout"]["policies"]
    assert set(policies) == {"uniform", "eps_greedy_q"}, policies
