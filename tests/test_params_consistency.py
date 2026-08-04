"""Guards on params.yaml (and the run scripts' seed arithmetic) that no
runtime test can catch.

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

import argparse
import importlib.util
from pathlib import Path

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
PARAMS_PATH = REPO_ROOT / "params.yaml"

# (params key path to the benchmark block, human name). door_code is at
# the top level; the other three are nested under their own key.
BENCHMARKS = [
    ((), "door_code"),
    (("minigrid",), "minigrid_door_code"),
    (("rock_sample",), "rock_sample"),
    (("factored_tiger",), "factored_tiger"),
]

# scripts/run_*.py::SHARD_SEED_STRIDE — shard i's RNG bases are the
# unsharded bases plus i * this.
SHARD_STRIDE = 1_000_003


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
def test_ids_rollout_seed_never_collides_with_a_shard_seed(path, name) -> None:
    """IDS's Monte-Carlo noise must be independent of the BAMCP arm's, on
    every shard.

    The BAMCP arm seeds its rollouts from runner.seed. If IDS did too, its
    tree would be the *same* tree and its reported row would be BAMCP's
    row relabelled — which is precisely the reviewer's objection that IDS
    carries no independent evidential weight.

    Sharded runs offset BOTH bases by ``shard_index * SHARD_STRIDE`` (see
    ``scripts/run_*.py::_planner_seeds``), so ``ids_base + i*S`` must never
    equal ``runner_base + j*S`` for any pair of shards (i, j) — i.e. the
    two bases must differ by something that is *not* a multiple of the
    stride. Plain inequality is not enough: the previous default was
    1_000_003, the stride itself, which lands exactly on shard 1's runner
    base when runner.seed is 0.
    """
    block = _block(_load(), path)
    ids_base = block["planner"]["ids_rollout_seed"]
    runner_base = block["runner"]["seed"]
    assert (ids_base - runner_base) % SHARD_STRIDE != 0, (
        f"{name}: ids_rollout_seed ({ids_base}) differs from runner.seed "
        f"({runner_base}) by a multiple of the shard stride "
        f"({SHARD_STRIDE}), so IDS and BAMCP share a rollout RNG stream on "
        f"some shard and IDS is not an independent arm there."
    )


RUN_SCRIPTS = [
    "run_door_code.py", "run_minigrid_door_code.py",
    "run_rock_sample.py", "run_factored_tiger.py",
]


def _load_run_script(name: str):
    """Import a scripts/*.py module by path (scripts/ is not a package)."""
    path = REPO_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("script", RUN_SCRIPTS)
def test_planner_seeds_vary_per_shard(script) -> None:
    """Each shard must get its own MCTS stream.

    The runner base has always been offset per shard, but the planners were
    handed ``args.seed`` directly — so every seed a sharded run averaged
    over drew *bit-identical* rollout noise. That makes the Monte-Carlo
    error common across seeds instead of independent, and the cross-seed
    CI too narrow. Shard 0 must still be unshifted, or the canonical
    single-shard DVC pipeline would change results.
    """
    module = _load_run_script(script)
    args = [
        argparse.Namespace(seed=0, ids_rollout_seed=7919, shard_index=i)
        for i in range(4)
    ]
    rollout, ids = zip(*(module._planner_seeds(a) for a in args))
    assert rollout[0] == 0, "shard 0 must keep the unsharded planner seed"
    assert len(set(rollout)) == len(rollout), (
        f"shards share a planner stream: {rollout}"
    )
    assert len(set(ids)) == len(ids), f"IDS shards share a stream: {ids}"
    assert not set(rollout) & set(ids), (
        f"an IDS shard collides with a BAMCP shard: {rollout} vs {ids}"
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


def test_rock_sample_ids_depths_are_endpoints_of_the_sweep() -> None:
    """IDS is sampled at the endpoint depths only (cost: ~233 min/seed vs
    BAMCP's ~2.1, and depth-invariant — see the params.yaml block).

    A reduced series is only defensible if it still spans the axis: the
    cells must be real cells of the sweep and must include both ends, so
    the two points straddle the canonical horizon and the plot's
    "endpoints only" label is true.
    """
    block = _load()["rock_sample_depth"]
    sweep, ids_depths = block["depth_sweep"], block["ids_depths"]
    assert set(ids_depths) <= set(sweep), (
        f"ids_depths {ids_depths} is not a subset of depth_sweep {sweep}"
    )
    assert min(ids_depths) == min(sweep) and max(ids_depths) == max(sweep), (
        f"ids_depths {ids_depths} does not cover both ends of {sweep}, so "
        f"the reduced series no longer spans the depth axis"
    )


def test_rollout_ablation_covers_both_policies() -> None:
    """The rollout ablation is only decisive if it runs the shipped
    default alongside the corrected policy."""
    policies = _load()["door_code_rollout"]["policies"]
    assert set(policies) == {"uniform", "eps_greedy_q"}, policies
