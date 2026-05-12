"""Cluster-shard aggregation: verify the new `derived` block survives.

`scripts/aggregate_shards.py` concatenates per-shard JSON outputs along
the seed axis. Before this fix it dropped the `derived` block entirely;
cluster-aggregated JSONs were missing Brier / NLL / episodes-to-identify
even though each shard's JSON had them.

These tests pin down the rebuild path: after aggregation, `derived` must
exist, must reflect the across-all-shards seed pool, and must be derived
from the correct per_episode posterior key for each env family.
"""

import json
import subprocess
from pathlib import Path

import numpy as np


def _write_shard(
    path: Path,
    *,
    posterior_key: str,
    posterior: list[list[float]],
    seed: int,
    extra_per_episode: dict | None = None,
) -> None:
    n_seeds = len(posterior)
    n_episodes = len(posterior[0])
    per_episode = {posterior_key: posterior}
    if extra_per_episode:
        per_episode.update(extra_per_episode)
    # Match the runner JSON schema closely enough for the aggregator's
    # validation. `curves` need only contain keys present in per_episode
    # (the aggregator pulls keys from shards[0]).
    curves = {
        posterior_key: {
            "mean": list(np.mean(posterior, axis=0)),
            "p05": list(np.percentile(posterior, 5, axis=0)),
            "p95": list(np.percentile(posterior, 95, axis=0)),
        }
    }
    shard = {
        "config": {"env": {"K": 3}, "n_seeds": n_seeds, "seed": seed},
        "n_seeds": n_seeds,
        "n_episodes": n_episodes,
        "theta_trues": list(range(n_seeds)),
        "per_episode": per_episode,
        "curves": curves,
        # Per-shard derived blocks intentionally diverge from each
        # other so we can confirm the aggregator recomputes rather than
        # copying shard 0's.
        "derived": {"stale_from_shard": seed},
    }
    with path.open("w") as f:
        json.dump(shard, f)


def _run_aggregator(input_glob: str, output: Path) -> dict:
    subprocess.run(
        [
            "uv",
            "run",
            "python",
            "scripts/aggregate_shards.py",
            "--input-glob",
            input_glob,
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
    )
    with output.open() as f:
        return json.load(f)


def test_aggregator_rebuilds_derived_for_door_code(tmp_path: Path) -> None:
    # Two shards × 2 seeds × 3 episodes. Shard 0 identifies by ep 2;
    # shard 1 never crosses. Aggregated fraction_identified = 2/4 = 0.5.
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    _write_shard(
        shard_dir / "aif.shard0.json",
        posterior_key="posterior_mass_on_true_theta",
        posterior=[[0.3, 0.7, 0.95], [0.2, 0.5, 0.92]],
        seed=0,
    )
    _write_shard(
        shard_dir / "aif.shard1.json",
        posterior_key="posterior_mass_on_true_theta",
        posterior=[[0.1, 0.2, 0.4], [0.1, 0.3, 0.5]],
        seed=1,
    )
    out = tmp_path / "aif.json"
    agg = _run_aggregator(str(shard_dir / "aif.shard*.json"), out)

    assert "derived" in agg
    assert "stale_from_shard" not in agg["derived"]
    assert "brier" in agg["derived"]
    assert "nll" in agg["derived"]
    eti = agg["derived"]["episodes_to_identify"]
    assert eti["fraction_identified"] == 0.5
    # Only the two crossing seeds (shard 0) contribute to the median;
    # both cross at episode 2.
    assert eti["median"] == 2.0


def test_aggregator_rebuilds_derived_for_factored_envs(tmp_path: Path) -> None:
    # FT/RS use a different posterior key — confirm the aggregator
    # auto-detects it.
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    _write_shard(
        shard_dir / "aif.shard0.json",
        posterior_key="posterior_mass_on_persistent_theta",
        posterior=[[0.5, 0.95]],
        seed=0,
    )
    out = tmp_path / "aif.json"
    agg = _run_aggregator(str(shard_dir / "aif.shard*.json"), out)
    assert "derived" in agg
    assert agg["derived"]["episodes_to_identify"]["fraction_identified"] == 1.0
    assert agg["derived"]["episodes_to_identify"]["median"] == 1.0


def test_aggregator_skips_derived_when_no_posterior_key(tmp_path: Path) -> None:
    # Shards without either posterior key (hypothetical future env) get
    # no derived block rather than a crash.
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    shard = {
        "config": {"env": {"K": 3}, "n_seeds": 1, "seed": 0},
        "n_seeds": 1,
        "n_episodes": 2,
        "theta_trues": [0],
        "per_episode": {"some_other_metric": [[1.0, 2.0]]},
        "curves": {
            "some_other_metric": {"mean": [1.0, 2.0], "p05": [1.0, 2.0], "p95": [1.0, 2.0]}
        },
    }
    with (shard_dir / "aif.shard0.json").open("w") as f:
        json.dump(shard, f)
    out = tmp_path / "aif.json"
    agg = _run_aggregator(str(shard_dir / "aif.shard*.json"), out)
    assert "derived" not in agg
