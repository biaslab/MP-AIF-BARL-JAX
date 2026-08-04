"""Tests for cluster/preflight.py — the submit_all stage-coverage gate.

The first two tests pin failures a reviewer produced empirically against
an earlier version of the gate: it passed with a whole planner slate's
submit script deleted, and it accepted a commented-out call site as
"wired". Both would let an overnight submit silently skip work, which is
the exact failure the gate exists to prevent.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load_preflight():
    """Import cluster/preflight.py by path (cluster/ is not a package)."""
    spec = importlib.util.spec_from_file_location(
        "cluster_preflight", REPO / "cluster" / "preflight.py",
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cluster_preflight"] = mod
    spec.loader.exec_module(mod)
    return mod


pf = _load_preflight()


def test_repo_passes_its_own_gate(capsys) -> None:
    """The committed tree must be submittable, or submit_all aborts."""
    assert pf.main() == 0
    assert "preflight OK" in capsys.readouterr().out


def test_slate_needing_both_partitions_requires_both_scripts() -> None:
    """A stage running JAX *and* NumPy planners needs both submit
    scripts. Accepting either one let all four CPU baselines (bamcp,
    boss, factored_bamcp, ids) go unrun while the gate reported OK."""
    both = {"aif", "vbp", "oracle", "bamcp", "boss", "ids"}
    assert pf.required_partitions(both) == {"gpu", "cpu"}

    # And the single-partition slates still resolve to one.
    assert pf.required_partitions({"bamcp"}) == {"cpu"}
    assert pf.required_partitions({"aif"}) == {"gpu"}
    # `random` runs on both, so alone it forces neither specifically.
    assert pf.required_partitions({"random"}) == {"any"}


def test_commented_out_call_site_does_not_count_as_wired() -> None:
    """The gate regexes submit_all.sh; without stripping comments, a
    commented-out `collect` line still matched and the stage reported
    ok."""
    text = (
        "collect door_code cluster/submit_door_code.sh\n"
        "# collect rock_sample cluster/submit_rock_sample.sh\n"
        "bash cluster/submit_cpu_door_code.sh   # trailing comment\n"
    )
    stripped = pf._strip_comments(text)
    assert "submit_door_code.sh" in stripped
    assert "submit_cpu_door_code.sh" in stripped
    assert "submit_rock_sample.sh" not in stripped


@pytest.mark.parametrize(
    "body, expected",
    [
        ({"foreach": {"aif": {}, "bamcp": {}}}, {"aif", "bamcp"}),
        ({"matrix": {"planner": ["aif", "ids"], "K": "${x}"}}, {"aif", "ids"}),
        ({"cmd": "uv run python s.py --planner bamcp --K 6"}, {"bamcp"}),
        # Unresolved interpolation is not a planner name.
        ({"cmd": "uv run python s.py --planner ${item.planner}"}, set()),
    ],
)
def test_planner_slate_extraction(body, expected) -> None:
    assert pf.planner_slate(body) == expected


def test_every_canonical_stage_declares_both_partitions() -> None:
    """Guards the structural GPU/CPU split: each canonical benchmark runs
    JAX and NumPy planners, so each needs two submit scripts."""
    stages = pf.load_stages()
    for stage in [
        "door_code", "minigrid_door_code", "rock_sample",
        "rock_sample_kscaling", "factored_tiger",
    ]:
        slate = pf.planner_slate(stages[stage])
        assert pf.required_partitions(slate) == {"gpu", "cpu"}, stage


def test_deferred_stage_is_skipped_but_never_silent(monkeypatch, capsys) -> None:
    """A stage deferred on cost grounds must not fail the gate, and must
    still be printed. Silence is the failure mode that matters: an
    overnight submit that quietly omits a stage reads as a complete run.
    """
    monkeypatch.setitem(pf.DEFERRED, "door_code", "test reason 12345")
    assert pf.main() == 0
    out = capsys.readouterr().out
    assert "DEFERRED door_code" in out
    assert "test reason 12345" in out
    assert "deferred by choice" in out
    # It must NOT be reported as submittable.
    assert "ok       door_code  (" not in out


def test_deferred_is_not_pending(monkeypatch, capsys) -> None:
    """DEFERRED and PENDING must stay distinct. PENDING means 'someone is
    landing this, delete the entry when they do'; DEFERRED means 'we chose
    not to spend the SBU'. Collapsing them invites a future reader to
    'fix' a deferral by wiring a stage that costs 46% of the budget.
    """
    assert not set(pf.DEFERRED) & set(pf.PENDING), (
        "a stage cannot be both awaiting wiring and deliberately unwired"
    )
    # Every deferral states its cost, so the decision can be revisited
    # with numbers rather than re-derived from scratch.
    for stage, reason in pf.DEFERRED.items():
        assert "SBU" in reason, f"{stage}: deferral reason states no cost"
