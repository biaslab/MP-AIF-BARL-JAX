"""Check that every DVC run-stage has a cluster submit script wired in.

`submit_all.sh` historically hard-coded the five canonical stages, so
ablation stages added later (door_code_simscaling, door_code_preference)
were never submitted by it and silently produced no cluster output. This
check makes that failure loud and immediate instead of discovering it
after an overnight run.

Run standalone, or let `submit_all.sh` call it before it submits
anything:

    uv run python cluster/preflight.py

Exits 1 and lists the gaps if any run-stage lacks a submit script, or if
a submit script exists but `submit_all.sh` never calls it.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
CLUSTER = REPO / "cluster"

# Stages that legitimately have no cluster submit script. Plot stages run
# via job_plot.sh chained after the aggregates, and these two need no
# compute of their own.
LOCAL_ONLY = {
    "rock_sample_viz",   # renders animations from an existing aif.json
    "plot_environments",  # static schematics, no run data
}

# Gaps that are known and already owned, reported as warnings rather than
# hard failures so an overnight submit is not blocked by in-flight work.
# Delete an entry the moment its owner lands — a stage left here is a
# stage submit_all will not run.
PENDING = {
    "door_code_preference": "adds submit scripts in the item-3 sweeps PR",
}


def run_stages() -> list[str]:
    """Stage names from dvc.yaml, minus plot stages and LOCAL_ONLY."""
    with (REPO / "dvc.yaml").open() as fh:
        stages = yaml.safe_load(fh).get("stages", {})
    return sorted(
        name for name in stages
        if not name.startswith("plot") and name not in LOCAL_ONLY
    )


def submit_scripts_for(stage: str) -> list[Path]:
    """Submit scripts that cover `stage`, GPU and/or CPU."""
    return [
        p for p in (CLUSTER / f"submit_{stage}.sh",
                    CLUSTER / f"submit_cpu_{stage}.sh")
        if p.exists()
    ]


def main() -> int:
    submit_all = (CLUSTER / "submit_all.sh").read_text()
    missing: list[str] = []
    pending: list[str] = []
    unwired: list[str] = []
    ok: list[tuple[str, int]] = []

    for stage in run_stages():
        scripts = submit_scripts_for(stage)
        if not scripts:
            (pending if stage in PENDING else missing).append(stage)
            continue
        # Every script covering this stage must be invoked by submit_all.
        not_called = [
            s.name for s in scripts
            if not re.search(rf"\b{re.escape(s.name)}\b", submit_all)
        ]
        if not_called:
            unwired.append(f"{stage} ({', '.join(not_called)})")
        else:
            ok.append((stage, len(scripts)))

    for stage, n in ok:
        print(f"  ok       {stage}  ({n} submit script{'s' if n > 1 else ''})")
    for stage in pending:
        print(f"  PENDING  {stage}  — {PENDING[stage]}; WILL NOT RUN")
    for stage in missing:
        print(f"  MISSING  {stage}  — no cluster/submit_{stage}.sh "
              f"or submit_cpu_{stage}.sh")
    for entry in unwired:
        print(f"  UNWIRED  {entry} — exists but submit_all.sh never calls it")

    if missing or unwired:
        print(
            f"\npreflight FAILED: {len(missing)} stage(s) without a submit "
            f"script, {len(unwired)} not wired into submit_all.sh.\n"
            "A submit_all run would silently skip these. Add the scripts (or "
            "add the stage to LOCAL_ONLY here if it needs no cluster job).",
            file=sys.stderr,
        )
        return 1

    print(f"\npreflight OK: all {len(ok)} run-stages are submittable.")
    if pending:
        print(
            f"WARNING: {len(pending)} declared-pending stage(s) will be "
            f"skipped by this run: {', '.join(pending)}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
