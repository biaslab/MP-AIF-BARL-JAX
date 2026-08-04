"""Check that every DVC run-stage is actually submittable by submit_all.sh.

`submit_all.sh` historically hard-coded the five canonical stages, so
ablation stages added later (door_code_simscaling, door_code_preference)
were never submitted by it and silently produced no cluster output. This
check makes that failure loud and immediate instead of discovering it
after an overnight run.

Four things are verified per stage, all derived from `dvc.yaml` rather
than from a hand-maintained list:

1. The stage's planner slate is read from its `foreach` keys,
   `matrix.planner`, or a literal `--planner X` in its command.
2. Each partition that slate needs has a submit script. The GPU/CPU
   split is structural — `submit_<stage>.sh` covers the JAX planners and
   `submit_cpu_<stage>.sh` the BA-RL slate — so a stage running both
   needs *both*. Accepting either one lets a whole slate go unrun.
3. `submit_all.sh` actually calls each of those scripts, checked against
   the file with comments stripped so a commented-out call cannot
   satisfy it.
4. A stage with a `scripts/plot_<stage>.py` is covered by a plot job, so
   an enabled ablation cannot produce shards and an aggregate but no
   figure.

Run standalone, or let `submit_all.sh` call it before it submits
anything:

    uv run python cluster/preflight.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
CLUSTER = REPO / "cluster"

# Stages that legitimately have no cluster submit script. Plot stages are
# checked via rule 4 against their run-stage, not on their own.
LOCAL_ONLY = {
    "rock_sample_viz",    # renders animations from an existing aif.json
    "plot_environments",  # static schematics, no run data
}

# Gaps that are known and already owned, reported as warnings rather than
# hard failures so an overnight submit is not blocked by in-flight work.
# Delete an entry the moment its owner lands — a stage left here is a
# stage submit_all will not run.
PENDING: dict[str, str] = {
    "door_code_preference": "submit scripts land in the item-3 sweeps PR",
}

# Stages deliberately excluded from the cluster slate on cost grounds, with
# the reason. Distinct from PENDING: these are NOT waiting on anyone, and
# wiring one is a budget decision, not a fix. Keep the SBU figure in the
# reason so a future reader can re-decide with numbers rather than guessing.
DEFERRED: dict[str, str] = {
    "rock_sample_depth_ids": (
        "~3043 SBU (46% of the genoa budget remaining) for two markers on a "
        "line already known to be flat; IDS depth-invariance is reported "
        "from profiling (8.07 h -> 8.18 h) instead. Runnable by hand via "
        "`dvc repro rock_sample_depth_ids` if budget frees up."
    ),
}

# Which partition each planner runs on. `submit_*.sh` iterates the JAX
# planners on gpu_a100; `submit_cpu_*.sh` iterates the NumPy/Numba slate
# on genoa. See cluster/README.md.
GPU_PLANNERS = {
    "aif", "vbp", "psrl", "oracle",
    "persistent_oracle", "persistent_oracle_aif",
}
CPU_PLANNERS = {
    "belief_q", "boss", "bamcp", "pomcp", "ids", "factored_bamcp",
}
# Submitted on both partitions; on its own it forces neither.
EITHER_PLANNERS = {"random"}


def _strip_comments(text: str) -> str:
    """Drop full-line and trailing shell comments.

    Without this, commenting out a `collect ...` line still satisfies the
    "is it called" check — the string is present, just inert.
    """
    out = []
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue
        out.append(line.split("#", 1)[0])
    return "\n".join(out)


def load_stages() -> dict:
    with (REPO / "dvc.yaml").open() as fh:
        return yaml.safe_load(fh).get("stages", {})


def run_stages(stages: dict) -> list[str]:
    return sorted(
        name for name in stages
        if not name.startswith("plot") and name not in LOCAL_ONLY
    )


def planner_slate(body: dict) -> set[str]:
    """Planners a stage runs, from foreach / matrix.planner / --planner."""
    foreach = body.get("foreach")
    if isinstance(foreach, dict):
        return set(foreach)
    if isinstance(foreach, list):
        return {v for v in foreach if isinstance(v, str)}

    matrix = body.get("matrix") or {}
    if isinstance(matrix.get("planner"), list):
        return set(matrix["planner"])

    cmd = body.get("cmd")
    cmd = " ".join(cmd) if isinstance(cmd, list) else (cmd or "")
    # Skip unresolved ${item.*} interpolations — those come from matrix.
    return {
        p for p in re.findall(r"--planner\s+(\S+)", cmd)
        if not p.startswith("${")
    }


def required_partitions(slate: set[str]) -> set[str]:
    """Partitions a slate needs. Empty slate -> unknown, require at least
    one script (reported by the caller as a single-script stage)."""
    need = set()
    if slate & GPU_PLANNERS:
        need.add("gpu")
    if slate & CPU_PLANNERS:
        need.add("cpu")
    if not need and (slate & EITHER_PLANNERS or not slate):
        need.add("any")
    return need


def main() -> int:
    stages = load_stages()
    submit_all_raw = (CLUSTER / "submit_all.sh").read_text()
    submit_all = _strip_comments(submit_all_raw)

    problems: list[str] = []
    pending: list[str] = []
    ok: list[str] = []

    deferred: list[str] = []

    for stage in run_stages(stages):
        if stage in DEFERRED:
            deferred.append(stage)
            continue
        slate = planner_slate(stages[stage])
        need = required_partitions(slate)
        scripts = {
            "gpu": CLUSTER / f"submit_{stage}.sh",
            "cpu": CLUSTER / f"submit_cpu_{stage}.sh",
        }
        present = {k for k, p in scripts.items() if p.exists()}

        if not present:
            (pending if stage in PENDING else problems).append(
                f"MISSING  {stage}  — no submit_{stage}.sh or "
                f"submit_cpu_{stage}.sh (slate: "
                f"{', '.join(sorted(slate)) or 'unknown'})"
            )
            continue

        wanted = present if need == {"any"} else need
        for part in sorted(wanted):
            script = scripts[part]
            if not script.exists():
                problems.append(
                    f"MISSING  {stage}  — slate needs the {part} partition "
                    f"({', '.join(sorted(slate & (GPU_PLANNERS if part == 'gpu' else CPU_PLANNERS)))}) "
                    f"but {script.name} does not exist"
                )
            elif not re.search(rf"\b{re.escape(script.name)}\b", submit_all):
                problems.append(
                    f"UNWIRED  {stage}  — {script.name} exists but "
                    f"submit_all.sh never calls it"
                )

        # Rule 4: an enabled stage with a plot script must get a plot job.
        if (REPO / "scripts" / f"plot_{stage}.py").exists():
            if not re.search(rf"\b{re.escape(stage)}\b", submit_all):
                problems.append(
                    f"NOPLOT   {stage}  — scripts/plot_{stage}.py exists but "
                    f"submit_all.sh submits no plot job for it"
                )

        if not any(stage in p for p in problems):
            ok.append(f"ok       {stage}  ({'+'.join(sorted(present))})")

    for line in ok:
        print(f"  {line}")
    for stage in deferred:
        print(f"  DEFERRED {stage}  — {DEFERRED[stage]}")
    for line in pending:
        print(f"  PENDING  {line}  ({PENDING.get(line.split()[1], '')})")
    for line in problems:
        print(f"  {line}")

    if problems:
        print(
            f"\npreflight FAILED: {len(problems)} problem(s). A submit_all "
            "run would silently skip work. Fix the scripts, or add the "
            "stage to LOCAL_ONLY here if it needs no cluster job.",
            file=sys.stderr,
        )
        return 1

    suffix = f" ({len(deferred)} deferred by choice)" if deferred else ""
    print(f"\npreflight OK: all {len(ok)} run-stages are submittable{suffix}.")
    if pending:
        print(
            f"WARNING: {len(pending)} declared-pending stage(s) will be "
            "skipped by this run.",
            file=sys.stderr,
        )
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
