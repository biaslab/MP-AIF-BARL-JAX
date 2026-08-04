"""Emit the paper's scalar / timing / ablation tables as .tex from output/.

Every number in the paper's Tables 1-4 (per-benchmark scalar summaries),
7 (planning time per decision), 8 (deferred ablation baselines) and 9
(BAMCP simulation-budget sweep) used to be a hand-typed LaTeX literal,
audited once by hand. This script computes them all from the canonical
`output/` JSONs so they cannot drift silently.

Conventions, all documented at their source:

  * Early / final windows: per-seed then across-seed mean +/- 1.96*SEM.
    See `learningpomdp/experiment/report.py` for why that convention and
    not the two alternatives.
  * Identification: the **crossing fraction** is the primary number.
    The conditional median over crossing seeds compares different
    subpopulations of blocks across methods, so the secondary number is
    the right-censored median from
    `derived.episodes_to_identify.censored_*`.
  * Planning time: `per_episode.planning_time_s` is the *episode total*.
    The per-decision figure divides by `per_episode.n_steps`.
  * Oracle and Random are emitted as explicit reference bounds. Bold
    marks the best **learning** agent, so a bound cannot silently win a
    column, and the caption states the Oracle headroom.

Planners are looked up from an explicit ordered list, never by globbing,
so a missing arm is a visible warning rather than a silently shorter
table.

Usage:
    uv run python scripts/make_tables.py \\
        --input-dir output --output-dir output/tables
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from learningpomdp.experiment.door_code_runner import episodes_to_identify
from learningpomdp.experiment.report import (
    final_episode_mean_ci,
    paired_window_difference,
    per_decision_planning_time,
    theta_pairing,
    window_mean_ci,
)


@dataclass(frozen=True)
class Benchmark:
    dirname: str
    label: str          # display name in captions / row groups
    tex_label: str      # \label{...} the paper already uses
    metric: str         # per_episode key holding the reported return
    metric_word: str    # caption wording for that metric
    mass_key: str       # per_episode key holding true-persistent-theta mass
    n_early: int
    n_final: int
    family: str | None  # shared-task family note (reviewer item 11)


# Window sizes and metrics follow sections/evaluation.tex's protocol
# paragraph: (n_early, n_final) = (5,5) door_code, (5,3) minigrid and
# rock_sample, (3,3) factored_tiger; raw episode reward on the Door-Code
# family, normalized reward where the achievable reward varies with theta.
_DOOR_CODE_FAMILY = (
    "Door-Code and MiniGrid Door-Code are the same identification task "
    "-- one permutation parameter with probe-bit semantics -- differing "
    "in whether it is embedded in a grid, so they are not independent "
    "benchmarks"
)

BENCHMARKS = (
    Benchmark(
        "door_code", "Door-Code", "tab:door-code-scalars",
        "cumulative_reward", "mean returns",
        "posterior_mass_on_true_theta", 5, 5, _DOOR_CODE_FAMILY,
    ),
    Benchmark(
        "minigrid_door_code", "MiniGrid Door-Code", "tab:minigrid-scalars",
        "cumulative_reward", "mean returns",
        "posterior_mass_on_true_theta", 5, 3, _DOOR_CODE_FAMILY,
    ),
    Benchmark(
        "factored_tiger", "Multi-Door Tiger", "tab:factored-tiger-scalars",
        "reward_normalised", "normalized rewards",
        "posterior_mass_on_persistent_theta", 3, 3, None,
    ),
    Benchmark(
        "rock_sample", "RockSample-derived", "tab:rock-sample-scalars",
        "reward_normalised", "normalized rewards",
        "posterior_mass_on_persistent_theta", 5, 3, None,
    ),
)

PLANNER_LABELS = {
    "aif": "AIF-MP",
    "psrl": "PSRL",
    "bamcp": "BAMCP",
    "boss": "BOSS",
    "ids": "IDS",
    "factored_bamcp": "F-BA-POMCP",
    "vbp": "VBP",
    "belief_q": "Belief-Q",
    "pomcp": "POMCP",
    # PR #12 ships two persistent-oracle arms and is renaming them so the
    # unsuffixed name carries the AIF-inner variant, so the unsuffixed
    # label names no inner solver -- hard-coding one here would print a
    # false label after the rename. If that PR lands a third name, add it
    # to PLANNER_LABELS, REFERENCE_SLATE and TIMING_ORDER together, or the
    # arm is dropped without a warning.
    "persistent_oracle": "Persistent Oracle",
    "persistent_oracle_aif": "Persistent Oracle (AIF)",
    "oracle": "Oracle",
    "random": "Random",
}

# Learning agents: the rows bold competes over.
LEARNING_SLATE = ("aif", "psrl", "bamcp", "boss", "ids", "factored_bamcp")
# Reference bounds, emitted but excluded from bold (reviewer item 5).
# The two persistent-oracle arms land with PR #12 and are absent until
# then; the loader warns and skips.
REFERENCE_SLATE = (
    "persistent_oracle", "persistent_oracle_aif", "oracle", "random",
)
# Ablation baselines the paper defers to its appendix.
DEFERRED_SLATE = ("vbp", "belief_q", "pomcp")
# Timing table row order (matches the paper's Table 7 ordering).
TIMING_ORDER = (
    "aif", "vbp", "psrl", "oracle", "persistent_oracle",
    "persistent_oracle_aif", "belief_q", "bamcp", "pomcp", "boss",
    "factored_bamcp", "ids", "random",
)

GENERATED_BY = "scripts/make\\_tables.py"
GENERATED_COMMENT = "% Generated by scripts/make_tables.py — do not edit by hand."


def tt(text: str) -> str:
    r"""\texttt{...} with LaTeX-unsafe underscores escaped."""
    return "\\texttt{" + text.replace("_", "\\_") + "}"


# --------------------------------------------------------------------------
# loading


def load_runs(env_dir: Path, planners: tuple[str, ...]) -> dict[str, dict]:
    """Load the named planners from env_dir, warning about absent ones."""
    runs: dict[str, dict] = {}
    for name in planners:
        path = env_dir / f"{name}.json"
        if not path.exists():
            print(
                f"warning: no {path} — skipping planner '{name}' in "
                f"{env_dir.name}",
                file=sys.stderr,
            )
            continue
        with path.open() as f:
            runs[name] = json.load(f)
    return runs


# --------------------------------------------------------------------------
# formatting


def fmt_pm(mean: float, ci: float, bold: bool = False) -> str:
    if not np.isfinite(mean):
        return "--"
    body = f"{mean:.2f} \\pm {ci:.2f}"
    return f"$\\boldsymbol{{{body}}}$" if bold else f"${body}$"


def fmt_frac(value: float, bold: bool = False) -> str:
    if not np.isfinite(value):
        return "--"
    body = f"{value:.2f}"
    return f"$\\boldsymbol{{{body}}}$" if bold else f"${body}$"


def fmt_censored_median(eti: dict) -> str:
    """Censored median [p25, p75], counting episodes from one.

    A quantile the survival curve never reaches within the budget prints
    as `{>}budget` rather than being dropped.
    """
    budget = int(eti["n_episodes_budget"])

    def one(key: str) -> str:
        value = eti[key]
        return f"{value + 1:.1f}" if value is not None else f"{{>}}{budget}"

    median, p25, p75 = (
        one("censored_median"), one("censored_p25"), one("censored_p75")
    )
    return f"${median}$ [${p25}$, ${p75}$]"


def fmt_time(value: float) -> str:
    if not np.isfinite(value):
        return "--"
    if value < 0.005:
        return "$<0.01$"
    return f"{value:.1f}" if value >= 10 else f"{value:.2f}"


def _best(values: dict[str, float]) -> set[str]:
    """Names whose value ties the maximum at two-decimal display precision."""
    finite = {k: v for k, v in values.items() if np.isfinite(v)}
    if not finite:
        return set()
    top = max(round(v, 2) for v in finite.values())
    return {k for k, v in finite.items() if round(v, 2) == top}


# --------------------------------------------------------------------------
# row computation


def scalar_row(run: dict, bench: Benchmark) -> dict:
    ret = np.asarray(run["per_episode"][bench.metric], dtype=float)
    mass = np.asarray(run["per_episode"][bench.mass_key], dtype=float)
    early, early_ci = window_mean_ci(ret, bench.n_early, "early")
    final, final_ci = window_mean_ci(ret, bench.n_final, "final")
    mass_mean, mass_ci = final_episode_mean_ci(mass)
    # Recomputed from the raw posterior rather than read out of
    # `run["derived"]`: JSONs written before the censored fields existed
    # carry a `derived` block without them, and recomputing keeps the
    # tables and the runner on one code path.
    eti = episodes_to_identify(mass)
    return {
        "early": early, "early_ci": early_ci,
        "final": final, "final_ci": final_ci,
        "mass": mass_mean, "mass_ci": mass_ci,
        "eti": eti,
        "n_seeds": int(run["n_seeds"]),
        "n_episodes": int(run["n_episodes"]),
    }


def scalar_body(
    rows: dict[str, dict], learning: tuple[str, ...],
    reference: tuple[str, ...], n_cols: int,
) -> list[str]:
    """Learning rows, then a labelled reference-bound group."""
    best = {
        col: _best({n: rows[n][col] for n in learning if n in rows})
        for col in ("early", "final", "mass")
    }
    best["frac"] = _best(
        {n: rows[n]["eti"]["fraction_identified"] for n in learning if n in rows}
    )
    lines: list[str] = []

    def emit(name: str, compete: bool) -> str:
        r = rows[name]
        return " & ".join([
            PLANNER_LABELS[name],
            fmt_pm(r["early"], r["early_ci"], compete and name in best["early"]),
            fmt_pm(r["final"], r["final_ci"], compete and name in best["final"]),
            fmt_pm(r["mass"], r["mass_ci"], compete and name in best["mass"]),
            fmt_frac(
                r["eti"]["fraction_identified"],
                compete and name in best["frac"],
            ),
            fmt_censored_median(r["eti"]),
        ]) + r" \\"

    for name in learning:
        if name in rows:
            lines.append(emit(name, True))
    present_refs = [n for n in reference if n in rows]
    if present_refs:
        lines.append(r"\midrule")
        note = r"\emph{Reference bounds (not learning agents; excluded from bold)}"
        lines.append(rf"\multicolumn{{{n_cols}}}{{l}}{{{note}}} \\")
        for name in present_refs:
            lines.append(emit(name, False))
    return lines


# --------------------------------------------------------------------------
# tables


_SCALAR_HEADER = (
    r"Method & Early & Final & Final mass & Identified & "
    r"Median ep. (censored) \\"
)


def _table(body: list[str], colspec: str, caption: str, label: str) -> str:
    return "\n".join([
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
        "",
    ])


def scalar_table(bench: Benchmark, runs: dict[str, dict]) -> str:
    rows = {name: scalar_row(run, bench) for name, run in runs.items()}
    body = [_SCALAR_HEADER, r"\midrule"]
    body += scalar_body(rows, LEARNING_SLATE, REFERENCE_SLATE, 6)
    any_row = next(iter(rows.values()))
    caption = (
        f"{bench.label} scalar summaries. "
        f"Early and final are {bench.metric_word} over the first "
        f"{bench.n_early} and last {bench.n_final} episodes of a block, "
        f"averaged within a block and then across blocks, with 95\\% "
        f"confidence intervals of the across-block mean. "
        f"Final mass is posterior mass on the true persistent parameter in "
        f"the final episode. "
        f"Identified is the fraction of blocks whose true-parameter mass "
        f"reaches {any_row['eti']['threshold']} within the budget; it is "
        f"the primary identification number because the median first "
        f"crossing is defined only on blocks that cross. "
        f"Median ep. is the first-crossing median with non-crossing "
        f"blocks right-censored at the "
        f"{any_row['eti']['n_episodes_budget']}-episode budget, counting "
        f"from one, with censored quartiles; a quantile the survival curve "
        f"never reaches within the budget prints as ``$>n$''. "
        f"It is the Kaplan-Meier quantile, i.e. the earliest episode at "
        f"which the crossing fraction reaches the quantile, so it differs "
        f"from an interpolated percentile over crossing blocks alone even "
        f"where every block crosses. "
        f"Bold marks the best learning agent per column; Oracle and Random "
        f"are reported as bounds and excluded from bold. "
    )
    if "oracle" in rows and "aif" in rows:
        gap = rows["oracle"]["final"] - rows["aif"]["final"]
        caption += (
            f"Oracle's final window is {rows['oracle']['final']:.2f}, "
            f"i.e. {gap:+.2f} against AIF-MP. "
        )
    if bench.family:
        caption += f"Note that {bench.family}. "
    caption += (
        f"Generated by {GENERATED_BY} from {tt('output/' + bench.dirname)} "
        f"over {any_row['n_seeds']} blocks of "
        f"{any_row['n_episodes']} episodes."
    )
    return _table(body, "lccccc", caption, bench.tex_label)


def timing_table(all_runs: dict[str, dict[str, dict]]) -> str:
    body = [
        "Method & " + " & ".join(b.label for b in BENCHMARKS) + r" \\",
        r"\midrule",
    ]
    for name in TIMING_ORDER:
        cells = []
        for bench in BENCHMARKS:
            run = all_runs[bench.dirname].get(name)
            if run is None:
                cells.append("--")
                continue
            cells.append(fmt_time(per_decision_planning_time(
                run["per_episode"]["planning_time_s"],
                run["per_episode"]["n_steps"],
            )))
        if set(cells) == {"--"}:
            continue
        body.append(" & ".join([PLANNER_LABELS[name], *cells]) + r" \\")
    caption = (
        "Planning time per decision in seconds, over all decisions of all "
        "blocks. \\texttt{planning\\_time\\_s} in the result JSONs is an "
        "episode total, so each cell is "
        "$\\sum \\text{time} / \\sum \\text{steps}$ over the block "
        "$\\times$ episode grid. "
        "Message-passing planners (AIF-MP, VBP, PSRL, Oracle) ran on one "
        "NVIDIA A100 GPU; sample-based planners ran on AMD EPYC CPU cores, "
        "so columns are not matched-hardware comparisons. "
        "``--'' marks a planner not implemented for that benchmark. "
        f"Generated by {GENERATED_BY}."
    )
    return _table(body, "l" + "c" * len(BENCHMARKS), caption,
                  "tab:appx-timing")


def deferred_table(all_runs: dict[str, dict[str, dict]]) -> str:
    body = ["Environment & " + _SCALAR_HEADER, r"\midrule"]
    first = True
    for bench in BENCHMARKS:
        rows = {
            name: scalar_row(run, bench)
            for name, run in all_runs[bench.dirname].items()
            if name in DEFERRED_SLATE
        }
        if not rows:
            continue
        if not first:
            body.append(r"\midrule")
        first = False
        for i, name in enumerate(n for n in DEFERRED_SLATE if n in rows):
            prefix = bench.label if i == 0 else ""
            body.append(f"{prefix} & " + " & ".join([
                PLANNER_LABELS[name],
                fmt_pm(rows[name]["early"], rows[name]["early_ci"]),
                fmt_pm(rows[name]["final"], rows[name]["final_ci"]),
                fmt_pm(rows[name]["mass"], rows[name]["mass_ci"]),
                fmt_frac(rows[name]["eti"]["fraction_identified"]),
                fmt_censored_median(rows[name]["eti"]),
            ]) + r" \\")
    caption = (
        "Scalar summaries for the deferred ablation baselines, under the "
        "conventions of the per-benchmark scalar tables. Returns are raw "
        "on the Door-Code variants and normalized on Multi-Door Tiger and "
        "RockSample-derived. No bold: these rows are not in competition "
        f"with the main slate. Generated by {GENERATED_BY}."
    )
    return _table(body, "ll" + "c" * 5, caption, "tab:appx-deferred")


def simscaling_table(input_dir: Path) -> str | None:
    sweep_dir = input_dir / "door_code_simscaling"
    cells: list[tuple[int, dict]] = []
    for child in sorted(sweep_dir.glob("sims*")) if sweep_dir.is_dir() else []:
        path = child / "bamcp.json"
        if not path.exists():
            continue
        try:
            sims = int(child.name[len("sims"):])
        except ValueError:
            continue
        with path.open() as f:
            cells.append((sims, json.load(f)))
    if not cells:
        print(
            f"warning: no sims<N>/bamcp.json under {sweep_dir} — skipping "
            f"the simulation-budget table",
            file=sys.stderr,
        )
        return None
    bench = BENCHMARKS[0]  # the sweep is door_code, same metric and windows
    body = [
        r"Simulations & Early & Final & Final mass & Identified & "
        r"Median ep. (censored) \\",
        r"\midrule",
    ]
    for sims, run in sorted(cells):
        r = scalar_row(run, bench)
        body.append(" & ".join([
            f"${sims:,}$".replace(",", "\\,"),
            fmt_pm(r["early"], r["early_ci"]),
            fmt_pm(r["final"], r["final_ci"]),
            fmt_pm(r["mass"], r["mass_ci"]),
            fmt_frac(r["eti"]["fraction_identified"]),
            fmt_censored_median(r["eti"]),
        ]) + r" \\")
    n_seeds = sorted(cells)[0][1]["n_seeds"]
    caption = (
        "BAMCP on Door-Code under a simulation-budget sweep "
        f"(${n_seeds}$ blocks per budget, all other settings as in the "
        "main experiment), under the conventions of the per-benchmark "
        f"scalar tables. Generated by {GENERATED_BY}."
    )
    return _table(body, "cccccc", caption, "tab:appx-simscaling")


# --------------------------------------------------------------------------
# pairing (reviewer item 8)


_PAIRING_PROSE = r"""\paragraph{What is and is not paired across methods.}
Every block is one draw of $\theta^\star$ from a dedicated RNG consumed
for nothing else (\texttt{run\_outer\_loop} in
\texttt{door\_code\_runner.py}), and the same
\texttt{-{}-seed} is passed to every planner, so a shared shard layout
makes $\theta^\star$ identical seed-for-seed across methods.
Environment randomness is common random numbers only at the seed level:
\texttt{obs\_seed} is a deterministic function of the outer seed
(the same loop) but probe bit-flips are drawn lazily
(\texttt{DoorCodeEnv.\_make\_obs}), so two planners consume the
same stream at different offsets and their noise realizations are not
step-matched.
The shard layout is \emph{not} in fact shared across the canonical runs:
\texttt{shard\_seed = seed + shard\_index} $\times$ \texttt{1\_000\_003}
(\texttt{run\_door\_code.py}) re-seeds per shard, and the GPU and CPU
SLURM submissions of the same benchmark used different shard counts, so
the two planner families drew different (but identically distributed)
$\theta^\star$ sequences.
The measured overlap per benchmark is below.
Blocks are therefore \textbf{not paired across methods} in general, and
the confidence intervals in the scalar tables are unpaired.
"""


def pairing_block(all_runs: dict[str, dict[str, dict]]) -> str:
    lines = [_PAIRING_PROSE]
    body = [
        r"Environment & Comparison & Shared $\theta^\star$ & "
        r"Paired $\Delta$ early & Paired $\Delta$ final \\",
        r"\midrule",
    ]
    first = True
    for bench in BENCHMARKS:
        runs = all_runs[bench.dirname]
        if "aif" not in runs:
            continue
        base = runs["aif"]
        others = [
            n for n in (*LEARNING_SLATE, *REFERENCE_SLATE, *DEFERRED_SLATE)
            if n != "aif" and n in runs
        ]
        if not others:
            continue
        if not first:
            body.append(r"\midrule")
        first = False
        for i, name in enumerate(others):
            pairing = theta_pairing(base["theta_trues"], runs[name]["theta_trues"])
            shared = (
                f"${pairing['n_shared_theta']}/{pairing['n_compared']}$"
            )
            if pairing["paired"]:
                de = paired_window_difference(
                    base["per_episode"][bench.metric],
                    runs[name]["per_episode"][bench.metric],
                    bench.n_early, "early",
                )
                df = paired_window_difference(
                    base["per_episode"][bench.metric],
                    runs[name]["per_episode"][bench.metric],
                    bench.n_final, "final",
                )
                cells = [fmt_pm(*de), fmt_pm(*df)]
            else:
                cells = ["unpaired", "unpaired"]
            prefix = bench.label if i == 0 else ""
            body.append(" & ".join([
                prefix,
                f"AIF-MP $-$ {PLANNER_LABELS[name]}",
                shared, *cells,
            ]) + r" \\")
    caption = (
        "Per-block paired differences of the window means, AIF-MP minus "
        "each other method, with 95\\% confidence intervals of the paired "
        "mean. ``Shared $\\theta^\\star$'' counts seed indices at which "
        "the two runs drew the same true parameter; a paired difference is "
        "reported only where every index matches, and pairs on "
        "$\\theta^\\star$ alone -- environment noise is not step-matched. "
        f"Generated by {GENERATED_BY}."
    )
    lines.append(_table(body, "llccc", caption, "tab:appx-pairing"))
    return "\n".join(lines)


# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Emit the paper's tables as .tex from output/.",
    )
    parser.add_argument(
        "--input-dir", type=Path, default=Path("output"),
        help="directory holding the per-benchmark result subdirectories",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("output/tables"),
        help="directory to write the .tex files into",
    )
    args = parser.parse_args()

    slate = (*LEARNING_SLATE, *REFERENCE_SLATE, *DEFERRED_SLATE)
    all_runs: dict[str, dict[str, dict]] = {}
    for bench in BENCHMARKS:
        env_dir = args.input_dir / bench.dirname
        if not env_dir.is_dir():
            raise FileNotFoundError(
                f"no {env_dir}; run `dvc repro {bench.dirname}` first"
            )
        all_runs[bench.dirname] = load_runs(env_dir, slate)
        if not all_runs[bench.dirname]:
            raise FileNotFoundError(
                f"no planner results in {env_dir}; "
                f"run `dvc repro {bench.dirname}` first"
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def write(name: str, text: str) -> None:
        path = args.output_dir / name
        path.write_text(f"{GENERATED_COMMENT}\n{text}")
        written.append(path)

    for bench in BENCHMARKS:
        write(
            f"scalars_{bench.dirname}.tex",
            scalar_table(bench, all_runs[bench.dirname]),
        )
    write("timing.tex", timing_table(all_runs))
    write("deferred_baselines.tex", deferred_table(all_runs))
    sims = simscaling_table(args.input_dir)
    if sims is not None:
        write("simscaling.tex", sims)
    write("pairing.tex", pairing_block(all_runs))

    for path in written:
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
