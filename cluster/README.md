# Snellius (SURF) cluster runner

Submit-and-aggregate scaffolding for running the GPU-eligible JAX
planners (`aif`, `vbp`, `psrl`, `oracle`, `random`) of all five
experiment stages on Snellius `gpu_a100`. The local `dvc repro` path is
unaffected.

## One-time setup (login node)

```bash
ssh snellius
cd <path>/LearningPOMDP-snellius
source cluster/setup_env.sh    # bootstraps ~/.local/bin/uv and .venv-gpu
uv run python -c "import jax; print(jax.devices())"
```

Compute nodes have no outbound internet, so `uv sync` must succeed once
on the login node before any `sbatch`.

## Submit

| stage | submit script |
|---|---|
| door_code | `bash cluster/submit_door_code.sh` |
| minigrid_door_code | `bash cluster/submit_minigrid_door_code.sh` |
| rock_sample | `bash cluster/submit_rock_sample.sh` |
| rock_sample K-sweep | `bash cluster/submit_rock_sample_kscaling.sh` |
| factored_tiger | `bash cluster/submit_factored_tiger.sh` |
| AIF convergence sweep | `bash cluster/submit_aif_convergence.sh` |
| the five experiment stages (GPU + CPU) | `bash cluster/submit_all.sh` |

`submit_all.sh` covers the five experiment stages only. The AIF
convergence sweep and the AIF timing anchor are not wired into it yet, so
submit those two individually.

`submit_aif_convergence.sh` double-loops
`aif_convergence.iterations_sweep` × `aif_convergence.damping_sweep`,
submitting one array per cell into
`output/aif_convergence/iter<N>_damp<D>/shards/`. AIF only — the
sample-based baselines have no message-passing fixed point to sweep.

Each submit script:
- Reads `cluster.<stage>.n_shards` from `params.yaml`
- Reads `runner.n_seeds` (or `<stage>.runner.n_seeds`) as `--total-seeds`
- For each GPU-eligible planner, `sbatch`es one array job:
  `--array=0-(N_SHARDS-1)`, env vars `PLANNER` and `N_SHARDS`
- Skips planners whose aggregated `output/<stage>/<planner>.json`
  already exists
- After each planner's array is submitted, queues a per-planner
  aggregate job (`cluster/job_aggregate.sh`) with
  `--dependency=afterok:$JID --kill-on-invalid-dep=yes`. SLURM stitches
  that planner's shards into `output/<stage>/<planner>.json` the moment
  its array finishes successfully. If any shard fails or times out, the
  aggregate is cancelled (state: `DependencyNeverSatisfied`) so a
  partial run never writes a "valid-looking" but incomplete JSON. Only
  planners actually submitted in this invocation get an aggregate job,
  so stale shards under a skipped (already-complete) planner are never
  re-stitched.

Each array task runs one shard via
`scripts/run_<env>.py --shard-index N --n-shards M --total-seeds K`,
writing `output/<stage>/shards/<planner>.shard<NN>.json`.

The `rock_sample_kscaling` script adds an outer loop over
`rock_sample.k_sweep`, so it submits `len(k_sweep) × len(planners)`
arrays into `output/rock_sample_kscaling/K<K>/shards/`.

## Aggregate

Aggregation is normally chained automatically via SLURM dependencies
(see above). The standalone scripts remain as a manual fallback — useful
if you want to re-stitch after the dep-chained job was killed or
cancelled:

```bash
bash cluster/aggregate_all.sh                       # all stages
bash cluster/aggregate_all.sh door_code             # one stage
bash cluster/aggregate_all.sh rock_sample_kscaling  # iterates over K
```

This combines `*.shard*.json` files into per-planner JSONs that match
the non-sharded runner schema. Curves are recomputed with
`nanmean`/`nanpercentile`. Pass each per-planner JSON's parent
directory to the existing `scripts/plot_*.py` to regenerate the paper
figures.

## CPU partition (genoa)

CPU-only planners (`bamcp`, `boss`, `ids`, `pomcp`, `belief_q`,
`factored_bamcp`) are pure NumPy/Numba — they don't touch CUDA, so
they're submitted to the `genoa` partition under the separate CPU
budget. A second venv (`.venv-cpu`, built without `--extra gpu`) keeps
the CUDA jaxlib out of `sys.path`.

One-time setup (login node):

```bash
source cluster/setup_env_cpu.sh   # creates .venv-cpu, installs CPU jax
```

Submit / aggregate:

| stage | submit | per-stage planners |
|---|---|---|
| door_code | `bash cluster/submit_cpu_door_code.sh` | belief_q, boss, bamcp, pomcp, ids, random |
| minigrid_door_code | `bash cluster/submit_cpu_minigrid_door_code.sh` | belief_q, boss, bamcp, pomcp, ids, random |
| rock_sample | `bash cluster/submit_cpu_rock_sample.sh` | bamcp, boss, factored_bamcp, ids, random |
| rock_sample K-sweep | `bash cluster/submit_cpu_rock_sample_kscaling.sh` | bamcp, boss, factored_bamcp, ids, random |
| factored_tiger | `bash cluster/submit_cpu_factored_tiger.sh` | bamcp, boss, factored_bamcp, ids, random |
| AIF timing anchor | `bash cluster/submit_cpu_aif_timing.sh` | aif |

The AIF timing anchor is the one CPU stage that runs a *GPU-eligible*
planner. It exists so the compute table has an AIF seconds-per-decision
column measured on the same hardware family as the CPU-run tree-search
baselines — the table otherwise compares an A100 against EPYC cores. It
runs at reduced seeds/episodes: the output is a *timing*, and its returns
are not a result. **Nothing in this repo reads its JSON yet** — the table
emitter is the intended consumer and does not exist here, so the file is
currently written and not read.

Because that column only means anything against a matched baseline,
`job_cpu_aif_timing.sh` takes what `job_cpu_door_code.sh` takes and
nothing more: `--partition=genoa`, `--cpus-per-task=2`, and
`JAX_PLATFORMS=cpu` as the single environment override. Neither script
caps thread counts. Matching is what matters, and matching by *removal*
is free: DVC does not track env vars and `submit_cpu_door_code.sh` skips
planners whose JSON already exists, so a cap added to the baselines only
takes effect on a rerun — which would leave AIF pinned to one thread
against unpinned baselines, biased against the method the table exists to
defend. What remains is a method asymmetry, not a configuration one: AIF's
timed region is XLA and may use both allocated cores while the tree-search
baselines' is pure NumPy/Python and uses one. That is bounded by the
shared 2-core allocation and it favours AIF, so it cannot manufacture the
conclusion the table wants. Every run records the regime it measured in
`config.runtime` (backend, affinity-mask size, thread env vars, warm-up
flag), so a reader can tell which regime produced a number. Change the two
scripts together or the table stops being comparable.

One seed per shard (`cluster.cpu.aif_timing.n_shards` = 10 against
`aif_cpu_timing.n_seeds` = 10) is for measurement isolation, not
throughput: it is **not** free. Each process pays its own XLA compiles,
and under `clip_horizon` the planner jits once per distinct effective
horizon — up to 8 at the canonical `max_steps=16, horizon=8`. That is why
the stage passes `--warmup-planner`: it runs one discarded `plan()` per
distinct horizon before the first timed decision, so the compiles land
outside `planning_time_s` in both the sharded cluster path and the
single-process `dvc repro` path. Without it the two paths measure
materially different things (10 compiles against one seed of work each,
versus one compile amortized over 10 seeds).

(For "submit everything in one go", use `bash cluster/submit_all.sh` — it
covers the five experiment stages on both the GPU and CPU partitions.
`aif_convergence` and the AIF timing anchor are **not** in it yet; submit
those two with their own scripts above.)

CPU submit scripts use the same self-chained aggregator (a CPU-kind
`job_aggregate.sh` queued behind the array JIDs), so no manual
aggregation step is needed. The standalone fallback:

```bash
bash cluster/aggregate_cpu_all.sh                       # all stages
bash cluster/aggregate_cpu_all.sh door_code             # one stage
bash cluster/aggregate_cpu_all.sh rock_sample_kscaling  # iterates over K
```

Parallelism model (set in `params.yaml` → `cluster.cpu.<stage>`):

- `door_code`, `minigrid_door_code`: 1 core per task, `n_shards = n_seeds`
  (the runners don't accept `--workers`).
- `rock_sample`, `rock_sample_kscaling`, `factored_tiger`: 1 shard,
  `--workers=N` spreading seeds across N cores in a single SLURM task.

CPU jobs write to the same `output/<stage>/shards/<planner>.shard*.json`
path the GPU pipeline uses, so per-planner outputs end up at
`output/<stage>/<planner>.json` and the existing `scripts/plot_*.py`
pick them up unchanged.

## What's deliberately omitted

- Each shard is an independent RNG stream (`shard_seed = base_seed +
  shard_index * 1_000_003`). The aggregated output is statistically
  equivalent to a single un-sharded run but **not bit-identical** to it.
- No DVC integration. The cluster path writes JSONs that any plot
  script can consume, but is not a tracked DVC stage. Add a
  `cluster_<stage>` stage if/when reproducibility-through-DVC matters.

## Layout

```
cluster/
  setup_env.sh                       # GPU venv (.venv-gpu, --extra gpu)
  setup_env_cpu.sh                   # CPU venv (.venv-cpu, no extras)
  job_door_code.sh                   # GPU SLURM template, one task per shard
  job_minigrid_door_code.sh
  job_rock_sample.sh
  job_rock_sample_kscaling.sh
  job_factored_tiger.sh
  job_aif_convergence.sh             # GPU, one task per (iters, damping) shard
  job_cpu_door_code.sh               # CPU SLURM templates (genoa)
  job_cpu_minigrid_door_code.sh
  job_cpu_rock_sample.sh
  job_cpu_rock_sample_kscaling.sh
  job_cpu_factored_tiger.sh
  submit_door_code.sh                # GPU: iterates planners, sbatch one array each
  submit_minigrid_door_code.sh
  submit_rock_sample.sh
  submit_rock_sample_kscaling.sh     # double-loops K × planner
  submit_factored_tiger.sh
  submit_aif_convergence.sh          # double-loops iterations × damping
  submit_cpu_door_code.sh            # CPU siblings of the above
  submit_cpu_minigrid_door_code.sh
  submit_cpu_rock_sample.sh
  submit_cpu_rock_sample_kscaling.sh
  submit_cpu_factored_tiger.sh
  job_cpu_aif_timing.sh              # matched-hardware AIF timing anchor
  submit_cpu_aif_timing.sh
  submit_all.sh                      # ten-in-one (the five stages, GPU + CPU;
                                     #   not the two AIF-only stages above)
  job_aggregate.sh                   # SBATCH wrapper, chained via afterany
  aggregate_all.sh                   # manual GPU aggregation fallback
  aggregate_cpu_all.sh               # manual CPU aggregation fallback
  README.md                          # you are here
```
