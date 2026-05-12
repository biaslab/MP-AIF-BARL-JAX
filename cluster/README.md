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
| all five | `bash cluster/submit_all.sh` |

Each submit script:
- Reads `cluster.<stage>.n_shards` from `params.yaml`
- Reads `runner.n_seeds` (or `<stage>.runner.n_seeds`) as `--total-seeds`
- For each GPU-eligible planner, `sbatch`es one array job:
  `--array=0-(N_SHARDS-1)`, env vars `PLANNER` and `N_SHARDS`
- Skips planners whose aggregated `output/<stage>/<planner>.json`
  already exists

Each array task runs one shard via
`scripts/run_<env>.py --shard-index N --n-shards M --total-seeds K`,
writing `output/<stage>/shards/<planner>.shard<NN>.json`.

The `rock_sample_kscaling` script adds an outer loop over
`rock_sample.k_sweep`, so it submits `len(k_sweep) × len(planners)`
arrays into `output/rock_sample_kscaling/K<K>/shards/`.

## Aggregate

After arrays finish (check with `squeue -u $USER`):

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

## What's deliberately omitted

- CPU/Numba planners (`bamcp`, `boss`, `ids`, `pomcp`,
  `factored_bamcp`, `belief_q`) are not submitted: they don't use the
  GPU, so running them on `gpu_a100` would burn GPU credits idly. Run
  them locally with the existing `dvc repro` path.
- Each shard is an independent RNG stream (`shard_seed = base_seed +
  shard_index * 1_000_003`). The aggregated output is statistically
  equivalent to a single un-sharded run but **not bit-identical** to it.
- No DVC integration. The cluster path writes JSONs that any plot
  script can consume, but is not a tracked DVC stage. Add a
  `cluster_<stage>` stage if/when reproducibility-through-DVC matters.

## Layout

```
cluster/
  setup_env.sh                   # module load + uv venv (login + job-script)
  job_door_code.sh               # SLURM template, one task per shard
  job_minigrid_door_code.sh
  job_rock_sample.sh
  job_rock_sample_kscaling.sh
  job_factored_tiger.sh
  submit_door_code.sh            # iterates planners, sbatch one array each
  submit_minigrid_door_code.sh
  submit_rock_sample.sh
  submit_rock_sample_kscaling.sh # double-loops K × planner
  submit_factored_tiger.sh
  submit_all.sh                  # five-in-one
  aggregate_all.sh               # login-node aggregation
  README.md                      # you are here
```
