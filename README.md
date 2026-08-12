# Message-Passing Active Inference for Parametric Bayes-Adaptive POMDPs

Anonymized code release accompanying the paper submission.

Discrete Active Inference message-passing (AIF-MP) planner for
**parametric Bayes-Adaptive POMDPs**, benchmarked against an online
Bayes-Adaptive RL slate (PSRL, BAMCP / BA-POMCP, POMCP, BOSS, Belief-Q,
IDS) on discrete system-identification tasks.

The single-sentence claim:

> AIF message passing solves parametric BA-POMDPs by exploiting the
> factor structure between hidden state `x` and persistent task
> parameter `θ` — something posterior-sampling, tree-search, and
> tabular belief-feature baselines cannot do natively.

## Environments

Four discrete BA-POMDPs, each evaluated under a two-level outer
(`m` ground-truth θ samples) / inner (`n` episodes with persistent
`q(θ)` across resets) protocol:

- **Door-Code** — graph BA-POMDP. Persistent permutation `θ ∈ S_K`;
  probe / unlock task.
- **MiniGrid Door-Code** — Farama-MiniGrid spatial sibling of
  Door-Code. Same θ, partial 3×3 FOV, slip.
- **RockSample** — factorized θ split into K rock-quality components
  (episodic) and K sensor-reliability components (persistent).
- **Factored Tiger** — canonical-literature factored BA-POMDP (Katt
  et al. 2019, FBA-POMDP); pairs with RockSample to show the
  `ThetaSpec` / `FactorSpec` machinery covers persistent-only and
  persistent + episodic θ uniformly.

## Planner slate

| planner | family |
| --- | --- |
| `aif` | AIF message passing (this work) |
| `vbp` | variational BP cross-entropy planning (ablation) |
| `psrl` | posterior-sampling RL |
| `bamcp` | Bayes-Adaptive MCTS with θ resampling per simulation |
| `pomcp` | literal POMCP (BAMCP with θ fixed per simulation) |
| `factored_bamcp` | BAMCP over the factored θ posterior |
| `boss` | Best-of-Sampled-Set |
| `belief_q` | tabular Q over belief features (ablation) |
| `ids` | information-directed sampling |
| `oracle` / `persistent_oracle` | known-θ upper bounds |
| `random` | uniform-action floor |

Availability varies per environment; `--planner --help` on each runner
lists the exact set.

## Install

`uv` only — never pip.

```bash
uv sync                       # install deps
uv run pytest                 # run tests (slow tests opt-in via `-m slow`)
```

## Run

Reproduce all canonical benchmarks + figures via DVC:

```bash
dvc repro                     # all stages
dvc repro plot                # only the door-code figure
```

Single planner via CLI (matches `dvc.yaml`):

```bash
uv run python scripts/run_door_code.py --planner aif \
    --K 4 --lock-length 2 --probe-noise 0.2 --max-steps 4 \
    --n-seeds 12 --n-episodes 30 --learn-on-failure false \
    --output /tmp/aif.json
```

Hyperparameters live in [`params.yaml`](params.yaml); edit and
`dvc repro` to rerun affected stages. Results land in `output/<stage>/`
as one JSON per planner, alongside the figure PDFs and per-panel cards;
`output/tables/` holds the scalar tables.

## Repo map

```
learningpomdp/
  environments/   door_code.py, minigrid_door_code.py,
                  rock_sample.py, factored_tiger.py, base.py
  planning/       {aif,vbp,psrl,boss,bamcp,ids,oracle,
                   persistent_oracle,random}_planner.py,
                  belief_state_q.py
                  bp_core.py, messages.py — BP primitives
                  exact_ba.py — exact BA-POMDP reference solver
  inference/      state_inference.py — Bayesian filter over (x, θ)
  experiment/     *_runner.py — m × n outer/inner drivers
  observations/   ModalityRegistry / ObservationModality
  factors.py      ThetaSpec / FactorSpec

scripts/          run_*.py CLIs, plot_*.py figures, make_tables.py,
                  aggregate_shards.py (SLURM array stitching)
tests/            uv run pytest
cluster/          optional SLURM array driver (site-specific; not
                  needed for the local `dvc repro` path)
dvc.yaml          canonical pipeline
params.yaml       hyperparameters
output/           per-benchmark JSONs, figures, tables
```

## Tensor convention (4D)

```
T:      (n_states_new, n_states_old, n_static, n_actions)
B_list: per-channel; (n_obs, n_states) if θ-independent,
        (n_obs, n_states, n_static) if θ-conditional
Goal:   (n_states, n_static)
```
