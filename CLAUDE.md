# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
uv sync                                                # install deps
uv run pytest                                          # all tests (118 passing)
uv run pytest tests/test_door_code_runner.py -v        # multi-episode runner gate

# Reproduce all four planners + paper figure from params.yaml:
dvc repro                                              # ~90s, runs all stages
dvc repro plot                                         # only the plot stage

# Single planner from the CLI (matches what dvc.yaml runs internally):
uv run python scripts/run_door_code.py --planner aif \
    --K 4 --lock-length 2 --probe-noise 0.2 --max-steps 4 \
    --n-seeds 12 --n-episodes 30 --learn-on-failure false \
    --output /tmp/aif.json
```

## What this is

Discrete active-inference message-passing planner over POMDPs with a
persistent hidden parameter θ, evaluated against three RL baselines on
a **door-code system-identification** task.

The env: θ is a permutation in S_K (|Θ| = K!) that persists across
episodes within a "block". The agent must open one or more doors per
episode (lock length L) in the order encoded by θ, optionally
preceded by visits to M binary-partition probe stations that emit
1 bit (with optional flip noise) about θ. See
`door_code_system_id.md` for the paper plan and m × n evaluation
protocol.

The planners under test (`learningpomdp/planning/`):
- **AIF** — Active Inference with EFE, full epistemic + pragmatic value.
- **VBP** — pragmatic-only planning-as-inference baseline.
- **PSRL** — Posterior Sampling for RL (sample θ once per episode,
  plan deterministically against it).
- **BeliefQ** — tabular Bayes-adaptive Q-learning over a coarse
  belief feature (state, MAP π(0..L-1), entropy bin).

Upstream sources: **MinigridMP-AIF-JAX** (BP-based AIF planning) was
ported in. The existing port already factorizes x and θ via the 4D
tensor convention and computes θ-cavity messages natively in
`bp_core.py`. No augmented-state z = (x, θ) collapse step.

## Architecture

`door_code_runner.py` is the experiment driver. It orchestrates:

- **Per-step**: Bayesian state filtering (`inference/state_inference.py`)
  with theta-aware joint update, and planning via the duck-typed
  Planner protocol (`plan(q_state, q_static, T, B_list, goal,
  horizon, theta_mask) → action_dist`).
- **Per-episode**: optional `prepare_episode(q_static, rng)` hook
  (PSRL samples θ̃ here; BeliefQ resets pending-TD); optional
  `post_step_update(q_state, q_static, reward, terminated)` hook
  after each filter (BeliefQ TD update).
- **Per-block**: q(θ) persists across env resets within the block;
  q(x) is reset to a START-prior one-hot at each episode.
- **Outer loop** (m × n protocol): `run_outer_loop` runs n_seeds
  blocks with sampled θ_true, returns stacked per-episode metric
  arrays, and emits a JSON-friendly summary with per-curve mean /
  p05 / p95 percentiles.

All planner state is mutated in place by the planner objects (PSRL's
sampled θ̃, BeliefQ's Q-table). Env state is plain numpy; planner
internals are JAX.

The `learn_on_failure` flag on the runner: when False, skip the
Bayesian update on a transition that ended in FAILURE — the agent is
"dead" and can't extract information from a transition it didn't
survive to observe. This is the canonical paper setting; the
standard Bayesian filter (True) is kept for ablations.

## Tensor conventions (4D, from MinigridMP)

```
T: (n_states_new, n_states_old, n_static, n_actions)
B_list: per-channel tensors with natural shapes
  - θ-INDEPENDENT          : (n_obs, n_states)
  - θ-DEPENDENT/CONDITIONAL : (n_obs, n_states, n_static)
Goal: (n_states, n_static)
```

The planner consumes the factored form directly via `theta_mask`.

## DVC pipeline

`dvc.yaml` defines two stages:
- `door_code` (foreach over {aif, vbp, psrl, belief_q}) — runs the
  m × n protocol per planner with params from `params.yaml`. Output:
  `output/door_code/<planner>.json`.
- `plot` — reads all four JSONs, produces a 4-panel
  `output/door_code/figure.pdf` (success curve, posterior mass,
  probes/episode, deaths-vs-truncations).

Edit `params.yaml` and `dvc repro` reruns affected stages. Per-stage
deps are pinned to `scripts/run_door_code.py` and `learningpomdp/`,
so editing a planner re-runs only the planners that depend on it.

`params.yaml` exposes: env (K, lock_length, probe_noise),
runner (n_seeds, n_episodes, max_steps, horizon, seed,
learn_on_failure), and per-planner hyperparameters
(iterations/damping for the model-based planners; lr/epsilon/gamma
for BeliefQ).

## Roadmap status

The active paper plan is in `door_code_system_id.md`. `roadmap.md`
is a one-paragraph pointer to it; the earlier T-Maze /
neural.md / hierarchy.md / CP-decomp tracks are retired.

Current state:
- Door-code env (`learningpomdp/environments/door_code.py`) —
  K-configurable, M binary-partition probe stations, optional
  probe_noise, optional multi-step lock (lock_length L). L=1
  reduces to the single-step case.
- 4 planners implemented and tested
  (`learningpomdp/planning/{aif,vbp,psrl,belief_q}_planner.py`).
- Multi-episode runner with tqdm, JSON output, optional
  learn_on_failure (`learningpomdp/experiment/door_code_runner.py`).
- DVC pipeline runs all 4 planners + paper figure end-to-end.
- 118 tests passing.

At the canonical paper config (K=4, L=2, probe_noise=0.2,
max_steps=4, learn_on_failure=False, 12 seeds × 30 eps):
  AIF      cum_succ=24.7  catastrophes=0
  VBP      cum_succ= 7.5  catastrophes=22
  PSRL     cum_succ=23.2  catastrophes=7
  BeliefQ  cum_succ= 0.0  catastrophes=9
AIF is the only catastrophe-free planner.

## Why RL² is in the repo but not in the canonical figure

`learningpomdp/planning/rl2_*.py`, `learningpomdp/training/rl2_trainer.py`,
and `scripts/train_rl2.py` implement an RL² (recurrent PPO meta-RL)
baseline. It is intentionally NOT a `dvc.yaml` stage and not in the
canonical paper figure. The reason:

The four canonical baselines (AIF, VBP, PSRL, BeliefQ) all deploy with
the same generative model (T, B, prior over θ) and zero pre-training.
RL² is an **amortized meta-RL** method — it pre-trains a recurrent
policy across ~100k task-trials before deployment. It is solving a
different problem (learn a policy distribution, not infer θ online),
and head-to-head comparison on "first-block performance" is a category
mismatch: RL² either wins because it had a 100k-trial head start (the
"AIF beats undertrained baselines" critique) or loses to bad
hyperparameters (the "your RL² is weak" critique). Neither story is
clean.

The code is kept for the future-work bullet "amortized vs online
identification" — running RL² as an explicit appendix experiment with
compute-budget framing is a reasonable extension. Do not promote it to
the canonical figure without that framing.

## Constraints

- **Only inference-based or RL planners** — no greedy / heuristic
  stubs. AIF, VBP, model-based RL (PSRL), or tabular Bayes-adaptive
  RL (BeliefQ) — RL² / VariBAD are kept as future-work scaffolding
  (see above).
- Use `uv` for package management, never pip.
- Use `dvc repro` to run experiments; do not write one-off
  `python -c` sweep scripts. Add new ablations as DVC stages.
- Roadmap requests mean write the doc, don't start coding unless
  asked.
- Reference only the repos named here; don't substitute sibling
  repos.
- Always use `uv run` to execute scripts, never `python` or
  `python3` directly.


Any code changes you make in this repo will be reviewed by Codex, which prompts me to assess which product is more worth the subscription fee.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.
