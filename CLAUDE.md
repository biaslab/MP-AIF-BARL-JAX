# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
uv sync                                                     # install deps
uv run pytest                                               # all tests (270 passing)
uv run pytest tests/test_door_code_runner.py -v             # M3 identification gate
uv run python scripts/run_tmaze.py --mode oracle --planner aif \
    --episodes 50 --output-dir /tmp/tmaze
```

## What this is

Discrete active-inference message-passing planner over POMDPs with a
persistent hidden parameter θ. The active paper experiment is
**door-code system identification**: a discrete env where θ is a
permutation in S_K (|Θ| = K!) that persists across episodes, and the
agent must trade off task progress against probe stations that emit
binary partition bits about θ. See `door_code_system_id.md` for the
full plan, milestones, and m × n evaluation protocol.

T-Maze is the smallest discrete regression environment, kept for
sanity-checking the planner and learner stack — not the experimental
target.

Upstream sources: **Gated_POMDP** (gated Dirichlet-Categorical
learning) and **MinigridMP-AIF-JAX** (BP-based AIF planning). The
existing port already factorizes x and θ via the 4D tensor convention
and computes θ-cavity messages natively in `bp_core.py`. There is no
augmented-state z = (x, θ) step.

## Architecture

Agent = **StateInference** + **ParameterLearning** + **Planner** —
three pluggable components on three timescales:

- **Per-step**: Bayesian state filtering (`inference/state_inference.py`)
  and planning (`planning/base.py` protocol; AIFPlanner / VBPPlanner
  consume log-tensors).
- **Per-episode**: Dirichlet batch T/B updates via the
  `ParameterLearner` protocol (`inference/parameter_learning.py`,
  `gated_learning.py`). Door-code uses `FixedLearner` with the env's
  true T and B — the paper studies θ inference, not full POMDP
  learning.

All agent state is a **frozen dataclass** mutated via `replace()`.
Environments use numpy; agent internals use JAX.

For door-code, θ persists *across* episodes: `run_block` in
`learningpomdp/experiment/door_code_runner.py` carries q(θ) through
env resets while resetting q(x) to a START-prior one-hot. The outer
loop over m θ_true seeds is the caller's responsibility, kept out of
the runner so the same primitive serves later RL-baseline harnesses.

## Tensor conventions (4D, from MinigridMP)

```
T: (n_states_new, n_states_old, n_static, n_actions)
B_list: per-channel tensors with natural shapes
  - θ-INDEPENDENT          : (n_obs, n_states)
  - θ-DEPENDENT/CONDITIONAL : (n_obs, n_states, n_static)
Goal: (n_states, n_static)
```

The planner consumes the factored form directly via `theta_mask`.

## Roadmap status

The active paper plan is in `door_code_system_id.md`. `roadmap.md` is
a one-paragraph pointer to it; the previous neural.md / hierarchy.md
tracks have been retired.

Current substrate:
- Discrete AIF-MP / VBP / BP-core ported from MinigridMP-AIF-JAX (in
  `learningpomdp/planning/`).
- Dirichlet, Gated, and Bethe-FE learners in
  `learningpomdp/inference/`.
- Door-code env (`learningpomdp/environments/door_code.py`) — M
  binary-partition probe stations (M ∈ {3, 5, 7} for K ∈ {3, 4, 5}),
  configurable `probe_noise` ∈ [0, 0.5], default partitions verified
  to uniquely identify S_K.
- Multi-episode runner with persistent q(θ)
  (`learningpomdp/experiment/door_code_runner.py`).
- M2 and M3 gates pass: under uniform prior the planner prefers
  probes; under sharp prior it commits directly; across a block the
  agent identifies and converges. Paper-default config (K=4,
  probe_noise=0.2, max_steps=2) produces a ~20-episode identification
  curve.

Next: M4 RL baselines (PSRL, belief-state tabular Q-learning,
RL²/VariBAD).

## Constraints

- **Only inference-based planners** — no greedy/heuristic stubs. AIF,
  VBP, or model-based RL only. (RL baselines for the paper —
  PSRL, belief-state Q-learning, RL² / VariBAD — are tracked in
  `door_code_system_id.md` §"Phase 4 RL baselines".)
- Use `uv` for package management, never pip.
- Roadmap requests mean write the doc, don't start coding unless asked.
- Reference only the repos named here; don't substitute sibling repos.
- Always use `uv run` to execute scripts, never `python` or `python3`
  directly.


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
