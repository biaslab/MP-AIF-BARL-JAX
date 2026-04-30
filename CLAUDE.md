# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
uv sync                              # install deps
uv run pytest                        # all tests
uv run pytest tests/test_tmaze.py -k "test_cue"  # single test
uv run python scripts/run_tmaze.py --mode oracle --planner aif --episodes 50 \
    --output-dir /tmp/tmaze
```

## What this is

Discrete active-inference message-passing planner over POMDPs with a
persistent hidden parameter θ, plus Dirichlet-Categorical learning of
the transition (T) and observation (B) tensors. The active paper
experiment is **door-code system identification** — a discrete env
where θ is a permutation over K symbols/doors and the agent must trade
off task progress against probes that identify θ. See
`door_code_system_id.md` for the full plan, milestones, and evaluation
protocol.

T-Maze is the smallest discrete regression environment, kept for
sanity-checking the planner and learner stack.

Upstream sources: **Gated_POMDP** (gated Dirichlet-Categorical
learning) and **MinigridMP-AIF-JAX** (BP-based AIF planning).

## Architecture

Agent = **StateInference** + **ParameterLearning** + **Planner** —
three pluggable components on three timescales:

- **Per-step**: Bayesian state filtering (`inference/state_inference.py`)
  and planning (`planning/base.py` protocol; AIFPlanner / VBPPlanner
  consume log-tensors).
- **Per-episode**: Dirichlet batch T/B updates via the
  `ParameterLearner` protocol (`inference/parameter_learning.py`,
  `gated_learning.py`).

All agent state is a **frozen dataclass** mutated via `replace()`.
Environments use numpy; agent internals use JAX.

**Learning structure.** AIF planning, state inference, and parameter
learning are three distinct procedures: the planner runs against fixed
expected T/B (no θ cavity messages during planning), state inference
updates q(x) and q(θ) per step from observations, and every ~N
episodes the trajectory buffer is re-smoothed to refit the
Dirichlet-Categorical posteriors.

For door-code, θ persists *across* episodes (q(θ) carries through env
resets while q(x) is reset). Level 1 implements this by augmenting
state to z = (x, θ); Level 2 keeps explicit x, θ regions and uses
the static-parameter cavity helpers in `bp_core.py`.

## Tensor conventions (4D, from MinigridMP)

```
T: (n_states_new, n_states_old, n_static, n_actions)
B: (n_channels, n_obs_types, n_states, n_static)
Goal: (n_states, n_static)
```

For augmented-state planning over z = (x, θ) the n_static axis is
collapsed (|n_static_z| = 1) and the n_states_z axis carries
|x| × |Θ| entries. See `door_code_system_id.md` §"Planner
Representations".

## Roadmap status

The active paper plan is in `door_code_system_id.md`. `roadmap.md` is
a one-paragraph pointer to it; the previous neural.md / hierarchy.md
tracks have been retired.

Current substrate (verify before claiming):
- Discrete AIF-MP / VBP / BP-core ported from MinigridMP-AIF-JAX (in
  `learningpomdp/planning/`).
- Dirichlet, Gated, and Bethe-FE learners in
  `learningpomdp/inference/`.
- T-Maze env + experiment runner stable; `scripts/run_tmaze.py`
  end-to-ends in oracle / learned / bethe / gated / frozen modes.

Next door-code work (M1–M3 of `door_code_system_id.md`): door-code
environment with permutation θ, augmented-state z prototype, and
multi-episode runner with persistent q(θ).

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
