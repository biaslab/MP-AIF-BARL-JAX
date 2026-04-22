# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
uv sync                              # install deps
uv run pytest                        # all tests (361 passing, 1 xfailed)
uv run pytest tests/test_tmaze.py -k "test_cue"  # single test
uv run python scripts/run_tmaze.py --agent informed --episodes 50 --output results.json
uv run python scripts/verify_online_learning_loop.py \
    --buffer-capacity 500 --gradient-steps-per-episode 20   # M_N7 gate
```

## What this is

Online learning of POMDP transition (T) and observation (B) matrices via Dirichlet-Categorical conjugacy, feeding into Active Inference planning via belief propagation on temporal factor graphs. Test bed is a 5-state T-Maze with a hidden context variable (theta = reward location).

Combines two upstream repos: **Gated_POMDP** (gated parameter learning) and **MinigridMP-AIF-JAX** (BP-based AIF planning).

## Architecture

Agent = **StateInference** + **ParameterLearning** + **Planner** — three pluggable components operating at different timescales:

- **Per-step**: Bayesian state filtering (`inference/state_inference.py`) and planning (`planning/base.py` protocol)
- **Per-episode** (planned): Dirichlet batch T/B learning via `ParameterLearner` protocol

All agent state is a **frozen dataclass** mutated via `replace()`. Environments use numpy; agent internals use JAX.

**Learning structure.** AIF planning, state inference, and world model learning are three distinct procedures on three different timescales: episode experiences are gathered with AIF planning (`q(θ) = p(θ)` held fixed — no theta cavity messages during planning), θ is inferred during state inference from the observation likelihood at each observed y_t, and every ~N episodes the replay buffer is re-smoothed to train a consistent world model — smoothing can revise the agent's internal representations of past beliefs.

**Two parallel tracks.**
- *Discrete* (T-Maze): 4D-tensor `T`/`B` learned via Dirichlet-Categorical conjugacy (M1–M8); BP/AIF planner consumes log-tensors.
- *Continuous* (point-mass, neural-factor): `NeuralWorldModel` emitting Gaussian conditionals, trained via sequential ELBO + EM θ-smoother, consumed by `ContinuousAIFPlanner`. M_N7 closes the loop end-to-end; catastrophic forgetting across online updates requires `buffer_capacity` (reservoir) + `gradient_steps_per_episode` (update-to-data ratio) on `OnlineTrainingConfig`. See `neural.md` §"M_N7 landed" for the ablation and default recommendation.

## Tensor conventions (4D, from MinigridMP)

```
T: (n_states_new, n_states_old, n_static, n_actions)
B: (n_channels, n_obs_types, n_states, n_static)
Goal: (n_states, n_static)
Obs vector: [location_onehot(5), cue(2)]  (T-Maze specific)
```

## Roadmap status

Three roadmaps. See `roadmap.md` for the discrete track (T-Maze, Dirichlet
learner, BP+EFE planner), `neural.md` for the continuous neural-factor
track (point-mass, ELBO-trained `NeuralWorldModel`, `ContinuousAIFPlanner`,
latent `LatentWorldModel`), and `hierarchy.md` for the M_H multi-layer
hierarchy track (design substrate for M_H0–M_H3+ milestones; not yet coded).

Current headlines (verify against `roadmap.md` / `neural.md` / `hierarchy.md` before claiming):
- Discrete track is mature (T-Maze + CP-decomposition learner + Dirichlet + BP/AIF planners in place).
- Continuous track: **M_N7 landed** — closed online loop gate passes 100% eval on point-mass with `buffer_capacity=500` + `gradient_steps_per_episode=20`. M_N7.5 / M_N8 / M_N9 are next.

## Constraints

- **Only inference-based planners** — no greedy/heuristic stubs. Only AIF or model-based RL planners.
- Use `uv` for package management, never pip.
- Roadmap requests mean write the doc, don't start coding unless asked.
- Reference only the repos named in `roadmap.md`; don't substitute sibling repos.
- Always use `uv run` to execute scripts, never `python` or `python3` directly.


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
