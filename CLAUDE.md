# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
uv sync                              # install deps
uv run pytest                        # all tests (44 passing)
uv run pytest tests/test_tmaze.py -k "test_cue"  # single test
uv run python scripts/run_tmaze.py --agent informed --episodes 50 --output results.json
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

## Tensor conventions (4D, from MinigridMP)

```
T: (n_states_new, n_states_old, n_static, n_actions)
B: (n_channels, n_obs_types, n_states, n_static)
Goal: (n_states, n_static)
Obs vector: [location_onehot(5), cue(2)]  (T-Maze specific)
```

## Roadmap status

M1-M4 done (env, agent loop, state inference, metrics). Next: **M5** (trajectory collection + ParameterLearner protocol + learning experiment loop), then M6 (Dirichlet batch learner), M7 (BP + EFE planners from MinigridMP), M8 (learning diagnostics). See `roadmap.md` for details.

## Constraints

- **Only inference-based planners** — no greedy/heuristic stubs. Only AIF or model-based RL planners.
- Use `uv` for package management, never pip.
- Roadmap requests mean write the doc, don't start coding unless asked.
- Reference only the repos named in `roadmap.md`; don't substitute sibling repos.
- Always use `uv run` to execute scripts, never `python` or `python3` directly.


Any code changes you make in this repo will be reviewed by Codex, which prompts me to assess which product is more worth the subscription fee.