# Door-Code System Identification Plan

## Purpose

This track replaces the current broad exploratory scope with a focused
discrete active system-identification problem.

The goal is to show that Active Inference message passing is especially useful
when a latent parameter persists across episodes and the agent can choose
actions that trade off task progress against information about that parameter.

The intended paper claim is not that we invent a new generic discrete planner.
The UAI planner already supplies the core message-passing machinery. The new
claim is:

> Active inference message passing supports data-efficient identification of
> persistent combinatorial task structure because it plans over explicit
> dependencies between hidden state, observations, and static parameters.

The environment should be discrete, inspectable, and nontrivial enough that
identification cannot be dismissed as a two-context toy.

## Core Model

Everything starts in the discrete domain:

```text
x_t     in finite states
u_t     in finite actions
y_t     in finite observations
theta   in finite persistent parameter values
```

The generative model is:

```text
theta ~ p(theta)
x_0   ~ p(x_0)
x_{t+1} ~ T(x_{t+1} | x_t, theta, u_t)
y_t     ~ B(y_t | x_t, theta)
```

For the first environment, `theta` is a hidden door-code permutation rather
than a dense transition or observation table. With `K` symbols/doors:

```text
theta in S_K
|Theta| = K!
```

Examples:

```text
K = 3 -> |Theta| = 6
K = 4 -> |Theta| = 24
K = 5 -> |Theta| = 120
```

This gives a discrete but scalable latent parameter without moving immediately
to intractable Dirichlet-count posteriors.

## Observation Channels

Use multiple observation modalities so the state and parameter roles stay
separated.

```text
y_t = (y_pos_t, y_probe_t, y_outcome_t)
```

### Position Channel

```text
B_pos(y_pos | x)
```

`B_pos` is theta-independent and should initially be deterministic identity.
This grounds the hidden state labels and prevents the first paper experiment
from becoming a representation-learning or label-identifiability problem.

### Probe Channel

```text
B_probe(y_probe | x, theta)
```

Probe observations are informative only at dedicated probe states. Each probe
partitions the permutation space into subsets.

For example, with four symbols and four doors:

```text
probe_0 reports whether red maps to A/B/C/D
probe_1 reports whether blue is in {A,B} or {C,D}
probe_2 reports a parity or equivalence class of the permutation
```

The initial version should use deterministic probe emissions. Later versions
can add observation noise.

### Outcome Channel

```text
B_outcome(y_outcome | x, theta)
```

The outcome channel emits neutral away from doors and success/failure at final
door states. It provides task feedback and can also identify theta after a
failed or successful attempt.

Initial outcomes:

```text
neutral
success
failure
```

## Environment Sketch

Minimal topology:

```text
start
hallway
probe stations
door approach states
terminal success/failure states
```

Each episode resets `x` to `start`. The hidden `theta` persists across many
episodes.

The agent must enter the correct final door. Which door is correct depends on
the hidden code. Probe stations reveal partial information about the code.

Expected behavior:

```text
early episodes:
  posterior over theta is broad
  AIF visits probe stations

middle episodes:
  posterior narrows
  AIF chooses only probes that split remaining hypotheses

late episodes:
  posterior is sharp
  AIF skips probes and goes directly to the correct door
```

## Why Not Dirichlet Counts First

Using actual Dirichlet counts as `theta` would be scientifically interesting
but is too large for the first focused experiment.

If the unknown object is a full table:

```text
T ~ Dirichlet(alpha)
x_{t+1} ~ Cat(T[:, x_t, u_t])
```

then exact inference with hidden states requires a posterior over latent
trajectories and sufficient counts:

```text
q(x_{0:T}, count_table)
```

This grows quickly and is exactly why existing approaches use structured
mean-field approximations such as:

```text
q(T) q(x_{0:T})
```

That approximation breaks the dependency structure the AIF planner needs for
epistemic control. The door-code permutation gives us a richer parameter than
a two-context toy while preserving exact discrete inference.

Dirichlet-count learning should remain a later extension or discussion point,
not the first target.

## Planner Representation

The UAI / MinigridMP-AIF-JAX planner already factorizes x and theta. Keep
explicit regions:

```text
x_t
theta
u_t
y_t
```

with factors:

```text
T(x_{t+1} | x_t, theta, u_t)
B(y_t | x_t, theta)
```

The 4D tensor convention encodes this directly: T has shape
(n_states, n_states, n_static, n_actions) and each B channel is either
(n_obs, n_states) when theta-independent or (n_obs, n_states, n_static)
when theta-dependent. The planner consumes the factored form natively
and computes cavity messages between the x and theta regions:

```text
transition region quotient:
  q(x_t, theta, x_{t+1}, u_t) / r(x_{t+1} | x_t, theta, u_t)

observation region quotient:
  q(y_t, x_t, theta) / r(y_t | x_t, theta)
```

Both quotients are implemented in `learningpomdp/planning/bp_core.py`
(`compute_theta_cavities_extended`, `compute_dyn_to_theta_msgs`,
`compute_obs_to_x_msgs`, `compute_obs_to_theta_msgs`) and used by
`AIFPlanner.plan(q_state, q_static, T, B_list, goal, horizon,
theta_mask)`.

There is no separate augmented-state prototype step. Earlier drafts
of this plan described a Level 1 z = (x, theta) collapse, but that
would discard the theta cavity structure the existing planner already
provides. The work for door-code is to wire the existing factored
planner up to the new env and persist q(theta) across episode resets,
not to build augmented-state utilities.

Runtime constraint:

```text
q(u_t)
```

must not become an oracle policy that conditions on the true theta —
the planner returns the action marginal, with theta integrated against
the agent's belief q(theta).

## Baselines

The experiment should include competitive alternatives, not only weak
baselines.

Required baselines:

```text
oracle-theta planner:
  upper bound with true theta known

joint AIF:
  active inference planner with persistent q(x, theta)

pragmatic BP / planning-as-inference:
  same model but without epistemic observation factor

mean-field AIF:
  uses q(x) q(theta), breaking x-theta dependencies

random:
  lower bound
```

RL candidates to wire later:

```text
tabular Q-learning with episode observations
Bayes-adaptive / belief-state Q-learning over q(theta)
PSRL / Thompson sampling over theta
information-gain bonus RL
```

The strongest RL baseline is likely not vanilla Q-learning. A fair comparison
should include at least one belief-state or posterior-sampling method.

## Metrics

Primary metrics:

```text
success rate over episodes
steps-to-success
cumulative regret against oracle theta
entropy H[q(theta)] over episodes
posterior mass on true theta
number and timing of probe visits
episodes to theta identification threshold
```

Useful diagnostics:

```text
probe chosen as a function of posterior
theta posterior after each probe
confusion matrix over theta values
failure/success outcome informativeness
action distribution before and after identification
```

The central qualitative curve should be:

```text
probe usage decreases as posterior confidence increases
```

## Incremental Implementation Plan

### M0: Freeze Old Scope

Stop expanding the continuous, hierarchy, neural, CP, and mountain-car tracks.
Keep them only as reference until the new track is stable.

Deliverable:

```text
this plan file
```

### M1: Environment Generator

Implement a standalone door-code environment with:

```text
finite states
finite actions
persistent theta
position/probe/outcome modalities
deterministic tensors T and B
K configurable, starting with K=3 or K=4
```

Deliverables:

```text
environment tensors
manual rollout tests
tests for theta persistence
tests for probe informativeness
tests for outcome correctness
```

### M2: Single-Episode AIF Wiring

Wire the existing factored AIFPlanner (`learningpomdp/planning/aif_planner.py`)
to the door-code env. No new tensor builders needed — the env already
emits T (n_states, n_states, K!, 2K) and B_list with per-channel theta
masks that the planner consumes natively.

Deliverables:

```text
DoorCodeAgent or scripts/run_door_code.py wiring AIFPlanner +
  bayesian_state_update against DoorCodeEnv
single-episode oracle check (q(theta) collapsed to true theta -> direct door)
single-episode broad-prior check (q(theta) uniform -> agent visits a probe
  before committing)
end-to-end test that walks an episode and checks first-action behavior
  in both regimes
```

Gate:

```text
With uniform q(theta), AIF visits at least one probe before opening any door.
With q(theta) collapsed to the true theta, AIF opens the correct door
  without probing.
```

### M3: Persistent Cross-Episode Loop

Carry `q(theta)` across episodes while resetting `q(x)` to the START
prior. This is the canonical cross-episode identification setup.

Deliverables:

```text
multi-episode runner with persistent q_static across env resets
theta posterior logging (entropy, mass on true theta, full distribution)
probe-visit logging
oracle-theta comparison (success rate, steps-to-success)
```

Gate:

```text
posterior entropy H[q(theta)] drops across episodes
success rate rises across episodes
probe-visit rate per episode falls after identification
```

### M4: Baselines

Implement or port:

```text
pragmatic BP (planning-as-inference; same model, no epistemic obs factor)
mean-field AIF (q(x) q(theta), breaking x-theta dependencies)
PSRL (sample theta ~ q(theta) per episode, plan under that fixed theta)
belief-state tabular Q-learning over (x, q(theta) summary)
```

Gate:

```text
AIF is competitive on cumulative regret and identification speed
  vs PSRL and belief-state Q-learning.
```

### M5: Focused Experiment Suite

Run controlled experiments:

```text
K = 3, 4, 5
deterministic vs noisy probes
single full-reveal probe vs multiple partial probes
short vs long probe detours
fixed theta blocks vs theta resampling blocks
```

Deliverables:

```text
JSON experiment outputs
plot scripts
paper tables
ablation figures
```

## Evaluation Protocol

Every experiment uses a two-level sampling structure:

```text
outer loop (m seeds):
  sample theta_true ~ p(theta)
  initialize agent with prior over theta

  inner loop (n episodes):
    reset x to start, keep q(theta) persistent across resets
    run agent for up to max_steps
    log: success, steps, q(theta), entropy H[q(theta)],
         posterior mass on theta_true, probe visits, action distribution

aggregate across the m outer seeds:
  per-episode index i in [0, n):
    mean and (5%, 95%) quantiles of each metric
```

Why this shape:
- The inner loop captures the central paper claim: identification speed.
  We watch the *trajectory* of metrics across episodes, not just the
  final value.
- The outer loop turns each method's identification curve into a
  distribution rather than a single sample, so we can show robustness
  bounds and avoid lucky-theta artifacts.
- Pairing across seeds (every method runs on the *same* m theta_true
  draws) supports paired hypothesis tests on cumulative regret and
  episodes-to-identification.

Default sizes (subject to wall-clock budget):

```text
K = 3:  m = 50,  n = 30
K = 4:  m = 50,  n = 60
K = 5:  m = 25,  n = 120
```

Primary curves to report (mean +/- 90% CI across outer seeds):

```text
success rate vs episode index
H[q(theta_true)] vs episode index
posterior mass on theta_true vs episode index
probe visits per episode vs episode index
cumulative regret vs episode index (against oracle theta)
```

Headline scalar: episodes-to-identification (first episode at which
posterior mass on theta_true exceeds 0.95), reported as a distribution
over the m seeds.

Implementation note: the outer/inner loop should live in
`scripts/run_door_code.py` (single binary, JSON output) and be
parameterizable by K, n, m, agent type, and seed offset, so multiple
agents can be benchmarked on identical theta seeds for paired
comparison.

## Phase 0 Decision: Upstream Port Gaps

Diff against `MinigridMP-AIF-JAX` (sibling repo) shows we already have
the dense AIF-MP / VBP / BP-core stack. To unblock door-code at K=4-5,
port these upstream utilities now (they exist in
`MinigridMP-AIF-JAX/inference/messages.py`):

```text
compute_log_base_sparse
sparse_reduced
sparse_reduced_weighted
sparse_dyn_to_theta
sparse_dyn_to_theta_weighted
sparse_pair_marginal
sparse_efe_action_prior
```

Reason: |Theta| = K! grows quickly; sparse theta-marginalization keeps
factor messages over (x, theta) tractable as K scales.

Defer until needed:

```text
nuijten_mp.py — compute_efe_action_prior, compute_obs_region_beliefs_original
   (alternative region-quotient helpers; only port if AIFPlanner shows
    a gap on door-code)
convergence.py — VFE traces (only if planner convergence needs debugging)
```

Skip:

```text
loopy_vbp.py, dyn_channel_loopy_bp.py — covered by current vbp/aif planners
precise_info_seeking.py — offline analysis, not planning mechanics
```

## Purge Strategy

Once M1-M3 pass, simplify the repo around the new paper.

Candidates to remove or archive:

```text
continuous state experiments
mountain car hierarchy scripts
neural latent world model track
CP decomposition learner track
legacy broad roadmap files
unused diagnostics from previous pivots
```

Candidates to keep or import:

```text
UAI discrete AIF message-passing code
minimal environment/runner abstractions
observation modality registry
experiment metrics and JSON output helpers
tests that protect discrete tensor conventions
```

The purge has been done (commit a3e5ba3). The continuous, neural-latent,
mountain car / hierarchy, and CP decomposition tracks are gone; T-Maze
remains as the smallest discrete regression env.

