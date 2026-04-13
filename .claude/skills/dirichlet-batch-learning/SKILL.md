---
description: >
  Implementation guide for Dirichlet-Categorical batch parameter learning with
  gated tempering in JAX. Trigger when implementing DirichletLearner,
  ParameterLearner.update(), batch count accumulation, get_expected_T/B,
  gamma_bar computation, or when refactoring parameter_learning.py from
  per-step to batch. Covers the concrete batch update loop, how gating
  modifies the existing count accumulation, tensor shapes, numerical
  stability, and testing strategy.
globs:
  - "**/parameter_learning.py"
  - "**/state_inference.py"
  - "**/runner.py"
---

# Dirichlet Batch Learning with Gating -- Implementation Guide

Connects the gated variational tempering math (see `gated-variational-tempering`
skill) to concrete JAX implementation in this repository.

## 1. Current State of parameter_learning.py

The file provides:

- `ParameterLearner` protocol with `initial_beliefs()`, `update()`,
  `expected_T()`, `expected_B()`.
- `FixedLearner` stub returning constant T/B.
- `DirichletParameters` frozen dataclass with `T_counts` and `B_counts`.
- `update_parameters()` — per-step soft count accumulation (ungated).
- `get_expected_T()` / `get_expected_B()` — normalise counts to probabilities.
- `create_initial_parameters()` — symmetric Dirichlet priors.

### What changes for batch + gating (M6)

- `update_parameters()` becomes an **inner loop** inside `DirichletLearner.update()`:
  iterate forward pass -> responsibilities -> count accumulation -> gamma update.
- B count increments are scaled by `gamma_bar`.
- T count increments remain ungated.
- `DirichletLearner` stores gating hyperparameters (alpha, beta).

### What stays the same

- `DirichletParameters` dataclass (T_counts, B_counts).
- `get_expected_T()` and `get_expected_B()` (just normalise).
- The einsum patterns for count accumulation.
- The per-channel observation handling with padding.


## 2. The Batch Update Loop

Given a trajectory of (obs, action, q_state, q_theta) tuples and current
DirichletParameters, one call to `DirichletLearner.update()` runs:

```
Inputs:
  - trajectory: list of (obs_t, action_t) for t = 1..T
  - current beliefs: DirichletParameters (T_counts, B_counts)
  - gating params: alpha, beta

Initialise:
  gamma_bar = alpha / beta
  E_T = get_expected_T(beliefs)   # (s', s, theta, a)
  E_B = get_expected_B(beliefs)   # (c, o, s, theta)

For iter = 1 to N_inner:

  1. FORWARD PASS: Run Bayesian filtering over trajectory using E_T, E_B
     to get per-step posteriors q(z_t) and forward messages.

  2. BACKWARD PASS (optional for smoothing): Run backward messages to get
     smoothed responsibilities r_{k,t}.

  3. EMISSION ENERGY: For each timestep t, compute E_{k,theta,t}:
     - Fixed B:  E[k,theta] = -SUM_c SUM_m obs_c[m] * log(E_B[c,m,k,theta])
     - Learned B: E[k,theta] = SUM_c SUM_m obs_c[m] * (digamma(SUM_j B_counts[c,j,k,theta]) - digamma(B_counts[c,m,k,theta]))

  4. AVERAGE ENERGY (untempered):
     F_x = SUM_t SUM_k r_{k,t} * SUM_theta q_theta[theta] * E_{k,theta,t}

  5. GAMMA UPDATE:
     T = len(trajectory)
     gamma_bar = (alpha * T) / (beta * T + F_x)

  6. T COUNT ACCUMULATION (ungated):
     For consecutive pairs (t, t+1):
       T_increment[s',s,theta,a] += r_{s',t+1} * r_{s,t} * q_theta[theta] * action[a]
     T_counts = T_prior + SUM over trajectory of T_increment

  7. B COUNT ACCUMULATION (gated):
     For each timestep t:
       B_increment[c,m,k,theta] += gamma_bar * r_{k,t} * obs_c[m] * q_theta[theta]
     B_counts = B_prior + SUM over trajectory of B_increment

  8. UPDATE EXPECTED T, B:
     E_T = get_expected_T(new_beliefs)
     E_B = get_expected_B(new_beliefs)

Return: DirichletParameters(T_counts, B_counts)
```

### Key points

- **gamma_bar scales B counts, NOT T counts.** This is the fundamental
  asymmetry. T is exterior to the gate; B is interior.

- **Per-frame scaling:** alpha and beta are multiplied by T (trajectory
  length) before the gamma computation. This keeps gamma_bar stable across
  different sequence lengths. See `gate_tempering.jl` lines 17-23.

- **N_inner iterations:** The Julia code uses n_iter=40 VMP iterations.
  For batch mode, 5-15 inner iterations is typical. Start with 10.

- **Responsibilities from filtering vs smoothing:** Forward-only filtering
  gives q(z_t | y_{1:t}). Forward-backward smoothing gives q(z_t | y_{1:T}).
  Smoothed responsibilities are better for batch learning. The current
  `state_inference.py` does forward-only; smoothing is needed for M6.


## 3. The Gamma Cancellation Property

In the Julia code's message-passing formulation, gamma_bar appears in the
message to B but **cancels** in the posterior update:

```
nu_{f->B}(B) proportional to B_{k,y}^{gamma_bar * r_k}
```

The product of T such messages gives B_{k,y}^{gamma_bar * SUM_t r_{k,t}}.
Combined with the prior Dir(alpha_prior), the posterior is
Dir(alpha_prior + gamma_bar * SUM_t r_{k,t} * delta(m, y_t)).

In the batch counting approach used here, this translates to explicitly
scaling the count increment by gamma_bar:

```python
B_increment[c, m, k, theta] += gamma_bar * r_k * obs_c[m] * q_theta[theta]
```

This is mathematically equivalent to the message-passing formulation.


## 4. Tensor Shapes and Einsum Patterns

### Core tensors

```
T_counts: (n_states_new, n_states_old, n_static, n_actions)
B_counts: (n_channels, n_obs_types, n_states, n_static)
E_T:      (n_states_new, n_states_old, n_static, n_actions)  = normalised T_counts
E_B:      (n_channels, n_obs_types, n_states, n_static)      = normalised B_counts
```

### Per-step quantities

```
r:            (n_states,)       — responsibility (state posterior)
q_theta:      (n_static,)       — theta belief
obs_c:        (n_obs_types_c,)  — one-hot obs for channel c (may need padding)
action:       (n_actions,)      — one-hot action
E_energy:     (n_states, n_static) — emission energy per (k, theta)
```

### Einsum patterns

```python
# T count increment (ungated)
T_inc = jnp.einsum("i,j,k,l->ijkl", r_new, r_old, q_theta, action)

# B count increment per channel (gated)
B_inc_c = gamma_bar * jnp.einsum("o,s,t->ost", obs_c, r, q_theta)

# Emission energy (fixed B, per channel)
log_B_c = jnp.log(jnp.clip(E_B[c], 1e-12))     # (n_obs, n_states, n_static)
E_c = -jnp.einsum("o,osk->sk", obs_c, log_B_c)  # (n_states, n_static)

# Emission energy (learned B, per channel) — uses digamma on B_counts
psi_sum = digamma(B_counts[c].sum(axis=0))        # (n_states, n_static)
psi_obs = jnp.einsum("o,osk->sk", obs_c, digamma(B_counts[c]))
E_c = psi_sum - psi_obs                           # (n_states, n_static)

# Total energy over channels
E_total = sum(E_c for each channel c)             # (n_states, n_static)

# Marginalise energy over theta for state update
E_marginal = jnp.einsum("sk,k->s", E_total, q_theta)  # (n_states,)

# Tempered state log-likelihood
log_lik = -gamma_bar * E_marginal                 # (n_states,)
```


## 5. Normalisation Axes

```python
# E[T]: normalise over axis 0 (n_states_new)
E_T = T_counts / jnp.clip(T_counts.sum(axis=0, keepdims=True), 1e-12)

# E[B]: normalise over axis 1 (n_obs_types)
E_B = B_counts / jnp.clip(B_counts.sum(axis=1, keepdims=True), 1e-12)
```


## 6. Numerical Stability

- **Log-space softmax for responsibilities:** Always subtract max before exp.
  `jax.nn.log_softmax` handles this.

- **Digamma for learned B energy:** Use `jax.scipy.special.digamma`.
  At small concentrations (alpha ~ 1), digamma(1) ~ -0.577. The difference
  psi(sum) - psi(alpha_{k,y}) is well-behaved.

- **Clip normalizers:** `jnp.clip(normalizer, 1e-12, None)` prevents
  division by zero.

- **Clip F_x:** Clamp negative F_x to 0 (as in `gate_tempering.jl` line 70).
  Negative Bethe free energy can occur with mean-field approximations.

- **Log B for fixed emission:** `jnp.log(jnp.clip(B, 1e-12, None))`.


## 7. Standard VMP Emulation

To recover standard (ungated) VMP, set alpha = 1e10, beta = 1e10:

```
gamma_bar = 1e10 * T / (1e10 * T + F_x) -> 1.0
```

Never hardcode gamma_bar = 1 in the learner. Always pass alpha/beta and let
the formula produce it. This makes ablation studies trivial: gated vs standard
is just a hyperparameter change.


## 8. DirichletLearner Sketch

```python
@dataclass(frozen=True)
class DirichletBeliefs:
    T_counts: jnp.ndarray   # (s', s, theta, a)
    B_counts: jnp.ndarray   # (c, o, s, theta)

class DirichletLearner(ParameterLearner[DirichletBeliefs]):
    def __init__(self, T_prior, B_prior, alpha=5.0, beta=1.0, n_inner=10):
        ...

    def initial_beliefs(self) -> DirichletBeliefs:
        return DirichletBeliefs(T_counts=self.T_prior, B_counts=self.B_prior)

    def update(self, beliefs, trajectories) -> DirichletBeliefs:
        # Batch update loop from section 2 above
        ...

    def expected_T(self, beliefs) -> jnp.ndarray:
        return beliefs.T_counts / beliefs.T_counts.sum(axis=0, keepdims=True).clip(1e-12)

    def expected_B(self, beliefs) -> jnp.ndarray:
        return beliefs.B_counts / beliefs.B_counts.sum(axis=1, keepdims=True).clip(1e-12)
```


## 9. Testing Strategy

### Count accumulation
- Manual 2-step trajectory with known obs/actions/beliefs.
- Verify T_increment and B_increment match hand-computed values.
- Verify gamma_bar scaling appears in B but not T.

### Normalisation
- `expected_T(beliefs).sum(axis=0)` == 1 everywhere.
- `expected_B(beliefs).sum(axis=1)` == 1 everywhere.

### KL convergence
- Generate data from a known POMDP (known T, B).
- Run DirichletLearner for many episodes.
- Verify KL(learned || true) decreases monotonically.

### Gating off
- With alpha=1e10, beta=1e10, DirichletLearner results should match
  an ungated baseline (within numerical tolerance).

### Batch equals sequential
- N steps accumulated as one batch should give same counts as N
  individual per-step updates (modulo gamma_bar effect on B).

### Gamma trajectory
- Verify gamma_bar starts low, rises through 1, stabilises at ~4-5.
- Plot gamma_history across inner iterations.
