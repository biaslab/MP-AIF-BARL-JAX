---
description: >
  Mathematical reference for gated variational tempering applied to discrete
  POMDPs. Trigger when implementing gating, tempering, gamma updates, posterior
  collapse prevention, or when the user asks about the theory behind the
  learning algorithm. Covers the two pathologies, gate partition, adaptive
  temperature, message passing equations (in 4D tensor convention), convergence
  phases, and identifiability. Source: Gated_POMDP/gating.md.
globs:
  - "**/parameter_learning.py"
  - "**/state_inference.py"
---

# Gated Variational Tempering for POMDP Learning

Mathematical reference adapted from `Gated_POMDP/gating.md` to the 4D tensor
convention used in this repository.

## 1. The Problem: Structure Learning Under Partial Observability

Learning a POMDP means placing Dirichlet priors on the transition tensor T and
the observation tensor B, then performing variational message passing (VMP) to
obtain posteriors over both parameters and latent states simultaneously.

This is a chicken-and-egg problem: accurate state inference requires good T/B
estimates, but learning T/B requires accurate state assignments. VMP must solve
both at once, and two failure modes obstruct this.

## 2. The Two Pathologies

### 2.1 The Uniform Fixed Point

With symmetric Dirichlet priors on T and B and uniform initial belief q(z_0):

1. Forward message is uniform: E_q[T] is identical for every z_t under
   symmetric prior, and uniform belief over z_{t-1} averages these.
2. Backward message is uniform: symmetric Dirichlet on B gives
   E_q[ln B] = psi(theta) - psi(|O|*theta) for every state, regardless
   of which observation was received.
3. Hence q(z_t) is uniform, and Dirichlet updates for T and B receive
   equal increments of 1/|S| from every timestep.

This is a **stable fixed point**. It persists regardless of data volume.

### 2.2 Posterior Collapse

If the uniform symmetry **is** broken (by asymmetric init or informative
prior), a second pathology emerges. Slightly peaked q(z_t) at some state z*
leads to:

```
peaked q(z_t) --> peaked pseudo-count updates to B
              --> sharper backward messages
              --> even more peaked q(z_t)
```

States that lose the initial competition become **dead**: they receive
negligible responsibility, their B columns are never updated, and they cannot
attract future assignments.

### 2.3 The Responsibility as Information Gate

The responsibility r_{k,t} = q(z_t = k) **alone** gates both downstream
pathways:

- **Pathway to B (emission):** Pseudo-count increment for state k is
  proportional to r_{k,t}. When r_{k,t} -> 0, state k stops learning.
- **Pathway to T (transition):** Pairwise marginals q(z_t, z_{t-1}) factor
  through adjacent responsibilities. When r_{k,t} -> {0,1}, T collapses.

There is no separate precision variable. The responsibility *is* the gate.


## 3. The Gated Tempering Solution

### 3.1 Gate Partition

| Region              | Variables             | Role                                 |
|---------------------|-----------------------|--------------------------------------|
| Interior (in gate)  | y_{1:T}, B            | Observations and emission parameters |
| Boundary            | z_{1:T}               | Latent states; messages are tempered |
| Exterior (no gate)  | T (transition)        | Receives flexible responsibilities   |
| Tempering variable  | gamma ~ Gamma(alpha, beta) | Controls emission influence on z |

### 3.2 Gate Placement Principle

The gate is placed at the **emission-z interface** because the emission
likelihood drives premature commitment. The transition messages provide the
**alternative symmetry-breaking signal** and must remain ungated.

### 3.3 The Adaptive Temperature

```
q(gamma) = Gamma(alpha, beta + F_x)

gamma_bar = alpha / (beta + F_x)
```

where F_x is the Bethe free energy of the interior subgraph (emission fit).

- F_x large (poor fit) -> gamma_bar small -> soft boundaries -> flexible z
- F_x small (good fit) -> gamma_bar large -> responsibilities commit
- gamma_bar = 1 -> standard VMP recovered exactly

This is not a hand-tuned annealing schedule. It arises from variational
minimisation over q(gamma).

**Per-frame scaling for batch inference:** F_x scales as O(T) for T frames.
To keep gamma_bar stable per-frame:

```
alpha_scaled = alpha * T
beta_scaled = beta * T
gamma_bar = alpha_scaled / (beta_scaled + F) ~ alpha / (beta + F/T)
```


## 4. Message Passing Equations (4D Convention)

This section adapts the Julia 2D equations to the 4D tensors used in this repo.

**Notation:**
- `B: (n_channels, n_obs_types, n_states, n_static)` — emission tensor
- `B_counts: (n_channels, n_obs_types, n_states, n_static)` — Dirichlet concentrations
- `obs_c: (n_obs_types,)` — one-hot observation for channel c
- `r_k = q(z_t = k)` — responsibility (state belief)
- `q_theta: (n_static,)` — belief over static configuration (theta)

### 4.1 Per-Component Energy

The energy is summed over observation channels.

**Fixed B:**

```
E_{k,theta,t} = -SUM_c SUM_m obs_c[m] * log B[c, m, k, theta]
```

**Learned B** (Dirichlet posterior with concentration alpha[c,m,k,theta]):

```
E_{k,theta,t} = SUM_c SUM_m obs_c[m] * (psi(SUM_j alpha[c,j,k,theta]) - psi(alpha[c,m,k,theta]))
```

where psi is the digamma function. When B is uncertain (alpha ~ 1), all
E_{k,theta,t} are approximately equal, compressing the softmax and preventing
premature commitment.

**Note:** The Julia code has no theta dimension (flat POMDP, K x M matrices).
The 4D generalisation adds the theta and channel dimensions. The energy is
computed per (k, theta) pair, then marginalised over theta for the state
belief update.

### 4.2 Boundary Message to z (Tempered)

The tempered emission evidence for state k, marginalised over theta:

```
log_lik[k] = SUM_theta q_theta[theta] * (-gamma_bar * E_{k,theta,t})
mu(z_t = k) proportional to exp(log_lik[k])
```

Effect of tempering:
- gamma_bar < 1: energy differences compressed -> flat responsibilities
- gamma_bar > 1: amplified -> sharp responsibilities
- gamma_bar = 1: standard VMP

### 4.3 Pseudo-Count Update for B (Inside Gate)

Per channel c, the Dirichlet concentration increment is:

```
alpha_increment[c, m, k, theta] = gamma_bar * r_{k,t} * obs_c[m] * q_theta[theta]
```

where r_{k,t} is the responsibility from the current iteration.

**The gamma_bar factor:** Both z and B are boundary edges of the per-factor
gate. Both outgoing messages are raised to gamma_bar. The pseudo-count
increment is therefore scaled by gamma_bar.

### 4.4 T Update (Ungated)

Standard transition count accumulation, NOT scaled by gamma_bar:

```
T_increment[s', s, theta, a] = r_{s',t} * r_{s,t-1} * q_theta[theta] * action[a]
```

The transition chain is exterior to the gate and receives flexible
responsibilities. This is the key asymmetry that makes gating work.

### 4.5 Responsibilities

The marginal responsibility combines tempered emission evidence with the
HMM forward-backward messages:

```
r_{k,t} = [mu_fwd(z_t=k) * exp(-gamma_bar * E_k) * mu_bwd(z_t=k)]
         / [SUM_l mu_fwd(z_t=l) * exp(-gamma_bar * E_l) * mu_bwd(z_t=l)]
```

where E_k is the theta-marginalised energy. The forward-backward messages
are standard (ungated).

### 4.6 Average Energy (Untempered)

The average energy feeds into the Bethe free energy F_x used by the
tempering update. It is **not** scaled by gamma_bar:

```
U_t = SUM_k r_{k,t} * SUM_theta q_theta[theta] * E_{k,theta,t}
F_x = SUM_t U_t   (+ KL terms from emission posteriors, if learned)
```

### 4.7 Tempering Update

```
gamma_bar = alpha / (beta + F_x)
```

Or with per-frame scaling: `gamma_bar = alpha_scaled / (beta_scaled + F_x)`.


## 5. Iteration Summary

Initialise r_{k,t} = 1/K, gamma_bar = alpha/beta, B_counts = B_prior.

Repeat for N_inner iterations:

1. **Emission energy:** compute E_{k,theta,t} for all k, theta, t.
2. **Boundary message to z:** mu(z=k) proportional to exp(-gamma_bar * E_k).
3. **HMM forward-backward:** compute mu_fwd, mu_bwd (ungated, standard).
4. **Responsibilities:** combine tempered evidence with HMM messages.
5. **B count update:** alpha_increment scaled by gamma_bar (if B learned).
6. **T count update:** standard pairwise marginals (ungated).
7. **Average energy:** compute U_t (untempered).
8. **Gate free energy:** accumulate F_x.
9. **Tempering update:** gamma_bar = alpha / (beta + F_x).


## 6. Three Convergence Phases

1. **Soft phase** (early): F_x large -> gamma_bar < 1 -> flat
   responsibilities -> A and B receive balanced counts and begin learning.

2. **Transition** (middle): F_x decreases -> gamma_bar rises through 1 ->
   responsibilities begin differentiating, guided by both improving emission
   evidence and temporal structure learned by A.

3. **Amplification** (convergence): F_x stabilises -> gamma_bar ~ 4-5 ->
   final responsibilities sharper than standard VMP. The gate amplifies
   emission evidence because the learned parameters are now trustworthy.

Standard VMP applies full emission evidence from iteration 1, commits at
iteration ~2 with uncertain B, and is stuck. Gated VMP defers commitment
until parameters warrant it.


## 7. What Gating Does and Does Not Solve

| Problem                 | Helps? | Mechanism / Alternative                    |
|-------------------------|--------|--------------------------------------------|
| Uniform fixed point     | No     | Requires asymmetric init or structured prior |
| Posterior collapse       | Yes    | Softens emission boundary, keeps r flexible |
| Label switching (S_K)   | No     | Post-hoc permutation alignment (Hungarian)  |
| Transition learning      | Yes    | Flexible z -> balanced pairwise -> A learns |


## 8. Breaking the Uniform Fixed Point

Must be done external to the gate:

- **Asymmetric B prior:** Give each state a preferred observation.
  `B_prior[c, preferred_obs, k, theta] += delta` where delta > 0.
  Washed out by data but sufficient to escape the fixed point.

- **Sticky T prior:** Higher self-transition probability.
  `T_prior[k, k, theta, a] = concentration * (1 - 1/dwell_time)`.

- **Random perturbation:** B_prior[c,m,k,theta] = 1 + epsilon with
  epsilon ~ Uniform(0, 0.3). Simpler but less principled.


## 9. Hyperparameter Guidance

| Setting            | alpha  | beta  | gamma_bar behaviour           |
|--------------------|--------|-------|-------------------------------|
| Default gating     | 5.0    | 1.0   | Adaptive, typically 0.3 -> 4  |
| Standard VMP       | 1e10   | 1e10  | gamma_bar -> 1 (no tempering) |
| Aggressive gating  | 2.0    | 1.0   | Stronger early softening      |
| Conservative       | 10.0   | 1.0   | Less softening, faster commit |

Never hardcode gamma = 1 in node logic. Always use alpha = beta = 1e10 for
standard VMP emulation.

The K=3 exception in experiments suggests alpha=5 may be suboptimal for larger
state spaces. Sensitivity analysis shows benefit is robust to (alpha, beta)
choice but magnitude varies.
