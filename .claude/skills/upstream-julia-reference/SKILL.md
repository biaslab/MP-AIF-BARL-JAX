---
description: >
  Rosetta stone for reading the upstream Gated_POMDP Julia/RxInfer codebase.
  Trigger when the user references Julia source files, asks how something is
  done in the RxInfer version, or when cross-referencing the upstream
  implementation to verify a translation. Maps Julia patterns to Python/JAX
  equivalents and documents key structural differences.
---

# Upstream Julia Reference (Gated_POMDP)

Guide for reading the Gated_POMDP Julia/RxInfer code when cross-referencing
against this Python/JAX codebase.


## 1. Repository Location and File Map

```
/Users/wnuijten/Documents/biaslab/Gated_POMDP/
  gating.md                            -- Full mathematical reference (675 lines)
  manuscript_material/
    pomdp_emission_derivations.tex     -- Formal derivations
  src/gating/
    gating.jl                          -- Entry point (include guard)
    nodes/
      gate_tempering.jl                -- TemperingGate node + GateMeta + register_v4
      gated_emission.jl                -- GatedEmission node + @average_energy
      gate_internal.jl                 -- @rule GatedEmission(:B, ...) — message to B
      gate_boundary.jl                 -- @rule GatedEmission(:z, ...) — message to z
    models/
      pomdp_gated.jl                   -- @model definitions + run_* drivers
  src/experiments/
    common.jl                          -- Data generation, metrics, paired statistics
    exp_main_learn_ab.jl               -- Canonical: learn A + B, gated vs standard
    exp_ablation_fixed_b.jl            -- Ablation: fixed B, learn A only
    exp_sensitivity_alpha_beta.jl      -- (alpha, beta) hyperparameter sweep
    exp_trace_z.jl                     -- z trajectory visualisation
  test/nodes/
    gate_tempering_tests.jl            -- gamma formula, history, clamping
    gate_boundary_tests.jl             -- boundary msg to z, softmax, Dirichlet energy
    gate_internal_tests.jl             -- gamma cancellation in B msg
```


## 2. Equation-to-File Mapping

| Equation / Quantity                | Julia File              | JAX Equivalent                          |
|------------------------------------|-------------------------|-----------------------------------------|
| E_{k,t} (learned B, digamma)      | `gate_boundary.jl` `_discrete_energy()`      | digamma-based energy in batch loop      |
| E_{k,t} (fixed B, -log)           | `gate_boundary.jl` `_discrete_energy_fixed()`| -log(B) energy in batch loop            |
| mu_{gate->z} (tempered boundary)  | `gate_boundary.jl` `@rule :z`                | softmax(-gamma * E) in responsibilities |
| nu_{f->B} (pseudo-counts to B)    | `gate_internal.jl` `@rule :B`                | gamma-scaled B count increment          |
| U[f_E] (average energy)           | `gated_emission.jl` `@average_energy`        | untempered sum_k r_k * E_k              |
| gamma_bar = alpha/(beta+F_x)      | `gate_tempering.jl` `@rule :gamma`           | gamma computation in batch loop         |


## 3. Naming Translation Table

| Julia (Gated_POMDP)     | Python (LearningPOMDP)     | Meaning                           |
|--------------------------|----------------------------|-----------------------------------|
| `A`                      | `T` or `T_counts`          | Transition matrix/counts          |
| `B`                      | `B` or `B_counts`          | Emission/observation matrix/counts|
| `z`                      | `q_state`                  | Latent state beliefs              |
| `K`                      | `n_states`                 | Number of hidden states           |
| `M`                      | `n_obs_types`              | Number of observation types       |
| `alpha` (Dirichlet)      | `T_counts` / `B_counts`    | Dirichlet concentrations          |
| `gamma` / `gamma_bar`    | `gamma_bar`                | Tempering parameter               |
| `r` / `r_k`              | `q_state` / responsibilities | State posterior probabilities    |
| `gpa`, `gpb`             | `alpha_scaled`, `beta_scaled`| Scaled gate prior params         |
| `n_iter`                 | `n_inner`                  | VMP / batch iterations            |
| `init_z`                 | `q_state` (initial)        | Initial state belief              |
| `A_prior`                | `T_prior`                  | Transition Dirichlet prior        |
| `B_prior`                | `B_prior`                  | Emission Dirichlet prior          |
| `y_obs`                  | trajectory observations    | Observation sequence              |


## 4. Key RxInfer Patterns (for reading, not implementing)

### `@model function ...` — Generative model specification
```julia
@model function gated_pomdp_ab(y, gpa, gpb)
    gamma ~ TemperingGate(gpa, gpb)   # factor node
    A ~ DirichletCollection(prior)     # parameter with prior
    B ~ DirichletCollection(prior)
    z[1] ~ Categorical(init_z)
    for t = 2:T
        z[t] ~ DiscreteTransition(z[t-1], A)
        y[t] ~ GatedEmission(z[t], B) where {meta = emission_meta}
    end
end
```
This declares a factor graph. `~` creates a stochastic edge. `where {meta = ...}`
attaches metadata to a factor node. The graph is built once, then VMP iterates.

### `@rule NodeType(:edge, Marginalisation) (q_x::Dist, ...) = begin ... end`
Defines a message computation. The function receives incoming marginals
(`q_x`, `q_y`, ...) and metadata, and returns an outgoing message (a
distribution). This is where the math lives.

### `@average_energy NodeType (q_x::Dist, ...) = begin ... end`
Defines the Bethe free energy contribution of a factor node. Called by
RxInfer's score infrastructure. For GatedEmission, this is the untempered
`sum_k r_k * E_k`. For TemperingGate, this returns 0.0 (structural only).

### `DirichletCollection(alpha)` — K x M matrix of Dirichlet concentrations
A product of independent Dirichlet distributions, one per row. Equivalent
to `B_counts` in the Python code, but 2D (K x M) rather than 4D.

### `GateMeta` — Mutable metadata carrying gamma state
```julia
mutable struct GateMeta
    gamma::Float64
    current_free_energy::Any    # Ref to live BFE subscription
    gamma_history::Vector{Float64}
end
```
Updated in-place by the `@rule TemperingGate(:gamma, ...)`. This mutable
state is the main difference from the Python frozen-dataclass pattern.

### `register_v4(meta, subscription)` — BFE subscription setup
Returns an `after_model_creation` callback that subscribes to RxInfer's
live Bethe Free Energy stream. Each VMP iteration pushes a new F_x value
into `meta.current_free_energy[]`, which the tempering rule reads.

In the Python batch version, this is replaced by explicit F_x computation
in the inner loop.

### `@constraints function ...` — Mean-field factorisation
```julia
@constraints function pomdp_ab_constraints()
    q(z, A, B) = q(z)q(A)q(B)
end
```
Declares the mean-field factorisation. In the Python code, this is implicit
in how beliefs are maintained as separate arrays.

### `@initialization begin ... end` — Starting marginals
```julia
init = @initialization begin
    q(z) = Categorical(init_z)
    q(A) = DirichletCollection(A_prior)
    q(B) = DirichletCollection(B_prior)
end
```
Sets the starting point for VMP iteration. Python equivalent: the
`initial_beliefs()` method of `ParameterLearner`.


## 5. Structural Differences

| Aspect                | Julia / RxInfer                           | Python / JAX                              |
|-----------------------|-------------------------------------------|-------------------------------------------|
| Inference engine      | Message passing on factor graph           | Explicit predict-update loop              |
| State update          | VMP messages (fwd/bwd/emission)           | Bayesian filtering + batch smoothing      |
| Parameter update      | Messages to parameter nodes               | Einsum count accumulation                 |
| Gamma update          | Live BFE subscription + @rule             | Explicit F_x computation in inner loop    |
| Tensor convention     | 2D: A is K x K, B is K x M               | 4D: T is (s',s,theta,a), B is (c,o,s,theta) |
| Theta variable        | Not present (flat POMDP)                  | Explicit n_static dimension               |
| Observation channels  | Single observation y (integer index)      | Multi-channel obs vector with padding     |
| Mutability            | GateMeta is mutable struct                | Frozen dataclass + replace()              |
| Iteration control     | `infer(iterations=40)` handles VMP loop   | Explicit for-loop in DirichletLearner     |
| Standard VMP          | alpha=beta=1e10 passed to same model      | alpha=beta=1e10 passed to same learner    |


## 6. Reading the Julia Tests

Test files use `@testitem` (a shim for `@testset`). Key tests to cross-reference:

- **`gate_tempering_tests.jl`**: Verifies gamma formula. alpha=2, beta=1,
  F=0 -> gamma=2. Standard VMP limit: 1e10 -> gamma~1. History accumulation.

- **`gate_boundary_tests.jl`**: Boundary message matches softmax formula.
  Tests both fixed B (log-based) and learned B (digamma-based). Verifies
  gamma flattens (gamma<1) and sharpens (gamma>1).

- **`gate_internal_tests.jl`**: **Critical test:** gamma cancellation in B
  message. Runs with gamma in {0.1, 1.0, 10.0} and verifies the B message
  is identical. This tests that the B posterior is independent of gamma
  (the scaling cancels in the Dirichlet update).

  Note: In the batch counting approach, gamma does NOT cancel — it appears
  as an explicit scaling factor. The cancellation happens in the
  message-passing formulation because it applies to both the message
  numerator and denominator. The batch approach must track the scaling.
