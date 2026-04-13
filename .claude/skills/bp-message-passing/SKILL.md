---
description: >
  Core discrete message-passing primitives and method family for BP-based
  planning in JAX. Trigger when implementing any planner (loopy BP, VBP,
  AIF-MP), writing forward/backward passes, building factor graph kernels,
  or working with sparse/dense transition tensors. Covers the full method
  taxonomy, core primitives from messages.py, kernel modification rules,
  and the implementation pipeline. Source: MinigridMP-AIF-JAX.
globs:
  - "**/planning/*.py"
  - "**/planner*.py"
---

# Discrete Message Passing — Core Primitives and Method Family

Implementation protocol for discrete factor graph inference using JAX. All
computation is in **log-space**. Source: MinigridMP-AIF-JAX `message-passing`
skill and `inference/messages.py`.

Upstream repo: `/Users/wnuijten/Documents/biaslab/MinigridMP-AIF-JAX/`


## 1. Method Family

The codebase implements a family of planning algorithms that progressively add
entropy corrections to standard Bethe BP. Each method modifies factor kernels
via channel variables.

Reference: paper Table 1 for taxonomy, Appendices D and E for derivations.

| Method | Upstream module | Channels | Obs kernel | Dyn kernel | theta |
|---|---|---|---|---|---|
| Loopy BP | `loopy_bp.py` | None | N/A | p(x\|x',theta,u) | Inferred (cavity) |
| Loopy VBP | `loopy_vbp.py` | None | N/A | p (max over u) | Inferred (cavity) |
| Region-extended | `region_extended_loopy_bp.py` | r_{x\|xu}, r_{y\|xtheta}, r_{y\|x} | p * r^2 / r_marg | p / r_{x\|xu} | Prior |
| VBP-channel | `vbp_channel.py` | r_{u\|x} | Standard p | p * r_{u\|x} | Inferred (cavity) |
| AIF-MP | `active_inference.py` | All 4 channels | p * r^2 / r_marg | p * r_{u\|x} / r_{x\|xu} | Prior |

**For LearningPOMDP (M7):** Start with VBP-channel (simplest useful planner)
or AIF-MP (most complete). Both implement the `Planner` protocol via
`plan(q_state, q_static, T, B, goal, horizon) -> action_dist`.


## 2. Core Primitives (from `inference/messages.py`)

### Constants

```python
LOG_ZERO = -1e12      # Sentinel for log(0)
EPSILON = 1e-10       # Small constant for normalization
```

### Utilities

| Function | Purpose |
|---|---|
| `safe_log(x)` | Maps 0 -> LOG_ZERO, avoids -inf |
| `safe_log_div(log_num, log_den)` | log(num/den), handles 0/0 -> LOG_ZERO |

### Dense tensor messages

| Function | Signature | Use |
|---|---|---|
| `forward_message_2d` | `(n_out, n_in), (n_in,) -> (n_out,)` | 2D forward |
| `forward_message_3d` | `(n_out, n_in1, n_in2), (n_in1,), (n_in2,) -> (n_out,)` | 3D forward |
| `forward_message_4d` | `(n_out, n_in1, n_in2, n_in3), ... -> (n_out,)` | 4D forward |
| `backward_message_2d` | `(n_obs, n_state), (n_obs,) -> (n_state,)` | Clamped obs backward |
| `backward_message_3d` | `(n_obs, n_state, n_other), ... -> (n_state,)` | 3D obs backward |
| `combine_messages(list)` | list of `(n,)` prob -> `(n,)` prob | Normalized product (prob space) |
| `combine_messages_log(list)` | list of `(n,)` log -> `(n,)` prob | Normalized product (log space) |
| `marginalize_static(log_T, log_q)` | `(S,S,theta,A), (theta,) -> (S,S,A)` | theta marginalization |

### Sparse transition operations

For large state spaces, transitions stored as `T_idx: (S, A, theta) int32`
where `T_idx[x_old, action, theta] = x_new` (deterministic per config).

| Function | Purpose |
|---|---|
| `compute_log_base_sparse(T_idx, log_weights, n_states)` | theta-marginalized base `(S, S, A)` |
| `sparse_reduced(T_idx, log_cavity, n_states)` | Per-timestep reduced `(T, S_new, S_old, A)` |
| `sparse_pair_marginal(T_idx, ...)` | Pair marginal q(x_old, u) for channel update |

### Shared higher-level functions (from `region_extended_loopy_bp.py`)

| Function | Purpose |
|---|---|
| `forward_pass(log_reduced, log_q0, log_action, log_obs_to_x, T)` | Forward with obs injection + optional damping |
| `backward_pass(log_reduced, log_fwd, log_goal, log_action, log_obs_to_x, T)` | Backward + action marginals + optional damping |
| `compute_theta_cavities_extended(prior, dyn_to_theta, obs_to_theta)` | Per-timestep theta cavity beliefs |
| `compute_dyn_region_beliefs(log_kernels, fwd, bwd, obs_to_x, cavity, action)` | `(T, x_old, x_new, theta, u)` unnormalized |
| `compute_dyn_channels(log_region)` | r(x_new \| x_old, u) from region beliefs |
| `compute_obs_channels(log_region)` | r(y\|x,theta) from obs region beliefs |
| `damp_log_channel(old, new, damping, cond_axis)` | Geometric damping in log-space |


## 3. Kernel Modification Rules

When implementing a channel-based method, replace the original factor with
its modified kernel. All in log-space:

### Observation kernel (AIF-MP, region-extended)

```python
log_obs_kernels = log_B + log_obs_ch + safe_log_div(log_obs_ch, log_marg_obs_ch[..., None])
# = log(B * r_{y|xtheta}^2 / r_{y|x})
```

### Dynamics kernel — VBP (action channel in NUMERATOR)

```python
log_dyn_kernels = log_T_kernel[None] + log_r_ux[:, :, None, None, :]
# = log(T * r_{u|x})
```

### Dynamics kernel — Dyn-channel (predictive channel in DENOMINATOR)

```python
log_dyn_kernels = safe_log_div(log_T_kernel[None], log_dyn_channels[:, :, :, None, :])
# = log(T / r_{x|xu})
```

### Combined AIF dynamics kernel

```python
base_4d = log_base[None] + neg_dyn_ch + log_r_ux[:, :, None, :]
# = log(T_marg * r_{u|x} / r_{x|xu})
```


## 4. Implementation Pipeline

### Phase 1: Setup
- Log all inputs: `safe_log(T)`, `safe_log(B)`, `safe_log(goal)`
- Transpose T to `(x_old, x_new, theta, u)` convention if needed
- Initialize channels to uniform (log 1/K), messages to zeros

### Phase 2: Iteration loop (`jax.lax.fori_loop`)
1. **Theta cavities** (if theta-inferred): prefix-sum exclusion
2. **Compute kernels**: Apply channel modifications to original factors
3. **Reduce**: Marginalize theta from dyn kernels -> `(T, x_new, x_old, u)`
4. **Local messages**: obs->x, pref->x (if applicable)
5. **Forward pass**: Propagate state beliefs forward
6. **Backward pass**: Propagate goal backward + compute action marginals
7. **Theta messages** (if theta-inferred): dyn->theta, obs->theta
8. **Region beliefs**: Factor beliefs from kernels * variable-to-factor messages
9. **Channel updates**: Conditionals from region beliefs, with damping

### Phase 3: Output
- Action distribution from `q_u[0]` (first timestep)
- Channels for warm-starting or diagnostics


## 5. Numerical Guardrails

- **Log-space throughout**: All messages, beliefs, channels stored as
  log-probabilities. Convert to prob only at final output via softmax.
- **LOG_ZERO = -1e12**: Sentinel for structural zeros.
  Check `> LOG_ZERO / 2` before division.
- **safe_log_div**: Handles 0/0 gracefully (returns LOG_ZERO).
- **Channel normalization**: After geometric damping, renormalize to maintain
  valid conditionals. `damp_log_channel` does this automatically.
- **JIT compilation**: All planning functions use `@jax.jit` with
  `static_argnums` for horizon and n_iterations. Use `jax.lax.fori_loop`
  inside JIT, not Python loops.


## 6. Integration with LearningPOMDP Planner Protocol

The `Planner` protocol in `planning/base.py`:

```python
class Planner(Protocol):
    def plan(self, q_state, q_static, T, B, goal, horizon) -> jnp.ndarray:
        """Return (n_actions,) action distribution."""
```

A BP-based planner wraps the iteration loop:

```python
class BPPlanner:
    def __init__(self, method, n_iterations, damping, ...):
        ...

    def plan(self, q_state, q_static, T, B, goal, horizon):
        # 1. Build log kernels from T, B
        # 2. Run iteration loop (fwd/bwd + channels)
        # 3. Return action_dist from q_u[0]
```

Inputs map directly:
- `q_state` -> initial forward message (log_q0)
- `q_static` -> theta prior (log_prior_theta)
- `T` -> log_T_kernel (after transpose to (x_old, x_new, theta, u))
- `B` -> log_B (for obs->x messages)
- `goal` -> log_goal (for backward initialization)
- `horizon` -> T (number of planning steps)


## 7. Upstream File Reference

| Concept | Upstream file |
|---|---|
| Message primitives | `inference/messages.py` |
| Forward/backward passes | `inference/region_extended_loopy_bp.py` |
| VBP planning | `inference/vbp_channel.py` |
| AIF-MP planning | `inference/active_inference.py` |
| State inference | `inference/state_inference.py` |
| Agent integration | `agents/frozen_lake_agent.py` |
