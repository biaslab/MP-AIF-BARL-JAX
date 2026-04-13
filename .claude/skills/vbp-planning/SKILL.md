---
description: >
  VBP (Variational Belief Propagation) cross-entropy planning with a single
  action channel. Trigger when implementing the VBP planner, working with
  action channels, or when a simpler alternative to full AIF-MP is needed.
  Substantially simpler than AIF-MP (1 channel vs 4). Covers the VBP
  objective, single channel mechanics, modified dynamics kernel, theta
  inference via cavities, and iteration structure.
  Source: MinigridMP-AIF-JAX. Reference: paper Appendix E.
globs:
  - "**/planning/*.py"
  - "**/planner*.py"
  - "**/vbp*.py"
---

# VBP Message Passing (Cross-Entropy Planning)

VBP is standard Bethe BP with a single entropy correction -- the policy
entropy -- reparameterized into the dynamics kernel via one action channel
per time step. Substantially simpler than AIF-MP (1 channel vs 4).

Source: MinigridMP-AIF-JAX `vbp-message-passing` skill.
Upstream: `/Users/wnuijten/Documents/biaslab/MinigridMP-AIF-JAX/inference/vbp_channel.py`
Reference: paper Section 4.2, Appendix E (full derivation).


## 1. Objective (paper eq E.4)

```
Delta_F_VBP = +SUM_t H[q(u_t | x_{t-1})]
```

Penalizes action entropy, pushing the agent toward a committed policy.
This is cross-entropy planning = expected reward maximization with policy
commitment.

**No epistemic terms.** VBP does not seek information; it only exploits
known structure. For information-seeking behaviour, use AIF-MP instead.


## 2. Single Channel

| Channel | Symbol | Normalizes over | Enters kernel |
|---|---|---|---|
| Policy | r_{u\|x,t}(u\|x') | SUM_u r = 1 for all x' | Dyn numerator |

Setting r_{u\|x} to uniform recovers standard BP.

Since `+H[q(u|x)]` has a positive sign, the channel enters the
**numerator** (multiplicative), unlike AIF's dynamics channel r_{x\|xu}
which enters the denominator.


## 3. Modified Kernels (paper eq E.8)

| Factor | VBP kernel |
|---|---|
| f_obs | p(y\|x,theta) -- **unmodified** |
| f_dyn | p(x\|x',theta,u) * r_{u\|x,t}(u\|x') |

In log-space:
```python
log_dyn_kernels = log_T_kernel[None] + log_r_ux[:, :, None, None, :]
```


## 4. Channel Update (paper Proposition 19, eq E.11)

```
r_{u|x,t}(u|x') = q_pair(x', u) / q_{x'}(x') = q(u|x')
```

where `q_pair = SUM_{x,theta} q_dyn` is the pair marginal from the
dynamics factor belief.


## 5. Key Difference from AIF-MP: Theta Handling

VBP infers theta via **cavity messages** (per-timestep exclusion beliefs),
while AIF-MP uses the theta prior directly.

- `compute_theta_cavities_extended(prior, dyn_to_theta, obs_to_theta)`
  computes forward-backward prefix sums that exclude one timestep's
  contribution from the joint theta belief.
- This is more expensive per iteration but gives better theta inference.
- The dyn->theta messages use the kernel weight (action channel):
  `sparse_dyn_to_theta_weighted(T_idx, ..., log_kernel_weight=log_r_ux, ...)`


## 6. Iteration Structure

```
Initialize: r_{u|x} = uniform, theta messages = zeros

For each iteration:
  1. Theta cavities (exclude dyn[t] for dyn, exclude obs[t] for obs)
  2. Dyn kernels: T * r_{u|x}  (channel in numerator)
  3. Reduce: marginalize theta from dyn kernels using cavity beliefs
  4. obs->x messages (raw B with obs cavity), pref->x if applicable
  5. Forward pass
  6. Backward pass + action marginals
  7. dyn->theta messages (with kernel weight = action channel)
  8. obs->theta messages (raw B)
  9. pref->theta messages (if applicable)
  10. Dyn region beliefs -> pair marginal -> action channel -> damp

Output: action_dist = softmax(q_u[0])
```


## 7. Properties (paper Section E.6)

- **No min-max structure**: Single channel in numerator only. Joint
  optimization over (q, r_{u|x}) is pure minimization, avoiding AIF's
  saddle-point convergence difficulties.

- **Reduction to standard BP**: Setting r_{u|x} to uniform removes the
  correction.

- **Fixed-point interpretation**: At convergence, dyn kernel becomes
  `p(x|x',theta,u) * q(u|x')`, reweighting the transition by the
  learned policy.

- **Simpler convergence**: One channel vs four means fewer interacting
  fixed-point equations, typically converges faster and more reliably
  than AIF-MP.


## 8. When to Use VBP vs AIF-MP

| Criterion | VBP | AIF-MP |
|---|---|---|
| Information seeking | No | Yes (epistemic terms) |
| Convergence | More stable | Can oscillate |
| Channels | 1 (action) | 4 (action + dyn + 2 obs) |
| Theta handling | Inferred (cavity) | Prior only |
| Complexity | Lower | Higher |
| Use case | Known model, exploit | Uncertain model, explore+exploit |

**For LearningPOMDP:** VBP is the recommended starting point for M7.
It's simpler to implement, converges more reliably, and the exploration
benefit of AIF-MP may be less important when the learning loop already
handles exploration through parameter uncertainty. Add AIF-MP as a
second planner if epistemic action selection is needed.


## 9. Verification Checklist

- [ ] Observation messages are standard sum-product (no channel)
- [ ] Dynamics kernel: p * r_{u|x} (channel in **numerator**)
- [ ] Setting r_{u|x} to uniform recovers standard BP
- [ ] Channel update: r_{u|x} <- q_pair / q_x
- [ ] Geometric damping (log-space interpolation)
- [ ] Theta inferred via cavity messages (not prior-only)
- [ ] T transposed to (s_old, s_new, theta, a) before entering BP loop
