---
description: >
  Active Inference Message Passing (AIF-MP) planning algorithm with four
  channel reparameterizations. Trigger when implementing the AIF planner,
  working with observation channels, dynamics channels, policy channels,
  or computing Expected Free Energy via modified factor kernels. Covers
  the combined EFE objective, four channels per time step, modified kernels,
  channel update equations, and iteration structure.
  Source: MinigridMP-AIF-JAX. Reference: paper Appendix D.
globs:
  - "**/planning/*.py"
  - "**/planner*.py"
  - "**/active_inference*.py"
---

# Active Inference Message Passing (AIF-MP)

AIF-MP is standard Bethe BP with entropy corrections reparameterized into
modified factor kernels via **four** channel variables per time step. It
combines cross-entropy planning (VBP) with three epistemic corrections.

Source: MinigridMP-AIF-JAX `aif-message-passing` skill.
Upstream: `/Users/wnuijten/Documents/biaslab/MinigridMP-AIF-JAX/inference/active_inference.py`
Reference: paper Section 5, Appendix D (T=1 derivation), Section D.6 (generic T).


## 1. Objective

The combined EFE-based planning objective adds to the Bethe free energy
(paper eq 13, Corollary 9 eq B.5):

```
Delta_F_comb = Delta_AIF + Delta_planning

Delta_AIF     = SUM_t [ 2*H[q(y|x,theta)] - H[q(x|x',u)] - H[q(y|x)] ]
Delta_planning = SUM_t H[q(u|x')]
```

The three AIF terms are epistemic corrections:
- `2*H[q(y|x,theta)]`: observation uncertainty given state AND config
- `-H[q(x|x',u)]`: predictive dynamics certainty (negative = reward certainty)
- `-H[q(y|x)]`: marginal observation certainty (negative = penalise ambiguity)

The planning term penalises action entropy (cross-entropy planning).


## 2. Four Channels per Time Step

Each time step t has four channel variables (paper eq D.37):

| Channel | Symbol | Normalizes over | Enters kernel |
|---|---|---|---|
| Observation | r_{y\|xtheta,t}(y\|x,theta) | SUM_y r = 1 for all (x,theta) | Obs numerator (squared) |
| Marginal observation | r_{y\|x,t}(y\|x) | SUM_y r = 1 for all x | Obs denominator |
| Predictive dynamics | r_{x\|xu,t}(x\|x',u) | SUM_x r = 1 for all (x',u) | Dyn denominator |
| Policy | r_{u\|x,t}(u\|x') | SUM_u r = 1 for all x' | Dyn numerator |

**Setting all four channels to uniform recovers standard Bethe BP.**


## 3. Modified Kernels (paper eq D.38)

### Observation kernel

```
f_obs_AIF = p(y|x,theta) * r_{y|xtheta}^2(y|x,theta) / r_{y|x}(y|x)
```

In log-space:
```python
log_obs_kernels = log_B + log_obs_ch + safe_log_div(log_obs_ch, log_marg_obs_ch[..., None])
```

The squared numerator + denominator implements the epistemic information gain.

### Dynamics kernel

```
f_dyn_AIF = p(x|x',theta,u) * r_{u|x}(u|x') / r_{x|xu}(x|x',u)
```

In log-space (using precomputed theta-marginalized base):
```python
log_base = marginalize_theta(log_T_kernel, log_prior_theta)  # (S, S, A)
base_4d = log_base[None] + neg_dyn_ch + log_r_ux[:, :, None, :]
```

The action channel (numerator) sharpens policy; the dynamics channel
(denominator) spreads mass over futures (epistemic). See paper Remark 16.


## 4. Channel Updates (paper eq D.42)

At each iteration, channels recover conditionals from factor beliefs:

```
r_{y|xtheta}  <-  q_obs / q_sep           where q_sep = SUM_y q_obs
r_{y|x}       <-  q_{yx} / q_x            where q_{yx} = SUM_theta q_obs
r_{x|xu}      <-  q_trip / q_pair          where q_trip = SUM_theta q_dyn, q_pair = SUM_x q_trip
r_{u|x}       <-  q_pair / q_{x'}
```

All normalizations maintain valid conditional distributions (sum to 1 over
the conditioned variable).


## 5. Implementation Details

Key differences from the generic paper scheme in the upstream code:

- **theta handling**: Uses p(theta) prior directly -- no theta cavity
  messages, no theta inference. Simplifies iteration (no dyn->theta or
  obs->theta messages).

- **Damping**: Geometric damping in log-space:
  `damped = (1-alpha)*log_old + alpha*log_new`, followed by renormalization.
  NOT arithmetic damping.

- **Precomputed obs path**: When `log_local_to_x` is provided, obs channels
  are precomputed outside the planning loop via `precompute_obs_channels()`,
  since obs channel updates depend only on B, prior_theta, and damping --
  not on fwd/bwd messages.

- **theta-marginalized base**: Precomputes
  `log_base = logsumexp(log_T_kernel + log_prior_theta, axis=theta)`
  giving shape `(S, S, A)`. Per-iteration dynamics kernel is then
  `log_base - log_dyn_channels + log_r_ux` (4D, no theta dimension in loop).


## 6. Iteration Structure (precomputed obs path)

```
Initialize: r_{u|x} = uniform, r_{x|xu} = uniform
Precompute: log_base = marginalize_theta(T)
            log_local_to_x = obs_channels(B) + pref(C)

For each iteration:
  1. Build 4D kernel: base / r_{x|xu} * r_{u|x}
  2. Forward pass (inject log_local_to_x at each step)
  3. Backward pass + action marginals
  4. Compute theta-marginalized dyn region: kernel * fwd * bwd * action_prior
  5. Dyn channels: normalize region over x_new
  6. Action channels: marginalize x_new from region, normalize over u
  7. Damp both channels (geometric)

Output: action_dist = softmax(q_u[0])
```


## 7. Planner Protocol Integration

```python
class AIFPlanner:
    def __init__(self, n_iterations=20, damping=0.25, precompute_obs=True):
        ...

    def plan(self, q_state, q_static, T, B, goal, horizon):
        log_T = safe_log(T)       # (s_new, s_old, theta, a) -> transpose to (s_old, s_new, theta, a)
        log_B = safe_log(B)       # (c, o, s, theta)
        log_q0 = safe_log(q_state)
        log_theta = safe_log(q_static)
        log_goal = safe_log(goal) # (s, theta)

        # Precompute theta-marginalized base and obs channels
        # Run iteration loop
        # Return action_dist from q_u[0]
```

Note: T in LearningPOMDP is `(s_new, s_old, theta, a)` but the upstream BP
code expects `(s_old, s_new, theta, a)`. Transpose axis 0 and 1 at the
boundary.


## 8. Verification Checklist

- [ ] Obs kernel: p * r_{y|xtheta}^2 / r_{y|x} (squared numerator, denominator)
- [ ] Dyn kernel: p * r_{u|x} / r_{x|xu} (action in numerator, dyn in denominator)
- [ ] Four channels per timestep, all initialized uniform
- [ ] Setting all channels to uniform recovers standard BP
- [ ] Geometric damping (log-space interpolation), not arithmetic
- [ ] Channel normalization maintained after damping
- [ ] theta uses prior directly (no cavity messages)
- [ ] T transposed to (s_old, s_new, theta, a) before entering BP loop
