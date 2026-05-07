---
description: >
  AIF-MP for factorized state spaces with per-component predictive channels.
  Trigger when implementing AIF-MP under x = (x^(1), ..., x^(K)) — the M5
  milestone — or when the joint state-enumeration cost |x| · ... · 2^K
  becomes the bottleneck and the structured predictive-entropy approximation
  is needed to scale. Extends the four-channel scheme in `aif-planning`
  with one predictive channel per state component. Source: internal
  derivation; companion to the base AIF-MP scheme (paper Appendix D).
globs:
  - "**/planning/*.py"
  - "**/planner*.py"
  - "**/active_inference*.py"
---

# AIF-MP for Factorized State Spaces

This skill extends the base [`aif-planning`](../aif-planning/SKILL.md) scheme
to the case where the state factorizes as
`x_t = (x^(1)_t, ..., x^(K)_t)`. It introduces **one predictive channel per
state component** under a structured variational approximation of the
predictive entropy.

**When to use this skill:** implementing the M5 milestone (factored
state-space refactor), or any AIF-MP work where joint-x BP is the
bottleneck and the env's dynamics admit per-component factorization.

**When NOT to use this skill:** if x is small enough to enumerate jointly
(|x| ≤ a few hundred), use the base `aif-planning` scheme. The base scheme
is exact; this one introduces a structured variational approximation
(see §3 below).


## 1. Setup: factorized dynamics

Suppose the state factorizes and the dynamics kernel is represented by
component factors:

```
f_dyn^(k)_t (x^(k)_t, x_{t-1}, theta, u_t)  =  p(x^(k)_t | x_{t-1}, theta, u_t)
                                              for k = 1, ..., K
```

Each component has its own dynamics belief in the Bethe coordinates:

```
q_dyn^(k)_t (x^(k)_t, x_{t-1}, theta, u_t)
```

Note `x_{t-1}` is still the **joint** previous state in each component
factor — only `x^(k)_t` is the per-component slice. This is the standard
"factor over child, share parent" pattern.


## 2. The trap: factoring the kernel ≠ per-component channels

If you only factorize the dynamics kernel and keep the **joint**
predictive channel from the base scheme, you have not actually escaped
the joint-x cost. The EFE correction involves the joint predictive
entropy `H[q(x_t | x_{t-1}, u_t)]`. The Bethe region and predictive
channel remain joint in `x_t`; factorizing the kernel is just an
implementation detail for evaluating messages.

To get per-component predictive channels (which is the whole point —
they're what avoids enumerating the joint x_t), you need an additional
**structured variational assumption** on the predictive entropy.


## 3. Structured predictive-entropy approximation

Define the per-component predictive conditional from each component
region:

```
q_k(x^(k)_t | x_{t-1}, u_t)  =  marginalize_theta_then_normalize_x_k(q_dyn^(k))
```

i.e.
```
q_k(x^(k)_t | x_{t-1}, u_t) = (∫ q_dyn^(k) dθ) / (∫∫ q_dyn^(k) dx^(k)_t dθ)
```

The structured approximation:

```
H[q(x_t | x_{t-1}, u_t)]  ≈  Σ_k H[q_k(x^(k)_t | x_{t-1}, u_t)]
```

This is the **standard mean-field decomposition across state
components**, applied to the predictive distribution.

### When this is exact

Exact iff the components are conditionally independent given
`(x_{t-1}, u_t)`:

```
q(x_t | x_{t-1}, u_t)  =  Π_k q_k(x^(k)_t | x_{t-1}, u_t)
```

Concretely, this holds in env classes where **each action touches at
most one state component at a time** (e.g., RockSample: a "move"
action only changes position; a "sample rock k" action only changes
component k's flag). No instantaneous coupling across components is
induced.

### Bias direction when not exact

By subadditivity of entropy: `Σ_k H_k ≥ H_joint`, with equality iff
independence. So the structured approximation is an **upper bound on
the true entropy**, and the dynamics-side correction
`H[q(u_t|x_{t-1})] − Σ_k H_k` is a **lower bound** on the true
correction. This is conservative on the epistemic side: it
under-attributes information gain, never over-attributes.


## 4. Modified kernels per component

The dynamics-side correction becomes:

```
H[q(u_t | x_{t-1})]  −  Σ_k H[q_k(x^(k)_t | x_{t-1}, u_t)]
```

Applying the same channel reparameterization as the base scheme
(paper Appendix D) to each component entropy introduces **one
predictive channel per component**:

```
r_{x^(k) | x, u, t} (x^(k)_t | x_{t-1}, u_t),    k = 1, ..., K
```

with fixed-point updates

```
r_{x^(k) | x, u, t}^*  =  q_k(x^(k)_t | x_{t-1}, u_t)
```

The **policy channel remains a single correction** — there is one
`u_t`, one `H[q(u_t | x_{t-1})]`, one policy channel. It is hosted in
some chosen component region `h ∈ {1, ..., K}` (any choice works; the
others are equivalent up to BP message routing).

### Modified kernel for the host region (k = h)

```
f_dyn^(h)_AIF  =  p(x^(h)_t | x_{t-1}, theta, u_t)
                  · r_{u | x, t}(u_t | x_{t-1})
                  / r_{x^(h) | x, u, t}(x^(h)_t | x_{t-1}, u_t)
```

### Modified kernel for non-host regions (k ≠ h)

```
f_dyn^(k)_AIF  =  p(x^(k)_t | x_{t-1}, theta, u_t)
                  / r_{x^(k) | x, u, t}(x^(k)_t | x_{t-1}, u_t)
```

i.e. non-host components get their per-component predictive channel in
the denominator, **but no policy-channel numerator** (the policy
correction is already hosted elsewhere).

### Observation kernels

Unchanged from the base scheme. The structured approximation is on the
*predictive* (dynamics) entropy only; observation kernels still use
the joint-x observation channel construction from `aif-planning` §3,
unless observations themselves factor over components (env-dependent).


## 5. Channel updates

### Per-component predictive channels (k = 1, ..., K)

```
r_{x^(k) | x, u, t}^*  =  q_k(x^(k)_t | x_{t-1}, u_t)
                       =  (∫ q_dyn^(k) dθ)
                          / (∫∫ q_dyn^(k) dx^(k)_t dθ)
```

i.e. read the per-component predictive conditional out of each
component dynamics region by marginalizing θ and normalizing over
that component's x_t.

### Policy channel (hosted in region h)

```
r_{u | x, t}^*(u_t | x_{t-1})
   =   (∫∫ q_dyn^(h) dx^(h)_t dθ)
       / (∫∫∫ q_dyn^(h) dx^(h)_t dθ du_t)
```

i.e. marginalize the host region over its component-x and θ to get
`q(u_t, x_{t-1})`, then normalize over `u_t` to get the conditional.

### Observation channels

Unchanged from `aif-planning` §4 (assuming joint-x observation
factors).


## 6. Relationship to the base scheme

The per-component scheme is **the same channel construction applied
after choosing a structured variational representation of the
predictive entropy**. It is not a different epistemic-prior
construction. Specifically:

- **No new channel types.** Predictive and policy channels remain;
  only the predictive channel is *replicated per component*.
- **Same fixed-point logic.** Each new predictive channel updates from
  its own component region the same way the original predictive
  channel updates from the joint-x dynamics region.
- **Same iteration structure.** The base scheme's iteration loop
  (forward, backward, channel updates, damping) generalizes by
  iterating over component regions.
- **Setting all channels to uniform recovers a structured
  Bethe BP** with per-component dynamics regions — still an
  approximation (the entropy is lower-bounded), but no AIF
  corrections.


## 7. Implementation hints

### Axis layout

In the LearningPOMDP convention, the joint dynamics kernel is
`(x_new, x_old, theta, u)`. Per-component kernels become:

```
T_k: (x^(k)_new, x_old, theta, u)    -- x_old is still joint
```

Component-region beliefs `q_dyn^(k)` carry the same shape. Forward and
backward messages on the state side are now **per-component**:

```
fwd_k: (T+1, x^(k))    -- belief over component k after t steps
```

with consistency on the joint x_old enforced by the shared parent in
each component dynamics factor.

### Region-graph caveat

If you want to do this *without* the structured entropy approximation
(i.e., separate component dynamics regions but keep the joint
predictive correction), you need a **region-graph construction with
additional consistency constraints**. This is real region-graph BP, not
factor-graph BP. Substantially more machinery; not the recommended
path.

### Host-region choice

The policy channel must live in exactly one component region. Common
choices: (1) the component most strongly affected by actions
(highest mutual information), (2) component 0 by convention. The
choice does not affect the fixed point but may affect convergence
speed.

### Compatibility with factored θ

This skill composes with the M3 factored-θ refactor: each
component dynamics factor `f_dyn^(k)_t` can take a factored θ as
input. The per-component dynamics-to-θ messages are then computed
per-component on both sides — `O(K_x · K_θ)` work per iteration
instead of joint enumeration on either side.


## 8. Verification checklist

- [ ] One predictive channel per state component (K channels total)
- [ ] One policy channel total, hosted in chosen component region h
- [ ] Host region kernel: `p · r_u / r_{x^(h)}` (policy in numerator,
      host predictive in denominator)
- [ ] Non-host region kernels: `p / r_{x^(k)}` (no policy numerator)
- [ ] Structured entropy approximation explicitly documented at the
      planner boundary (it is not an exact extension of base AIF-MP)
- [ ] Component conditional independence verified for the env class
      in use; if approximation is loose, document direction of bias
      (lower bound on dynamics correction)
- [ ] Setting all channels to uniform recovers structured Bethe BP
      with per-component regions
- [ ] Damping and channel normalization same as base scheme


## 9. References

- Companion skill: `aif-planning` (base four-channel scheme, exact)
- Companion skill: `vbp-planning` (single action channel, exact)
- Plan doc: `~/.claude/plans/let-s-plan-the-next-lazy-squid.md`
  Appendix A (the verbatim derivation this skill is built from)
- Roadmap: M5 ("factored state-space refactor")
