"""Information-Directed Sampling (IDS) for the parametric BA-POMDP.

Russo & Van Roy 2018 (bandit IDS); Lu & Van Roy 2019 (RL-IDS).
Information-theoretic exploration: pick the action minimising the
information ratio ``Δ(a)² / I(a)``, where ``Δ(a) = max_a' Q(a') - Q(a)``
is the regret proxy and ``I(a) = E_{o ~ p(o|a)}[KL(q(θ|o,a) || q(θ))]``
is the expected information gain about θ from observing the action's
outcome.

IDS is the canonical non-AIF baseline that explicitly optimises
information gain — making it the methodological foil for AIF's
epistemic-value term. Posterior-sampling baselines (PSRL, BAMCP, BOSS)
explore via random θ samples; IDS exploits info gain directly.

This planner reuses BAMCPPlanner for the Q(a) estimate (BAMCP already
marginalises T over q(θ) at the root, which is the right pragmatic
target). I(a) is computed in closed form by enumerating joint
observations over θ-dependent channels.

Action selection is deterministic argmin over the ratio (Lu & Van Roy
2019 RL convention). The variant ``Δ² − λI`` and Russo–Van Roy 2018's
randomised 2-action support are deliberate omissions; add only if
reviewers ask.
"""

from __future__ import annotations

from itertools import product as iter_product
from typing import TYPE_CHECKING, Callable, Optional

import jax.numpy as jnp
import numpy as np

from learningpomdp.planning.bamcp_planner import BAMCPPlanner

if TYPE_CHECKING:
    from learningpomdp.factors import FactorSpec, ThetaSpec
    from learningpomdp.observations import ModalityRegistry


EPSILON = 1e-12


def _align_full_components_np(
    arr: np.ndarray,
    factor_spec: "FactorSpec",
    theta_spec: "ThetaSpec",
    n_leading: int,
) -> np.ndarray:
    """NumPy mirror of ``learningpomdp.factors.align_to_full_components``.

    Input arr shape: ``(*leading[:n_leading], *factor.shape_for(θ))``.
    Output shape: ``(*leading[:n_leading], *component_sizes)`` where
    axes for components the factor doesn't see are size-1 (broadcast).
    """
    factor_components = factor_spec.theta_components
    full_shape = list(arr.shape[:n_leading])
    for k in range(theta_spec.n_components):
        if k in factor_components:
            full_shape.append(theta_spec.component_sizes[k])
        else:
            full_shape.append(1)

    sorted_components = tuple(sorted(factor_components))
    if factor_components == sorted_components:
        return arr.reshape(full_shape)
    sort_perm = [factor_components.index(c) for c in sorted_components]
    full_perm = list(range(n_leading)) + [n_leading + p for p in sort_perm]
    return arr.transpose(full_perm).reshape(full_shape)


class IDSPlanner:
    """IDS planner: deterministic argmin over Δ²/(I+ε).

    Args:
        bamcp: BAMCPPlanner instance used as the Q-value oracle. It
            must accept ``return_q_values=True`` (added by this
            milestone). All BAMCP knobs (n_simulations, depth, ucb_c,
            gamma) are inherited from this instance.
        epsilon_info: ε in the information ratio. With ε > 0 the ratio
            is finite when ``I(a) = 0``; argmin then reduces to
            Q-greedy in the all-zero-info limit. Default 1e-6.
    """

    def __init__(
        self,
        bamcp: BAMCPPlanner,
        epsilon_info: float = 1e-6,
    ) -> None:
        self._bamcp = bamcp
        self.epsilon_info = float(epsilon_info)

    # ----- runner hook (IDS is stateless across episodes) -----

    def prepare_episode(
        self,
        q_static: jnp.ndarray,
        rng: np.random.Generator,
        theta_spec: "Optional[ThetaSpec]" = None,
    ) -> None:
        # No persistent state. Forward to BAMCP in case it grows one.
        self._bamcp.prepare_episode(q_static, rng)

    # ----- main planning -----

    def plan(
        self,
        q_state: jnp.ndarray,
        q_static: jnp.ndarray,
        T: jnp.ndarray,
        B_list: list,
        goal,
        horizon: int,
        theta_mask=None,
        theta_spec: "Optional[ThetaSpec]" = None,
        t_factor_spec: "Optional[FactorSpec]" = None,
        b_factor_specs: "Optional[tuple[FactorSpec, ...]]" = None,
        registry: "Optional[ModalityRegistry]" = None,
        reward_fn: Optional[Callable[..., float]] = None,
        terminal_fn: Optional[Callable[..., bool]] = None,
        reward_table: Optional[np.ndarray] = None,
    ) -> jnp.ndarray:
        # (a) Q(a) from BAMCP. One tree-search call.
        q_values, _ = self._bamcp.plan(
            q_state, q_static, T, B_list, goal, horizon,
            theta_mask=theta_mask,
            theta_spec=theta_spec,
            t_factor_spec=t_factor_spec,
            b_factor_specs=b_factor_specs,
            registry=registry,
            reward_fn=reward_fn,
            terminal_fn=terminal_fn,
            reward_table=reward_table,
            return_q_values=True,
        )
        q_values = np.asarray(q_values, dtype=np.float64)
        n_actions = q_values.shape[0]

        # (b) I(a) closed-form over discrete observations.
        info_gain = self._info_gain_per_action(
            q_state, q_static, T, B_list, n_actions,
            theta_spec=theta_spec,
            t_factor_spec=t_factor_spec,
            b_factor_specs=b_factor_specs,
        )

        # (c) Information ratio + argmin.
        delta = q_values.max() - q_values
        ratio = (delta ** 2) / (info_gain + self.epsilon_info)
        a_star = int(np.argmin(ratio))

        dist = np.zeros(n_actions, dtype=np.float64)
        dist[a_star] = 1.0
        return jnp.asarray(dist, dtype=jnp.float32)

    # ----- info-gain computation -----

    def _info_gain_per_action(
        self,
        q_state: jnp.ndarray,
        q_static: jnp.ndarray,
        T: jnp.ndarray,
        B_list: list,
        n_actions: int,
        theta_spec: "Optional[ThetaSpec]" = None,
        t_factor_spec: "Optional[FactorSpec]" = None,
        b_factor_specs: "Optional[tuple[FactorSpec, ...]]" = None,
    ) -> np.ndarray:
        """Compute ``I(a) = E_o[KL(q(θ|o,a) || q(θ))]`` per action.

        Enumerates joint observations over ALL channels. θ-independent
        channels are kept in the enumeration because, under a
        θ-dependent transition ``T``, the predictive p(x_new|a, θ) is
        a function of θ — so even observations whose B factor is
        θ-independent (success/failure, position) can change q(θ) by
        revealing which θ-conditioned trajectory landed there.
        Excluding them under θ-dependent T zeros out info gain on
        actions whose discriminative power flows through T (e.g.
        door-opening outcomes).
        """
        T_np = np.asarray(T, dtype=np.float64)
        q_state_np = np.asarray(q_state, dtype=np.float64)
        q_state_np = q_state_np / (q_state_np.sum() + EPSILON)
        n_states = q_state_np.shape[0]

        # θ-space layout.
        if theta_spec is not None:
            component_sizes = theta_spec.component_sizes
        else:
            component_sizes = (int(np.prod(q_static.shape)),)
        q_static_np = np.asarray(q_static, dtype=np.float64).reshape(component_sizes)
        q_static_np = q_static_np / (q_static_np.sum() + EPSILON)

        # Catalogue every channel with its θ-dep flag — we enumerate
        # joint observations over the full obs vector, since θ-indep
        # channels still inform q(θ) when T is θ-dep.
        channels: list[tuple[int, np.ndarray, bool]] = []
        any_theta_dep_B = False
        for c, B_c in enumerate(B_list):
            B_c_np = np.asarray(B_c, dtype=np.float64)
            if b_factor_specs is not None:
                is_indep = b_factor_specs[c].is_theta_independent
            else:
                # Fallback: rank-2 means θ-independent.
                is_indep = B_c_np.ndim <= 2
            if not is_indep:
                any_theta_dep_B = True
            channels.append((c, B_c_np, is_indep))

        # Pre-build predicted x for each action.
        # T_np shape (single-component case): (n_states_new, n_states_old, *t_theta, n_actions).
        # Contract n_states_old with q_state. Result: (n_states_new, *t_theta, n_actions).
        t_is_indep = (
            t_factor_spec is not None and t_factor_spec.is_theta_independent
        ) or T_np.ndim == 3

        # Exact-zero short-circuit: with θ-indep T AND no θ-dep B,
        # observations carry no information about θ — I(a) ≡ 0.
        if t_is_indep and not any_theta_dep_B:
            return np.zeros(n_actions, dtype=np.float64)

        if t_is_indep:
            # T shape: (n_states_new, n_states_old, n_actions).
            # predicted_x_a[x_new, a] independent of θ.
            predicted_x_a = np.tensordot(T_np, q_state_np, axes=([1], [0]))
            # predicted_x_a shape (n_states_new, n_actions)
        else:
            # T shape: (n_states_new, n_states_old, *t_theta, n_actions).
            # Contract n_states_old axis (=1).
            predicted_x_theta_a = np.tensordot(T_np, q_state_np, axes=([1], [0]))
            # predicted_x_theta_a shape (n_states_new, *t_theta, n_actions)

        channel_cards = [B_c.shape[0] for _, B_c, _ in channels]

        info_gain = np.zeros(n_actions, dtype=np.float64)
        log_q_static = np.log(q_static_np + EPSILON)

        for a in range(n_actions):
            # Predicted joint p(x_new, θ | a, current beliefs).
            if t_is_indep:
                # Broadcast T_eff[x, a] · q(θ) onto (n_states, *component_sizes).
                shape_x = (n_states,) + (1,) * len(component_sizes)
                shape_t = (1,) + component_sizes
                predicted_joint = (
                    predicted_x_a[:, a].reshape(shape_x)
                    * q_static_np.reshape(shape_t)
                )
            else:
                slice_a = predicted_x_theta_a[..., a]
                # slice_a shape (n_states_new, *t_theta_shape)
                predicted_aligned = _align_full_components_np(
                    slice_a, t_factor_spec, theta_spec, n_leading=1,
                )
                predicted_joint = (
                    predicted_aligned
                    * q_static_np.reshape((1,) + component_sizes)
                )
            # Normalise to a proper joint distribution.
            predicted_joint = predicted_joint / (predicted_joint.sum() + EPSILON)

            # Enumerate joint observations over all channels.
            for joint_obs in iter_product(*(range(c) for c in channel_cards)):
                # Build joint likelihood p(o | x, θ) over (x, θ) axes.
                ll = np.ones((n_states,) + component_sizes, dtype=np.float64)
                for ci, (c, B_c, is_indep) in enumerate(channels):
                    o_c = joint_obs[ci]
                    if is_indep:
                        # B_c shape (n_obs, n_states): broadcast over θ axes.
                        ll_slice = B_c[o_c]
                        ll_slice_aligned = ll_slice.reshape(
                            (n_states,) + (1,) * len(component_sizes),
                        )
                    else:
                        # B_c shape (n_obs, n_states, *b_theta_shape).
                        B_c_slice = B_c[o_c]
                        ll_slice_aligned = _align_full_components_np(
                            B_c_slice, b_factor_specs[c], theta_spec, n_leading=1,
                        )
                    ll = ll * ll_slice_aligned

                unnorm = ll * predicted_joint  # (n_states, *component_sizes)
                p_o = unnorm.sum()
                if p_o < EPSILON:
                    continue
                # q(θ | o, a) = marginalise x out of normalised unnorm.
                q_theta_new = unnorm.sum(axis=0) / p_o  # (*component_sizes,)
                log_q_theta_new = np.log(q_theta_new + EPSILON)
                # KL(q_new || q_static) = sum q_new (log q_new - log q_static).
                kl = float(
                    (q_theta_new * (log_q_theta_new - log_q_static)).sum()
                )
                # Clamp negative KL (numerical noise on small distributions).
                if kl < 0.0:
                    kl = 0.0
                info_gain[a] += p_o * kl

        return info_gain
