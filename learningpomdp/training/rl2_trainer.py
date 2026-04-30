"""PPO trainer for RL².

Meta-training loop:
- A "trial" samples a fresh theta_true and runs n_episodes_per_trial
  episodes back-to-back with persistent hidden state.
- Each iteration collects a batch of trials, computes GAE returns, then
  runs a PPO clipped-objective update for several epochs.

Implementation choices (kept lean for paper-baseline use):
- Vanilla PPO: clipped objective + value loss + entropy bonus.
- GAE for advantages.
- Episode boundaries within a trial are NOT bootstrap boundaries — the
  hidden state and the value bootstrap both flow across episode resets.
  (RL² cares about the trial-return, not per-episode return.)
- Action sampling at training time is stochastic (categorical from
  softmax(logits)), unlike eval where the wrapper uses argmax.

The trainer exposes a `train(env_kwargs, n_iterations, ...)` entry
point that returns the final params and a metrics dict.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from tqdm import tqdm

from learningpomdp.environments.door_code import DoorCodeEnv
from learningpomdp.planning.rl2_net import RL2Net, init_params, initial_hidden


@dataclass(frozen=True)
class PPOConfig:
    """RL² + PPO training hyperparameters."""

    n_iterations: int = 200
    trials_per_iter: int = 16            # batch of trials collected per iter
    episodes_per_trial: int = 30
    max_steps_per_episode: int = 4

    hidden_dim: int = 64
    learning_rate: float = 3e-4
    n_ppo_epochs: int = 4
    minibatch_size: int = 64
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    gamma: float = 0.99
    gae_lambda: float = 0.95
    max_grad_norm: float = 0.5

    seed: int = 0


def _select_action_categorical(
    logits: jnp.ndarray, rng: jax.Array,
) -> tuple[int, float, jnp.ndarray]:
    """Sample an action and return (action, log_prob, dist)."""
    dist = jax.nn.softmax(logits)
    action = int(jax.random.categorical(rng, logits))
    log_prob = float(jnp.log(dist[action] + 1e-12))
    return action, log_prob, dist


@dataclass
class _Step:
    obs: np.ndarray
    prev_action_onehot: np.ndarray
    prev_reward: float
    prev_done: float
    hidden: np.ndarray         # hidden BEFORE this step's GRU update
    action: int
    log_prob: float
    value: float
    reward: float
    done: float


def _collect_trial(
    env: DoorCodeEnv,
    net: RL2Net,
    params: dict,
    cfg: PPOConfig,
    rng: jax.Array,
    theta_true: int,
) -> list[_Step]:
    """Run one trial (episodes_per_trial episodes back-to-back) and return
    the flat list of timestep records used by PPO."""
    n_actions = env.n_actions
    obs_dim = env.n_states  # we feed q_state as obs
    hidden = initial_hidden(cfg.hidden_dim)
    prev_action_onehot = jnp.zeros(n_actions, dtype=jnp.float32)
    prev_reward = jnp.float32(0.0)
    prev_done = jnp.float32(0.0)

    steps: list[_Step] = []
    for _ in range(cfg.episodes_per_trial):
        env.reset(theta=theta_true)
        # The env's "observation" the agent sees: a one-hot of the
        # current state (which is what q_state collapses to under
        # deterministic transitions; see RL2Agent for the same view).
        obs = jnp.zeros(obs_dim, dtype=jnp.float32).at[env.agent_state].set(1.0)

        for _step_in_ep in range(cfg.max_steps_per_episode):
            logits, value, new_hidden = net.apply(
                params, obs, prev_action_onehot, prev_reward, prev_done, hidden,
            )
            rng, sample_rng = jax.random.split(rng)
            action, log_prob, _dist = _select_action_categorical(logits, sample_rng)

            env_step = env.step(action)
            reward = float(env_step.reward)
            done = float(env_step.terminated)

            steps.append(_Step(
                obs=np.asarray(obs),
                prev_action_onehot=np.asarray(prev_action_onehot),
                prev_reward=float(prev_reward),
                prev_done=float(prev_done),
                hidden=np.asarray(hidden),
                action=action,
                log_prob=log_prob,
                value=float(value),
                reward=reward,
                done=done,
            ))

            # Advance state for the next step.
            hidden = new_hidden
            prev_action_onehot = jnp.zeros(n_actions, dtype=jnp.float32).at[action].set(1.0)
            prev_reward = jnp.float32(reward)
            # `prev_done` is set when the *next* GRU step starts: it
            # signals "previous step terminated". We carry it forward.
            prev_done = jnp.float32(done)

            if env_step.terminated:
                break
            obs = jnp.zeros(obs_dim, dtype=jnp.float32).at[env.agent_state].set(1.0)

        # Episode boundary: prev_done was set above; on the next
        # episode's first step, hidden persists, and prev_done=1
        # signals the boundary.
    return steps


def _compute_gae(
    steps: list[_Step], gamma: float, lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalized Advantage Estimation across a trial. Bootstrap=0 at
    the very end (we collected a full trial with no further timesteps)."""
    n = len(steps)
    rewards = np.array([s.reward for s in steps], dtype=np.float32)
    values = np.array([s.value for s in steps], dtype=np.float32)
    dones = np.array([s.done for s in steps], dtype=np.float32)

    advantages = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(n)):
        next_value = 0.0 if t == n - 1 else values[t + 1]
        next_nonterm = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * next_nonterm - values[t]
        last_gae = delta + gamma * lam * next_nonterm * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


def _ppo_loss_fn(
    params: dict,
    net: RL2Net,
    batch: dict,
    cfg: PPOConfig,
) -> tuple[jnp.ndarray, dict]:
    """PPO clipped objective + value loss + entropy bonus.

    `batch` is a dict of jnp arrays (n_steps, ...). We run the network
    on each step independently using the cached hidden state — no
    backprop-through-time. (Truncated BPTT to a 1-step window. This is
    simpler than full BPTT and is a common simplification for small
    nets when each step is already informed by the cached hidden.)
    """
    obs = batch["obs"]
    prev_a = batch["prev_action_onehot"]
    prev_r = batch["prev_reward"]
    prev_d = batch["prev_done"]
    hidden = batch["hidden"]
    actions = batch["action"]
    old_log_probs = batch["log_prob"]
    advantages = batch["advantage"]
    returns = batch["return"]

    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    logits, values, _new_hidden = net.apply(params, obs, prev_a, prev_r, prev_d, hidden)
    log_probs_all = jax.nn.log_softmax(logits)
    log_probs = log_probs_all[jnp.arange(actions.shape[0]), actions]
    ratio = jnp.exp(log_probs - old_log_probs)

    policy_loss_unclipped = ratio * advantages
    policy_loss_clipped = jnp.clip(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * advantages
    policy_loss = -jnp.minimum(policy_loss_unclipped, policy_loss_clipped).mean()

    value_loss = 0.5 * jnp.mean((values - returns) ** 2)
    entropy = -(jax.nn.softmax(logits) * log_probs_all).sum(axis=-1).mean()

    loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
    info = {
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": entropy,
        "approx_kl": jnp.mean((old_log_probs - log_probs) ** 2),
    }
    return loss, info


def train(
    env_kwargs: dict[str, Any],
    cfg: PPOConfig,
    progress: bool = True,
) -> tuple[dict, dict[str, Any]]:
    """Train RL² via PPO. Returns (params, metrics_history)."""
    env = DoorCodeEnv(**{**env_kwargs, "obs_seed": cfg.seed})
    n_actions = env.n_actions
    obs_dim = env.n_states

    rng = jax.random.PRNGKey(cfg.seed)
    rng, init_rng = jax.random.split(rng)
    params = init_params(
        init_rng, n_actions=n_actions, obs_dim=obs_dim, hidden_dim=cfg.hidden_dim,
    )
    net = RL2Net(n_actions=n_actions, hidden_dim=cfg.hidden_dim)

    optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm),
        optax.adam(cfg.learning_rate),
    )
    opt_state = optimizer.init(params)

    loss_grad_fn = jax.jit(jax.value_and_grad(_ppo_loss_fn, has_aux=True), static_argnames=("cfg", "net"))

    metrics: dict[str, list] = {
        "iter": [],
        "mean_return": [],
        "policy_loss": [],
        "value_loss": [],
        "entropy": [],
    }

    np_rng = np.random.default_rng(cfg.seed)
    iterator = range(cfg.n_iterations)
    if progress:
        iterator = tqdm(iterator, desc="rl2-train", unit="iter")

    for it in iterator:
        # Collect a batch of trials.
        all_steps: list[_Step] = []
        all_advs: list[np.ndarray] = []
        all_rets: list[np.ndarray] = []
        trial_returns: list[float] = []

        for _ in range(cfg.trials_per_iter):
            theta_true = int(np_rng.integers(0, env.n_static))
            rng, trial_rng = jax.random.split(rng)
            steps = _collect_trial(env, net, params, cfg, trial_rng, theta_true)
            advs, rets = _compute_gae(steps, cfg.gamma, cfg.gae_lambda)
            all_steps.extend(steps)
            all_advs.append(advs)
            all_rets.append(rets)
            trial_returns.append(float(sum(s.reward for s in steps)))

        if not all_steps:
            continue

        batch_size = len(all_steps)
        batch = {
            "obs": jnp.stack([jnp.asarray(s.obs) for s in all_steps]),
            "prev_action_onehot": jnp.stack(
                [jnp.asarray(s.prev_action_onehot) for s in all_steps]),
            "prev_reward": jnp.array([s.prev_reward for s in all_steps], dtype=jnp.float32),
            "prev_done": jnp.array([s.prev_done for s in all_steps], dtype=jnp.float32),
            "hidden": jnp.stack([jnp.asarray(s.hidden) for s in all_steps]),
            "action": jnp.array([s.action for s in all_steps], dtype=jnp.int32),
            "log_prob": jnp.array([s.log_prob for s in all_steps], dtype=jnp.float32),
            "advantage": jnp.array(np.concatenate(all_advs), dtype=jnp.float32),
            "return": jnp.array(np.concatenate(all_rets), dtype=jnp.float32),
        }

        # PPO epochs over minibatches.
        epoch_metrics: list[dict] = []
        for _epoch in range(cfg.n_ppo_epochs):
            perm = np_rng.permutation(batch_size)
            for start in range(0, batch_size, cfg.minibatch_size):
                idx = perm[start:start + cfg.minibatch_size]
                mb = {k: v[idx] for k, v in batch.items()}
                (loss, info), grads = loss_grad_fn(params, net, mb, cfg)
                updates, opt_state = optimizer.update(grads, opt_state, params)
                params = optax.apply_updates(params, updates)
                epoch_metrics.append({k: float(v) for k, v in info.items()})

        # Aggregate metrics for this iteration.
        mean_return = float(np.mean(trial_returns))
        agg = {k: float(np.mean([m[k] for m in epoch_metrics])) for k in epoch_metrics[0]}
        metrics["iter"].append(it)
        metrics["mean_return"].append(mean_return)
        metrics["policy_loss"].append(agg["policy_loss"])
        metrics["value_loss"].append(agg["value_loss"])
        metrics["entropy"].append(agg["entropy"])

        if progress:
            iterator.set_postfix(
                ret=f"{mean_return:.2f}",
                pl=f"{agg['policy_loss']:.3f}",
                ent=f"{agg['entropy']:.2f}",
            )

    return params, metrics
