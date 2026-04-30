"""Smoke tests for the RL² PPO trainer.

These tests do not assert convergence — they verify that the trainer
runs end-to-end without crashing and produces params of the right
shape. Convergence is verified empirically via dvc repro.
"""

import jax
import jax.numpy as jnp

from learningpomdp.training.rl2_trainer import (
    PPOConfig,
    _collect_trial,
    _compute_gae,
    train,
)
from learningpomdp.environments.door_code import DoorCodeEnv
from learningpomdp.planning.rl2_net import RL2Net, init_params


def _tiny_cfg() -> PPOConfig:
    return PPOConfig(
        n_iterations=2,
        trials_per_iter=2,
        episodes_per_trial=2,
        max_steps_per_episode=2,
        hidden_dim=8,
        learning_rate=3e-4,
        n_ppo_epochs=2,
        minibatch_size=4,
        seed=0,
    )


def test_trainer_runs_end_to_end() -> None:
    cfg = _tiny_cfg()
    params, metrics = train(
        env_kwargs=dict(K=3, probe_noise=0.0, lock_length=1),
        cfg=cfg, progress=False,
    )
    assert "params" in params
    assert len(metrics["iter"]) == cfg.n_iterations
    assert len(metrics["mean_return"]) == cfg.n_iterations


def test_collect_trial_shapes() -> None:
    cfg = _tiny_cfg()
    env = DoorCodeEnv(K=3, probe_noise=0.0, lock_length=1)
    rng = jax.random.PRNGKey(0)
    params = init_params(
        rng, n_actions=env.n_actions, obs_dim=env.n_states,
        hidden_dim=cfg.hidden_dim,
    )
    net = RL2Net(n_actions=env.n_actions, hidden_dim=cfg.hidden_dim)
    steps = _collect_trial(env, net, params, cfg, rng, theta_true=0)
    # Each episode is at most max_steps long; trials have
    # episodes_per_trial episodes.
    assert 1 <= len(steps) <= cfg.episodes_per_trial * cfg.max_steps_per_episode


def test_gae_returns_match_length() -> None:
    """GAE output arrays match the input length, no NaNs."""
    cfg = _tiny_cfg()
    env = DoorCodeEnv(K=3, probe_noise=0.0, lock_length=1)
    rng = jax.random.PRNGKey(0)
    params = init_params(
        rng, n_actions=env.n_actions, obs_dim=env.n_states,
        hidden_dim=cfg.hidden_dim,
    )
    net = RL2Net(n_actions=env.n_actions, hidden_dim=cfg.hidden_dim)
    steps = _collect_trial(env, net, params, cfg, rng, theta_true=0)
    advs, rets = _compute_gae(steps, gamma=0.99, lam=0.95)
    assert advs.shape == (len(steps),)
    assert rets.shape == (len(steps),)
    assert bool(jnp.isfinite(jnp.asarray(advs)).all())
    assert bool(jnp.isfinite(jnp.asarray(rets)).all())
