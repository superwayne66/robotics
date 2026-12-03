"""End-to-end JAX + MuJoCo MJX JIT-compiled PPO trainer for GPU-parallel locomotion.

Pure JAX implementation (no external Flax/Optax requirement) using `jax.lax.scan`
over vectorized MJX environments, enabling seamless scaling from laptop CPU smoke
runs (32-64 envs) to multi-thousand-env NVIDIA CUDA GPU training (1024-4096 envs).
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tron1_agi.sim.mjx_env import HAS_MJX, MJXEnvConfig, Tron1MJXEnv

if HAS_MJX:
    import jax
    import jax.numpy as jnp


@dataclass
class MJXPPOConfig:
    seed: int = 42
    num_envs: int = 64
    unroll_length: int = 16
    num_updates: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    learning_rate: float = 3e-4
    num_epochs: int = 3
    hidden_dim: int = 64
    entropy_coef: float = 0.005
    value_coef: float = 0.5


def _init_mlp(rng, dims: Tuple[int, ...], last_scale: float = 1.0):
    params = []
    for i in range(len(dims) - 1):
        rng, k = jax.random.split(rng)
        scale = last_scale if i == len(dims) - 2 else np.sqrt(2.0 / dims[i])
        w = jax.random.normal(k, (dims[i], dims[i + 1]), dtype=jnp.float32) * scale
        b = jnp.zeros((dims[i + 1],), dtype=jnp.float32)
        params.append((w, b))
    return params


def _apply_mlp(params, x):
    for w, b in params[:-1]:
        x = jax.nn.elu(x @ w + b)
    w, b = params[-1]
    return x @ w + b


def _init_adam(params):
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    return m, v, jnp.int32(0)


def _adam_step(params, grads, opt_state, lr: float, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
    m, v, step = opt_state
    step = step + 1
    # Global norm gradient clipping
    g_norm = jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree_util.tree_leaves(grads)) + 1e-12)
    clip_coef = jnp.minimum(1.0, 0.5 / g_norm)
    grads = jax.tree_util.tree_map(lambda g: g * clip_coef, grads)

    m = jax.tree_util.tree_map(lambda m_i, g_i: b1 * m_i + (1.0 - b1) * g_i, m, grads)
    v = jax.tree_util.tree_map(lambda v_i, g_i: b2 * v_i + (1.0 - b2) * (g_i * g_i), v, grads)
    m_hat = jax.tree_util.tree_map(lambda m_i: m_i / (1.0 - b1 ** step), m)
    v_hat = jax.tree_util.tree_map(lambda v_i: v_i / (1.0 - b2 ** step), v)
    params = jax.tree_util.tree_map(lambda p, mh, vh: p - lr * mh / (jnp.sqrt(vh) + eps), params, m_hat, v_hat)
    return params, (m, v, step)


def train_mjx_ppo(
    ppo_cfg: Optional[MJXPPOConfig] = None,
    env_cfg: Optional[MJXEnvConfig] = None,
) -> Dict[str, Any]:
    """Run end-to-end JIT-compiled JAX/MJX PPO updates and report throughput + reward curve."""
    if not HAS_MJX:
        raise RuntimeError("MJX PPO requires `jax` and `mujoco-mjx`.")

    cfg = ppo_cfg or MJXPPOConfig()
    env = Tron1MJXEnv(env_cfg or MJXEnvConfig())
    rng = jax.random.PRNGKey(cfg.seed)
    rng, k_a, k_c, k_env = jax.random.split(rng, 4)

    params = {
        "actor": _init_mlp(k_a, (env.obs_dim, cfg.hidden_dim, cfg.hidden_dim, env.act_dim), last_scale=0.01),
        "critic": _init_mlp(k_c, (env.obs_dim, cfg.hidden_dim, cfg.hidden_dim, 1), last_scale=0.1),
        "log_std": jnp.full((env.act_dim,), -0.6, dtype=jnp.float32),
    }
    opt_state = _init_adam(params)

    env_keys = jax.random.split(k_env, cfg.num_envs)
    env_state = env.reset_batch(env_keys)

    def forward_ac(p, obs):
        mean = jnp.tanh(_apply_mlp(p["actor"], obs))
        val = _apply_mlp(p["critic"], obs).squeeze(-1)
        std = jnp.exp(jnp.clip(p["log_std"], -2.5, 0.5))
        return mean, std, val

    def gaussian_logp(act, mean, std):
        return -0.5 * jnp.sum(((act - mean) / std) ** 2 + 2.0 * jnp.log(std) + jnp.log(2.0 * jnp.pi), axis=-1)

    @jax.jit
    def collect_and_update(params, opt_state, env_state, rng):
        def rollout_step(carry, _):
            st, r_key = carry
            r_key, k_act = jax.random.split(r_key)
            mean, std, val = forward_ac(params, st.obs)
            noise = jax.random.normal(k_act, shape=mean.shape)
            act = mean + std * noise
            logp = gaussian_logp(act, mean, std)
            next_st = env.step_batch(st, jnp.clip(act, -1.0, 1.0))
            transition = (st.obs, act, logp, next_st.reward, next_st.done.astype(jnp.float32), val)
            return (next_st, r_key), transition

        (env_state, rng), traj = jax.lax.scan(rollout_step, (env_state, rng), None, length=cfg.unroll_length)
        obs_b, act_b, logp_b, rew_b, done_b, val_b = traj
        _, _, last_val = forward_ac(params, env_state.obs)

        # Reverse scan GAE
        def gae_step(carry, inp):
            next_gae, next_v = carry
            r_t, d_t, v_t = inp
            non_term = 1.0 - d_t
            delta = r_t + cfg.gamma * next_v * non_term - v_t
            gae = delta + cfg.gamma * cfg.gae_lambda * non_term * next_gae
            return (gae, v_t), gae

        _, adv_b = jax.lax.scan(
            gae_step,
            (jnp.zeros_like(last_val), last_val),
            (rew_b, done_b, val_b),
            reverse=True,
        )
        ret_b = adv_b + val_b
        adv_norm = (adv_b - jnp.mean(adv_b)) / (jnp.std(adv_b) + 1e-8)

        flat_obs = obs_b.reshape((-1, env.obs_dim))
        flat_act = act_b.reshape((-1, env.act_dim))
        flat_logp = logp_b.reshape((-1,))
        flat_adv = adv_norm.reshape((-1,))
        flat_ret = ret_b.reshape((-1,))

        def loss_fn(p):
            mean, std, val = forward_ac(p, flat_obs)
            new_logp = gaussian_logp(flat_act, mean, std)
            ratio = jnp.exp(new_logp - flat_logp)
            pg1 = -flat_adv * ratio
            pg2 = -flat_adv * jnp.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
            pg_loss = jnp.mean(jnp.maximum(pg1, pg2))
            v_loss = 0.5 * jnp.mean((val - flat_ret) ** 2)
            ent = jnp.mean(jnp.sum(0.5 + 0.5 * jnp.log(2.0 * jnp.pi) + jnp.log(std), axis=-1))
            total = pg_loss + cfg.value_coef * v_loss - cfg.entropy_coef * ent
            return total, (pg_loss, v_loss)

        def epoch_step(carry, _):
            p, os_ = carry
            (loss_val, (pg_l, v_l)), grads = jax.value_and_grad(loss_fn, has_aux=True)(p)
            p, os_ = _adam_step(p, grads, os_, lr=cfg.learning_rate)
            return (p, os_), (loss_val, pg_l, v_l)

        (params, opt_state), losses = jax.lax.scan(epoch_step, (params, opt_state), None, length=cfg.num_epochs)
        metrics = {
            "mean_step_reward": jnp.mean(rew_b),
            "done_rate": jnp.mean(done_b),
            "loss": losses[0][-1],
        }
        return params, opt_state, env_state, rng, metrics

    # Warmup JIT compile
    t_compile0 = time.perf_counter()
    params, opt_state, env_state, rng, first_m = collect_and_update(params, opt_state, env_state, rng)
    jax.block_until_ready(first_m["mean_step_reward"])
    compile_s = time.perf_counter() - t_compile0

    history: List[Dict[str, float]] = [
        {
            "update": 1,
            "mean_step_reward": round(float(first_m["mean_step_reward"]), 4),
            "done_rate": round(float(first_m["done_rate"]), 4),
            "loss": round(float(first_m["loss"]), 4),
        }
    ]

    t0 = time.perf_counter()
    for u in range(2, cfg.num_updates + 1):
        params, opt_state, env_state, rng, m = collect_and_update(params, opt_state, env_state, rng)
        jax.block_until_ready(m["mean_step_reward"])
        history.append(
            {
                "update": int(u),
                "mean_step_reward": round(float(m["mean_step_reward"]), 4),
                "done_rate": round(float(m["done_rate"]), 4),
                "loss": round(float(m["loss"]), 4),
            }
        )
    train_s = max(time.perf_counter() - t0, 1e-6)
    timed_steps = max(1, cfg.num_updates - 1) * cfg.num_envs * cfg.unroll_length
    env_sps = timed_steps / train_s
    physics_sps = env_sps * env.cfg.control_substeps

    return {
        "backend": str(jax.default_backend()),
        "num_envs": int(cfg.num_envs),
        "unroll_length": int(cfg.unroll_length),
        "num_updates": int(cfg.num_updates),
        "jit_compile_seconds": round(compile_s, 3),
        "train_env_steps_per_sec": round(env_sps, 1),
        "train_physics_steps_per_sec": round(physics_sps, 1),
        "history": history,
    }
