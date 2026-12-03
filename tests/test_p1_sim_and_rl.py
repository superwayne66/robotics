"""P1 tests: MuJoCo wheel-legged RL env, MJX JAX parallel env, PPO update, and ONNX runtime."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tron1_agi.rl.policy_runtime import PolicyRuntime
from tron1_agi.rl.ppo_mjx import MJXPPOConfig, train_mjx_ppo
from tron1_agi.rl.ppo_torch import PPOConfig, train_ppo_torch
from tron1_agi.sim.mjx_env import HAS_MJX, MJXEnvConfig, Tron1MJXEnv
from tron1_agi.sim.tron1_env import EnvConfig, Tron1LocomotionEnv


def test_tron1_locomotion_env_reset_step_and_push():
    env = Tron1LocomotionEnv(EnvConfig(curriculum_level=1, domain_randomization=False), seed=7)
    obs, info = env.reset(seed=7, options={"command": np.array([0.3, 0.0, 0.76], dtype=np.float32)})
    assert obs.shape == (34,)
    assert np.all(np.isfinite(obs))
    assert not info["fallen"]

    for _ in range(30):
        obs, reward, term, trunc, info = env.step(np.zeros(8, dtype=np.float32))
        assert np.all(np.isfinite(obs))
        assert np.isfinite(reward)
        assert not term
        assert not trunc

    dvx, dvy = env.apply_external_push((0.1, 0.0))
    assert dvx == pytest.approx(0.1)
    assert info["pushes_applied"] == 0  # info was before push
    _, _, _, _, info2 = env.step(np.zeros(8, dtype=np.float32))
    assert info2["pushes_applied"] == 1


def test_ppo_torch_smoke_and_onnx_export(tmp_path: Path):
    onnx_file = tmp_path / "policy.onnx"
    res = train_ppo_torch(
        ppo_cfg=PPOConfig(total_timesteps=256, rollout_steps=128, num_epochs=2, minibatch_size=64, hidden_dims=[32, 32]),
        env_cfg=EnvConfig(episode_seconds=2.0, domain_randomization=False),
        onnx_output_path=onnx_file,
    )
    assert onnx_file.exists()
    assert len(res["history"]) == 2
    rt = PolicyRuntime(str(onnx_file), backend="onnx")
    lat = rt.benchmark_latency(obs_dim=34, iters=100, warmup=10)
    assert lat["backend"] == "onnx"
    assert lat["p99_ms"] < 5.0


@pytest.mark.skipif(not HAS_MJX, reason="MJX/JAX not installed")
def test_mjx_parallel_env_and_ppo_smoke():
    import jax
    import jax.numpy as jnp

    env = Tron1MJXEnv(MJXEnvConfig(control_substeps=5, episode_length=50))
    keys = jax.random.split(jax.random.PRNGKey(0), 16)
    st = env.reset_batch(keys)
    assert st.obs.shape == (16, 34)
    st2 = env.step_batch(st, jnp.zeros((16, 8), dtype=jnp.float32))
    assert bool(jnp.all(jnp.isfinite(st2.obs)))

    mjx_res = train_mjx_ppo(
        MJXPPOConfig(num_envs=16, unroll_length=4, num_updates=2, num_epochs=1, hidden_dim=32),
        MJXEnvConfig(control_substeps=5, episode_length=50),
    )
    assert mjx_res["train_physics_steps_per_sec"] > 0
    assert len(mjx_res["history"]) == 2
