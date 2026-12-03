"""Simulation throughput (CPU vs Multi-Proc vs MJX) and ONNX latency benchmark."""

from __future__ import annotations

import platform
import time
from typing import Any, Dict, List, Optional

import numpy as np

from tron1_agi.rl.policy_runtime import PolicyRuntime
from tron1_agi.sim.mjx_env import HAS_MJX, MJXEnvConfig, Tron1MJXEnv
from tron1_agi.sim.tron1_env import EnvConfig, Tron1LocomotionEnv
from tron1_agi.sim.vec_env import SubprocVecTron1Env


def benchmark_cpu_single(num_policy_steps: int = 500) -> Dict[str, Any]:
    env = Tron1LocomotionEnv(EnvConfig(use_mjx_model=True, domain_randomization=False), seed=0)
    env.reset(seed=0)
    zero_act = np.zeros(env.act_dim, dtype=np.float32)

    # Warmup
    for _ in range(20):
        _, _, term, trunc, _ = env.step(zero_act)
        if term or trunc:
            env.reset()

    t0 = time.perf_counter()
    for _ in range(num_policy_steps):
        _, _, term, trunc, _ = env.step(zero_act)
        if term or trunc:
            env.reset()
    dt = max(time.perf_counter() - t0, 1e-6)
    policy_sps = num_policy_steps / dt
    return {
        "name": "MuJoCo CPU (1 env)",
        "num_envs": 1,
        "policy_steps_per_sec": round(policy_sps, 1),
        "physics_steps_per_sec": round(policy_sps * env.substeps, 1),
        "elapsed_s": round(dt, 3),
    }


def benchmark_cpu_multiproc(num_envs: int = 4, steps_per_env: int = 150) -> Dict[str, Any]:
    vec = SubprocVecTron1Env(
        num_envs=num_envs,
        config=EnvConfig(use_mjx_model=True, domain_randomization=False),
        seed=0,
    )
    try:
        vec.reset()
        actions = np.zeros((num_envs, 8), dtype=np.float32)
        for _ in range(10):
            vec.step(actions)
        t0 = time.perf_counter()
        for _ in range(steps_per_env):
            vec.step(actions)
        dt = max(time.perf_counter() - t0, 1e-6)
        policy_sps = (num_envs * steps_per_env) / dt
        return {
            "name": f"MuJoCo CPU MultiProc ({num_envs} envs)",
            "num_envs": int(num_envs),
            "policy_steps_per_sec": round(policy_sps, 1),
            "physics_steps_per_sec": round(policy_sps * 10, 1),
            "elapsed_s": round(dt, 3),
        }
    finally:
        vec.close()


def benchmark_mjx_parallel(env_counts: List[int] = (64, 256), policy_steps: int = 30) -> List[Dict[str, Any]]:
    if not HAS_MJX:
        return []
    import jax
    import jax.numpy as jnp

    env = Tron1MJXEnv(MJXEnvConfig(control_substeps=10))
    results: List[Dict[str, Any]] = []
    backend = str(jax.default_backend())

    for n_envs in env_counts:
        keys = jax.random.split(jax.random.PRNGKey(n_envs), n_envs)
        state = env.reset_batch(keys)
        actions = jnp.zeros((n_envs, env.act_dim), dtype=jnp.float32)

        # JIT warmup
        t_c0 = time.perf_counter()
        state = env.step_batch(state, actions)
        jax.block_until_ready(state.obs)
        compile_s = time.perf_counter() - t_c0

        t0 = time.perf_counter()
        for _ in range(policy_steps):
            state = env.step_batch(state, actions)
        jax.block_until_ready(state.obs)
        dt = max(time.perf_counter() - t0, 1e-6)

        policy_sps = (n_envs * policy_steps) / dt
        results.append(
            {
                "name": f"MuJoCo MJX JAX-{backend.upper()} ({n_envs} envs)",
                "num_envs": int(n_envs),
                "backend": backend,
                "jit_compile_s": round(compile_s, 3),
                "policy_steps_per_sec": round(policy_sps, 1),
                "physics_steps_per_sec": round(policy_sps * env.cfg.control_substeps, 1),
                "elapsed_s": round(dt, 3),
            }
        )
    return results


def run_full_throughput_benchmark(
    onnx_path: Optional[str] = None,
    cpu_procs: List[int] = (4, 8),
    mjx_env_counts: List[int] = (64, 256),
) -> Dict[str, Any]:
    """Run complete P1 simulation scaling + ONNX runtime latency profiling."""
    rows: List[Dict[str, Any]] = [benchmark_cpu_single()]
    for n in cpu_procs:
        rows.append(benchmark_cpu_multiproc(num_envs=n))
    rows.extend(benchmark_mjx_parallel(env_counts=list(mjx_env_counts)))

    latency = None
    if onnx_path:
        rt = PolicyRuntime(onnx_path, backend="onnx")
        latency = rt.benchmark_latency(obs_dim=34, iters=1000)

    return {
        "platform": platform.platform(),
        "processor": platform.machine(),
        "simulation_scaling": rows,
        "onnx_inference_latency": latency,
    }
