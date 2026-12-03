"""JAX + MuJoCo MJX GPU-parallel vectorized environment for TRON1 locomotion.

Designed for high-throughput parallel rollouts (vmap + jit + lax.scan) on CUDA GPUs
(1024-4096 envs) as well as Apple Silicon / CPU benchmarking (64-512 envs).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Optional, Tuple

import mujoco
import numpy as np

from tron1_agi.paths import tron1_mjx_mjcf_path
from tron1_agi.sim.tron1_env import NOMINAL_BASE_Z, NOMINAL_Q

try:
    import jax
    import jax.numpy as jnp
    from mujoco import mjx

    HAS_MJX = True
except ImportError:  # pragma: no cover
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    mjx = None  # type: ignore[assignment]
    HAS_MJX = False


class MJXEnvState(NamedTuple):
    data: object  # mjx.Data
    obs: object   # jnp.ndarray (34,)
    reward: object
    done: object
    step_count: object
    prev_action: object
    command: object
    rng: object


@dataclass
class MJXEnvConfig:
    control_substeps: int = 10   # 0.002s * 10 = 0.02s (50 Hz)
    episode_length: int = 300    # 6.0 s
    leg_kp: float = 140.0
    leg_kd: float = 8.0
    wheel_balance_kp: float = 42.0
    wheel_balance_kd: float = 6.5
    action_scale_leg: float = 0.12
    action_scale_wheel: float = 8.0
    target_height: float = 0.76
    fall_height_thr: float = 0.42
    fall_tilt_rad: float = 0.90


def _quat_rotate_inverse_jax(q, v):
    w = q[0]
    u = q[1:4]
    t = 2.0 * jnp.cross(-u, v)
    return v + w * t + jnp.cross(-u, t)


def _quat_to_rpy_jax(q):
    qw, qx, qy, qz = q[0], q[1], q[2], q[3]
    roll = jnp.arctan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    sinp = jnp.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)
    pitch = jnp.arcsin(sinp)
    yaw = jnp.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return roll, pitch, yaw


class Tron1MJXEnv:
    """Vectorized JAX/MJX TRON1 wheel-legged environment."""

    obs_dim = 34
    act_dim = 8

    def __init__(self, config: Optional[MJXEnvConfig] = None, xml_path: Optional[str] = None) -> None:
        if not HAS_MJX:
            raise RuntimeError("MJX backend requires `jax` and `mujoco-mjx`. Install with `pip install -e .[mjx]`.")
        self.cfg = config or MJXEnvConfig()
        path = xml_path or str(tron1_mjx_mjcf_path())
        self.mj_model = mujoco.MjModel.from_xml_path(path)
        self.mjx_model = mjx.put_model(self.mj_model)
        self._nominal_q = jnp.asarray(NOMINAL_Q, dtype=jnp.float32)
        self._ctrl_lo = jnp.asarray(self.mj_model.actuator_ctrlrange[:, 0], dtype=jnp.float32)
        self._ctrl_hi = jnp.asarray(self.mj_model.actuator_ctrlrange[:, 1], dtype=jnp.float32)
        self._leg_indices = jnp.array([0, 1, 2, 4, 5, 6], dtype=jnp.int32)

        # Build initial template data
        init_d = mujoco.MjData(self.mj_model)
        init_d.qpos[0:3] = [0.0, 0.0, NOMINAL_BASE_Z]
        init_d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        init_d.qpos[7:15] = NOMINAL_Q
        init_d.qvel[:] = 0.0
        mujoco.mj_forward(self.mj_model, init_d)
        self._init_qpos = jnp.asarray(init_d.qpos, dtype=jnp.float32)
        self._init_qvel = jnp.asarray(init_d.qvel, dtype=jnp.float32)

        # Precompile batched reset & step
        self.reset_batch = jax.jit(jax.vmap(self.reset_single))
        self.step_batch = jax.jit(jax.vmap(self.step_single))

    def _compute_obs(self, data, prev_action, command):
        quat = data.qpos[3:7]
        grav_body = _quat_rotate_inverse_jax(quat, jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32))
        lin_vel_body = _quat_rotate_inverse_jax(quat, data.qvel[0:3])
        ang_vel_body = data.qvel[3:6]
        q_joints = data.qpos[7:15]
        qd_joints = data.qvel[6:14]
        leg_q_err = (q_joints - self._nominal_q)[self._leg_indices]
        return jnp.concatenate(
            [
                grav_body,
                ang_vel_body * 0.25,
                lin_vel_body * 0.5,
                leg_q_err,
                qd_joints * 0.1,
                prev_action,
                command,
            ]
        )

    def _compute_ctrl(self, data, action, command):
        act = jnp.clip(action, -1.0, 1.0)
        q = data.qpos[7:15]
        qd = data.qvel[6:14]
        _roll, pitch, _yaw = _quat_to_rpy_jax(data.qpos[3:7])
        wy = data.qvel[4]
        wz = data.qvel[5]
        lin_vel_body = _quat_rotate_inverse_jax(data.qpos[3:7], data.qvel[0:3])
        vx_body = lin_vel_body[0]

        dh = jnp.clip(command[2] - self.cfg.target_height, -0.18, 0.06)
        q_nom = self._nominal_q + jnp.array([0.0, -2.0 * dh, -3.8 * dh, 0.0, 0.0, 2.0 * dh, 3.8 * dh, 0.0])

        q_des = q_nom + act * self.cfg.action_scale_leg
        tau_leg = self.cfg.leg_kp * (q_des - q) - self.cfg.leg_kd * qd

        pitch_des = 0.030 + jnp.clip(0.28 * (command[0] - vx_body), -0.22, 0.22)
        tau_pitch = self.cfg.wheel_balance_kp * (pitch - pitch_des) + self.cfg.wheel_balance_kd * wy
        tau_yaw = 5.0 * (command[1] - wz)
        tau_wl = tau_pitch - tau_yaw + act[3] * self.cfg.action_scale_wheel
        tau_wr = tau_pitch + tau_yaw + act[7] * self.cfg.action_scale_wheel

        tau = tau_leg.at[3].set(tau_wl).at[7].set(tau_wr)
        return jnp.clip(tau, self._ctrl_lo, self._ctrl_hi)

    def reset_single(self, rng) -> MJXEnvState:
        rng, k_q, k_vx, k_wz = jax.random.split(rng, 4)
        data = mjx.make_data(self.mjx_model)
        jitter = jax.random.uniform(k_q, shape=(8,), minval=-0.02, maxval=0.02)
        jitter = jitter.at[3].set(0.0).at[7].set(0.0)
        qpos = self._init_qpos.at[7:15].add(jitter)
        data = data.replace(qpos=qpos, qvel=self._init_qvel)
        data = mjx.forward(self.mjx_model, data)

        vx_cmd = jax.random.uniform(k_vx, minval=-0.45, maxval=0.65)
        wz_cmd = jax.random.uniform(k_wz, minval=-0.50, maxval=0.50)
        command = jnp.array([vx_cmd, wz_cmd, self.cfg.target_height], dtype=jnp.float32)
        prev_action = jnp.zeros((self.act_dim,), dtype=jnp.float32)
        obs = self._compute_obs(data, prev_action, command)
        return MJXEnvState(
            data=data,
            obs=obs,
            reward=jnp.float32(0.0),
            done=jnp.bool_(False),
            step_count=jnp.int32(0),
            prev_action=prev_action,
            command=command,
            rng=rng,
        )

    def step_single(self, state: MJXEnvState, action) -> MJXEnvState:
        act = jnp.clip(action, -1.0, 1.0)

        def substep_fn(data, _):
            ctrl = self._compute_ctrl(data, act, state.command)
            data = data.replace(ctrl=ctrl)
            data = mjx.step(self.mjx_model, data)
            return data, None

        data, _ = jax.lax.scan(substep_fn, state.data, None, length=self.cfg.control_substeps)

        finite = jnp.all(jnp.isfinite(data.qpos)) & jnp.all(jnp.isfinite(data.qvel))
        roll, pitch, _yaw = _quat_to_rpy_jax(data.qpos[3:7])
        base_z = data.qpos[2]
        lin_vel_body = _quat_rotate_inverse_jax(data.qpos[3:7], data.qvel[0:3])
        wz = data.qvel[5]

        fallen = (~finite) | (base_z < self.cfg.fall_height_thr) | (jnp.abs(roll) > self.cfg.fall_tilt_rad) | (
            jnp.abs(pitch) > self.cfg.fall_tilt_rad
        )
        step_count = state.step_count + 1
        truncated = step_count >= self.cfg.episode_length
        done = fallen | truncated

        vx_err = lin_vel_body[0] - state.command[0]
        vy_err = lin_vel_body[1]
        wz_err = wz - state.command[1]
        h_err = base_z - state.command[2]

        r_vel = 1.5 * jnp.exp(-2.5 * vx_err * vx_err)
        r_yaw = 0.75 * jnp.exp(-2.0 * wz_err * wz_err)
        r_height = 0.5 * jnp.exp(-20.0 * h_err * h_err)
        r_upright = -1.2 * (roll * roll + pitch * pitch)
        r_lat = -0.25 * (vy_err * vy_err)
        r_act_rate = -0.04 * jnp.sum((act - state.prev_action) ** 2)
        r_alive = jnp.where(fallen, -6.0, 0.35)
        reward = jnp.where(finite, r_vel + r_yaw + r_height + r_upright + r_lat + r_act_rate + r_alive, -10.0)

        next_obs = jnp.where(finite, self._compute_obs(data, act, state.command), jnp.zeros((self.obs_dim,), dtype=jnp.float32))
        next_state = MJXEnvState(
            data=data,
            obs=next_obs,
            reward=reward,
            done=done,
            step_count=step_count,
            prev_action=act,
            command=state.command,
            rng=state.rng,
        )

        # Auto-reset finished environments seamlessly inside jit/vmap
        rng_reset, rng_keep = jax.random.split(state.rng)
        reset_st = self.reset_single(rng_reset)
        next_state = jax.tree_util.tree_map(
            lambda r_val, n_val: jnp.where(done, r_val, n_val),
            reset_st._replace(reward=reward, done=done),
            next_state._replace(rng=rng_keep),
        )
        return next_state
