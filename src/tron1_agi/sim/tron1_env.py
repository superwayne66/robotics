"""Gymnasium-compatible MuJoCo locomotion environment for LimX TRON1 wheel-biped.

Features:
- 50 Hz policy control rate over 500 Hz (0.002s) physics substeps.
- Residual leg joint PD + actuated wheel torque/velocity stabilization.
- Velocity tracking (vx, wz) and target base height tracking.
- Curriculum levels (0: balance/low-speed, 1: multi-speed + yaw + pushes, 2: strong DR + pushes).
- Domain randomization (ground friction, body mass scaling, actuator gain jitter, obs noise).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from tron1_agi.paths import tron1_mjcf_path, tron1_mjx_mjcf_path


LEG_JOINT_INDICES = (0, 1, 2, 4, 5, 6)  # abad_L, hip_L, knee_L, abad_R, hip_R, knee_R
WHEEL_JOINT_INDICES = (3, 7)            # wheel_L, wheel_R

# Nominal standing leg pose solved for exact wheel-under-COM equilibrium on TRON1:
# wheel_x = -0.0011m, subtree_com_x = -0.0011m, base_z = 0.795m -> wheel_z = 0.1275m
# [abad_L, hip_L, knee_L, wheel_L, abad_R, hip_R, knee_R, wheel_R]
NOMINAL_Q = np.array([0.0, 0.25, 0.60, 0.0, 0.0, -0.25, -0.60, 0.0], dtype=np.float32)
NOMINAL_BASE_Z = 0.795
# Nominal LQR pitch prior (leaves ~0.06 rad unmodeled gravity-sag offset for residual RL to learn)
PITCH_PRIOR = 0.030


def quat_to_rpy(quat: np.ndarray) -> Tuple[float, float, float]:
    """Convert MuJoCo [w, x, y, z] quaternion to (roll, pitch, yaw) radians."""
    qw, qx, qy, qz = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    roll = float(np.arctan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy)))
    sinp = np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)
    pitch = float(np.arcsin(sinp))
    yaw = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
    return roll, pitch, yaw


def quat_rotate_inverse(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate world-frame vector into body frame using inverse of [w, x, y, z]."""
    w = quat[0]
    u = quat[1:4]
    # Inverse rotation uses -u
    t = 2.0 * np.cross(-u, vec)
    return vec + w * t + np.cross(-u, t)


@dataclass
class EnvConfig:
    xml_path: Optional[str] = None
    use_mjx_model: bool = True
    control_hz: float = 50.0
    episode_seconds: float = 6.0
    curriculum_level: int = 1
    domain_randomization: bool = True
    push_interval_s: float = 2.0
    push_impulse_xy: float = 3.5
    leg_kp: float = 140.0
    leg_kd: float = 8.0
    wheel_kd: float = 1.6
    wheel_balance_kp: float = 42.0
    wheel_balance_kd: float = 6.5
    action_scale_leg: float = 0.12
    action_scale_wheel: float = 8.0
    obs_noise_std: float = 0.015
    target_height_default: float = 0.76
    fall_height_thr: float = 0.42
    fall_tilt_rad: float = 0.90


class Tron1LocomotionEnv(gym.Env):
    """TRON1 wheel-legged locomotion & push-recovery MuJoCo environment."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, config: Optional[EnvConfig] = None, seed: Optional[int] = None) -> None:
        super().__init__()
        self.cfg = config or EnvConfig()
        xml = self.cfg.xml_path or str(
            tron1_mjx_mjcf_path() if self.cfg.use_mjx_model else tron1_mjcf_path()
        )
        self.model = mujoco.MjModel.from_xml_path(xml)
        self.data = mujoco.MjData(self.model)

        self._base_body_mass = self.model.body_mass.copy()
        self._base_geom_friction = self.model.geom_friction.copy()
        self._actuator_gain_scale = np.ones(self.model.nu, dtype=np.float32)

        self.sim_dt = float(self.model.opt.timestep)
        self.control_dt = 1.0 / float(self.cfg.control_hz)
        self.substeps = max(1, int(round(self.control_dt / self.sim_dt)))
        self.max_steps = max(1, int(round(self.cfg.episode_seconds * self.cfg.control_hz)))
        self.push_every_steps = max(1, int(round(self.cfg.push_interval_s * self.cfg.control_hz)))

        self.obs_dim = 34
        self.act_dim = 8
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.act_dim,), dtype=np.float32
        )

        self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._prev_action = np.zeros(self.act_dim, dtype=np.float32)
        self._command = np.array([0.0, 0.0, self.cfg.target_height_default], dtype=np.float32)
        self._pushes_survived = 0
        self._pushes_applied = 0
        self._curriculum_level = int(self.cfg.curriculum_level)
        self._base_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_Link")

    def set_curriculum_level(self, level: int) -> None:
        self._curriculum_level = int(np.clip(level, 0, 2))

    def _apply_domain_randomization(self) -> None:
        if not self.cfg.domain_randomization:
            self.model.body_mass[:] = self._base_body_mass
            self.model.geom_friction[:] = self._base_geom_friction
            self._actuator_gain_scale[:] = 1.0
            return

        scale = 0.08 + 0.06 * self._curriculum_level
        mass_mult = self._rng.uniform(1.0 - scale, 1.0 + scale, size=self._base_body_mass.shape)
        self.model.body_mass[:] = self._base_body_mass * mass_mult

        fric_mult = self._rng.uniform(0.65, 1.35)
        self.model.geom_friction[:, 0] = self._base_geom_friction[:, 0] * fric_mult

        self._actuator_gain_scale = self._rng.uniform(0.90, 1.10, size=self.model.nu).astype(np.float32)

    def _sample_command(self, fixed_command: Optional[np.ndarray] = None) -> np.ndarray:
        if fixed_command is not None:
            return np.asarray(fixed_command, dtype=np.float32).copy()
        if self._curriculum_level == 0:
            vx = float(self._rng.uniform(-0.25, 0.35))
            wz = float(self._rng.uniform(-0.25, 0.25))
            h = float(self.cfg.target_height_default)
        elif self._curriculum_level == 1:
            vx = float(self._rng.uniform(-0.45, 0.70))
            wz = float(self._rng.uniform(-0.60, 0.60))
            h = float(self._rng.uniform(0.72, 0.80))
        else:
            vx = float(self._rng.uniform(-0.60, 0.90))
            wz = float(self._rng.uniform(-0.90, 0.90))
            h = float(self._rng.uniform(0.68, 0.81))
        return np.array([vx, wz, h], dtype=np.float32)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        options = options or {}
        self._apply_domain_randomization()
        mujoco.mj_resetData(self.model, self.data)

        # Initialize upright wheel-standing pose at exact wheel-under-COM equilibrium
        self.data.qpos[0:3] = [0.0, 0.0, NOMINAL_BASE_Z]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        jitter = self._rng.uniform(-0.025, 0.025, size=8) if self.cfg.domain_randomization else np.zeros(8)
        self.data.qpos[7:15] = NOMINAL_Q + jitter
        self.data.qpos[10] = 0.0  # wheel_L
        self.data.qpos[14] = 0.0  # wheel_R
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self._step_count = 0
        self._prev_action[:] = 0.0
        self._pushes_survived = 0
        self._pushes_applied = 0
        self._command = self._sample_command(options.get("command"))

        obs = self._get_obs()
        return obs, self._get_info(fallen=False, reward_terms={})

    def _get_obs(self) -> np.ndarray:
        quat = self.data.qpos[3:7].copy()
        grav_body = quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0], dtype=np.float64))
        lin_vel_body = quat_rotate_inverse(quat, self.data.qvel[0:3].copy())
        ang_vel_body = self.data.qvel[3:6].copy()

        q_joints = self.data.qpos[7:15].copy()
        qd_joints = self.data.qvel[6:14].copy()
        leg_q_err = np.array([q_joints[i] - NOMINAL_Q[i] for i in LEG_JOINT_INDICES], dtype=np.float32)

        obs = np.concatenate(
            [
                grav_body.astype(np.float32),                 # 3
                (ang_vel_body * 0.25).astype(np.float32),     # 3
                (lin_vel_body * 0.5).astype(np.float32),      # 3
                leg_q_err,                                    # 6
                (qd_joints * 0.1).astype(np.float32),         # 8
                self._prev_action.astype(np.float32),         # 8
                self._command.astype(np.float32),             # 3
            ]
        )
        if self.cfg.domain_randomization and self.cfg.obs_noise_std > 0.0:
            obs = obs + self._rng.normal(0.0, self.cfg.obs_noise_std, size=obs.shape).astype(np.float32)
        return obs

    def _compute_ctrl(self, action: np.ndarray) -> np.ndarray:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        q = self.data.qpos[7:15]
        qd = self.data.qvel[6:14]
        roll, pitch, _yaw = quat_to_rpy(self.data.qpos[3:7])
        wx, wy, wz = float(self.data.qvel[3]), float(self.data.qvel[4]), float(self.data.qvel[5])

        # Height offset: negative dh bends hip/knee deeper to crouch while keeping wheel under COM
        dh = float(np.clip(self._command[2] - self.cfg.target_height_default, -0.18, 0.06))
        q_nom = NOMINAL_Q.copy()
        q_nom[1] -= 2.0 * dh   # hip_L (+angle = flex forward/crouch)
        q_nom[2] -= 3.8 * dh   # knee_L (+angle = deeper knee bend)
        q_nom[5] += 2.0 * dh   # hip_R (mirrored)
        q_nom[6] += 3.8 * dh   # knee_R (mirrored)

        tau = np.zeros(8, dtype=np.float32)

        # 6 leg joints: residual target PD around nominal posture
        for idx in LEG_JOINT_INDICES:
            q_des = float(q_nom[idx]) + float(act[idx]) * self.cfg.action_scale_leg
            tau[idx] = self.cfg.leg_kp * (q_des - float(q[idx])) - self.cfg.leg_kd * float(qd[idx])

        # 2 wheel joints: LQR-style wheeled inverted pendulum pitch-velocity controller + RL residual torque
        vx_cmd, wz_cmd = float(self._command[0]), float(self._command[1])
        lin_vel_body = quat_rotate_inverse(self.data.qpos[3:7], self.data.qvel[0:3])
        vx_body = float(lin_vel_body[0])

        # Positive pitch offset leans torso forward relative to nominal LQR pitch prior
        pitch_des = PITCH_PRIOR + float(np.clip(0.28 * (vx_cmd - vx_body), -0.22, 0.22))
        tau_pitch = (
            self.cfg.wheel_balance_kp * (pitch - pitch_des)
            + self.cfg.wheel_balance_kd * wy
        )
        tau_yaw = 5.0 * (wz_cmd - wz)

        tau[3] = tau_pitch - tau_yaw + float(act[3]) * self.cfg.action_scale_wheel
        tau[7] = tau_pitch + tau_yaw + float(act[7]) * self.cfg.action_scale_wheel

        tau = tau * self._actuator_gain_scale
        ctrl_lo = self.model.actuator_ctrlrange[:, 0]
        ctrl_hi = self.model.actuator_ctrlrange[:, 1]
        return np.clip(tau, ctrl_lo, ctrl_hi)

    def apply_external_push(self, dv_xy: Optional[Tuple[float, float]] = None) -> Tuple[float, float]:
        """Apply instantaneous horizontal velocity impulse to base_Link for push recovery."""
        if dv_xy is None:
            mag = self.cfg.push_impulse_xy * (0.5 + 0.5 * self._curriculum_level)
            angle = float(self._rng.uniform(0.0, 2.0 * np.pi))
            # Convert impulse (N*s) to delta-v using total robot mass (~19 kg)
            dv = mag / 19.0
            dvx, dvy = float(dv * np.cos(angle)), float(dv * np.sin(angle))
        else:
            dvx, dvy = float(dv_xy[0]), float(dv_xy[1])
        self.data.qvel[0] += dvx
        self.data.qvel[1] += dvy
        self._pushes_applied += 1
        return dvx, dvy

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self._step_count += 1

        # Periodic push disturbance for push-recovery training
        pushed_now = False
        if (
            self.cfg.domain_randomization
            and self._curriculum_level >= 1
            and self._step_count > 15
            and (self._step_count % self.push_every_steps == 0)
        ):
            self.apply_external_push()
            pushed_now = True

        for _ in range(self.substeps):
            self.data.ctrl[:] = self._compute_ctrl(act)
            mujoco.mj_step(self.model, self.data)

        finite = bool(np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel)))
        if not finite:
            obs = np.zeros(self.obs_dim, dtype=np.float32)
            return obs, -10.0, True, False, self._get_info(fallen=True, reward_terms={"nan": -10.0})

        quat = self.data.qpos[3:7]
        roll, pitch, _yaw = quat_to_rpy(quat)
        base_z = float(self.data.xpos[self._base_bid, 2]) if self._base_bid >= 0 else float(self.data.qpos[2])
        lin_vel_body = quat_rotate_inverse(quat, self.data.qvel[0:3])
        wz = float(self.data.qvel[5])

        fallen = (
            base_z < self.cfg.fall_height_thr
            or abs(roll) > self.cfg.fall_tilt_rad
            or abs(pitch) > self.cfg.fall_tilt_rad
        )
        if not fallen and pushed_now:
            self._pushes_survived += 1

        # Shaped reward terms
        vx_err = float(lin_vel_body[0] - self._command[0])
        vy_err = float(lin_vel_body[1])
        wz_err = float(wz - self._command[1])
        h_err = float(base_z - self._command[2])

        r_vel = 1.5 * float(np.exp(-2.5 * (vx_err * vx_err)))
        r_yaw = 0.75 * float(np.exp(-2.0 * (wz_err * wz_err)))
        r_height = 0.5 * float(np.exp(-20.0 * (h_err * h_err)))
        r_upright = -1.2 * (roll * roll + pitch * pitch)
        r_lat = -0.25 * (vy_err * vy_err)
        r_act_rate = -0.04 * float(np.sum((act - self._prev_action) ** 2))
        r_torque = -1e-4 * float(np.sum(self.data.ctrl ** 2))
        r_alive = 0.35 if not fallen else -6.0

        reward = float(r_vel + r_yaw + r_height + r_upright + r_lat + r_act_rate + r_torque + r_alive)
        self._prev_action = act.copy()

        terminated = bool(fallen)
        truncated = bool(self._step_count >= self.max_steps and not terminated)

        reward_terms = {
            "r_vel": r_vel,
            "r_yaw": r_yaw,
            "r_height": r_height,
            "r_upright": r_upright,
            "r_alive": r_alive,
            "vx_err": abs(vx_err),
            "wz_err": abs(wz_err),
        }
        return self._get_obs(), reward, terminated, truncated, self._get_info(fallen=fallen, reward_terms=reward_terms)

    def _get_info(self, fallen: bool, reward_terms: Dict[str, float]) -> Dict[str, Any]:
        roll, pitch, yaw = quat_to_rpy(self.data.qpos[3:7])
        base_z = float(self.data.xpos[self._base_bid, 2]) if self._base_bid >= 0 else float(self.data.qpos[2])
        lin_vel_body = quat_rotate_inverse(self.data.qpos[3:7], self.data.qvel[0:3])
        return {
            "step": self._step_count,
            "fallen": fallen,
            "base_pos": self.data.qpos[0:3].copy(),
            "base_z": base_z,
            "rpy": (roll, pitch, yaw),
            "vx_body": float(lin_vel_body[0]),
            "vy_body": float(lin_vel_body[1]),
            "wz": float(self.data.qvel[5]),
            "command": self._command.copy(),
            "pushes_applied": self._pushes_applied,
            "pushes_survived": self._pushes_survived,
            "reward_terms": reward_terms,
        }
