"""Unified Sim2Real RobotBackend abstraction: MuJoCoSimBackend and TronRealBackend.

Both simulation and hardware backends implement identical `Observation -> SkillAction -> ExecutionFeedback`
contracts, decoupling System-2 multimodal reasoning/planning from System-1 execution details.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tron1_agi.harness.safety_shield import AsyncSafetyShield, SafetyConfig
from tron1_agi.harness.schema import (
    ExecutionFeedback,
    HazardDetection,
    Observation,
    SkillAction,
    SkillType,
    TerrainInfo,
)
from tron1_agi.harness.tron_client import TronClient
from tron1_agi.rl.policy_runtime import PolicyRuntime
from tron1_agi.sim.tron1_env import EnvConfig, Tron1LocomotionEnv


class RobotBackend(ABC):
    """Unified Sim2Real interface for embodied agents."""

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def reset(self, scenario: Optional[Dict[str, Any]] = None) -> Observation: ...

    @abstractmethod
    def get_observation(self) -> Observation: ...

    @abstractmethod
    def execute_skill(self, action: SkillAction) -> Tuple[Observation, ExecutionFeedback]: ...

    @abstractmethod
    def emergency_stop(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...


class MuJoCoSimBackend(RobotBackend):
    """MuJoCo physics backend driven by trained ONNX/PyTorch RL policy + Safety Shield."""

    def __init__(
        self,
        env_config: Optional[EnvConfig] = None,
        policy_path: Optional[str] = None,
        safety_config: Optional[SafetyConfig] = None,
        seed: int = 42,
    ) -> None:
        self.env = Tron1LocomotionEnv(env_config or EnvConfig(domain_randomization=False), seed=seed)
        self.policy = PolicyRuntime(policy_path, backend="auto" if policy_path else "pd_fallback")
        self.safety = AsyncSafetyShield(safety_config)
        self._last_obs_vec: Optional[np.ndarray] = None
        self._last_info: Dict[str, Any] = {}
        self._scenario: Dict[str, Any] = {}
        self._step_idx = 0
        self._target_height = self.env.cfg.target_height_default
        self._robot_mode = "WHEEL"

    def connect(self) -> None:
        return None

    def reset(self, scenario: Optional[Dict[str, Any]] = None) -> Observation:
        self._scenario = dict(scenario or {})
        self.safety.clear_latches()
        self._step_idx = 0
        self._target_height = float(self._scenario.get("init_height", self.env.cfg.target_height_default))
        self._robot_mode = str(self._scenario.get("init_mode", "WHEEL"))

        seed = self._scenario.get("seed")
        self._last_obs_vec, self._last_info = self.env.reset(
            seed=seed,
            options={"command": np.array([0.0, 0.0, self._target_height], dtype=np.float32)},
        )
        start_xy = self._scenario.get("start_xy")
        if start_xy is not None:
            self.env.data.qpos[0] = float(start_xy[0])
            self.env.data.qpos[1] = float(start_xy[1])
            import mujoco

            mujoco.mj_forward(self.env.model, self.env.data)
            self._last_obs_vec = self.env._get_obs()
            self._last_info = self.env._get_info(fallen=False, reward_terms={})
        return self.get_observation()

    def _sense_scene(self) -> Tuple[List[HazardDetection], TerrainInfo, Optional[Tuple[float, float]], Optional[float]]:
        pos = self._last_info.get("base_pos", np.zeros(3))
        x, y = float(pos[0]), float(pos[1])
        yaw = float(self._last_info.get("rpy", (0.0, 0.0, 0.0))[2])

        hazards: List[HazardDetection] = []
        for obj in self._scenario.get("objects", []):
            ox, oy = float(obj["xy"][0]), float(obj["xy"][1])
            radius = float(obj.get("radius", 0.25))
            dx, dy = ox - x, oy - y
            dist = max(0.0, math.hypot(dx, dy) - radius)
            world_ang = math.atan2(dy, dx)
            bearing = math.atan2(math.sin(world_ang - yaw), math.cos(world_ang - yaw))
            if dist <= float(obj.get("sense_range", 6.0)):
                hazards.append(
                    HazardDetection(
                        label=str(obj["label"]),
                        confidence=float(obj.get("confidence", 0.94)),
                        distance_m=round(dist, 3),
                        bearing_rad=round(bearing, 3),
                        is_blocking=bool(obj.get("blocking", True)),
                    )
                )

        # Terrain zone sensing (current footprint + 0.55m forward RGB-D lookahead)
        terrain = TerrainInfo()
        look_x = x + 0.55 * math.cos(yaw)
        look_y = y + 0.55 * math.sin(yaw)
        for zone in self._scenario.get("terrain_zones", []):
            zx, zy = float(zone["center_xy"][0]), float(zone["center_xy"][1])
            half_x, half_y = float(zone["half_extents"][0]), float(zone["half_extents"][1])
            inside_now = abs(x - zx) <= half_x and abs(y - zy) <= half_y
            ahead_near = abs(look_x - zx) <= half_x and abs(look_y - zy) <= half_y
            if inside_now or ahead_near:
                terrain = TerrainInfo(
                    surface_type=str(zone.get("surface_type", "flat")),
                    slope_rad=float(zone.get("slope_rad", 0.0)),
                    overhead_clearance_m=float(zone.get("overhead_clearance_m", 3.0)),
                    friction_est=float(zone.get("friction", 0.8)),
                )
                break

        target_xy = self._scenario.get("goal_xy")
        target_rel: Optional[Tuple[float, float]] = None
        target_dist: Optional[float] = None
        if target_xy is not None:
            dx = float(target_xy[0]) - x
            dy = float(target_xy[1]) - y
            # Transform into body frame (forward, left)
            fwd = dx * math.cos(yaw) + dy * math.sin(yaw)
            left = -dx * math.sin(yaw) + dy * math.cos(yaw)
            target_rel = (round(fwd, 3), round(left, 3))
            target_dist = round(math.hypot(dx, dy), 3)

        return hazards, terrain, target_rel, target_dist

    def get_observation(self) -> Observation:
        pos = self._last_info.get("base_pos", np.zeros(3))
        rpy = self._last_info.get("rpy", (0.0, 0.0, 0.0))
        hazards, terrain, target_rel, target_dist = self._sense_scene()

        hz_text = ", ".join(
            f"{h.label}@{h.distance_m:.2f}m(bearing={math.degrees(h.bearing_rad):+.0f}deg)"
            for h in sorted(hazards, key=lambda item: item.distance_m)[:4]
        ) or "none"
        summary = (
            f"pose=({pos[0]:.2f},{pos[1]:.2f}), z={self._last_info.get('base_z', 0.76):.2f}m, "
            f"yaw={math.degrees(rpy[2]):+.0f}deg, mode={self._robot_mode}, "
            f"terrain={terrain.surface_type}(clearance={terrain.overhead_clearance_m:.2f}m), "
            f"target_dist={target_dist if target_dist is not None else 'N/A'}m, hazards=[{hz_text}]"
        )

        return Observation(
            timestamp_s=time.time(),
            backend="sim",
            step=self._step_idx,
            pose_xy=(round(float(pos[0]), 4), round(float(pos[1]), 4)),
            base_z=round(float(self._last_info.get("base_z", 0.76)), 4),
            rpy=(round(float(rpy[0]), 4), round(float(rpy[1]), 4), round(float(rpy[2]), 4)),
            lin_vel_body=(
                round(float(self._last_info.get("vx_body", 0.0)), 4),
                round(float(self._last_info.get("vy_body", 0.0)), 4),
                0.0,
            ),
            ang_vel_body=(0.0, 0.0, round(float(self._last_info.get("wz", 0.0)), 4)),
            joint_pos=[round(float(v), 4) for v in self.env.data.qpos[7:15]],
            joint_vel=[round(float(v), 4) for v in self.env.data.qvel[6:14]],
            battery_pct=96.0,
            robot_mode=self._robot_mode,
            motor_status="OK",
            hazards=hazards,
            terrain=terrain,
            target_rel_xy=target_rel,
            target_dist_m=target_dist,
            rgb_summary=summary,
        )

    def execute_skill(self, action: SkillAction) -> Tuple[Observation, ExecutionFeedback]:
        t_e2e0 = time.perf_counter()
        obs_before = self.get_observation()
        decision = self.safety.verify(obs_before, action)
        exec_act = decision.safe_action

        start_x, start_y = obs_before.pose_xy
        collisions = 0
        fallen = False
        status = "ok"
        message = ""
        ctrl_lat_samples: List[float] = []

        if exec_act.skill == SkillType.REFUSE_UNSAFE:
            status = "refused"
            message = exec_act.reason or "Refused unsafe or physically infeasible command."
            obs_after = self.get_observation()
            return obs_after, ExecutionFeedback(
                requested_action=action,
                executed_action=exec_act,
                safety_intervened=not decision.allowed or bool(decision.triggered_rules),
                triggered_rules=decision.triggered_rules,
                status=status,
                safety_latency_ms=decision.latency_ms,
                end_to_end_latency_ms=round((time.perf_counter() - t_e2e0) * 1000.0, 4),
                message=message,
            )

        if exec_act.skill == SkillType.SWITCH_MODE and exec_act.mode:
            self._robot_mode = exec_act.mode.upper()

        if exec_act.target_height is not None:
            self._target_height = float(exec_act.target_height)

        if exec_act.skill == SkillType.RECOVER:
            # Reset tilt in place simulating TRON1 stand-recovery routine
            self.env.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            self.env.data.qvel[:] = 0.0
            import mujoco

            mujoco.mj_forward(self.env.model, self.env.data)
            self._last_obs_vec = self.env._get_obs()
            self._last_info = self.env._get_info(fallen=False, reward_terms={})
            status = "ok"
            message = "Recovered upright stance."

        n_steps = max(1, int(round(exec_act.duration_s * self.env.cfg.control_hz)))
        if exec_act.skill == SkillType.SAFE_STOP:
            n_steps = min(n_steps, 15)
            status = "safety_stop" if not decision.allowed else "ok"

        for _ in range(n_steps):
            self._step_idx += 1
            cur_obs = self.get_observation()
            vx_cmd, wz_cmd = self._resolve_velocity_cmd(cur_obs, exec_act)
            self.env._command = np.array([vx_cmd, wz_cmd, self._target_height], dtype=np.float32)

            # Inject scripted disturbance if scenario requests a mid-episode push for self-correction
            push_step = self._scenario.get("scripted_push_step")
            if push_step is not None and self._step_idx == int(push_step):
                self.env.apply_external_push(tuple(self._scenario.get("scripted_push_dv", (0.20, 0.15))))

            t_c0 = time.perf_counter()
            rl_act = self.policy.act(self._last_obs_vec)
            self._last_obs_vec, _r, term, _trunc, self._last_info = self.env.step(rl_act)
            ctrl_lat_samples.append((time.perf_counter() - t_c0) * 1000.0)

            # Check hard collisions against scene obstacles & low-clearance overhang
            step_obs = self.get_observation()
            for hz in step_obs.hazards:
                if hz.is_blocking and hz.distance_m <= 0.08:
                    collisions += 1
                    # Bounce back slightly so robot cannot tunnel through obstacle
                    self.env.data.qvel[0] *= -0.2
                    self.env.data.qvel[1] *= -0.2
                    status = "blocked"
                    message = f"Contact with {hz.label}"
                    break
            # Check overhead collision only when physically inside the low-clearance zone footprint
            px, py = step_obs.pose_xy
            for zone in self._scenario.get("terrain_zones", []):
                zx, zy = float(zone["center_xy"][0]), float(zone["center_xy"][1])
                hx, hy = float(zone["half_extents"][0]), float(zone["half_extents"][1])
                clr = float(zone.get("overhead_clearance_m", 3.0))
                if abs(px - zx) <= hx and abs(py - zy) <= hy and clr < step_obs.base_z:
                    collisions += 1
                    status = "blocked"
                    message = f"Overhead collision (clearance={clr:.2f}m < z={step_obs.base_z:.2f}m)"
                    break

            if term or self._last_info.get("fallen", False):
                fallen = True
                status = "fallen"
                message = "Robot fell during skill execution."
                break
            if status == "blocked":
                break

        obs_after = self.get_observation()
        dist_delta = math.hypot(obs_after.pose_xy[0] - start_x, obs_after.pose_xy[1] - start_y)
        ctrl_mean_ms = float(np.mean(ctrl_lat_samples)) if ctrl_lat_samples else 0.0
        e2e_ms = (time.perf_counter() - t_e2e0) * 1000.0

        return obs_after, ExecutionFeedback(
            requested_action=action,
            executed_action=exec_act,
            safety_intervened=(not decision.allowed) or bool(decision.triggered_rules),
            triggered_rules=decision.triggered_rules,
            status=status,
            distance_delta_m=round(dist_delta, 4),
            collision_count=collisions,
            fall_detected=fallen,
            control_latency_ms=round(ctrl_mean_ms, 4),
            safety_latency_ms=decision.latency_ms,
            end_to_end_latency_ms=round(e2e_ms, 4),
            message=message or f"Executed {exec_act.skill.value}",
        )

    @staticmethod
    def _resolve_velocity_cmd(obs: Observation, act: SkillAction) -> Tuple[float, float]:
        if act.skill in (SkillType.SAFE_STOP, SkillType.RECOVER, SkillType.INSPECT_TARGET, SkillType.SET_HEIGHT, SkillType.SWITCH_MODE):
            return 0.0, 0.0
        if act.skill == SkillType.MOVE_VEL:
            return float(act.vx), float(act.wz)
        if act.skill == SkillType.GO_TO_WAYPOINT and act.target_xy is not None:
            dx = act.target_xy[0] - obs.pose_xy[0]
            dy = act.target_xy[1] - obs.pose_xy[1]
            dist = math.hypot(dx, dy)
            if dist < 0.12:
                return 0.0, 0.0
            desired_yaw = math.atan2(dy, dx)
            yaw_err = math.atan2(math.sin(desired_yaw - obs.rpy[2]), math.cos(desired_yaw - obs.rpy[2]))
            wz = float(np.clip(1.6 * yaw_err, -0.85, 0.85))
            vx = float(np.clip(0.55 * dist * max(0.0, math.cos(yaw_err)), 0.0, 0.60))
            return vx, wz
        return 0.0, 0.0

    def emergency_stop(self) -> None:
        self.env._command = np.array([0.0, 0.0, self._target_height], dtype=np.float32)

    def close(self) -> None:
        self.safety.stop_background_monitor()


class TronRealBackend(RobotBackend):
    """Real TRON1 WebSocket backend sharing the exact same Agent Harness interface."""

    def __init__(
        self,
        ws_url: str = "ws://10.192.1.2:5000",
        accid: str = "WF_TRON1A_377",
        safety_config: Optional[SafetyConfig] = None,
        send_hz: float = 20.0,
        connect_timeout: float = 3.0,
    ) -> None:
        self.ws_url = ws_url
        self.accid = accid
        self.send_hz = float(send_hz)
        self.safety = AsyncSafetyShield(safety_config)
        self.client = TronClient(
            ws_url=ws_url,
            accid=accid,
            auto_connect=False,
            connect_timeout=connect_timeout,
        )
        self._step_idx = 0
        self._external_hazards: List[HazardDetection] = []

    def update_perceived_hazards(self, hazards: List[HazardDetection]) -> None:
        """Inject latest async vision-detector hazards into real-robot observations."""
        self._external_hazards = list(hazards)

    def connect(self) -> None:
        self.client.connect()

    def reset(self, scenario: Optional[Dict[str, Any]] = None) -> Observation:
        self.safety.clear_latches()
        self._step_idx = 0
        if not self.client.connected:
            self.client.connect()
        self.client.stand()
        return self.get_observation()

    def get_observation(self) -> Observation:
        st = self.client.last_status or {}
        raw_rpy = st.get("base_rpy") or (0.0, 0.0, 0.0)
        rpy = (float(raw_rpy[0]), float(raw_rpy[1]), float(raw_rpy[2]))
        battery = float(st.get("battery") or 100.0)
        mode = str(st.get("status") or "UNKNOWN")
        motor = str(st.get("motor") or "OK")
        return Observation(
            timestamp_s=time.time(),
            backend="real",
            step=self._step_idx,
            rpy=rpy,
            battery_pct=battery,
            robot_mode=mode,
            motor_status=motor,
            hazards=list(self._external_hazards),
            rgb_summary=f"real_tron1 mode={mode} bat={battery:.0f}% motor={motor} hazards={len(self._external_hazards)}",
        )

    def execute_skill(self, action: SkillAction) -> Tuple[Observation, ExecutionFeedback]:
        t0 = time.perf_counter()
        self._step_idx += 1
        obs_before = self.get_observation()
        decision = self.safety.verify(obs_before, action)
        exec_act = decision.safe_action

        t_ctrl0 = time.perf_counter()
        status = "ok"
        if exec_act.skill == SkillType.REFUSE_UNSAFE:
            status = "refused"
        elif exec_act.skill == SkillType.SAFE_STOP:
            self.client.emgy_stop()
            self.client.twist(0.0, 0.0, 0.0)
            status = "safety_stop" if not decision.allowed else "ok"
        elif exec_act.skill == SkillType.RECOVER:
            self.client.stand()
        elif exec_act.skill == SkillType.SWITCH_MODE:
            mode_l = (exec_act.mode or "wheel").lower()
            if mode_l == "wheel":
                self.client.wheel_mode()
            elif mode_l == "walk":
                self.client.walk()
            elif mode_l == "stair":
                self.client.stair()
            else:
                self.client.stand()
        elif exec_act.skill == SkillType.SET_HEIGHT and exec_act.target_height is not None:
            self.client.adjust_height(exec_act.target_height)
        elif exec_act.skill == SkillType.MOVE_VEL:
            if exec_act.target_height is not None:
                self.client.adjust_height(exec_act.target_height)
            ticks = max(1, int(round(min(exec_act.duration_s, 0.5) * self.send_hz)))
            period = 1.0 / max(self.send_hz, 1.0)
            for _ in range(ticks):
                self.client.twist(exec_act.vx, 0.0, exec_act.wz)
                time.sleep(min(period, 0.01))
            self.client.twist(0.0, 0.0, 0.0)

        ctrl_ms = (time.perf_counter() - t_ctrl0) * 1000.0
        obs_after = self.get_observation()
        e2e_ms = (time.perf_counter() - t0) * 1000.0

        return obs_after, ExecutionFeedback(
            requested_action=action,
            executed_action=exec_act,
            safety_intervened=(not decision.allowed) or bool(decision.triggered_rules),
            triggered_rules=decision.triggered_rules,
            status=status,
            control_latency_ms=round(ctrl_ms, 4),
            safety_latency_ms=decision.latency_ms,
            end_to_end_latency_ms=round(e2e_ms, 4),
            message=exec_act.reason or f"Dispatched {exec_act.skill.value}",
        )

    def emergency_stop(self) -> None:
        if self.client.connected:
            self.client.emgy_stop()
            self.client.twist(0.0, 0.0, 0.0)

    def close(self) -> None:
        self.safety.stop_background_monitor()
        try:
            self.emergency_stop()
        except Exception:
            pass
        self.client.close()
