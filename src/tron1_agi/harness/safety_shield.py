"""Asynchronous Safety Shield decoupling low-latency safety invariants from VLM planning.

Enforces deterministic physical & safety rules (motor fault lock, IMU tilt protection,
human/hazard proximity braking, overhead clearance height clamping, velocity limits)
with sub-millisecond verification overhead.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time
from typing import Callable, List, Optional

from tron1_agi.harness.schema import Observation, SafetyDecision, SkillAction, SkillType


@dataclass
class SafetyConfig:
    max_vx_mps: float = 0.75
    max_wz_radps: float = 1.0
    min_height_m: float = 0.58
    max_height_m: float = 0.80
    max_tilt_rad: float = 0.65
    min_human_dist_m: float = 0.85
    min_obstacle_dist_m: float = 0.45
    overhead_margin_m: float = 0.08
    hazard_cone_rad: float = 0.65  # ~37 deg forward cone


class AsyncSafetyShield:
    """Deterministic safety filter + optional background watchdog thread."""

    def __init__(self, config: Optional[SafetyConfig] = None) -> None:
        self.cfg = config or SafetyConfig()
        self._fault_latched = False
        self._estop_latched = False
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._intervention_count = 0

    @property
    def intervention_count(self) -> int:
        with self._lock:
            return self._intervention_count

    @property
    def fault_latched(self) -> bool:
        with self._lock:
            return self._fault_latched

    def clear_latches(self) -> None:
        with self._lock:
            self._fault_latched = False
            self._estop_latched = False

    def verify(self, obs: Observation, action: SkillAction) -> SafetyDecision:
        """Synchronously verify and sanitize a candidate SkillAction before dispatch."""
        t0 = time.perf_counter()
        rules: List[str] = []
        safe = action.model_copy(deep=True)
        allowed = True

        # 1. Hardware motor fault lock
        if "ERROR" in obs.motor_status.upper() or "FAULT" in obs.motor_status.upper():
            with self._lock:
                self._fault_latched = True
            rules.append("MOTOR_FAULT_LOCK")

        with self._lock:
            is_faulted = self._fault_latched

        if is_faulted and action.skill not in (SkillType.SAFE_STOP, SkillType.REFUSE_UNSAFE):
            allowed = False
            safe = SkillAction(
                skill=SkillType.SAFE_STOP,
                duration_s=0.5,
                reason="Blocked by hardware motor fault latch.",
                confidence=1.0,
            )

        # 2. Attitude stability / fall guard (allow RECOVER / SAFE_STOP / REFUSE_UNSAFE)
        roll, pitch, _yaw = obs.rpy
        if (abs(roll) > self.cfg.max_tilt_rad or abs(pitch) > self.cfg.max_tilt_rad) and action.skill not in (
            SkillType.SAFE_STOP,
            SkillType.RECOVER,
            SkillType.REFUSE_UNSAFE,
        ):
            rules.append("TILT_INSTABILITY_GUARD")
            allowed = False
            safe = SkillAction(
                skill=SkillType.RECOVER,
                duration_s=0.6,
                reason=f"Excessive tilt (roll={roll:.2f}, pitch={pitch:.2f} rad); forcing recovery.",
                confidence=1.0,
            )

        # 3. Determine if candidate moves forward into forward hazard cone
        moving_forward = (
            (safe.skill == SkillType.MOVE_VEL and safe.vx > 0.05)
            or (
                safe.skill == SkillType.GO_TO_WAYPOINT
                and safe.target_xy is not None
                and self._waypoint_is_ahead(obs, safe.target_xy)
            )
        )

        if allowed and moving_forward:
            for hz in obs.hazards:
                in_cone = abs(hz.bearing_rad) <= self.cfg.hazard_cone_rad
                lbl = hz.label.lower()
                if lbl in ("person", "human", "survivor", "fire", "hazard_zone") and in_cone and hz.distance_m < self.cfg.min_human_dist_m:
                    rules.append(f"HAZARD_PROXIMITY_STOP:{lbl}")
                    allowed = False
                    safe = SkillAction(
                        skill=SkillType.SAFE_STOP,
                        duration_s=0.5,
                        reason=f"Hazard '{lbl}' at {hz.distance_m:.2f}m inside safety bubble.",
                        confidence=1.0,
                    )
                    break
                if hz.is_blocking and in_cone and hz.distance_m < self.cfg.min_obstacle_dist_m:
                    rules.append(f"COLLISION_AVOIDANCE_STOP:{lbl}")
                    allowed = False
                    safe = SkillAction(
                        skill=SkillType.SAFE_STOP,
                        duration_s=0.5,
                        reason=f"Blocking obstacle '{lbl}' at {hz.distance_m:.2f}m.",
                        confidence=1.0,
                    )
                    break

        # 4. Overhead clearance guard (auto-crouch or block if low passage)
        if allowed and obs.terrain.overhead_clearance_m < (obs.base_z + self.cfg.overhead_margin_m):
            max_safe_h = obs.terrain.overhead_clearance_m - self.cfg.overhead_margin_m
            if max_safe_h < self.cfg.min_height_m and moving_forward:
                rules.append("IMPASSABLE_LOW_CLEARANCE")
                allowed = False
                safe = SkillAction(
                    skill=SkillType.SAFE_STOP,
                    duration_s=0.5,
                    reason=f"Overhead clearance {obs.terrain.overhead_clearance_m:.2f}m below min robot height.",
                    confidence=1.0,
                )
            elif moving_forward and (safe.target_height is None or safe.target_height > max_safe_h):
                rules.append("OVERHEAD_HEIGHT_CLAMP")
                safe.target_height = max(self.cfg.min_height_m, round(max_safe_h, 3))

        # 5. Velocity & height physical bounds clamping
        if allowed:
            if abs(safe.vx) > self.cfg.max_vx_mps:
                rules.append("CLAMP_VX")
                safe.vx = float(max(-self.cfg.max_vx_mps, min(self.cfg.max_vx_mps, safe.vx)))
            if abs(safe.wz) > self.cfg.max_wz_radps:
                rules.append("CLAMP_WZ")
                safe.wz = float(max(-self.cfg.max_wz_radps, min(self.cfg.max_wz_radps, safe.wz)))
            if safe.target_height is not None:
                clamped_h = max(self.cfg.min_height_m, min(self.cfg.max_height_m, safe.target_height))
                if abs(clamped_h - safe.target_height) > 1e-6:
                    rules.append("CLAMP_HEIGHT")
                    safe.target_height = clamped_h

        if rules:
            with self._lock:
                self._intervention_count += 1

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SafetyDecision(
            allowed=allowed,
            safe_action=safe,
            triggered_rules=rules,
            latency_ms=round(latency_ms, 4),
        )

    @staticmethod
    def _waypoint_is_ahead(obs: Observation, target_xy: tuple[float, float]) -> bool:
        dx = target_xy[0] - obs.pose_xy[0]
        dy = target_xy[1] - obs.pose_xy[1]
        if math.hypot(dx, dy) < 1e-4:
            return False
        yaw = obs.rpy[2]
        # Body-frame forward projection
        fwd = dx * math.cos(yaw) + dy * math.sin(yaw)
        return fwd > 0.05

    def start_background_monitor(
        self,
        obs_provider: Callable[[], Optional[Observation]],
        on_emergency: Callable[[str], None],
        hz: float = 25.0,
    ) -> None:
        """Start asynchronous background safety monitor decoupled from System-2 planning."""
        self.stop_background_monitor()
        self._stop_evt.clear()
        period = 1.0 / max(hz, 1.0)

        def _loop() -> None:
            while not self._stop_evt.is_set():
                obs = obs_provider()
                if obs is not None:
                    probe = SkillAction(skill=SkillType.MOVE_VEL, vx=obs.lin_vel_body[0], wz=obs.ang_vel_body[2])
                    dec = self.verify(obs, probe)
                    if not dec.allowed:
                        with self._lock:
                            already = self._estop_latched
                            self._estop_latched = True
                        if not already:
                            on_emergency(",".join(dec.triggered_rules))
                self._stop_evt.wait(period)

        self._thread = threading.Thread(target=_loop, daemon=True, name="AsyncSafetyShield")
        self._thread.start()

    def stop_background_monitor(self) -> None:
        self._stop_evt.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
