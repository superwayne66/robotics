"""Strongly-typed Pydantic schemas shared across Simulation and Real-Robot backends."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


class SkillType(str, Enum):
    MOVE_VEL = "move_vel"
    GO_TO_WAYPOINT = "go_to_waypoint"
    SET_HEIGHT = "set_height"
    SWITCH_MODE = "switch_mode"
    INSPECT_TARGET = "inspect_target"
    SAFE_STOP = "safe_stop"
    RECOVER = "recover"
    REFUSE_UNSAFE = "refuse_unsafe"


class HazardDetection(BaseModel):
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    distance_m: float = Field(ge=0.0)
    bearing_rad: float = 0.0
    is_blocking: bool = False
    bbox_xyxy: Optional[Tuple[int, int, int, int]] = None


class TerrainInfo(BaseModel):
    surface_type: str = "flat"  # flat | ramp | debris | low_clearance | hazard_zone
    slope_rad: float = 0.0
    overhead_clearance_m: float = 3.0
    friction_est: float = 0.8


class Observation(BaseModel):
    timestamp_s: float
    backend: str  # "sim" | "real"
    step: int = 0
    pose_xy: Tuple[float, float] = (0.0, 0.0)
    base_z: float = 0.76
    rpy: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    lin_vel_body: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    ang_vel_body: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    joint_pos: List[float] = Field(default_factory=lambda: [0.0] * 8)
    joint_vel: List[float] = Field(default_factory=lambda: [0.0] * 8)
    battery_pct: float = 100.0
    robot_mode: str = "WHEEL"
    motor_status: str = "OK"
    hazards: List[HazardDetection] = Field(default_factory=list)
    terrain: TerrainInfo = Field(default_factory=TerrainInfo)
    target_rel_xy: Optional[Tuple[float, float]] = None
    target_dist_m: Optional[float] = None
    rgb_summary: str = ""
    extra: Dict[str, Any] = Field(default_factory=dict)


class SkillAction(BaseModel):
    skill: SkillType
    vx: float = 0.0
    wz: float = 0.0
    target_xy: Optional[Tuple[float, float]] = None
    target_height: Optional[float] = None
    mode: Optional[str] = None
    duration_s: float = Field(default=0.8, ge=0.05, le=5.0)
    reason: str = ""
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class SafetyDecision(BaseModel):
    allowed: bool
    safe_action: SkillAction
    triggered_rules: List[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class ExecutionFeedback(BaseModel):
    requested_action: SkillAction
    executed_action: SkillAction
    safety_intervened: bool = False
    triggered_rules: List[str] = Field(default_factory=list)
    status: str = "ok"  # ok | blocked | fallen | timeout | safety_stop | refused | fault_locked
    distance_delta_m: float = 0.0
    collision_count: int = 0
    fall_detected: bool = False
    control_latency_ms: float = 0.0
    safety_latency_ms: float = 0.0
    end_to_end_latency_ms: float = 0.0
    message: str = ""


class TelemetryRecord(BaseModel):
    episode_id: str
    step_idx: int
    observation: Observation
    thought: str = ""
    feedback: ExecutionFeedback
    planner_latency_ms: float = 0.0
    verifier_score: Optional[float] = None
