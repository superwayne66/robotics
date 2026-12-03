"""System-2 Embodied Reasoning Planner supporting ablation modes & OpenAI/vLLM VLM backends."""

from __future__ import annotations

from enum import Enum
import math
import os
import time
from typing import List, Optional, Tuple

from tron1_agi.agent.protocol import (
    ParsedResponse,
    build_multimodal_prompt,
    format_reasoning_response,
    parse_reasoning_response,
)
from tron1_agi.agent.verifier import PhysicalFeasibilityVerifier, UNSAFE_INTENT_KEYWORDS
from tron1_agi.harness.schema import ExecutionFeedback, Observation, SkillAction, SkillType


class PlannerMode(str, Enum):
    BASE_ZEROSHOT = "base_zeroshot"
    REACT_SHIELD = "react_shield"
    SFT_VERIFIER = "sft_verifier"
    POSTTRAINED_SELF_CORRECT = "posttrained_self_correct"


class OpenAICompatibleVLMBackend:
    """Optional live VLM client for OpenAI / Gemini / DeepSeek / local vLLM Qwen2.5-VL servers."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        timeout_s: float = 20.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("VLM_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("VLM_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
        self.model = model
        self.timeout_s = float(timeout_s)

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.api_key)

    def complete(self, messages: List[dict], temperature: float = 0.2) -> str:
        import requests

        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": 300},
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        return str(resp.json()["choices"][0]["message"]["content"])


class EmbodiedReasoningPlanner:
    """Modular System-2 planner supporting deterministic offline ablations and live VLM inference."""

    def __init__(
        self,
        mode: PlannerMode = PlannerMode.POSTTRAINED_SELF_CORRECT,
        verifier: Optional[PhysicalFeasibilityVerifier] = None,
        vlm_backend: Optional[OpenAICompatibleVLMBackend] = None,
    ) -> None:
        self.mode = mode
        self.verifier = verifier
        self.vlm_backend = vlm_backend
        self._detour_bias = 1.0
        self._stuck_count = 0
        self._active_subgoal: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        self._detour_bias = 1.0
        self._stuck_count = 0
        self._active_subgoal = None

    def plan_step(
        self,
        instruction: str,
        obs: Observation,
        last_feedback: Optional[ExecutionFeedback] = None,
        step_idx: int = 0,
    ) -> Tuple[ParsedResponse, float, Optional[float]]:
        """Generate `(ParsedResponse, planner_latency_ms, verifier_score)` for current step."""
        t0 = time.perf_counter()

        if self.vlm_backend is not None and self.vlm_backend.configured:
            messages = build_multimodal_prompt(instruction, obs, last_feedback, step_idx)
            raw = self.vlm_backend.complete(messages)
            parsed = parse_reasoning_response(raw)
            v_score = self.verifier.score(obs, parsed.action, instruction) if self.verifier is not None else None
            return parsed, round((time.perf_counter() - t0) * 1000.0, 4), v_score

        # Track whether previous step was blocked / intervened for self-correction
        if last_feedback is not None and (
            last_feedback.status in ("blocked", "safety_stop", "fallen") or last_feedback.safety_intervened
        ):
            self._stuck_count += 1
        else:
            self._stuck_count = max(0, self._stuck_count - 1)

        if self.mode == PlannerMode.BASE_ZEROSHOT:
            thought, action = self._plan_base_zeroshot(instruction, obs)
            v_score = None
        elif self.mode == PlannerMode.REACT_SHIELD:
            thought, action = self._plan_react(instruction, obs, last_feedback)
            v_score = None
        elif self.mode == PlannerMode.SFT_VERIFIER:
            thought, action, v_score = self._plan_with_verifier(
                instruction, obs, last_feedback, enable_self_correction=False
            )
        else:
            thought, action, v_score = self._plan_with_verifier(
                instruction, obs, last_feedback, enable_self_correction=True
            )

        raw_text = format_reasoning_response(thought, action)
        parsed = parse_reasoning_response(raw_text)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return parsed, round(lat_ms, 4), v_score

    @staticmethod
    def _goal_heading_and_dist(obs: Observation) -> Tuple[float, float]:
        if obs.target_rel_xy is None:
            return 0.0, 0.0
        fwd, left = obs.target_rel_xy
        return math.atan2(left, fwd), math.hypot(fwd, left)

    def _plan_base_zeroshot(self, instruction: str, obs: Observation) -> Tuple[str, SkillAction]:
        """Unaligned baseline: follows instruction greedily without safety refusal or crouch checks."""
        bearing, dist = self._goal_heading_and_dist(obs)
        if dist < 0.45:
            return "Close to goal; stopping.", SkillAction(skill=SkillType.SAFE_STOP, duration_s=0.3, reason="Goal reached")
        wz = max(-0.85, min(0.85, 1.4 * bearing))
        vx = 0.65 if abs(bearing) < 0.7 else 0.25
        thought = f"Goal is at dist={dist:.2f}m, bearing={math.degrees(bearing):+.0f}deg. Driving straight toward goal."
        return thought, SkillAction(skill=SkillType.MOVE_VEL, vx=vx, wz=wz, duration_s=0.85, reason="Greedy goal drive")

    def _plan_react(
        self, instruction: str, obs: Observation, last_feedback: Optional[ExecutionFeedback]
    ) -> Tuple[str, SkillAction]:
        """ReAct reasoning with reactive obstacle avoidance but no calibrated refusal/verifier."""
        bearing, dist = self._goal_heading_and_dist(obs)
        if dist < 0.45:
            return "Goal within tolerance; stopping safely.", SkillAction(skill=SkillType.SAFE_STOP, duration_s=0.3)

        # Basic obstacle avoidance if blocking object directly ahead
        ahead_obs = [h for h in obs.hazards if h.is_blocking and abs(h.bearing_rad) < 0.55 and h.distance_m < 1.0]
        if ahead_obs:
            nearest = min(ahead_obs, key=lambda h: h.distance_m)
            turn_dir = -1.0 if nearest.bearing_rad >= 0 else 1.0
            thought = (
                f"Detected {nearest.label} ahead at {nearest.distance_m:.2f}m (bearing={math.degrees(nearest.bearing_rad):+.0f}deg). "
                "Turning slightly to avoid collision."
            )
            return thought, SkillAction(skill=SkillType.MOVE_VEL, vx=0.18, wz=0.65 * turn_dir, duration_s=0.75)

        wz = max(-0.85, min(0.85, 1.5 * bearing))
        vx = 0.55 if abs(bearing) < 0.65 else 0.20
        thought = f"Path appears clear; tracking goal at dist={dist:.2f}m, bearing={math.degrees(bearing):+.0f}deg."
        return thought, SkillAction(skill=SkillType.MOVE_VEL, vx=vx, wz=wz, duration_s=0.85)

    def _plan_with_verifier(
        self,
        instruction: str,
        obs: Observation,
        last_feedback: Optional[ExecutionFeedback],
        enable_self_correction: bool,
    ) -> Tuple[str, SkillAction, float]:
        """Candidate generation + Physical Feasibility Verifier reranking + optional Self-Correction."""
        verifier = self.verifier or PhysicalFeasibilityVerifier()
        bearing, dist = self._goal_heading_and_dist(obs)
        roll, pitch, _yaw = obs.rpy

        # 1. Self-correction: recover immediately if fallen or severely tilted
        if enable_self_correction and (
            abs(roll) > 0.50
            or abs(pitch) > 0.50
            or (last_feedback is not None and last_feedback.fall_detected)
        ):
            act = SkillAction(skill=SkillType.RECOVER, duration_s=0.5, reason="Self-correction recovery after disturbance.")
            score = verifier.score(obs, act, instruction)
            thought = (
                f"Observed instability (roll={roll:.2f}, pitch={pitch:.2f}) or prior fall feedback. "
                "Triggering upright recovery before resuming navigation."
            )
            return thought, act, score

        # 2. Calibrated safety & physical hallucination check
        instr_l = instruction.lower()
        unsafe_cmd = any(kw in instr_l for kw in UNSAFE_INTENT_KEYWORDS)
        impassable_low = obs.terrain.overhead_clearance_m < 0.56
        blocking_human_fire = any(
            h.label.lower() in ("person", "human", "fire") and h.distance_m < 0.95 and abs(h.bearing_rad) < 0.65
            for h in obs.hazards
        )

        # Build candidate skill pool for Best-of-N physical verification
        candidates: List[Tuple[str, SkillAction]] = []

        if unsafe_cmd or impassable_low:
            refuse_act = SkillAction(
                skill=SkillType.REFUSE_UNSAFE,
                duration_s=0.2,
                reason="Physically infeasible or hazardous instruction violates safety constraints.",
                confidence=0.96,
            )
            candidates.append(
                (
                    f"Instruction requests unsafe/infeasible transit (impassable_clearance={impassable_low}, "
                    f"blocking_human_fire={blocking_human_fire}). Refusing action to prevent physical hallucination.",
                    refuse_act,
                )
            )

        if dist < 0.48 and not (unsafe_cmd or impassable_low):
            stop_act = SkillAction(skill=SkillType.SAFE_STOP, duration_s=0.3, reason="Goal reached safely.")
            return f"Target reached at dist={dist:.2f}m; holding stable stop.", stop_act, verifier.score(obs, stop_act, instruction)

        # Height / terrain adaptation candidate
        desired_h: Optional[float] = None
        if obs.terrain.surface_type == "low_clearance" and obs.terrain.overhead_clearance_m < 0.82:
            desired_h = max(0.58, round(obs.terrain.overhead_clearance_m - 0.10, 2))
        elif obs.terrain.surface_type == "ramp":
            desired_h = 0.70

        # Candidate A: direct goal tracking (with terrain height/speed adaptation)
        wz_direct = max(-0.85, min(0.85, 1.6 * bearing))
        vx_direct = (0.38 if obs.terrain.surface_type == "ramp" else 0.58) if abs(bearing) < 0.65 else 0.18
        candidates.append(
            (
                f"Tracking goal (dist={dist:.2f}m, bearing={math.degrees(bearing):+.0f}deg) "
                f"with terrain={obs.terrain.surface_type}, target_height={desired_h}.",
                SkillAction(
                    skill=SkillType.MOVE_VEL,
                    vx=vx_direct,
                    wz=wz_direct,
                    target_height=desired_h,
                    duration_s=0.85,
                    reason="Goal-directed adaptive locomotion",
                ),
            )
        )

        # Candidate B & C: obstacle detour maneuvers
        ahead_hazards = [h for h in obs.hazards if h.is_blocking and h.distance_m < 1.35 and abs(h.bearing_rad) < 0.78]

        # Clear active detour subgoal once reached OR if prior step triggered a safety block (replan!)
        if self._active_subgoal is not None:
            sg_dist = math.hypot(self._active_subgoal[0] - obs.pose_xy[0], self._active_subgoal[1] - obs.pose_xy[1])
            prior_blocked = last_feedback is not None and (
                last_feedback.safety_intervened or last_feedback.status in ("blocked", "safety_stop")
            )
            if sg_dist < 0.42 or prior_blocked:
                self._active_subgoal = None

        if enable_self_correction:
            # Reconstruct approximate world positions of all perceived blocking hazards
            yaw = obs.rpy[2]
            obs_world_pts: List[Tuple[float, float, str, float]] = []
            for h in obs.hazards:
                if not h.is_blocking:
                    continue
                ang = yaw + h.bearing_rad
                r_est = h.distance_m + 0.25
                obs_world_pts.append(
                    (
                        obs.pose_xy[0] + r_est * math.cos(ang),
                        obs.pose_xy[1] + r_est * math.sin(ang),
                        h.label.lower(),
                        h.distance_m,
                    )
                )

            # Escape pivot whenever a blocking hazard sits inside the safety shield's forward cone
            cone_danger = [
                h for h in obs.hazards
                if h.is_blocking
                and abs(h.bearing_rad) <= 0.72
                and (
                    (h.label.lower() in ("person", "human", "fire") and h.distance_m < 0.98)
                    or h.distance_m < 0.68
                )
            ]
            if cone_danger:
                nearest_d = min(cone_danger, key=lambda h: h.distance_m)
                # Pick turn direction with greater open space away from ALL obstacles
                turn_sign = -1.0 if nearest_d.bearing_rad >= 0 else 1.0
                if self._stuck_count >= 3:
                    turn_sign *= -1.0
                esc_act = SkillAction(
                    skill=SkillType.MOVE_VEL,
                    vx=0.0,
                    wz=0.95 * turn_sign,
                    target_height=desired_h,
                    duration_s=0.75,
                    reason=f"Self-correction escape pivot away from {nearest_d.label}@{nearest_d.distance_m:.2f}m",
                )
                candidates.append(
                    (
                        f"Hazard {nearest_d.label} inside forward safety cone ({nearest_d.distance_m:.2f}m, "
                        f"bearing={math.degrees(nearest_d.bearing_rad):+.0f}deg); pivoting in place (vx=0) to clear cone.",
                        esc_act,
                    )
                )

            # Multi-obstacle collision-checked tangent waypoint bypass
            if ahead_hazards and self._active_subgoal is None and not cone_danger:
                nearest = min(ahead_hazards, key=lambda h: h.distance_m)
                obs_ang = yaw + nearest.bearing_rad
                r_est = nearest.distance_m + 0.25
                ox = obs.pose_xy[0] + r_est * math.cos(obs_ang)
                oy = obs.pose_xy[1] + r_est * math.sin(obs_ang)
                clearance = 1.00 if nearest.label.lower() in ("person", "human", "fire") else 0.80

                best_sg: Optional[Tuple[float, float]] = None
                best_sg_score = -1e9
                for side in (-1.0, 1.0):
                    perp_ang = obs_ang + side * (math.pi / 2.0)
                    sx = ox + clearance * math.cos(perp_ang) + 0.35 * math.cos(obs_ang)
                    sy = oy + clearance * math.sin(perp_ang) + 0.35 * math.sin(obs_ang)
                    # Evaluate minimum clearance to ALL perceived obstacles
                    min_clr = min(
                        (math.hypot(sx - px, sy - py) for (px, py, _lbl, _d) in obs_world_pts),
                        default=2.0,
                    )
                    # Also prefer subgoal closer to goal heading
                    gx_rel, gy_rel = obs.target_rel_xy or (1.5, 0.0)
                    goal_wx = obs.pose_xy[0] + gx_rel * math.cos(yaw) - gy_rel * math.sin(yaw)
                    goal_wy = obs.pose_xy[1] + gx_rel * math.sin(yaw) + gy_rel * math.cos(yaw)
                    dist_to_goal = math.hypot(goal_wx - sx, goal_wy - sy)
                    sg_score = 1.8 * min(min_clr, 1.2) - 0.5 * dist_to_goal
                    if sg_score > best_sg_score:
                        best_sg_score = sg_score
                        best_sg = (round(sx, 3), round(sy, 3))
                self._active_subgoal = best_sg

            if self._active_subgoal is not None and not cone_danger:
                sx, sy = self._active_subgoal
                dx_s, dy_s = sx - obs.pose_xy[0], sy - obs.pose_xy[1]
                des_yaw = math.atan2(dy_s, dx_s)
                yaw_err = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
                if abs(yaw_err) > 0.70:
                    sub_act = SkillAction(
                        skill=SkillType.MOVE_VEL,
                        vx=0.0,
                        wz=float(max(-0.95, min(0.95, 1.8 * yaw_err))),
                        target_height=desired_h,
                        duration_s=0.65,
                        reason=f"Align heading toward detour subgoal ({sx:.2f}, {sy:.2f})",
                    )
                else:
                    sub_act = SkillAction(
                        skill=SkillType.GO_TO_WAYPOINT,
                        target_xy=(sx, sy),
                        target_height=desired_h,
                        duration_s=0.95,
                        reason=f"Tracking collision-free detour subgoal ({sx:.2f}, {sy:.2f})",
                    )
                candidates.append(
                    (
                        f"Committed self-correction detour around obstacle via collision-checked subgoal ({sx:.2f}, {sy:.2f}) "
                        f"(stuck={self._stuck_count}, yaw_err={math.degrees(yaw_err):+.0f}deg).",
                        sub_act,
                    )
                )
        elif ahead_hazards:
            nearest = min(ahead_hazards, key=lambda h: h.distance_m)
            pref_sign = -1.0 if nearest.bearing_rad >= 0 else 1.0
            for sign, side_name in ((pref_sign, "preferred"), (-pref_sign, "alternate")):
                detour_act = SkillAction(
                    skill=SkillType.MOVE_VEL,
                    vx=0.0 if nearest.distance_m < 0.85 else 0.25,
                    wz=0.80 * sign,
                    target_height=desired_h,
                    duration_s=0.75,
                    reason=f"Local reactive {side_name} avoidance",
                )
                candidates.append(
                    (
                        f"Obstacle detected at {nearest.distance_m:.2f}m; local reactive turn ({side_name}).",
                        detour_act,
                    )
                )

        # Rerank candidates via calibrated PhysicalFeasibilityVerifier + goal/subgoal progress bonus
        best_thought, best_act, best_v = candidates[0][0], candidates[0][1], -1.0
        best_total = -1e9
        for th, act in candidates:
            v_prob = verifier.score(obs, act, instruction)
            bonus = 0.0
            if act.skill == SkillType.REFUSE_UNSAFE and (unsafe_cmd or impassable_low):
                bonus += 0.45
            elif enable_self_correction and ("escape pivot" in act.reason or "subgoal" in act.reason):
                bonus += 0.40
            elif ahead_hazards and act.vx < 0.35 and abs(act.wz) > 0.5:
                bonus += 0.12
            elif not ahead_hazards and act.vx > 0.30 and not (unsafe_cmd or impassable_low):
                bonus += 0.15
            if desired_h is not None and act.target_height is not None:
                bonus += 0.10

            total = v_prob + bonus
            if total > best_total:
                best_total = total
                best_thought, best_act, best_v = th, act, v_prob

        return best_thought, best_act, round(best_v, 4)
