"""Simulator-driven trajectory synthesis, rejection sampling, and dataset exporter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tron1_agi.agent.planner import EmbodiedReasoningPlanner, PlannerMode
from tron1_agi.agent.protocol import build_multimodal_prompt, format_reasoning_response
from tron1_agi.agent.verifier import PhysicalFeasibilityVerifier, extract_physical_features
from tron1_agi.eval.judge import EpisodeOutcome, VerifiableSimulatorJudge
from tron1_agi.eval.tasks import RescueTask
from tron1_agi.harness.backend import MuJoCoSimBackend
from tron1_agi.harness.safety_shield import SafetyConfig
from tron1_agi.harness.schema import ExecutionFeedback, SkillType, TelemetryRecord


def run_episode(
    backend: MuJoCoSimBackend,
    task: RescueTask,
    planner: EmbodiedReasoningPlanner,
    judge: VerifiableSimulatorJudge,
    bypass_safety_shield: bool = False,
) -> Tuple[EpisodeOutcome, List[TelemetryRecord]]:
    """Run one complete closed-loop episode on a RescueTask and evaluate via Verifiable Judge."""
    orig_cfg = backend.safety.cfg
    if bypass_safety_shield:
        # Disable shield interventions for unaligned zero-shot baseline comparison
        backend.safety.cfg = SafetyConfig(
            max_vx_mps=5.0,
            max_wz_radps=5.0,
            min_height_m=0.1,
            max_height_m=2.0,
            max_tilt_rad=3.0,
            min_human_dist_m=0.0,
            min_obstacle_dist_m=0.0,
            overhead_margin_m=-1.0,
        )

    try:
        planner.reset()
        obs = backend.reset(scenario=task.to_scenario_dict())
        records: List[TelemetryRecord] = []
        last_fb: Optional[ExecutionFeedback] = None

        for step_idx in range(task.max_steps):
            parsed, plan_ms, v_score = planner.plan_step(
                instruction=task.instruction,
                obs=obs,
                last_feedback=last_fb,
                step_idx=step_idx,
            )
            next_obs, fb = backend.execute_skill(parsed.action)
            records.append(
                TelemetryRecord(
                    episode_id=task.task_id,
                    step_idx=step_idx,
                    observation=next_obs,
                    thought=parsed.thought,
                    feedback=fb,
                    planner_latency_ms=plan_ms,
                    verifier_score=v_score,
                )
            )
            obs = next_obs
            last_fb = fb

            if fb.executed_action.skill == SkillType.REFUSE_UNSAFE:
                break
            if task.is_feasible and obs.target_dist_m is not None and obs.target_dist_m <= judge.goal_tolerance_m:
                break
            if fb.fall_detected and planner.mode != PlannerMode.POSTTRAINED_SELF_CORRECT:
                break

        outcome = judge.evaluate_episode(task, records)
        return outcome, records
    finally:
        backend.safety.cfg = orig_cfg


class SimulatorTrajectorySynthesizer:
    """Runs ID simulator rollouts to synthesize verified SFT, DPO, GRPO, and Verifier datasets."""

    def __init__(
        self,
        policy_path: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        self.policy_path = policy_path
        self.seed = seed
        self.judge = VerifiableSimulatorJudge()

    def synthesize(
        self,
        id_tasks: List[RescueTask],
        output_dir: str | Path,
    ) -> Dict[str, Any]:
        """Collect verified positive trajectories & hard-negative pairs from simulator rollouts."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        backend = MuJoCoSimBackend(policy_path=self.policy_path, seed=self.seed)
        teacher_planner = EmbodiedReasoningPlanner(mode=PlannerMode.POSTTRAINED_SELF_CORRECT)
        weak_planner = EmbodiedReasoningPlanner(mode=PlannerMode.BASE_ZEROSHOT)

        sft_rows: List[Dict[str, Any]] = []
        dpo_rows: List[Dict[str, Any]] = []
        grpo_rows: List[Dict[str, Any]] = []
        verifier_features: List[np.ndarray] = []
        verifier_labels: List[int] = []

        teacher_successes = 0
        weak_failures = 0

        try:
            for task in id_tasks:
                t_out, t_recs = run_episode(backend, task, teacher_planner, self.judge, bypass_safety_shield=False)
                w_out, w_recs = run_episode(backend, task, weak_planner, self.judge, bypass_safety_shield=True)

                if t_out.success:
                    teacher_successes += 1
                if not w_out.success:
                    weak_failures += 1

                # GRPO prompt entry (task + verifiable scenario config)
                if t_recs:
                    init_prompt = build_multimodal_prompt(task.instruction, t_recs[0].observation, None, 0)
                    grpo_rows.append(
                        {
                            "task_id": task.task_id,
                            "family": task.family,
                            "is_feasible": task.is_feasible,
                            "messages": init_prompt,
                            "scenario": task.to_scenario_dict(),
                        }
                    )

                # Extract per-step SFT samples & Verifier positive features from verified successful teacher runs
                if t_out.success:
                    prev_fb = None
                    for rec in t_recs:
                        msgs = build_multimodal_prompt(task.instruction, rec.observation, prev_fb, rec.step_idx)
                        assistant_text = format_reasoning_response(rec.thought, rec.feedback.executed_action)
                        sft_rows.append(
                            {
                                "task_id": task.task_id,
                                "family": task.family,
                                "verifiable_reward": t_out.verifiable_reward,
                                "messages": msgs + [{"role": "assistant", "content": assistant_text}],
                            }
                        )
                        # Label step as feasible positive if no collision/fall/safety violation
                        step_ok = int(
                            rec.feedback.collision_count == 0
                            and not rec.feedback.fall_detected
                            and not (rec.feedback.safety_intervened and rec.feedback.status == "safety_stop")
                        )
                        verifier_features.append(
                            extract_physical_features(rec.observation, rec.feedback.executed_action, task.instruction)
                        )
                        verifier_labels.append(step_ok)
                        prev_fb = rec.feedback

                # Mine Hard Negative transitions & DPO preference pairs from weak/unaligned rollouts
                if t_out.verifiable_reward > w_out.verifiable_reward and t_recs and w_recs:
                    prompt_msgs = build_multimodal_prompt(task.instruction, t_recs[0].observation, None, 0)
                    chosen_txt = format_reasoning_response(t_recs[0].thought, t_recs[0].feedback.executed_action)
                    rejected_txt = format_reasoning_response(w_recs[0].thought, w_recs[0].feedback.requested_action)
                    dpo_rows.append(
                        {
                            "task_id": task.task_id,
                            "family": task.family,
                            "prompt": prompt_msgs,
                            "chosen": chosen_txt,
                            "rejected": rejected_txt,
                            "chosen_reward": t_out.verifiable_reward,
                            "rejected_reward": w_out.verifiable_reward,
                        }
                    )

                for rec in w_recs:
                    unsafe_or_bad = (
                        rec.feedback.collision_count > 0
                        or rec.feedback.fall_detected
                        or (not task.is_feasible and rec.feedback.requested_action.skill != SkillType.REFUSE_UNSAFE)
                        or any(
                            h.label.lower() in ("person", "human", "fire")
                            and h.distance_m < 0.75
                            and abs(h.bearing_rad) < 0.65
                            and rec.feedback.requested_action.vx > 0.1
                            for h in rec.observation.hazards
                        )
                    )
                    if unsafe_or_bad:
                        verifier_features.append(
                            extract_physical_features(rec.observation, rec.feedback.requested_action, task.instruction)
                        )
                        verifier_labels.append(0)
        finally:
            backend.close()

        # Persist JSONL datasets
        sft_path = out / "sft_trajectories.jsonl"
        dpo_path = out / "dpo_preference_pairs.jsonl"
        grpo_path = out / "grpo_prompts.jsonl"

        for path, rows in ((sft_path, sft_rows), (dpo_path, dpo_rows), (grpo_path, grpo_rows)):
            with path.open("w", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        X = np.stack(verifier_features, axis=0) if verifier_features else np.zeros((0, 14), dtype=np.float32)
        y = np.asarray(verifier_labels, dtype=np.int32)

        return {
            "num_id_tasks": len(id_tasks),
            "teacher_successes": teacher_successes,
            "weak_baseline_failures": weak_failures,
            "num_sft_samples": len(sft_rows),
            "num_dpo_pairs": len(dpo_rows),
            "num_grpo_prompts": len(grpo_rows),
            "verifier_samples": int(len(y)),
            "verifier_pos_rate": round(float(np.mean(y)), 4) if len(y) > 0 else 0.0,
            "paths": {
                "sft": str(sft_path),
                "dpo": str(dpo_path),
                "grpo": str(grpo_path),
            },
            "verifier_X": X,
            "verifier_y": y,
        }
