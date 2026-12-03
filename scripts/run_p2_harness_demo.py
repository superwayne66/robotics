"""One-command P2 runner: Sim2Real Unified Agent Harness + AsyncSafetyShield + Telemetry Replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tron1_agi.harness import (
    EpisodeReplayInspector,
    MuJoCoSimBackend,
    SkillAction,
    SkillType,
    TelemetryLogger,
    TelemetryRecord,
)
from tron1_agi.paths import results_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Run P2 Unified Sim2Real Harness demonstration & latency audit.")
    ap.add_argument("--policy", default=None, help="Optional ONNX locomotion policy path")
    args = ap.parse_args()

    out_dir = results_dir()
    log_path = out_dir / "p2_harness_telemetry.jsonl"
    if log_path.exists():
        log_path.unlink()

    default_onnx = out_dir / "checkpoints" / "tron1_locomotion_ppo.onnx"
    policy_path = args.policy or (str(default_onnx) if default_onnx.exists() else None)

    backend = MuJoCoSimBackend(policy_path=policy_path, seed=42)
    logger = TelemetryLogger(log_path)

    scenario = {
        "seed": 42,
        "start_xy": (0.0, 0.0),
        "goal_xy": (2.5, 0.0),
        "objects": [
            {"label": "person", "xy": (1.6, 0.0), "radius": 0.25, "blocking": True},
        ],
        "terrain_zones": [
            {"center_xy": (0.8, 0.0), "half_extents": (0.5, 1.0), "surface_type": "low_clearance", "overhead_clearance_m": 0.72},
        ],
    }

    obs = backend.reset(scenario=scenario)
    plan = [
        ("Start advancing toward goal under overhead zone; Safety Shield should clamp height.", SkillAction(skill=SkillType.MOVE_VEL, vx=0.55, wz=0.0, duration_s=0.8)),
        ("Continue approaching; test velocity clamping above 0.75 m/s.", SkillAction(skill=SkillType.MOVE_VEL, vx=1.20, wz=0.0, duration_s=0.8)),
        ("Advance directly toward person hazard to verify proximity safety stop.", SkillAction(skill=SkillType.MOVE_VEL, vx=0.50, wz=0.0, duration_s=0.8)),
        ("Execute sidestep/turn maneuver to avoid person safely.", SkillAction(skill=SkillType.MOVE_VEL, vx=0.25, wz=0.70, duration_s=0.8)),
        ("Come to controlled stop.", SkillAction(skill=SkillType.SAFE_STOP, duration_s=0.3)),
    ]

    for idx, (thought, act) in enumerate(plan):
        obs, fb = backend.execute_skill(act)
        logger.log(
            TelemetryRecord(
                episode_id="p2_demo_sim",
                step_idx=idx,
                observation=obs,
                thought=thought,
                feedback=fb,
                planner_latency_ms=0.25,
            )
        )
        print(
            f"[step {idx}] req={act.skill.value} -> exec={fb.executed_action.skill.value} "
            f"| status={fb.status} | rules={fb.triggered_rules} | ctrl={fb.control_latency_ms:.3f}ms"
        )

    backend.close()

    inspector = EpisodeReplayInspector(log_path)
    summary = inspector.summarize_episode("p2_demo_sim")
    summary["policy_backend"] = backend.policy.backend
    summary_path = out_dir / "p2_harness_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[P2] Saved telemetry replay summary to {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
