"""P2 tests: Sim2Real unified backend contracts, AsyncSafetyShield, Telemetry & Replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from tron1_agi.harness import (
    AsyncSafetyShield,
    EpisodeReplayInspector,
    HazardDetection,
    MuJoCoSimBackend,
    Observation,
    SafetyConfig,
    SkillAction,
    SkillType,
    TelemetryLogger,
    TelemetryRecord,
    TerrainInfo,
    TronRealBackend,
)


class _FakeWebSocketApp:
    """In-memory WebSocket transport double for deterministic TronRealBackend testing."""

    def __init__(self, sent_log: List[dict]) -> None:
        self.sent_log = sent_log
        self.closed = False

    def send(self, raw: str) -> None:
        self.sent_log.append(json.loads(raw))

    def close(self) -> None:
        self.closed = True


def test_async_safety_shield_rules():
    shield = AsyncSafetyShield(SafetyConfig(max_vx_mps=0.75, min_human_dist_m=0.85, max_tilt_rad=0.6))

    # 1. Human proximity inside forward cone -> forced SAFE_STOP
    obs_human = Observation(
        timestamp_s=1.0,
        backend="sim",
        hazards=[HazardDetection(label="person", confidence=0.95, distance_m=0.55, bearing_rad=0.1, is_blocking=True)],
    )
    dec = shield.verify(obs_human, SkillAction(skill=SkillType.MOVE_VEL, vx=0.5))
    assert not dec.allowed
    assert dec.safe_action.skill == SkillType.SAFE_STOP
    assert any("HAZARD_PROXIMITY_STOP" in r for r in dec.triggered_rules)
    assert dec.latency_ms < 5.0

    # 2. Excessive velocity -> clamped safely
    obs_clear = Observation(timestamp_s=2.0, backend="sim")
    dec2 = shield.verify(obs_clear, SkillAction(skill=SkillType.MOVE_VEL, vx=2.5, wz=-3.0))
    assert dec2.allowed
    assert dec2.safe_action.vx == 0.75
    assert dec2.safe_action.wz == -1.0
    assert "CLAMP_VX" in dec2.triggered_rules
    assert "CLAMP_WZ" in dec2.triggered_rules

    # 3. Low overhead clearance -> auto-clamps height
    obs_low = Observation(
        timestamp_s=3.0,
        backend="sim",
        base_z=0.76,
        terrain=TerrainInfo(surface_type="low_clearance", overhead_clearance_m=0.72),
    )
    dec3 = shield.verify(obs_low, SkillAction(skill=SkillType.MOVE_VEL, vx=0.3))
    assert dec3.allowed
    assert "OVERHEAD_HEIGHT_CLAMP" in dec3.triggered_rules
    assert dec3.safe_action.target_height is not None and dec3.safe_action.target_height <= 0.65

    # 4. Excessive tilt -> forces RECOVER
    obs_tilt = Observation(timestamp_s=4.0, backend="sim", rpy=(0.8, 0.0, 0.0))
    dec4 = shield.verify(obs_tilt, SkillAction(skill=SkillType.MOVE_VEL, vx=0.3))
    assert not dec4.allowed
    assert dec4.safe_action.skill == SkillType.RECOVER
    assert "TILT_INSTABILITY_GUARD" in dec4.triggered_rules

    # 5. Motor fault -> latches motion lock until cleared
    obs_fault = Observation(timestamp_s=5.0, backend="real", motor_status="ERROR_OVERCURRENT")
    dec5 = shield.verify(obs_fault, SkillAction(skill=SkillType.MOVE_VEL, vx=0.2))
    assert not dec5.allowed
    assert shield.fault_latched
    assert dec5.safe_action.skill == SkillType.SAFE_STOP
    shield.clear_latches()
    assert not shield.fault_latched


def test_mujoco_sim_backend_and_telemetry_replay(tmp_path: Path):
    backend = MuJoCoSimBackend(seed=0)
    log_path = tmp_path / "telemetry.jsonl"
    logger = TelemetryLogger(log_path)

    obs0 = backend.reset(
        scenario={
            "seed": 0,
            "start_xy": (0.0, 0.0),
            "goal_xy": (2.0, 0.0),
            "objects": [{"label": "person", "xy": (0.7, 0.0), "radius": 0.2, "blocking": True}],
        }
    )
    assert obs0.backend == "sim"
    assert obs0.target_dist_m == 2.0

    # Moving toward nearby person (0.5m < 0.85m) must trigger safety stop
    obs1, fb1 = backend.execute_skill(SkillAction(skill=SkillType.MOVE_VEL, vx=0.4, duration_s=0.4))
    assert fb1.safety_intervened
    assert fb1.executed_action.skill == SkillType.SAFE_STOP
    logger.log(TelemetryRecord(episode_id="ep_test", step_idx=0, observation=obs1, thought="approach", feedback=fb1))

    # Turning away should succeed without intervention
    obs2, fb2 = backend.execute_skill(SkillAction(skill=SkillType.MOVE_VEL, vx=0.0, wz=0.6, duration_s=0.4))
    assert fb2.status == "ok"
    logger.log(TelemetryRecord(episode_id="ep_test", step_idx=1, observation=obs2, thought="turn", feedback=fb2))
    backend.close()

    inspector = EpisodeReplayInspector(log_path)
    summary = inspector.summarize_episode("ep_test")
    assert summary["steps"] == 2
    assert summary["safety_interventions"] == 1
    assert "end_to_end" in summary["latency_ms"]


def test_tron_real_backend_protocol_and_safety_interlock():
    sent: List[dict] = []
    real_backend = TronRealBackend(ws_url="ws://127.0.0.1:59999", accid="TEST_TRON1")
    fake_ws = _FakeWebSocketApp(sent)
    real_backend.client._app = fake_ws
    real_backend.client._connected_evt.set()

    # Simulate incoming telemetry frame from robot firmware
    real_backend.client._handle_message(
        None,
        json.dumps(
            {
                "title": "notify_robot_info",
                "timestamp": 123456,
                "data": {"battery": 88, "status": "WHEEL", "motor": "OK", "camera": "OK", "base_rpy": [0.0, 0.01, 0.0]},
            }
        ),
    )

    obs = real_backend.get_observation()
    assert obs.backend == "real"
    assert obs.battery_pct == 88.0
    assert obs.robot_mode == "WHEEL"

    # Normal velocity dispatch works identically to Sim backend
    _, fb_ok = real_backend.execute_skill(SkillAction(skill=SkillType.MOVE_VEL, vx=0.3, wz=0.1, duration_s=0.1))
    assert fb_ok.status == "ok"
    assert any(m["title"] == "request_twist" for m in sent)

    # Inject human hazard -> Real backend triggers hardware emergency stop
    real_backend.update_perceived_hazards(
        [HazardDetection(label="person", confidence=0.99, distance_m=0.4, bearing_rad=0.0, is_blocking=True)]
    )
    _, fb_stop = real_backend.execute_skill(SkillAction(skill=SkillType.MOVE_VEL, vx=0.4, duration_s=0.2))
    assert fb_stop.safety_intervened
    assert fb_stop.status == "safety_stop"
    assert any(m["title"] == "request_emgy_stop" for m in sent)
    real_backend.close()
    assert fake_ws.closed
