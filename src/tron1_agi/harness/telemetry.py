"""Telemetry JSONL logging, P50/P95/P99 latency profiling, and episode replay inspector."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from tron1_agi.harness.schema import TelemetryRecord


class LatencyTracker:
    """Tracks per-stage latency distributions (P50 / P95 / P99 / mean) across a run."""

    def __init__(self) -> None:
        self._samples: Dict[str, List[float]] = defaultdict(list)

    def record(self, stage: str, latency_ms: float) -> None:
        self._samples[stage].append(float(latency_ms))

    def summary(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for stage, vals in sorted(self._samples.items()):
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            out[stage] = {
                "count": int(arr.size),
                "mean_ms": round(float(np.mean(arr)), 4),
                "p50_ms": round(float(np.percentile(arr, 50)), 4),
                "p95_ms": round(float(np.percentile(arr, 95)), 4),
                "p99_ms": round(float(np.percentile(arr, 99)), 4),
                "max_ms": round(float(np.max(arr)), 4),
            }
        return out


class TelemetryLogger:
    """Append-only structured JSONL logger for deterministic replay & root-cause analysis."""

    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.count = 0

    def log(self, record: TelemetryRecord) -> None:
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")
        self.count += 1


class EpisodeReplayInspector:
    """Loads logged JSONL telemetry for offline root-cause debugging and latency audits."""

    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)

    def load_records(self, episode_id: Optional[str] = None) -> List[TelemetryRecord]:
        if not self.log_path.exists():
            return []
        records: List[TelemetryRecord] = []
        with self.log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = TelemetryRecord.model_validate_json(line)
                if episode_id is None or rec.episode_id == episode_id:
                    records.append(rec)
        return records

    def summarize_episode(self, episode_id: str) -> Dict[str, object]:
        recs = self.load_records(episode_id=episode_id)
        if not recs:
            return {"episode_id": episode_id, "steps": 0}

        tracker = LatencyTracker()
        interventions = 0
        collisions = 0
        falls = 0
        statuses: List[str] = []
        for r in recs:
            tracker.record("planner", r.planner_latency_ms)
            tracker.record("safety", r.feedback.safety_latency_ms)
            tracker.record("control", r.feedback.control_latency_ms)
            tracker.record("end_to_end", r.feedback.end_to_end_latency_ms)
            if r.feedback.safety_intervened:
                interventions += 1
            collisions += r.feedback.collision_count
            if r.feedback.fall_detected:
                falls += 1
            statuses.append(r.feedback.status)

        return {
            "episode_id": episode_id,
            "steps": len(recs),
            "safety_interventions": interventions,
            "total_collisions": collisions,
            "falls": falls,
            "final_status": statuses[-1],
            "final_pose_xy": recs[-1].observation.pose_xy,
            "latency_ms": tracker.summary(),
        }
