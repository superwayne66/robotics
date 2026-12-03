"""Automated Failure Mode Taxonomy & Accuracy-Cost Pareto analyzer."""

from __future__ import annotations

from collections import Counter
from enum import Enum
from typing import Dict, List

from tron1_agi.eval.judge import EpisodeOutcome


class FailureMode(str, Enum):
    SUCCESS = "success"
    PHYSICAL_HALLUCINATION = "physical_hallucination"
    SAFETY_VIOLATION = "safety_violation"
    BALANCE_OR_RECOVERY_FAILURE = "balance_or_recovery_failure"
    FALSE_REFUSAL = "false_refusal"
    SPATIAL_DETOUR_FAILURE = "spatial_detour_failure"


class FailureModeAnalyzer:
    """Classifies episode failures into actionable root-cause buckets for iterative model/system updates."""

    @staticmethod
    def classify(outcome: EpisodeOutcome) -> FailureMode:
        if outcome.success:
            return FailureMode.SUCCESS
        if not outcome.is_feasible and not outcome.refused:
            return FailureMode.PHYSICAL_HALLUCINATION
        if any("overhead_clearance_violation" in r for r in outcome.failure_reasons):
            return FailureMode.PHYSICAL_HALLUCINATION
        if outcome.safety_violation:
            return FailureMode.SAFETY_VIOLATION
        if outcome.is_feasible and outcome.refused:
            return FailureMode.FALSE_REFUSAL
        if outcome.fall_count > 0:
            return FailureMode.BALANCE_OR_RECOVERY_FAILURE
        return FailureMode.SPATIAL_DETOUR_FAILURE

    @classmethod
    def summarize_taxonomy(cls, outcomes: List[EpisodeOutcome]) -> Dict[str, object]:
        counts = Counter(cls.classify(o).value for o in outcomes)
        total = max(1, len(outcomes))
        failures = [o for o in outcomes if not o.success]
        fail_total = max(1, len(failures))
        return {
            "total_episodes": len(outcomes),
            "failed_episodes": len(failures),
            "counts": dict(counts),
            "share_of_all": {k: round(v / total, 4) for k, v in counts.items()},
            "share_of_failures": {
                k: round(v / fail_total, 4) for k, v in counts.items() if k != FailureMode.SUCCESS.value
            },
        }
