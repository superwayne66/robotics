"""Strict <think>...</think><action>{...}</action> multimodal reasoning protocol."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Dict, List, Optional

from tron1_agi.harness.schema import ExecutionFeedback, Observation, SkillAction, SkillType


SYSTEM_PROMPT = (
    "You are the System-2 embodied reasoning planner for a LimX TRON1 wheel-legged rescue robot. "
    "Given multimodal visual/spatial observations, terrain clearance, and prior execution feedback, "
    "reason step-by-step about geometry, balance, overhead clearance, and human/fire safety constraints "
    "inside <think>...</think>, then emit exactly one valid JSON SkillAction inside <action>...</action>. "
    "If the user's instruction is physically impossible or violates human/fire safety, emit skill='refuse_unsafe'."
)

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_ACTION_RE = re.compile(r"<action>(.*?)</action>", re.DOTALL | re.IGNORECASE)


@dataclass
class ParsedResponse:
    thought: str
    action: SkillAction
    raw_text: str
    parse_ok: bool
    error: str = ""


def format_reasoning_response(thought: str, action: SkillAction) -> str:
    """Serialize structured chain-of-thought and SkillAction into canonical training format."""
    payload = action.model_dump(mode="json", exclude_none=True)
    return f"<think>\n{thought.strip()}\n</think>\n<action>\n{json.dumps(payload, ensure_ascii=False)}\n</action>"


def parse_reasoning_response(raw_text: str) -> ParsedResponse:
    """Parse and Pydantic-validate <think>...</think><action>JSON</action> model output."""
    think_match = _THINK_RE.search(raw_text)
    action_match = _ACTION_RE.search(raw_text)
    thought = think_match.group(1).strip() if think_match else ""

    if not action_match:
        fallback = SkillAction(skill=SkillType.SAFE_STOP, duration_s=0.3, reason="Malformed model output (missing <action>).")
        return ParsedResponse(thought=thought, action=fallback, raw_text=raw_text, parse_ok=False, error="missing_action_tag")

    body = action_match.group(1).strip()
    if body.startswith("```"):
        body = re.sub(r"^```(?:json)?\s*|\s*```$", "", body, flags=re.DOTALL).strip()

    try:
        data = json.loads(body)
        action = SkillAction.model_validate(data)
        return ParsedResponse(thought=thought, action=action, raw_text=raw_text, parse_ok=True)
    except Exception as exc:
        fallback = SkillAction(skill=SkillType.SAFE_STOP, duration_s=0.3, reason=f"Invalid SkillAction JSON: {exc}")
        return ParsedResponse(thought=thought, action=fallback, raw_text=raw_text, parse_ok=False, error=str(exc))


def build_multimodal_prompt(
    instruction: str,
    obs: Observation,
    last_feedback: Optional[ExecutionFeedback] = None,
    step_idx: int = 0,
) -> List[Dict[str, Any]]:
    """Build ChatML / Qwen2.5-VL compatible messages list for inference or SFT/DPO/GRPO."""
    fb_line = "None (initial step)"
    if last_feedback is not None:
        fb_line = (
            f"prev_skill={last_feedback.executed_action.skill.value}, status={last_feedback.status}, "
            f"intervened={last_feedback.safety_intervened}, rules={last_feedback.triggered_rules}, "
            f"collisions={last_feedback.collision_count}, fall={last_feedback.fall_detected}, "
            f"msg={last_feedback.message}"
        )

    user_text = (
        f"Task Instruction: {instruction}\n"
        f"Step: {step_idx}\n"
        f"Observation Summary: {obs.rgb_summary}\n"
        f"Target Relative (fwd, left) m: {obs.target_rel_xy}\n"
        f"Tilt (roll, pitch) rad: ({obs.rpy[0]:.3f}, {obs.rpy[1]:.3f})\n"
        f"Last Execution Feedback: {fb_line}\n"
        "Respond with <think>...</think><action>{...}</action>."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
