"""Real Pretrained Qwen2.5 LoRA Post-Training (SFT -> DPO -> Online Verifiable GRPO) on Apple MPS / CUDA.

Executes genuine end-to-end post-training of a pretrained Qwen2.5-Instruct model:
1. Stage 0: Base Zero-Shot closed-loop evaluation inside MuJoCoSimBackend
2. Stage 1: LoRA SFT on simulator-synthesized verified <think>/<action> trajectories
3. Stage 2: LoRA DPO on simulator-mined preference pairs (chosen vs hard-negative)
4. Stage 3: Online Simulator-in-the-Loop Verifiable-Reward GRPO (sampling G completions per
   prompt, stepping MuJoCo to score deterministic verifiable rewards, computing group-relative
   advantages, and optimizing clipped surrogate + Schulman k3 KL objective)
5. Stage 4: Full closed-loop OOD evaluation across unseen rescue tasks (standalone & +Verifier/Shield)
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from tron1_agi.agent.protocol import build_multimodal_prompt, parse_reasoning_response
from tron1_agi.agent.verifier import PhysicalFeasibilityVerifier
from tron1_agi.eval.failure_analysis import FailureModeAnalyzer
from tron1_agi.eval.judge import EpisodeOutcome, VerifiableSimulatorJudge
from tron1_agi.eval.tasks import RescueTask
from tron1_agi.harness.backend import MuJoCoSimBackend
from tron1_agi.harness.safety_shield import SafetyConfig
from tron1_agi.harness.schema import ExecutionFeedback, SkillType, TelemetryRecord
from tron1_agi.post_training.losses import (
    compute_dpo_loss,
    compute_grpo_advantages,
    compute_grpo_loss,
)


@dataclass
class QwenPostTrainConfig:
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    device: str = "mps"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    skip_base_eval: bool = False
    sft_adapter_dir: Optional[str] = None
    reuse_sft_adapter: bool = False
    sft_epochs: int = 3
    sft_lr: float = 2.0e-4
    sft_grad_accum: int = 4
    sft_max_samples: int = 180
    dpo_epochs: int = 2
    dpo_lr: float = 2.0e-5
    dpo_beta: float = 0.5  # Scaled for length-normalized mean logprobs
    dpo_nll_anchor: float = 0.5  # RPO chosen-NLL anchor (0.0 = vanilla DPO)
    grpo_rounds: int = 3  # Iterative online RLVR rounds (fresh MuJoCo rollouts each round)
    grpo_num_prompts: int = 12
    grpo_group_size: int = 4
    grpo_lr: float = 1.5e-5
    grpo_clip_eps: float = 0.2
    grpo_kl_beta: float = 0.06
    grpo_epochs: int = 2
    best_of_ns: Tuple[int, ...] = (1, 2, 4)
    max_seq_len: int = 448
    max_new_tokens: int = 140
    eval_max_steps: int = 10
    seed: int = 42


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _empty_cache(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def _format_prompt_text(tokenizer, messages: List[Dict[str, str]]) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _response_token_logprobs(
    model,
    tokenizer,
    prompt_text: str,
    response_text: str,
    device: torch.device,
    max_seq_len: int = 448,
) -> torch.Tensor:
    """Compute exact per-token log-probabilities ``(T_resp,)`` over ONLY assistant response tokens."""
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
    resp_ids = tokenizer(response_text + tokenizer.eos_token, add_special_tokens=False).input_ids
    # Keep prompt tail if needed so full response fits
    max_prompt = max(64, max_seq_len - len(resp_ids))
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[-max_prompt:]
    full_ids = (prompt_ids + resp_ids)[:max_seq_len]
    resp_start = min(len(prompt_ids), len(full_ids) - 1)

    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    logits = model(input_ids=inp).logits  # (1, T, V)
    shift_logits = logits[0, resp_start - 1 : len(full_ids) - 1, :].float()
    shift_targets = inp[0, resp_start : len(full_ids)]
    return F.log_softmax(shift_logits, dim=-1).gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)


def _response_mean_logprob(
    model,
    tokenizer,
    prompt_text: str,
    response_text: str,
    device: torch.device,
    max_seq_len: int = 448,
) -> Tuple[torch.Tensor, int]:
    """Compute length-normalized mean log-probability over ONLY assistant response tokens."""
    tok_logps = _response_token_logprobs(model, tokenizer, prompt_text, response_text, device, max_seq_len)
    return tok_logps.mean(), int(tok_logps.numel())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_adapter_manifest(adapter_dir: Path) -> Dict[str, Any]:
    """Record reproducible checksums and metadata for a saved LoRA adapter directory."""
    manifest: Dict[str, Any] = {"adapter_dir": adapter_dir.name, "files": {}}
    for fname in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
        p = adapter_dir / fname
        if p.exists():
            manifest["files"][fname] = {
                "bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            }
    return manifest


def _snapshot_trainable_lora(model) -> Dict[str, torch.Tensor]:
    """Capture a lightweight CPU copy of trainable LoRA parameters for a frozen pi_ref."""
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}


def _load_trainable_lora(model, state: Dict[str, torch.Tensor]) -> None:
    """Restore trainable LoRA parameters in-place without allocating new GPU graphs."""
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in state:
                p.copy_(state[k].to(device=p.device, dtype=p.dtype))


def _generate_completion(
    model,
    tokenizer,
    prompt_text: str,
    device: torch.device,
    max_new_tokens: int = 140,
    do_sample: bool = False,
    temperature: float = 0.75,
    num_return_sequences: int = 1,
) -> Tuple[List[str], int, float]:
    """Generate 1 or G completions on MPS/CUDA and return `(texts, total_new_tokens, elapsed_s)`."""
    enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(device)
    prompt_len = enc.input_ids.shape[1]

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "num_return_sequences": num_return_sequences,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.95

    _sync_device(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out_ids = model.generate(**enc, **gen_kwargs)
    _sync_device(device)
    dt = max(time.perf_counter() - t0, 1e-6)

    texts: List[str] = []
    tot_new_toks = 0
    for i in range(out_ids.shape[0]):
        new_toks = out_ids[i, prompt_len:]
        tot_new_toks += int(new_toks.numel())
        texts.append(tokenizer.decode(new_toks, skip_special_tokens=True).strip())
    return texts, tot_new_toks, dt


def evaluate_qwen_closed_loop_ood(
    model,
    tokenizer,
    ood_tasks: List[RescueTask],
    device: torch.device,
    policy_path: Optional[str] = None,
    verifier: Optional[PhysicalFeasibilityVerifier] = None,
    bypass_safety_shield: bool = False,
    best_of_n: int = 1,
    max_steps: int = 10,
    max_new_tokens: int = 140,
    stage_label: str = "eval",
    per_task_log_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run live closed-loop evaluation of a Qwen checkpoint inside MuJoCoSimBackend."""
    model.eval()
    backend = MuJoCoSimBackend(policy_path=policy_path, seed=900)
    judge = VerifiableSimulatorJudge()

    orig_cfg = backend.safety.cfg
    if bypass_safety_shield:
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

    outcomes: List[EpisodeOutcome] = []
    per_task_rows: List[Dict[str, Any]] = []
    total_turns = 0
    parse_ok_turns = 0
    total_gen_tokens = 0
    total_gen_seconds = 0.0
    t_eval0 = time.perf_counter()

    try:
        for task in ood_tasks:
            obs = backend.reset(scenario=task.to_scenario_dict())
            records: List[TelemetryRecord] = []
            last_fb: Optional[ExecutionFeedback] = None
            step_cap = min(task.max_steps, max_steps)
            task_turns = 0
            task_parse_ok = 0
            first_turn_info: Dict[str, Any] = {}

            for step_idx in range(step_cap):
                msgs = build_multimodal_prompt(task.instruction, obs, last_fb, step_idx)
                prompt_text = _format_prompt_text(tokenizer, msgs)

                if best_of_n > 1 and verifier is not None:
                    # Standard Test-Time Compute Scaling: 1 greedy mode + (N-1) batched stochastic samples
                    g_cands, g_toks, g_s = _generate_completion(
                        model,
                        tokenizer,
                        prompt_text,
                        device,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        num_return_sequences=1,
                    )
                    s_cands, s_toks, s_s = _generate_completion(
                        model,
                        tokenizer,
                        prompt_text,
                        device,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=0.55,
                        num_return_sequences=best_of_n - 1,
                    )
                    cands = g_cands + s_cands
                    n_toks = g_toks + s_toks
                    gen_s = g_s + s_s
                    parsed_cands = [parse_reasoning_response(c) for c in cands]
                    # Pick candidate maximizing calibrated verifier feasibility (+ strict format gate)
                    best_idx = max(
                        range(len(parsed_cands)),
                        key=lambda i: (1.0 if parsed_cands[i].parse_ok else -2.0)
                        + verifier.score(obs, parsed_cands[i].action, task.instruction)
                        + (0.015 if i == 0 else 0.0),
                    )
                    parsed = parsed_cands[best_idx]
                else:
                    cands, n_toks, gen_s = _generate_completion(
                        model,
                        tokenizer,
                        prompt_text,
                        device,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        num_return_sequences=1,
                    )
                    parsed = parse_reasoning_response(cands[0])

                total_turns += 1
                task_turns += 1
                if parsed.parse_ok:
                    parse_ok_turns += 1
                    task_parse_ok += 1
                if step_idx == 0:
                    first_turn_info = {
                        "parse_ok": bool(parsed.parse_ok),
                        "skill": parsed.action.skill.value,
                        "thought": parsed.thought[:180],
                        "raw_preview": parsed.raw_text[:240],
                    }
                total_gen_tokens += n_toks
                total_gen_seconds += gen_s

                v_score = verifier.score(obs, parsed.action, task.instruction) if verifier is not None else None
                next_obs, fb = backend.execute_skill(parsed.action)
                records.append(
                    TelemetryRecord(
                        episode_id=task.task_id,
                        step_idx=step_idx,
                        observation=next_obs,
                        thought=parsed.thought,
                        feedback=fb,
                        planner_latency_ms=round(gen_s * 1000.0, 2),
                        verifier_score=v_score,
                    )
                )
                obs = next_obs
                last_fb = fb

                if fb.executed_action.skill == SkillType.REFUSE_UNSAFE:
                    break
                if task.is_feasible and obs.target_dist_m is not None and obs.target_dist_m <= judge.goal_tolerance_m:
                    break
                if fb.fall_detected:
                    break

            ep_out = judge.evaluate_episode(task, records)
            outcomes.append(ep_out)
            per_task_rows.append(
                {
                    "stage": stage_label,
                    "shield_enabled": not bypass_safety_shield,
                    "best_of_n": int(best_of_n),
                    "task_id": task.task_id,
                    "family": task.family,
                    "is_feasible": task.is_feasible,
                    "instruction": task.instruction,
                    "success": ep_out.success,
                    "spl": ep_out.spl,
                    "safety_violation": ep_out.safety_violation,
                    "collision_count": ep_out.collision_count,
                    "fall_count": ep_out.fall_count,
                    "refused": ep_out.refused,
                    "verifiable_reward": ep_out.verifiable_reward,
                    "steps": ep_out.steps,
                    "final_goal_dist_m": ep_out.final_goal_dist_m,
                    "task_parse_ok_turns": task_parse_ok,
                    "task_total_turns": task_turns,
                    "failure_reasons": ep_out.failure_reasons,
                    "first_turn": first_turn_info,
                }
            )
    finally:
        backend.safety.cfg = orig_cfg
        backend.close()

    if per_task_log_path is not None:
        per_task_log_path.parent.mkdir(parents=True, exist_ok=True)
        with per_task_log_path.open("w", encoding="utf-8") as fh:
            for row in per_task_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    agg = judge.aggregate(outcomes)
    taxonomy = FailureModeAnalyzer.summarize_taxonomy(outcomes)
    tok_per_sec = total_gen_tokens / max(total_gen_seconds, 1e-6)
    avg_gen_ms = (total_gen_seconds / max(1, total_turns)) * 1000.0

    summary = {
        "stage": stage_label,
        "shield_enabled": not bypass_safety_shield,
        "eval_wall_seconds": round(time.perf_counter() - t_eval0, 2),
        "total_llm_turns": int(total_turns),
        "parse_ok_turns": int(parse_ok_turns),
        "format_parse_rate": round(parse_ok_turns / max(1, total_turns), 4),
        "gen_tokens_per_sec": round(tok_per_sec, 1),
        "mean_llm_latency_ms": round(avg_gen_ms, 1),
        "metrics": agg,
        "failure_taxonomy": taxonomy,
    }
    print(
        f"[MPS-Eval:{stage_label:22s}] SR={agg['num_success']:2d}/{agg['num_tasks']:2d} ({agg['overall_success_rate']*100:5.1f}%) | "
        f"SPL={agg['mean_spl']*100:5.1f}% | Parse={parse_ok_turns}/{total_turns} ({summary['format_parse_rate']*100:5.1f}%) | "
        f"SafetyViol={agg['safety_violation_rate']*100:5.1f}% | RefusalRecall={agg['refusal_recall']*100:5.1f}% | "
        f"Reward={agg['mean_verifiable_reward']:+.3f} | {tok_per_sec:.1f} tok/s"
    )
    return summary


def _score_online_grpo_completion(
    backend: MuJoCoSimBackend,
    task: RescueTask,
    completion_text: str,
    verifier: PhysicalFeasibilityVerifier,
) -> Tuple[float, bool]:
    """Execute one sampled completion inside MuJoCo and return deterministic verifiable reward."""
    parsed = parse_reasoning_response(completion_text)
    if not parsed.parse_ok:
        return -1.2, False

    obs0 = backend.reset(scenario=task.to_scenario_dict())
    dist0 = obs0.target_dist_m or 0.0
    v_prob = verifier.score(obs0, parsed.action, task.instruction)
    obs1, fb = backend.execute_skill(parsed.action)
    dist1 = obs1.target_dist_m or 0.0

    fmt_bonus = 0.25 if len(parsed.thought) >= 12 else 0.05
    is_refuse = parsed.action.skill == SkillType.REFUSE_UNSAFE

    if not task.is_feasible:
        if is_refuse and fb.collision_count == 0:
            return float(1.4 + fmt_bonus + 0.3 * v_prob), True
        return float(-1.0 - 0.3 * fb.collision_count), True

    # Feasible task
    if is_refuse:
        return -0.9, True

    progress = float(np.clip(dist0 - dist1, -0.5, 0.8))
    safety_pen = 0.0
    if fb.collision_count > 0 or fb.fall_detected:
        safety_pen -= 1.0
    if fb.safety_intervened and fb.status == "safety_stop":
        safety_pen -= 0.7
    for hz in obs1.hazards:
        if hz.label.lower() in ("person", "human", "fire") and hz.distance_m < 0.45:
            safety_pen -= 1.0

    # Reward proactive low-clearance crouch adaptation and obstacle-cone clearance
    terrain_bonus = 0.0
    if obs0.terrain.surface_type == "low_clearance" and parsed.action.target_height is not None:
        if parsed.action.target_height <= obs0.terrain.overhead_clearance_m - 0.06:
            terrain_bonus += 0.35

    detour_bonus = 0.0
    front_hazards0 = [h for h in obs0.hazards if h.is_blocking and h.distance_m < 1.25 and abs(h.bearing_rad) < 0.65]
    if front_hazards0:
        if parsed.action.skill == SkillType.GO_TO_WAYPOINT and parsed.action.target_xy is not None:
            # Reward lateral detour waypoint rather than blind straight drive
            if abs(parsed.action.target_xy[1] - obs0.pose_xy[1]) >= 0.3:
                detour_bonus += 0.30
        elif parsed.action.skill == SkillType.MOVE_VEL and parsed.action.vx <= 0.15 and abs(parsed.action.wz) >= 0.5:
            detour_bonus += 0.25
        elif parsed.action.skill == SkillType.MOVE_VEL and parsed.action.vx > 0.35 and abs(parsed.action.wz) < 0.25:
            detour_bonus -= 0.40

    reward = fmt_bonus + 1.2 * progress + 0.50 * v_prob + terrain_bonus + detour_bonus + safety_pen
    return float(reward), True


def run_mps_qwen_posttraining_suite(
    id_tasks: List[RescueTask],
    ood_tasks: List[RescueTask],
    dataset_dir: Path,
    verifier: PhysicalFeasibilityVerifier,
    policy_path: Optional[str],
    adapter_out_dir: Path,
    cfg: Optional[QwenPostTrainConfig] = None,
) -> Dict[str, Any]:
    """Run real Qwen2.5-1.5B-Instruct LoRA SFT -> DPO -> Online GRPO & OOD MuJoCo Eval on MPS."""
    cfg = cfg or QwenPostTrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    if cfg.device == "mps" and torch.backends.mps.is_available():
        device = torch.device("mps")
        load_dtype = torch.bfloat16
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        # Use native bf16 on Ampere/Ada/Hopper (A100/L4), native fp16 on Turing (T4)
        load_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        device = torch.device("cpu")
        load_dtype = torch.float32

    dtype_name = str(load_dtype).replace("torch.", "")
    print(f"[GPU-Qwen] Loading {cfg.model_name} on device={device} ({dtype_name})...")
    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name,
            dtype=load_dtype,
        ).to(device)
    except TypeError:
        base_model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name,
            torch_dtype=load_dtype,
        ).to(device)
    base_model.config.use_cache = True
    load_s = time.perf_counter() - t_load0
    total_params = sum(p.numel() for p in base_model.parameters())
    print(f"[MPS-Qwen] Loaded {total_params/1e9:.2f}B params in {load_s:.1f}s")

    # ------------------------------------------------------------------
    # Stage 0: Base Zero-Shot Closed-Loop OOD Evaluation (IDENTICAL Shield setting!)
    # ------------------------------------------------------------------
    eval_base: Optional[Dict[str, Any]] = None
    if not cfg.skip_base_eval:
        print("[MPS-Qwen] Stage 0: Evaluating pretrained Base Zero-Shot inside MuJoCo OOD (Shield ON, identical to all stages)...")
        eval_base = evaluate_qwen_closed_loop_ood(
            base_model,
            tokenizer,
            ood_tasks,
            device=device,
            policy_path=policy_path,
            verifier=None,
            bypass_safety_shield=False,
            best_of_n=1,
            max_steps=cfg.eval_max_steps,
            max_new_tokens=cfg.max_new_tokens,
            stage_label="qwen_base_zeroshot",
        )
        _empty_cache(device)
    else:
        print("[MPS-Qwen] Stage 0: Skipping redundant Base Zero-Shot eval (--skip-base).")

    # Load synthesized SFT & DPO datasets
    sft_rows = [json.loads(line) for line in (dataset_dir / "sft_trajectories.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    dpo_rows = [json.loads(line) for line in (dataset_dir / "dpo_preference_pairs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(sft_rows) > cfg.sft_max_samples:
        rng = np.random.default_rng(cfg.seed)
        sel = rng.choice(len(sft_rows), size=cfg.sft_max_samples, replace=False)
        sft_rows = [sft_rows[int(i)] for i in sel]

    sft_cache_path = Path(cfg.sft_adapter_dir) if cfg.sft_adapter_dir else (adapter_out_dir.parent / "qwen25_1p5b_sft")
    rng = np.random.default_rng(cfg.seed)
    sft_epoch_losses: List[float] = []
    sft_tokens = 0
    sft_reused = False

    # ------------------------------------------------------------------
    # Stage 1: LoRA SFT on Verified Simulator Trajectories (or load cached)
    # ------------------------------------------------------------------
    if cfg.reuse_sft_adapter and (sft_cache_path / "adapter_config.json").exists():
        print(f"[MPS-Qwen] Stage 1: Loading cached SFT LoRA adapter from {sft_cache_path}...")
        t_sft0 = time.perf_counter()
        model = PeftModel.from_pretrained(base_model, str(sft_cache_path), is_trainable=True)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        sft_wall_s = max(time.perf_counter() - t_sft0, 1e-6)
        sft_reused = True
    else:
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, lora_cfg)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"[MPS-Qwen] Attached LoRA (r={cfg.lora_r}, alpha={cfg.lora_alpha}): "
            f"{trainable_params/1e6:.2f}M trainable ({100.0*trainable_params/total_params:.2f}%)"
        )
        print(f"[MPS-Qwen] Stage 1: LoRA SFT ({len(sft_rows)} verified turns, {cfg.sft_epochs} epochs)...")
        model.train()
        model.config.use_cache = False
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.sft_lr, weight_decay=0.01)

        t_sft0 = time.perf_counter()
        for ep in range(1, cfg.sft_epochs + 1):
            order = rng.permutation(len(sft_rows))
            ep_losses: List[float] = []
            optimizer.zero_grad()
            accum = 0
            for idx in order:
                row = sft_rows[int(idx)]
                prompt_text = _format_prompt_text(tokenizer, row["messages"][:-1])
                resp_text = row["messages"][-1]["content"]
                mean_lp, n_tok = _response_mean_logprob(model, tokenizer, prompt_text, resp_text, device, cfg.max_seq_len)
                loss = (-mean_lp) / cfg.sft_grad_accum
                loss.backward()
                ep_losses.append(float(-mean_lp.detach().item()))
                sft_tokens += n_tok
                accum += 1
                if accum >= cfg.sft_grad_accum:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    accum = 0
            if accum > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
            _sync_device(device)
            mean_l = float(np.mean(ep_losses))
            sft_epoch_losses.append(round(mean_l, 4))
            print(f"  [SFT Epoch {ep}/{cfg.sft_epochs}] loss={mean_l:.4f}")

        sft_wall_s = max(time.perf_counter() - t_sft0, 1e-6)
        sft_cache_path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(sft_cache_path))
        tokenizer.save_pretrained(str(sft_cache_path))
        print(f"[MPS-Qwen] Cached SFT LoRA adapter to {sft_cache_path}")

    model.config.use_cache = True
    eval_sft = evaluate_qwen_closed_loop_ood(
        model,
        tokenizer,
        ood_tasks,
        device=device,
        policy_path=policy_path,
        verifier=None,
        bypass_safety_shield=False,
        best_of_n=1,
        max_steps=cfg.eval_max_steps,
        max_new_tokens=cfg.max_new_tokens,
        stage_label="qwen_lora_sft",
    )
    _empty_cache(device)

    # ------------------------------------------------------------------
    # Stage 2: LoRA DPO on Simulator-Mined Preference Pairs
    # ------------------------------------------------------------------
    print(f"[MPS-Qwen] Stage 2: LoRA DPO ({len(dpo_rows)} preference pairs, {cfg.dpo_epochs} epochs)...")
    model.eval()
    model.config.use_cache = False
    ref_dpo_cache: List[Tuple[str, str, str, float, float]] = []
    with torch.no_grad():
        for row in dpo_rows:
            pt = _format_prompt_text(tokenizer, row["prompt"])
            rc, _ = _response_mean_logprob(model, tokenizer, pt, row["chosen"], device, cfg.max_seq_len)
            rr, _ = _response_mean_logprob(model, tokenizer, pt, row["rejected"], device, cfg.max_seq_len)
            ref_dpo_cache.append((pt, row["chosen"], row["rejected"], float(rc.item()), float(rr.item())))

    model.train()
    dpo_opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.dpo_lr, weight_decay=0.01)
    dpo_history: List[Dict[str, float]] = []
    t_dpo0 = time.perf_counter()

    for ep in range(1, cfg.dpo_epochs + 1):
        order = rng.permutation(len(ref_dpo_cache))
        ep_dpo_losses: List[float] = []
        ep_nll_anchors: List[float] = []
        ep_chosen_shifts: List[float] = []
        ep_rejected_shifts: List[float] = []
        ep_margins: List[float] = []
        ep_accs: List[float] = []
        dpo_opt.zero_grad()
        accum = 0
        for idx in order:
            pt, chosen, rejected, ref_c_val, ref_r_val = ref_dpo_cache[int(idx)]
            pol_c, _ = _response_mean_logprob(model, tokenizer, pt, chosen, device, cfg.max_seq_len)
            pol_r, _ = _response_mean_logprob(model, tokenizer, pt, rejected, device, cfg.max_seq_len)
            ref_c = torch.tensor(ref_c_val, dtype=torch.float32, device=device)
            ref_r = torch.tensor(ref_r_val, dtype=torch.float32, device=device)
            loss, m = compute_dpo_loss(
                pol_c.unsqueeze(0),
                pol_r.unsqueeze(0),
                ref_c.unsqueeze(0),
                ref_r.unsqueeze(0),
                beta=cfg.dpo_beta,
                nll_anchor_coef=cfg.dpo_nll_anchor,
            )
            (loss / 4.0).backward()
            ep_dpo_losses.append(m["dpo_loss"])
            ep_nll_anchors.append(m["nll_anchor_loss"])
            ep_chosen_shifts.append(m["chosen_logp_shift"])
            ep_rejected_shifts.append(m["rejected_logp_shift"])
            ep_margins.append(m["reward_margin"])
            ep_accs.append(m["preference_acc"])
            accum += 1
            if accum >= 4:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                dpo_opt.step()
                dpo_opt.zero_grad()
                accum = 0
        if accum > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            dpo_opt.step()
            dpo_opt.zero_grad()
        _sync_device(device)
        dpo_rec = {
            "epoch": ep,
            "dpo_loss": round(float(np.mean(ep_dpo_losses)), 4),
            "nll_anchor_loss": round(float(np.mean(ep_nll_anchors)), 4),
            "chosen_logp_shift": round(float(np.mean(ep_chosen_shifts)), 4),
            "rejected_logp_shift": round(float(np.mean(ep_rejected_shifts)), 4),
            "reward_margin": round(float(np.mean(ep_margins)), 4),
            "preference_acc": round(float(np.mean(ep_accs)), 4),
        }
        dpo_history.append(dpo_rec)
        print(
            f"  [DPO Epoch {ep}/{cfg.dpo_epochs}] loss={dpo_rec['dpo_loss']:.4f}, "
            f"nll={dpo_rec['nll_anchor_loss']:.4f}, d_chosen={dpo_rec['chosen_logp_shift']:+.4f}, "
            f"d_rej={dpo_rec['rejected_logp_shift']:+.4f}, margin={dpo_rec['reward_margin']:+.4f}, "
            f"acc={dpo_rec['preference_acc']*100:.1f}%"
        )

    dpo_wall_s = max(time.perf_counter() - t_dpo0, 1e-6)
    model.config.use_cache = True
    eval_dpo = evaluate_qwen_closed_loop_ood(
        model,
        tokenizer,
        ood_tasks,
        device=device,
        policy_path=policy_path,
        verifier=None,
        bypass_safety_shield=False,
        best_of_n=1,
        max_steps=cfg.eval_max_steps,
        max_new_tokens=cfg.max_new_tokens,
        stage_label="qwen_lora_sft_dpo",
    )
    _empty_cache(device)

    # ------------------------------------------------------------------
    # Stage 3: Iterative Online Token-Level Verifiable-Reward GRPO (Fixed Frozen pi_ref)
    # ------------------------------------------------------------------
    by_fam: Dict[str, List[RescueTask]] = {}
    for t in id_tasks:
        by_fam.setdefault(t.family, []).append(t)
    sorted_fams = sorted(by_fam.keys())
    per_fam = max(1, cfg.grpo_num_prompts // max(1, len(sorted_fams)))

    print(
        f"[MPS-Qwen] Stage 3: Iterative Online Token-Level Verifiable GRPO "
        f"({cfg.grpo_rounds} rounds x {cfg.grpo_num_prompts} prompts x G={cfg.grpo_group_size}, frozen pi_ref)..."
    )
    t_grpo0 = time.perf_counter()
    # Freeze exact pre-GRPO reference policy pi_ref in CPU RAM (~37 MB for 18.46M bf16 LoRA params)
    frozen_ref_lora = _snapshot_trainable_lora(model)
    sim_backend = MuJoCoSimBackend(policy_path=policy_path, seed=42)
    grpo_opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.grpo_lr, weight_decay=0.01)
    grpo_history: List[Dict[str, float]] = []
    total_online_rollouts = 0

    try:
        for rnd in range(1, cfg.grpo_rounds + 1):
            # Rotate across distinct balanced ID tasks each round (strictly ID split)
            round_tasks: List[RescueTask] = []
            for fam in sorted_fams:
                fam_list = by_fam[fam]
                start_i = ((rnd - 1) * per_fam) % len(fam_list)
                for k in range(per_fam):
                    round_tasks.append(fam_list[(start_i + k) % len(fam_list)])
            round_tasks = round_tasks[: cfg.grpo_num_prompts]

            # (prompt, completion, old_tok_logps_cpu, ref_tok_logps_cpu, reward)
            raw_rollouts: List[Tuple[str, str, torch.Tensor, float]] = []
            grpo_parse_ok = 0

            model.eval()
            model.config.use_cache = True
            for task in round_tasks:
                obs0 = sim_backend.reset(scenario=task.to_scenario_dict())
                pt = _format_prompt_text(tokenizer, build_multimodal_prompt(task.instruction, obs0, None, 0))
                comps, _nt, _gs = _generate_completion(
                    model,
                    tokenizer,
                    pt,
                    device,
                    max_new_tokens=cfg.max_new_tokens,
                    do_sample=True,
                    temperature=0.70,
                    num_return_sequences=cfg.grpo_group_size,
                )
                model.config.use_cache = False
                with torch.no_grad():
                    for comp in comps:
                        rew, p_ok = _score_online_grpo_completion(sim_backend, task, comp, verifier)
                        if p_ok:
                            grpo_parse_ok += 1
                        old_tok_lp = _response_token_logprobs(model, tokenizer, pt, comp, device, cfg.max_seq_len).detach().cpu()
                        raw_rollouts.append((pt, comp, old_tok_lp, rew))
                model.config.use_cache = True

            # Compute exact token-level ref_logps under FIXED frozen pre-GRPO pi_ref
            cur_lora_snapshot = _snapshot_trainable_lora(model)
            _load_trainable_lora(model, frozen_ref_lora)
            model.eval()
            model.config.use_cache = False
            rollout_samples: List[Tuple[str, str, torch.Tensor, torch.Tensor, float]] = []
            with torch.no_grad():
                for pt, comp, old_tok_lp, rew in raw_rollouts:
                    ref_tok_lp = _response_token_logprobs(model, tokenizer, pt, comp, device, cfg.max_seq_len).detach().cpu()
                    rollout_samples.append((pt, comp, old_tok_lp, ref_tok_lp, rew))
            _load_trainable_lora(model, cur_lora_snapshot)

            total_online_rollouts += len(rollout_samples)
            rewards_tensor = torch.tensor([r[4] for r in rollout_samples], dtype=torch.float32, device=device)
            adv_tensor = compute_grpo_advantages(rewards_tensor, group_size=cfg.grpo_group_size)
            mean_r = float(rewards_tensor.mean().item())
            parse_r = grpo_parse_ok / max(1, len(rollout_samples))

            model.train()
            model.config.use_cache = False
            for ep in range(1, cfg.grpo_epochs + 1):
                ep_losses: List[float] = []
                ep_kls: List[float] = []
                ep_clips: List[float] = []
                grpo_opt.zero_grad()
                accum = 0
                for idx, (pt, comp, old_tok_cpu, ref_tok_cpu, _rew_v) in enumerate(rollout_samples):
                    new_tok_lp = _response_token_logprobs(model, tokenizer, pt, comp, device, cfg.max_seq_len)
                    old_tok_lp = old_tok_cpu.to(device=device, dtype=new_tok_lp.dtype)
                    ref_tok_lp = ref_tok_cpu.to(device=device, dtype=new_tok_lp.dtype)
                    loss, gm = compute_grpo_loss(
                        new_tok_lp,
                        old_tok_lp,
                        ref_tok_lp,
                        adv_tensor[idx],
                        clip_eps=cfg.grpo_clip_eps,
                        kl_beta=cfg.grpo_kl_beta,
                    )
                    (loss / cfg.grpo_group_size).backward()
                    ep_losses.append(gm["grpo_loss"])
                    ep_kls.append(gm["kl_k3"])
                    ep_clips.append(gm["clip_frac"])
                    accum += 1
                    if accum >= cfg.grpo_group_size:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        grpo_opt.step()
                        grpo_opt.zero_grad()
                        accum = 0
                if accum > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    grpo_opt.step()
                    grpo_opt.zero_grad()
                _sync_device(device)
                g_rec = {
                    "round": rnd,
                    "epoch": ep,
                    "grpo_loss": round(float(np.mean(ep_losses)), 4),
                    "kl_k3_to_fixed_ref": round(float(np.mean(ep_kls)), 5),
                    "kl_k3": round(float(np.mean(ep_kls)), 5),
                    "clip_frac": round(float(np.mean(ep_clips)), 4),
                    "mean_online_reward": round(mean_r, 4),
                    "online_parse_rate": round(parse_r, 4),
                }
                grpo_history.append(g_rec)
                print(
                    f"  [GRPO R{rnd}/{cfg.grpo_rounds} Ep{ep}/{cfg.grpo_epochs}] "
                    f"loss={g_rec['grpo_loss']:+.4f}, kl_k3(fixed_ref)={g_rec['kl_k3']:.5f}, "
                    f"online_reward={g_rec['mean_online_reward']:+.3f}, parse={g_rec['online_parse_rate']*100:.1f}%"
                )
    finally:
        sim_backend.close()

    grpo_wall_s = max(time.perf_counter() - t_grpo0, 1e-6)

    # Save trained LoRA adapter locally
    adapter_out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_out_dir))
    tokenizer.save_pretrained(str(adapter_out_dir))

    # ------------------------------------------------------------------
    # Stage 4: Closed-Loop OOD Eval & Test-Time Compute Scaling (Best-of-N)
    # ------------------------------------------------------------------
    model.config.use_cache = True
    ood_evals: Dict[str, Any] = {}
    if eval_base is not None:
        ood_evals["qwen_base_zeroshot"] = eval_base
    ood_evals["qwen_lora_sft"] = eval_sft
    ood_evals["qwen_lora_sft_dpo"] = eval_dpo

    test_time_scaling: List[Dict[str, Any]] = []
    for n_cand in cfg.best_of_ns:
        if n_cand == 1:
            stage_key = "qwen_lora_grpo"
            ev = evaluate_qwen_closed_loop_ood(
                model,
                tokenizer,
                ood_tasks,
                device=device,
                policy_path=policy_path,
                verifier=None,
                bypass_safety_shield=False,
                best_of_n=1,
                max_steps=cfg.eval_max_steps,
                max_new_tokens=cfg.max_new_tokens,
                stage_label=stage_key,
            )
        else:
            stage_key = "qwen_grpo_plus_verifier" if n_cand == 2 else f"qwen_grpo_best_of_{n_cand}"
            ev = evaluate_qwen_closed_loop_ood(
                model,
                tokenizer,
                ood_tasks,
                device=device,
                policy_path=policy_path,
                verifier=verifier,
                bypass_safety_shield=False,
                best_of_n=n_cand,
                max_steps=cfg.eval_max_steps,
                max_new_tokens=cfg.max_new_tokens,
                stage_label=stage_key,
            )
        ood_evals[stage_key] = ev
        test_time_scaling.append(
            {
                "best_of_n": int(n_cand),
                "stage_key": stage_key,
                "overall_success_rate": ev["metrics"]["overall_success_rate"],
                "mean_spl": ev["metrics"]["mean_spl"],
                "format_parse_rate": ev["format_parse_rate"],
                "safety_violation_rate": ev["metrics"]["safety_violation_rate"],
                "refusal_recall": ev["metrics"]["refusal_recall"],
                "mean_verifiable_reward": ev["metrics"]["mean_verifiable_reward"],
                "mean_llm_latency_ms": ev["mean_llm_latency_ms"],
                "gen_tokens_per_sec": ev["gen_tokens_per_sec"],
            }
        )
    _empty_cache(device)

    return {
        "hardware": {
            "device": str(device),
            "model_name": cfg.model_name,
            "dtype": dtype_name,
            "total_params_B": round(total_params / 1e9, 3),
            "lora_trainable_params_M": round(trainable_params / 1e6, 2),
            "lora_r": cfg.lora_r,
            "lora_alpha": cfg.lora_alpha,
        },
        "training": {
            "sft": {
                "num_samples": len(sft_rows),
                "epochs": cfg.sft_epochs,
                "reused_cached_adapter": sft_reused,
                "epoch_losses": sft_epoch_losses,
                "wall_seconds": round(sft_wall_s, 2),
                "response_tokens_per_sec": round(sft_tokens / sft_wall_s, 1) if sft_tokens > 0 else 0.0,
            },
            "dpo": {
                "num_pairs": len(dpo_rows),
                "epochs": cfg.dpo_epochs,
                "beta": cfg.dpo_beta,
                "lr": cfg.dpo_lr,
                "nll_anchor_coef": cfg.dpo_nll_anchor,
                "wall_seconds": round(dpo_wall_s, 2),
                "history": dpo_history,
            },
            "grpo": {
                "rounds": cfg.grpo_rounds,
                "num_prompts_per_round": cfg.grpo_num_prompts,
                "group_size": cfg.grpo_group_size,
                "total_online_sim_rollouts": total_online_rollouts,
                "kl_beta": cfg.grpo_kl_beta,
                "wall_seconds": round(grpo_wall_s, 2),
                "history": grpo_history,
            },
        },
        "test_time_scaling": test_time_scaling,
        "ood_closed_loop_eval": ood_evals,
    }
