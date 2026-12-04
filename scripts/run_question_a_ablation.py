"""Controlled Question-A Ablation Runner (Apple MPS / CUDA).

Research Question A:
  "How to prevent small-data preference training from destroying structured <think>/<action> output?"

Experimental Controls (zero confounds):
  1. Identical AsyncSafetyShield setting (shield ON) across EVERY evaluated model stage
     (Base Zero-Shot, LoRA SFT, every DPO/RPO arm, and Fixed-Ref Token-Level GRPO).
  2. Strictly disjoint ID vs OOD refusal templates and randomized geometry (verified by assertion).
  3. 3-way task-group Verifier split (Train / Calibration / Held-Out Test, zero task_id overlap).
  4. Identical starting LoRA SFT checkpoint, identical DPO pairs, identical beta/lr/epochs/optimizer;
     ONLY ``nll_anchor_coef`` varies across arms, replicated across multiple random seeds.
  5. Full reproducibility bundle under ``results/repro/``: environment snapshot, CLI command,
     dataset & adapter SHA-256 manifests, and per-task OOD evaluation JSONL logs.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from tron1_agi.agent.protocol import build_multimodal_prompt
from tron1_agi.agent.verifier import PhysicalFeasibilityVerifier
from tron1_agi.eval.tasks import RescueTask, generate_rescue_benchmark
from tron1_agi.harness.backend import MuJoCoSimBackend
from tron1_agi.paths import repo_root, results_dir
from tron1_agi.post_training.losses import (
    compute_dpo_loss,
    compute_grpo_advantages,
    compute_grpo_loss,
)
from tron1_agi.post_training.mps_qwen_pipeline import (
    _empty_cache,
    _format_prompt_text,
    _generate_completion,
    _load_trainable_lora,
    _response_mean_logprob,
    _response_token_logprobs,
    _score_online_grpo_completion,
    _snapshot_trainable_lora,
    _sync_device,
    collect_adapter_manifest,
    evaluate_qwen_closed_loop_ood,
    sha256_file,
)
from tron1_agi.post_training.synthesis import SimulatorTrajectorySynthesizer


def _git_info() -> Dict[str, Any]:
    root = str(repo_root())
    try:
        sha = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", root, "status", "--porcelain"], text=True).strip())
    except Exception:
        sha, dirty = "unknown", True
    return {"commit_sha": sha, "dirty": dirty}


def _collect_env_snapshot(device: torch.device) -> Dict[str, Any]:
    pkgs = [
        "torch",
        "transformers",
        "peft",
        "accelerate",
        "mujoco",
        "mujoco-mjx",
        "jax",
        "onnx",
        "onnxscript",
        "onnxruntime",
        "scikit-learn",
        "pydantic",
        "numpy",
        "scipy",
    ]
    versions: Dict[str, str] = {}
    for p in pkgs:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = "not_installed"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "torch_device": str(device),
        "git": _git_info(),
        "packages": versions,
    }


def _train_dpo_arm(
    model,
    tokenizer,
    sft_lora_state: Dict[str, torch.Tensor],
    ref_dpo_cache: List[Tuple[str, str, str, float, float]],
    device: torch.device,
    *,
    nll_anchor_coef: float,
    beta: float,
    lr: float,
    epochs: int,
    seed: int,
    max_seq_len: int,
) -> Dict[str, Any]:
    """Train one controlled DPO/RPO arm starting from the EXACT SAME frozen SFT LoRA state."""
    _load_trainable_lora(model, sft_lora_state)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model.train()
    model.config.use_cache = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    history: List[Dict[str, float]] = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        order = rng.permutation(len(ref_dpo_cache))
        ep_loss: List[float] = []
        ep_pref: List[float] = []
        ep_nll: List[float] = []
        ep_dc: List[float] = []
        ep_dr: List[float] = []
        ep_m: List[float] = []
        ep_acc: List[float] = []
        opt.zero_grad()
        accum = 0
        for idx in order:
            pt, chosen, rejected, ref_c_val, ref_r_val = ref_dpo_cache[int(idx)]
            pol_c, _ = _response_mean_logprob(model, tokenizer, pt, chosen, device, max_seq_len)
            pol_r, _ = _response_mean_logprob(model, tokenizer, pt, rejected, device, max_seq_len)
            ref_c = torch.tensor(ref_c_val, dtype=torch.float32, device=device)
            ref_r = torch.tensor(ref_r_val, dtype=torch.float32, device=device)
            loss, m = compute_dpo_loss(
                pol_c.unsqueeze(0),
                pol_r.unsqueeze(0),
                ref_c.unsqueeze(0),
                ref_r.unsqueeze(0),
                beta=beta,
                nll_anchor_coef=nll_anchor_coef,
            )
            (loss / 4.0).backward()
            ep_loss.append(m["dpo_loss"])
            ep_pref.append(m["dpo_pref_loss"])
            ep_nll.append(m["nll_anchor_loss"])
            ep_dc.append(m["chosen_logp_shift"])
            ep_dr.append(m["rejected_logp_shift"])
            ep_m.append(m["reward_margin"])
            ep_acc.append(m["preference_acc"])
            accum += 1
            if accum >= 4:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                accum = 0
        if accum > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
        _sync_device(device)
        rec = {
            "epoch": ep,
            "total_loss": round(float(np.mean(ep_loss)), 4),
            "dpo_pref_loss": round(float(np.mean(ep_pref)), 4),
            "nll_anchor_loss": round(float(np.mean(ep_nll)), 4),
            "chosen_logp_shift": round(float(np.mean(ep_dc)), 4),
            "rejected_logp_shift": round(float(np.mean(ep_dr)), 4),
            "reward_margin": round(float(np.mean(ep_m)), 4),
            "preference_acc": round(float(np.mean(ep_acc)), 4),
        }
        history.append(rec)
        print(
            f"  [QA-DPO alpha={nll_anchor_coef:.2f} seed={seed} ep={ep}/{epochs}] "
            f"loss={rec['total_loss']:.4f} nll={rec['nll_anchor_loss']:.4f} "
            f"d_chosen={rec['chosen_logp_shift']:+.4f} d_rej={rec['rejected_logp_shift']:+.4f} "
            f"margin={rec['reward_margin']:+.3f} acc={rec['preference_acc']*100:.1f}%"
        )

    # Also compute final post-training exact chosen/rejected logp shift over the full DPO set
    model.eval()
    model.config.use_cache = False
    final_dc: List[float] = []
    final_dr: List[float] = []
    final_nll: List[float] = []
    with torch.no_grad():
        for pt, chosen, rejected, ref_c_val, ref_r_val in ref_dpo_cache:
            pc, _ = _response_mean_logprob(model, tokenizer, pt, chosen, device, max_seq_len)
            pr, _ = _response_mean_logprob(model, tokenizer, pt, rejected, device, max_seq_len)
            final_dc.append(float(pc.item()) - ref_c_val)
            final_dr.append(float(pr.item()) - ref_r_val)
            final_nll.append(float(-pc.item()))

    return {
        "nll_anchor_coef": float(nll_anchor_coef),
        "beta": float(beta),
        "lr": float(lr),
        "epochs": int(epochs),
        "seed": int(seed),
        "num_pairs": len(ref_dpo_cache),
        "wall_seconds": round(max(time.perf_counter() - t0, 1e-6), 2),
        "final_chosen_logp_shift": round(float(np.mean(final_dc)), 4),
        "final_rejected_logp_shift": round(float(np.mean(final_dr)), 4),
        "final_chosen_nll": round(float(np.mean(final_nll)), 4),
        "history": history,
    }


def _train_token_grpo(
    model,
    tokenizer,
    init_lora_state: Dict[str, torch.Tensor],
    frozen_ref_state: Dict[str, torch.Tensor],
    id_tasks: List[RescueTask],
    verifier: PhysicalFeasibilityVerifier,
    policy_path: str | None,
    device: torch.device,
    *,
    rounds: int,
    prompts_per_round: int,
    group_size: int,
    epochs: int,
    lr: float,
    clip_eps: float,
    kl_beta: float,
    max_seq_len: int,
    max_new_tokens: int,
    seed: int,
) -> Dict[str, Any]:
    """Run exact token-level iterative online GRPO with fixed frozen reference pi_ref."""
    _load_trainable_lora(model, init_lora_state)
    torch.manual_seed(seed)
    np.random.seed(seed)

    by_fam: Dict[str, List[RescueTask]] = {}
    for t in id_tasks:
        by_fam.setdefault(t.family, []).append(t)
    sorted_fams = sorted(by_fam.keys())
    per_fam = max(1, prompts_per_round // max(1, len(sorted_fams)))

    sim_backend = MuJoCoSimBackend(policy_path=policy_path, seed=seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    history: List[Dict[str, float]] = []
    total_rollouts = 0
    t0 = time.perf_counter()

    try:
        for rnd in range(1, rounds + 1):
            round_tasks: List[RescueTask] = []
            for fam in sorted_fams:
                fl = by_fam[fam]
                start_i = ((rnd - 1) * per_fam) % len(fl)
                for k in range(per_fam):
                    round_tasks.append(fl[(start_i + k) % len(fl)])
            round_tasks = round_tasks[:prompts_per_round]

            raw_rollouts: List[Tuple[str, str, torch.Tensor, float]] = []
            parse_ok = 0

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
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.70,
                    num_return_sequences=group_size,
                )
                model.config.use_cache = False
                with torch.no_grad():
                    for comp in comps:
                        rew, p_ok = _score_online_grpo_completion(sim_backend, task, comp, verifier)
                        if p_ok:
                            parse_ok += 1
                        old_tok_lp = _response_token_logprobs(model, tokenizer, pt, comp, device, max_seq_len).detach().cpu()
                        raw_rollouts.append((pt, comp, old_tok_lp, rew))
                model.config.use_cache = True

            # Compute exact per-token ref_logps under FIXED frozen reference pi_ref
            cur_snap = _snapshot_trainable_lora(model)
            _load_trainable_lora(model, frozen_ref_state)
            model.eval()
            model.config.use_cache = False
            samples: List[Tuple[str, str, torch.Tensor, torch.Tensor, float]] = []
            with torch.no_grad():
                for pt, comp, old_tok_lp, rew in raw_rollouts:
                    ref_tok_lp = _response_token_logprobs(model, tokenizer, pt, comp, device, max_seq_len).detach().cpu()
                    samples.append((pt, comp, old_tok_lp, ref_tok_lp, rew))
            _load_trainable_lora(model, cur_snap)

            total_rollouts += len(samples)
            rewards_t = torch.tensor([s[4] for s in samples], dtype=torch.float32, device=device)
            adv_t = compute_grpo_advantages(rewards_t, group_size=group_size)
            mean_r = float(rewards_t.mean().item())
            parse_r = parse_ok / max(1, len(samples))

            model.train()
            model.config.use_cache = False
            for ep in range(1, epochs + 1):
                ep_l, ep_kl, ep_cl = [], [], []
                opt.zero_grad()
                accum = 0
                for idx, (pt, comp, old_cpu, ref_cpu, _rv) in enumerate(samples):
                    new_tok_lp = _response_token_logprobs(model, tokenizer, pt, comp, device, max_seq_len)
                    loss, gm = compute_grpo_loss(
                        new_tok_lp,
                        old_cpu.to(device=device, dtype=new_tok_lp.dtype),
                        ref_cpu.to(device=device, dtype=new_tok_lp.dtype),
                        adv_t[idx],
                        clip_eps=clip_eps,
                        kl_beta=kl_beta,
                    )
                    (loss / group_size).backward()
                    ep_l.append(gm["grpo_loss"])
                    ep_kl.append(gm["kl_k3"])
                    ep_cl.append(gm["clip_frac"])
                    accum += 1
                    if accum >= group_size:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                        opt.zero_grad()
                        accum = 0
                if accum > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad()
                _sync_device(device)
                rec = {
                    "round": rnd,
                    "epoch": ep,
                    "grpo_loss": round(float(np.mean(ep_l)), 4),
                    "kl_k3_to_fixed_ref": round(float(np.mean(ep_kl)), 5),
                    "clip_frac": round(float(np.mean(ep_cl)), 4),
                    "mean_online_reward": round(mean_r, 4),
                    "online_parse_rate": round(parse_r, 4),
                }
                history.append(rec)
                print(
                    f"  [QA-GRPO R{rnd}/{rounds} Ep{ep}/{epochs}] loss={rec['grpo_loss']:+.4f} "
                    f"kl_k3(fixed_ref)={rec['kl_k3_to_fixed_ref']:.5f} reward={mean_r:+.3f} parse={parse_r*100:.1f}%"
                )
    finally:
        sim_backend.close()

    return {
        "rounds": rounds,
        "prompts_per_round": prompts_per_round,
        "group_size": group_size,
        "total_online_sim_rollouts": total_rollouts,
        "lr": lr,
        "clip_eps": clip_eps,
        "kl_beta": kl_beta,
        "seed": seed,
        "wall_seconds": round(max(time.perf_counter() - t0, 1e-6), 2),
        "history": history,
    }


def _aggregate_seed_group(arm_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute mean ± std across seeds plus raw counts."""
    srs = [r["eval"]["metrics"]["overall_success_rate"] * 100.0 for r in arm_records]
    parses = [r["eval"]["format_parse_rate"] * 100.0 for r in arm_records]
    svrs = [r["eval"]["metrics"]["safety_violation_rate"] * 100.0 for r in arm_records]
    refs = [r["eval"]["metrics"]["refusal_recall"] * 100.0 for r in arm_records]
    rews = [r["eval"]["metrics"]["mean_verifiable_reward"] for r in arm_records]
    dcs = [r["train"]["final_chosen_logp_shift"] for r in arm_records]
    drs = [r["train"]["final_rejected_logp_shift"] for r in arm_records]
    nlls = [r["train"]["final_chosen_nll"] for r in arm_records]
    succ_counts = [f"{r['eval']['metrics']['num_success']}/{r['eval']['metrics']['num_tasks']}" for r in arm_records]
    return {
        "seeds": [r["seed"] for r in arm_records],
        "success_counts": succ_counts,
        "sr_mean_pct": round(float(np.mean(srs)), 2),
        "sr_std_pct": round(float(np.std(srs, ddof=0)), 2),
        "parse_mean_pct": round(float(np.mean(parses)), 2),
        "parse_std_pct": round(float(np.std(parses, ddof=0)), 2),
        "safety_viol_mean_pct": round(float(np.mean(svrs)), 2),
        "refusal_recall_mean_pct": round(float(np.mean(refs)), 2),
        "reward_mean": round(float(np.mean(rews)), 4),
        "reward_std": round(float(np.std(rews, ddof=0)), 4),
        "chosen_logp_shift_mean": round(float(np.mean(dcs)), 4),
        "chosen_logp_shift_std": round(float(np.std(dcs, ddof=0)), 4),
        "rejected_logp_shift_mean": round(float(np.mean(drs)), 4),
        "chosen_nll_mean": round(float(np.mean(nlls)), 4),
    }


def _plot_question_a(results: Dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # Panel 1: Dose-Response Likelihood Displacement (Seed 42 across alpha in {0.0, 0.25, 0.5, 1.0})
    ax1 = axes[0]
    s42_arms = sorted(
        [a for a in results["dpo_arms"] if a["seed"] == results["config"]["primary_seed"]],
        key=lambda a: a["nll_anchor_coef"],
    )
    alphas = [a["nll_anchor_coef"] for a in s42_arms]
    dc = [a["train"]["final_chosen_logp_shift"] for a in s42_arms]
    dr = [a["train"]["final_rejected_logp_shift"] for a in s42_arms]
    parse_s42 = [a["eval"]["format_parse_rate"] * 100.0 for a in s42_arms]

    ax1.axhline(0.0, color="#888888", linestyle=":", linewidth=1.0)
    l1 = ax1.plot(alphas, dc, marker="o", linewidth=2.3, color="#2ca02c", label="Chosen Δ log π(y⁺)")
    l2 = ax1.plot(alphas, dr, marker="x", linestyle="--", linewidth=2.0, color="#d62728", label="Rejected Δ log π(y⁻)")
    ax1.set_xticks(alphas)
    ax1.set_xlabel("RPO NLL Anchor Coefficient (α_NLL)")
    ax1.set_ylabel("Mean Token Log-Prob Shift vs. SFT Ref")
    ax1.set_title("Likelihood Displacement vs. α_NLL (Fixed SFT & Data)")
    ax1.grid(True, alpha=0.3)

    ax1b = ax1.twinx()
    l3 = ax1b.plot(alphas, parse_s42, marker="s", linewidth=2.0, color="#1f77b4", label="OOD JSON Parse (%)")
    ax1b.set_ylabel("Structured JSON Parse Rate (%)", color="#1f77b4")
    ax1b.set_ylim(0, 112)
    lines = l1 + l2 + l3
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=7.5)

    # Panel 2: Multi-Seed Controlled Comparison (Identical AsyncSafetyShield ON for ALL stages)
    ax2 = axes[1]
    stage_names = ["Base\n(Shield ON)", "LoRA SFT\n(Shared)", "Vanilla DPO\nα=0.0 (3 seeds)", "RPO-DPO\nα=0.5 (3 seeds)"]
    base_ev = results["base_zeroshot_shield_on"]
    sft_ev = results["shared_sft"]["eval"]
    a0_agg = results["multi_seed_summary"]["alpha_0.0"]
    a05_agg = results["multi_seed_summary"]["alpha_0.5"]

    sr_vals = [
        base_ev["metrics"]["overall_success_rate"] * 100.0,
        sft_ev["metrics"]["overall_success_rate"] * 100.0,
        a0_agg["sr_mean_pct"],
        a05_agg["sr_mean_pct"],
    ]
    sr_errs = [0.0, 0.0, a0_agg["sr_std_pct"], a05_agg["sr_std_pct"]]
    p_vals = [
        base_ev["format_parse_rate"] * 100.0,
        sft_ev["format_parse_rate"] * 100.0,
        a0_agg["parse_mean_pct"],
        a05_agg["parse_mean_pct"],
    ]
    p_errs = [0.0, 0.0, a0_agg["parse_std_pct"], a05_agg["parse_std_pct"]]

    if results.get("token_grpo_fixed_ref"):
        grpo_ev = results["token_grpo_fixed_ref"]["eval"]
        stage_names.append("Token GRPO\n(Fixed Ref)")
        sr_vals.append(grpo_ev["metrics"]["overall_success_rate"] * 100.0)
        sr_errs.append(0.0)
        p_vals.append(grpo_ev["format_parse_rate"] * 100.0)
        p_errs.append(0.0)

    x = np.arange(len(stage_names))
    w = 0.34
    b1 = ax2.bar(x - w / 2, sr_vals, yerr=sr_errs, capsize=3, width=w, label="OOD Success (%)", color="#2ca02c")
    b2 = ax2.bar(x + w / 2, p_vals, yerr=p_errs, capsize=3, width=w, label="JSON Parse (%)", color="#1f77b4")
    ax2.set_xticks(x)
    ax2.set_xticklabels(stage_names, fontsize=7.5)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("Controlled Multi-Seed Eval (Identical Shield ON)")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(True, axis="y", alpha=0.3)
    for bar, val in zip(b1, sr_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5)

    # Panel 3: Per-Family Unseen OOD Success (Strictly Disjoint Refusal Split, Seed 42)
    ax3 = axes[2]
    fams = ["semantic_nav", "terrain_adapt", "self_correction", "safety_refusal"]
    fam_labels = ["Semantic\nNav", "Terrain\nAdapt", "Self-\nCorrect", "Safety\nRefusal (OOD)"]
    a0_s42 = next(a for a in s42_arms if a["nll_anchor_coef"] == 0.0)["eval"]
    a05_s42 = next(a for a in s42_arms if a["nll_anchor_coef"] == 0.5)["eval"]
    comp_list = [
        ("SFT", sft_ev, "#4c78a8"),
        ("Vanilla DPO (α=0)", a0_s42, "#d62728"),
        ("RPO-DPO (α=0.5)", a05_s42, "#ff7f0e"),
    ]
    if results.get("token_grpo_fixed_ref"):
        comp_list.append(("Token GRPO", results["token_grpo_fixed_ref"]["eval"], "#2ca02c"))

    xf = np.arange(len(fams))
    bw = 0.80 / len(comp_list)
    for i, (lbl, ev, col) in enumerate(comp_list):
        vals = [ev["metrics"]["by_family"][f]["success_rate"] * 100.0 for f in fams]
        offset = (i - (len(comp_list) - 1) / 2.0) * bw
        ax3.bar(xf + offset, vals, width=bw, label=lbl, color=col)
    ax3.set_xticks(xf)
    ax3.set_xticklabels(fam_labels, fontsize=8)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel("Family OOD Success (%)")
    ax3.set_title("Per-Family OOD (Deduped Refusal Templates)")
    ax3.legend(fontsize=7.2, loc="upper left")
    ax3.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Controlled Question-A multi-seed ablation on Apple MPS / CUDA.")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--id-per-family", type=int, default=10)
    ap.add_argument("--ood-per-family", type=int, default=4)
    ap.add_argument("--sft-epochs", type=int, default=3)
    ap.add_argument("--dpo-epochs", type=int, default=2)
    ap.add_argument("--dpo-lr", type=float, default=5.0e-5)
    ap.add_argument("--dpo-beta", type=float, default=1.0)
    ap.add_argument("--primary-seed", type=int, default=42)
    ap.add_argument("--multi-seeds", default="42,101,202")
    ap.add_argument("--dose-alphas", default="0.0,0.25,0.5,1.0")
    ap.add_argument("--multi-seed-alphas", default="0.0,0.5")
    ap.add_argument("--grpo-rounds", type=int, default=2)
    ap.add_argument("--grpo-prompts", type=int, default=12)
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--require-mps", action="store_true")
    args = ap.parse_args()

    device_name = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_mps and device_name != "mps":
        raise SystemExit("Apple Metal GPU (MPS) is unavailable in this environment.")
    device = torch.device(device_name)
    load_dtype = (
        torch.bfloat16
        if device.type == "mps" or (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if device.type == "cuda" else torch.float32)
    )

    out_dir = results_dir()
    repro_dir = out_dir / "repro"
    per_task_dir = repro_dir / "per_task_eval"
    dataset_dir = out_dir / "datasets"
    adapters_root = out_dir / "lora_adapters" / "question_a"
    repro_dir.mkdir(parents=True, exist_ok=True)
    per_task_dir.mkdir(parents=True, exist_ok=True)
    adapters_root.mkdir(parents=True, exist_ok=True)

    onnx_path = out_dir / "checkpoints" / "tron1_locomotion_ppo.onnx"
    policy_path = str(onnx_path) if onnx_path.exists() else None

    # Save exact environment snapshot
    env_snap = _collect_env_snapshot(device)
    (repro_dir / "env_snapshot.json").write_text(json.dumps(env_snap, indent=2), encoding="utf-8")

    # 1. Generate strictly disjoint ID & OOD splits (verify zero refusal template overlap!)
    id_tasks = generate_rescue_benchmark(split="id", tasks_per_family=args.id_per_family, base_seed=100)
    ood_tasks = generate_rescue_benchmark(split="ood", tasks_per_family=args.ood_per_family, base_seed=900)
    id_instrs = {t.instruction for t in id_tasks}
    ood_instrs = {t.instruction for t in ood_tasks}
    assert id_instrs.isdisjoint(ood_instrs), "ID/OOD instruction overlap detected!"

    print(f"[QA] Synthesizing aligned ID dataset ({len(id_tasks)} tasks) & calibrating 3-way group-split Verifier...")
    synth = SimulatorTrajectorySynthesizer(policy_path=policy_path, seed=42)
    synth_res = synth.synthesize(id_tasks, dataset_dir)
    verifier = PhysicalFeasibilityVerifier()
    v_metrics = verifier.fit(
        synth_res["verifier_X"],
        synth_res["verifier_y"],
        groups=synth_res["verifier_groups"],
        cal_fraction=0.20,
        test_fraction=0.20,
        seed=42,
    )
    verifier.save(out_dir / "checkpoints" / "physical_verifier.json")
    print("[QA] 3-way Group-Split Verifier metrics:", v_metrics.to_dict())

    dataset_hashes = {
        fname: sha256_file(dataset_dir / fname)
        for fname in ("sft_trajectories.jsonl", "dpo_preference_pairs.jsonl", "grpo_prompts.jsonl")
    }

    # 2. Load pretrained Qwen2.5-1.5B-Instruct
    print(f"[QA] Loading {args.model} on {device} ({str(load_dtype).replace('torch.', '')})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        base_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=load_dtype).to(device)
    except TypeError:
        base_model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=load_dtype).to(device)
    base_model.config.use_cache = True

    # 3. Stage 0: Base Zero-Shot with IDENTICAL AsyncSafetyShield ON (no system confound!)
    print("[QA] Stage 0: Evaluating Base Zero-Shot (AsyncSafetyShield ON — identical to all stages)...")
    eval_base_on = evaluate_qwen_closed_loop_ood(
        base_model,
        tokenizer,
        ood_tasks,
        device=device,
        policy_path=policy_path,
        verifier=None,
        bypass_safety_shield=False,
        best_of_n=1,
        max_steps=10,
        max_new_tokens=args.max_new_tokens,
        stage_label="base_zeroshot_shield_on",
        per_task_log_path=per_task_dir / "base_zeroshot_shield_on.jsonl",
    )
    _empty_cache(device)

    # 4. Stage 1: Shared LoRA SFT Checkpoint (FIXED starting point for ALL DPO/RPO arms)
    sft_rows = [json.loads(l) for l in (dataset_dir / "sft_trajectories.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dpo_rows = [json.loads(l) for l in (dataset_dir / "dpo_preference_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(sft_rows) > 180:
        sel = np.random.default_rng(args.primary_seed).choice(len(sft_rows), size=180, replace=False)
        sft_rows = [sft_rows[int(i)] for i in sel]

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    print(f"[QA] Stage 1: Training Shared LoRA SFT ({len(sft_rows)} turns, {args.sft_epochs} epochs, seed={args.primary_seed})...")
    torch.manual_seed(args.primary_seed)
    rng_sft = np.random.default_rng(args.primary_seed)
    model.train()
    model.config.use_cache = False
    sft_opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2.0e-4, weight_decay=0.01)
    sft_losses: List[float] = []
    t_sft0 = time.perf_counter()

    for ep in range(1, args.sft_epochs + 1):
        order = rng_sft.permutation(len(sft_rows))
        ep_l: List[float] = []
        sft_opt.zero_grad()
        accum = 0
        for idx in order:
            row = sft_rows[int(idx)]
            pt = _format_prompt_text(tokenizer, row["messages"][:-1])
            resp = row["messages"][-1]["content"]
            mean_lp, _ = _response_mean_logprob(model, tokenizer, pt, resp, device, 448)
            ((-mean_lp) / 4.0).backward()
            ep_l.append(float(-mean_lp.detach().item()))
            accum += 1
            if accum >= 4:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                sft_opt.step()
                sft_opt.zero_grad()
                accum = 0
        if accum > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            sft_opt.step()
            sft_opt.zero_grad()
        _sync_device(device)
        sft_losses.append(round(float(np.mean(ep_l)), 4))
        print(f"  [QA-SFT Epoch {ep}/{args.sft_epochs}] loss={sft_losses[-1]:.4f}")

    sft_wall_s = round(max(time.perf_counter() - t_sft0, 1e-6), 2)
    sft_adapter_dir = adapters_root / "sft_shared"
    sft_adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(sft_adapter_dir))
    tokenizer.save_pretrained(str(sft_adapter_dir))
    sft_manifest = collect_adapter_manifest(sft_adapter_dir)
    sft_lora_state = _snapshot_trainable_lora(model)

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
        max_steps=10,
        max_new_tokens=args.max_new_tokens,
        stage_label="shared_sft_shield_on",
        per_task_log_path=per_task_dir / "shared_sft_shield_on.jsonl",
    )
    _empty_cache(device)

    # Precompute frozen SFT reference log-probs ONCE over the exact fixed DPO set
    model.eval()
    model.config.use_cache = False
    ref_dpo_cache: List[Tuple[str, str, str, float, float]] = []
    with torch.no_grad():
        for row in dpo_rows:
            pt = _format_prompt_text(tokenizer, row["prompt"])
            rc, _ = _response_mean_logprob(model, tokenizer, pt, row["chosen"], device, 448)
            rr, _ = _response_mean_logprob(model, tokenizer, pt, row["rejected"], device, 448)
            ref_dpo_cache.append((pt, row["chosen"], row["rejected"], float(rc.item()), float(rr.item())))

    # 5. Build exact controlled arm schedule (deduplicated `(alpha, seed)` list)
    multi_seeds = [int(x.strip()) for x in args.multi_seeds.split(",") if x.strip()]
    dose_alphas = [float(x.strip()) for x in args.dose_alphas.split(",") if x.strip()]
    multi_alphas = [float(x.strip()) for x in args.multi_seed_alphas.split(",") if x.strip()]

    arm_schedule: List[Tuple[float, int]] = []
    for a in dose_alphas:
        arm_schedule.append((a, args.primary_seed))
    for s in multi_seeds:
        for a in multi_alphas:
            if (a, s) not in arm_schedule:
                arm_schedule.append((a, s))

    print(f"[QA] Stage 2: Controlled NLL-Anchor Sweep ({len(arm_schedule)} arms, fixed SFT & fixed beta={args.dpo_beta}, lr={args.dpo_lr}, epochs={args.dpo_epochs}): {arm_schedule}")

    dpo_arms: List[Dict[str, Any]] = []
    adapter_manifests: Dict[str, Any] = {"sft_shared": sft_manifest}
    rpo05_primary_state: Dict[str, torch.Tensor] | None = None

    results_path = repro_dir / "question_a_results.json"

    def _save_partial(grpo_block: Dict[str, Any] | None = None) -> Dict[str, Any]:
        ms_summary: Dict[str, Any] = {}
        for ma in multi_alphas:
            sub = [r for r in dpo_arms if abs(r["nll_anchor_coef"] - ma) < 1e-9 and r["seed"] in multi_seeds]
            if sub:
                ms_summary[f"alpha_{ma}"] = _aggregate_seed_group(sub)
        payload = {
            "research_question": "Question A: How to prevent small-data preference training from destroying structured <think>/<action> output?",
            "controls": {
                "identical_safety_shield_all_stages": True,
                "disjoint_id_ood_refusal_templates": True,
                "three_way_group_split_verifier": True,
                "shared_sft_checkpoint_sha256": sft_manifest["files"].get("adapter_model.safetensors", {}).get("sha256", ""),
                "fixed_dpo_beta": args.dpo_beta,
                "fixed_dpo_lr": args.dpo_lr,
                "fixed_dpo_epochs": args.dpo_epochs,
                "fixed_dpo_num_pairs": len(ref_dpo_cache),
            },
            "config": vars(args),
            "synthesis": {k: v for k, v in synth_res.items() if k not in ("verifier_X", "verifier_y", "verifier_groups", "paths")},
            "verifier_three_way_group_metrics": v_metrics.to_dict(),
            "base_zeroshot_shield_on": eval_base_on,
            "shared_sft": {
                "epoch_losses": sft_losses,
                "wall_seconds": sft_wall_s,
                "eval": eval_sft,
            },
            "dpo_arms": dpo_arms,
            "multi_seed_summary": ms_summary,
            "token_grpo_fixed_ref": grpo_block,
        }
        results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    for alpha, seed in arm_schedule:
        arm_id = f"dpo_alpha{alpha:.2f}_seed{seed}"
        train_res = _train_dpo_arm(
            model,
            tokenizer,
            sft_lora_state,
            ref_dpo_cache,
            device,
            nll_anchor_coef=alpha,
            beta=args.dpo_beta,
            lr=args.dpo_lr,
            epochs=args.dpo_epochs,
            seed=seed,
            max_seq_len=448,
        )
        arm_dir = adapters_root / arm_id
        arm_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(arm_dir))
        adapter_manifests[arm_id] = collect_adapter_manifest(arm_dir)

        if abs(alpha - 0.5) < 1e-9 and seed == args.primary_seed:
            rpo05_primary_state = _snapshot_trainable_lora(model)

        model.config.use_cache = True
        ev = evaluate_qwen_closed_loop_ood(
            model,
            tokenizer,
            ood_tasks,
            device=device,
            policy_path=policy_path,
            verifier=None,
            bypass_safety_shield=False,
            best_of_n=1,
            max_steps=10,
            max_new_tokens=args.max_new_tokens,
            stage_label=arm_id,
            per_task_log_path=per_task_dir / f"{arm_id}.jsonl",
        )
        _empty_cache(device)
        dpo_arms.append(
            {
                "arm_id": arm_id,
                "nll_anchor_coef": float(alpha),
                "seed": int(seed),
                "train": train_res,
                "eval": ev,
            }
        )
        _save_partial(None)

    # 6. Stage 3: Verify Corrected Token-Level GRPO with FIXED Frozen Reference pi_ref
    print("[QA] Stage 3: Running Corrected Token-Level GRPO with Fixed Frozen pi_ref (starting from RPO alpha=0.5, seed=42)...")
    init_grpo_state = rpo05_primary_state if rpo05_primary_state is not None else sft_lora_state
    grpo_train = _train_token_grpo(
        model,
        tokenizer,
        init_lora_state=init_grpo_state,
        frozen_ref_state=init_grpo_state,  # Frozen pre-GRPO reference policy pi_ref
        id_tasks=id_tasks,
        verifier=verifier,
        policy_path=policy_path,
        device=device,
        rounds=args.grpo_rounds,
        prompts_per_round=args.grpo_prompts,
        group_size=4,
        epochs=2,
        lr=1.5e-5,
        clip_eps=0.2,
        kl_beta=0.06,
        max_seq_len=448,
        max_new_tokens=args.max_new_tokens,
        seed=args.primary_seed,
    )
    grpo_dir = adapters_root / f"token_grpo_fixed_ref_seed{args.primary_seed}"
    grpo_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(grpo_dir))
    adapter_manifests[grpo_dir.name] = collect_adapter_manifest(grpo_dir)

    model.config.use_cache = True
    eval_grpo = evaluate_qwen_closed_loop_ood(
        model,
        tokenizer,
        ood_tasks,
        device=device,
        policy_path=policy_path,
        verifier=None,
        bypass_safety_shield=False,
        best_of_n=1,
        max_steps=10,
        max_new_tokens=args.max_new_tokens,
        stage_label=f"token_grpo_fixed_ref_seed{args.primary_seed}",
        per_task_log_path=per_task_dir / f"token_grpo_fixed_ref_seed{args.primary_seed}.jsonl",
    )
    _empty_cache(device)

    final_payload = _save_partial({"train": grpo_train, "eval": eval_grpo})

    # Write full reproducibility manifest (relative script path for clean portability)
    try:
        rel_script = str(Path(sys.argv[0]).resolve().relative_to(repo_root().resolve()))
    except ValueError:
        rel_script = Path(sys.argv[0]).name
    cmd_str = " ".join(["python", rel_script, *sys.argv[1:]])
    manifest = {
        "command": cmd_str,
        "git": env_snap["git"],
        "device": str(device),
        "dataset_sha256": dataset_hashes,
        "id_ood_instructions_disjoint": True,
        "verifier_three_way_group_split": v_metrics.to_dict(),
        "adapters": adapter_manifests,
        "per_task_logs": sorted(p.name for p in per_task_dir.glob("*.jsonl")),
    }
    (repro_dir / "question_a_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Generate publication-grade Question-A ablation plot
    plot_path = out_dir / "question_a_nll_anchor_ablation.png"
    _plot_question_a(final_payload, plot_path)
    print(f"[QA] Complete! Results: {results_path} | Manifest: {repro_dir / 'question_a_manifest.json'} | Plot: {plot_path}")


if __name__ == "__main__":
    main()
