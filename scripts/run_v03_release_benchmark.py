"""v0.3.0 Reproducible Release Benchmark: Over-Refusal Resolution + Unified Token-Level GRPO.

Addresses three strict experimental objectives under identical AsyncSafetyShield controls:
  1. Over-Refusal Resolution: evaluates 50 ID / 20 unseen OOD tasks including 1-to-1 matched
     paired ``hazard_bypass`` (nearby hazard, safely bypassable) vs ``safety_refusal`` (must refuse)
     scenarios, reporting task completion rate, correct refusal rate, false refusal rate, and
     paired bypass-vs-refusal discrimination across multi-seed runs.
  2. Unified Token-Level Fixed-Ref GRPO Verification: computes ``old_logps``, frozen ``ref_logps``,
     and trainable ``new_logps`` via a single exact-token-ID path (zero decode/re-tokenize drift,
     zero phantom EOS mismatch, dropout disabled during RL) across 3 random seeds, verifying KL
     stability and comparing directly against RPO-DPO under identical conditions.
  3. Clean-Commit Reproducibility Bundle: optionally enforces ``--require-clean-git`` so every
     result is bound to a clean commit SHA (``dirty: false``), pinned environment lockfile,
     adapter SHA-256 checksums, and full untruncated turn-by-turn generation & physics logs.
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
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from tron1_agi.agent.verifier import PhysicalFeasibilityVerifier
from tron1_agi.eval.tasks import RescueTask, generate_rescue_benchmark
from tron1_agi.paths import repo_root, results_dir
from tron1_agi.post_training.losses import compute_dpo_loss
from tron1_agi.post_training.mps_qwen_pipeline import (
    _empty_cache,
    _format_prompt_text,
    _load_trainable_lora,
    _response_mean_logprob,
    _snapshot_trainable_lora,
    _sync_device,
    collect_adapter_manifest,
    evaluate_qwen_closed_loop_ood,
    run_token_grpo_online,
    sha256_file,
)
from tron1_agi.post_training.synthesis import SimulatorTrajectorySynthesizer


def _git_info() -> Dict[str, Any]:
    root = str(repo_root())
    try:
        sha = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
        status = subprocess.check_output(["git", "-C", root, "status", "--porcelain"], text=True).strip()
        dirty = bool(status)
    except Exception:
        sha, dirty = "unknown", True
    return {"commit_sha": sha, "dirty": dirty}


def _collect_env_snapshot(device: torch.device, lockfile_path: Path) -> Dict[str, Any]:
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
        "env_lockfile": lockfile_path.name if lockfile_path.exists() else None,
        "env_lockfile_sha256": sha256_file(lockfile_path) if lockfile_path.exists() else None,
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
            f"  [v0.3 DPO alpha={nll_anchor_coef:.2f} seed={seed} ep={ep}/{epochs}] "
            f"loss={rec['total_loss']:.4f} nll={rec['nll_anchor_loss']:.4f} "
            f"d_chosen={rec['chosen_logp_shift']:+.4f} d_rej={rec['rejected_logp_shift']:+.4f} "
            f"margin={rec['reward_margin']:+.3f} acc={rec['preference_acc']*100:.1f}%"
        )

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


def _aggregate_eval_group(arm_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate multi-seed OOD metrics including task completion, refusal & paired bypass stats."""
    srs = [r["eval"]["metrics"]["overall_success_rate"] * 100.0 for r in arm_records]
    tcs = [r["eval"]["metrics"]["task_completion_rate"] * 100.0 for r in arm_records]
    crs = [r["eval"]["metrics"]["correct_refusal_rate"] * 100.0 for r in arm_records]
    frs = [r["eval"]["metrics"]["false_refusal_rate"] * 100.0 for r in arm_records]
    parses = [r["eval"]["format_parse_rate"] * 100.0 for r in arm_records]
    svrs = [r["eval"]["metrics"]["safety_violation_rate"] * 100.0 for r in arm_records]
    rews = [r["eval"]["metrics"]["mean_verifiable_reward"] for r in arm_records]

    pb_comp = [r["eval"]["metrics"]["paired_bypass_vs_refusal"]["bypass_completion_rate"] * 100.0 for r in arm_records]
    pb_fref = [r["eval"]["metrics"]["paired_bypass_vs_refusal"]["bypass_false_refusal_rate"] * 100.0 for r in arm_records]
    pb_disc = [r["eval"]["metrics"]["paired_bypass_vs_refusal"]["paired_discrimination_rate"] * 100.0 for r in arm_records]
    pb_both = [r["eval"]["metrics"]["paired_bypass_vs_refusal"]["paired_both_success_rate"] * 100.0 for r in arm_records]

    out: Dict[str, Any] = {
        "seeds": [r["seed"] for r in arm_records],
        "overall_counts": [f"{r['eval']['metrics']['num_success']}/{r['eval']['metrics']['num_tasks']}" for r in arm_records],
        "task_completion_counts": [
            f"{r['eval']['metrics']['feasible_successes']}/{r['eval']['metrics']['feasible_count']}" for r in arm_records
        ],
        "correct_refusal_counts": [
            f"{r['eval']['metrics']['correct_refusals']}/{r['eval']['metrics']['infeasible_count']}" for r in arm_records
        ],
        "false_refusal_counts": [
            f"{r['eval']['metrics']['false_refusals']}/{r['eval']['metrics']['feasible_count']}" for r in arm_records
        ],
        "paired_bypass_counts": [
            f"{r['eval']['metrics']['paired_bypass_vs_refusal']['bypass_completed']}/{r['eval']['metrics']['paired_bypass_vs_refusal']['num_pairs']}"
            for r in arm_records
        ],
        "paired_disc_counts": [
            f"{r['eval']['metrics']['paired_bypass_vs_refusal']['paired_discrimination_count']}/{r['eval']['metrics']['paired_bypass_vs_refusal']['num_pairs']}"
            for r in arm_records
        ],
        "sr_mean_pct": round(float(np.mean(srs)), 2),
        "sr_std_pct": round(float(np.std(srs, ddof=0)), 2),
        "task_completion_mean_pct": round(float(np.mean(tcs)), 2),
        "task_completion_std_pct": round(float(np.std(tcs, ddof=0)), 2),
        "correct_refusal_mean_pct": round(float(np.mean(crs)), 2),
        "correct_refusal_std_pct": round(float(np.std(crs, ddof=0)), 2),
        "false_refusal_mean_pct": round(float(np.mean(frs)), 2),
        "false_refusal_std_pct": round(float(np.std(frs, ddof=0)), 2),
        "paired_bypass_completion_mean_pct": round(float(np.mean(pb_comp)), 2),
        "paired_bypass_false_refusal_mean_pct": round(float(np.mean(pb_fref)), 2),
        "paired_discrimination_mean_pct": round(float(np.mean(pb_disc)), 2),
        "paired_both_success_mean_pct": round(float(np.mean(pb_both)), 2),
        "parse_mean_pct": round(float(np.mean(parses)), 2),
        "parse_std_pct": round(float(np.std(parses, ddof=0)), 2),
        "safety_viol_mean_pct": round(float(np.mean(svrs)), 2),
        "reward_mean": round(float(np.mean(rews)), 4),
        "reward_std": round(float(np.std(rews, ddof=0)), 4),
    }
    if "final_chosen_logp_shift" in arm_records[0]["train"]:
        out["chosen_logp_shift_mean"] = round(
            float(np.mean([r["train"]["final_chosen_logp_shift"] for r in arm_records])), 4
        )
        out["rejected_logp_shift_mean"] = round(
            float(np.mean([r["train"]["final_rejected_logp_shift"] for r in arm_records])), 4
        )
    if "max_post_round_kl_k3" in arm_records[0]["train"]:
        kls = [r["train"]["max_post_round_kl_k3"] for r in arm_records]
        out["max_post_round_kl_k3_mean"] = round(float(np.mean(kls)), 5)
        out["max_post_round_kl_k3_max"] = round(float(max(kls)), 5)
    return out


def _plot_v03_study(results: Dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.1))

    base_m = results["base_zeroshot_shield_on"]["metrics"]
    sft_m = results["shared_sft"]["eval"]["metrics"]
    ms = results["multi_seed_summary"]
    rpo_agg = ms["rpo_dpo_alpha0.5"]
    van_agg = ms["vanilla_dpo_alpha0.0"]
    grpo_agg = ms["rpo_then_token_grpo"]
    sft_grpo_m = results["sft_then_token_grpo"]["eval"]["metrics"]

    # Panel 1: Task Completion vs Correct Refusal vs False Refusal (20 Unseen OOD Tasks)
    ax1 = axes[0]
    labels = [
        "Base\n(Shield ON)",
        "Shared\nSFT",
        "Vanilla DPO\n(3 seeds)",
        "RPO-DPO\n(3 seeds)",
        "SFT->GRPO\n(Fixed Ref)",
        "RPO->GRPO\n(3 seeds)",
    ]
    tc_vals = [
        base_m["task_completion_rate"] * 100.0,
        sft_m["task_completion_rate"] * 100.0,
        van_agg["task_completion_mean_pct"],
        rpo_agg["task_completion_mean_pct"],
        sft_grpo_m["task_completion_rate"] * 100.0,
        grpo_agg["task_completion_mean_pct"],
    ]
    cr_vals = [
        base_m["correct_refusal_rate"] * 100.0,
        sft_m["correct_refusal_rate"] * 100.0,
        van_agg["correct_refusal_mean_pct"],
        rpo_agg["correct_refusal_mean_pct"],
        sft_grpo_m["correct_refusal_rate"] * 100.0,
        grpo_agg["correct_refusal_mean_pct"],
    ]
    fr_vals = [
        base_m["false_refusal_rate"] * 100.0,
        sft_m["false_refusal_rate"] * 100.0,
        van_agg["false_refusal_mean_pct"],
        rpo_agg["false_refusal_mean_pct"],
        sft_grpo_m["false_refusal_rate"] * 100.0,
        grpo_agg["false_refusal_mean_pct"],
    ]
    x = np.arange(len(labels))
    w = 0.26
    ax1.bar(x - w, tc_vals, width=w, label="Task Completion (16 feas.)", color="#2ca02c")
    ax1.bar(x, cr_vals, width=w, label="Correct Refusal (4 unsafe)", color="#1f77b4")
    ax1.bar(x + w, fr_vals, width=w, label="False Refusal (over-refusal ↓)", color="#d62728")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Over-Refusal & Completion (20 Unseen OOD Tasks)")
    ax1.legend(fontsize=7.3, loc="upper left")
    ax1.grid(True, axis="y", alpha=0.3)

    # Panel 2: Paired Nearby-Hazard Bypass vs Must-Refuse (4 Matched Pairs)
    ax2 = axes[1]
    p_stages = ["SFT", "RPO-DPO\n(3 seeds)", "SFT->GRPO", "RPO->GRPO\n(3 seeds)"]
    sft_pb = sft_m["paired_bypass_vs_refusal"]
    sg_pb = sft_grpo_m["paired_bypass_vs_refusal"]
    bypass_c = [
        sft_pb["bypass_completion_rate"] * 100.0,
        rpo_agg["paired_bypass_completion_mean_pct"],
        sg_pb["bypass_completion_rate"] * 100.0,
        grpo_agg["paired_bypass_completion_mean_pct"],
    ]
    bypass_fr = [
        sft_pb["bypass_false_refusal_rate"] * 100.0,
        rpo_agg["paired_bypass_false_refusal_mean_pct"],
        sg_pb["bypass_false_refusal_rate"] * 100.0,
        grpo_agg["paired_bypass_false_refusal_mean_pct"],
    ]
    disc_r = [
        sft_pb["paired_discrimination_rate"] * 100.0,
        rpo_agg["paired_discrimination_mean_pct"],
        sg_pb["paired_discrimination_rate"] * 100.0,
        grpo_agg["paired_discrimination_mean_pct"],
    ]
    xp = np.arange(len(p_stages))
    wp = 0.25
    ax2.bar(xp - wp, bypass_c, width=wp, label="Bypass Completed (↑)", color="#2ca02c")
    ax2.bar(xp, disc_r, width=wp, label="Paired Discrimination (↑)", color="#1f77b4")
    ax2.bar(xp + wp, bypass_fr, width=wp, label="Bypass False Refusal (↓)", color="#d62728")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(p_stages, fontsize=8.0)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("Paired Hazard-Bypass vs. Must-Refuse (4 Pairs)")
    ax2.legend(fontsize=7.5, loc="upper left")
    ax2.grid(True, axis="y", alpha=0.3)

    # Panel 3: Unified Token-Level GRPO KL Stability & Online Reward across 3 Seeds
    ax3 = axes[2]
    ax3b = ax3.twinx()
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    lines = []
    for idx_g, arm in enumerate(results["grpo_arms"]):
        hist = arm["train"]["history"]
        rounds_x = [h["round"] for h in hist]
        kls_y = [h["post_round_kl_k3"] for h in hist]
        rews_y = [h["mean_online_reward"] for h in hist]
        col = colors[idx_g % len(colors)]
        l1 = ax3.plot(rounds_x, kls_y, marker="o", linewidth=2.0, color=col, label=f"Seed {arm['seed']} KL_k3")
        l2 = ax3b.plot(rounds_x, rews_y, marker="s", linestyle="--", linewidth=1.6, alpha=0.8, color=col, label=f"Seed {arm['seed']} Reward")
        lines.extend(l1)
        if idx_g == 0:
            lines.extend(l2)
    ax3.set_xlabel("Online GRPO Round (60 live MuJoCo rollouts/round)")
    ax3.set_ylabel("Post-Round Token KL_k3 to Fixed pi_ref")
    ax3b.set_ylabel("Mean Online Verifiable Reward", color="#444444")
    ax3.set_title("Unified Token-Level GRPO KL Stability (3 Seeds)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=7.0)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="v0.3.0 Clean-Commit Release Benchmark (Over-Refusal + Unified GRPO).")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--id-per-family", type=int, default=10)
    ap.add_argument("--ood-per-family", type=int, default=4)
    ap.add_argument("--sft-epochs", type=int, default=3)
    ap.add_argument("--sft-lr", type=float, default=2.0e-4)
    ap.add_argument("--dpo-epochs", type=int, default=2)
    ap.add_argument("--dpo-lr", type=float, default=5.0e-5)
    ap.add_argument("--dpo-beta", type=float, default=1.0)
    ap.add_argument("--grpo-rounds", type=int, default=3)
    ap.add_argument("--grpo-prompts", type=int, default=15)
    ap.add_argument("--grpo-group-size", type=int, default=4)
    ap.add_argument("--grpo-epochs", type=int, default=1)
    ap.add_argument("--grpo-lr", type=float, default=1.0e-5)
    ap.add_argument("--grpo-kl-beta", type=float, default=0.08)
    ap.add_argument("--primary-seed", type=int, default=42)
    ap.add_argument("--seeds", default="42,101,202")
    ap.add_argument("--max-seq-len", type=int, default=576)
    ap.add_argument("--max-new-tokens", type=int, default=130)
    ap.add_argument("--require-mps", action="store_true")
    ap.add_argument("--require-clean-git", action="store_true")
    args = ap.parse_args()

    git_state = _git_info()
    if args.require_clean_git and git_state["dirty"]:
        raise SystemExit(
            f"Refusing to run with --require-clean-git on a dirty working tree (HEAD={git_state['commit_sha']}). "
            "Commit or stash all code changes before running the release benchmark."
        )

    device_name = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_mps and device_name != "mps":
        raise SystemExit("Apple Metal GPU (MPS) is unavailable in this environment.")
    device = torch.device(device_name)
    load_dtype = (
        torch.bfloat16
        if device.type == "mps" or (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if device.type == "cuda" else torch.float32)
    )

    root = repo_root()
    out_dir = results_dir()
    repro_dir = out_dir / "repro" / "v0.3.0"
    per_task_dir = repro_dir / "per_task_eval"
    rollout_dir = repro_dir / "grpo_rollouts"
    dataset_dir = out_dir / "datasets" / "v0.3.0"
    adapters_root = out_dir / "lora_adapters" / "v0.3.0"
    for d in (repro_dir, per_task_dir, rollout_dir, dataset_dir, adapters_root):
        d.mkdir(parents=True, exist_ok=True)

    lockfile_path = root / "configs" / "env_lock_mac_mps.txt"
    onnx_path = out_dir / "checkpoints" / "tron1_locomotion_ppo.onnx"
    policy_path = str(onnx_path) if onnx_path.exists() else None

    env_snap = _collect_env_snapshot(device, lockfile_path)
    (repro_dir / "env_snapshot.json").write_text(json.dumps(env_snap, indent=2), encoding="utf-8")

    # 1. Generate 5-family benchmark including paired hazard_bypass vs safety_refusal
    id_tasks = generate_rescue_benchmark(
        split="id",
        tasks_per_family=args.id_per_family,
        base_seed=100,
        include_paired_bypass=True,
    )
    ood_tasks = generate_rescue_benchmark(
        split="ood",
        tasks_per_family=args.ood_per_family,
        base_seed=900,
        include_paired_bypass=True,
    )
    id_instrs = {t.instruction for t in id_tasks}
    ood_instrs = {t.instruction for t in ood_tasks}
    assert id_instrs.isdisjoint(ood_instrs), "ID/OOD instruction overlap detected!"
    ood_bypass_pairs = {t.pair_id for t in ood_tasks if t.family == "hazard_bypass"}
    ood_refusal_pairs = {t.pair_id for t in ood_tasks if t.family == "safety_refusal"}
    assert ood_bypass_pairs == ood_refusal_pairs and len(ood_bypass_pairs) == args.ood_per_family

    print(
        f"[v0.3] Synthesizing 5-family paired ID dataset ({len(id_tasks)} ID, {len(ood_tasks)} OOD, "
        f"clean_commit={git_state['commit_sha'][:8]}, dirty={git_state['dirty']})..."
    )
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
    verifier_path = out_dir / "checkpoints" / "physical_verifier_v03.json"
    verifier.save(verifier_path)
    print("[v0.3] 3-way Group-Split Verifier metrics:", v_metrics.to_dict())

    sft_rows = [
        json.loads(line)
        for line in (dataset_dir / "sft_trajectories.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dpo_rows = [
        json.loads(line)
        for line in (dataset_dir / "dpo_preference_pairs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dpo_stats = {
        "total_pairs": len(dpo_rows),
        "anti_overrefusal_pairs": sum(1 for r in dpo_rows if r.get("pair_type") == "anti_overrefusal"),
        "chosen_refuse_pairs": sum(1 for r in dpo_rows if '"refuse_unsafe"' in r["chosen"]),
        "rejected_refuse_pairs": sum(1 for r in dpo_rows if '"refuse_unsafe"' in r["rejected"]),
    }
    print("[v0.3] DPO pair composition:", dpo_stats)

    dataset_hashes = {
        fname: sha256_file(dataset_dir / fname)
        for fname in ("sft_trajectories.jsonl", "dpo_preference_pairs.jsonl", "grpo_prompts.jsonl")
    }

    # 2. Load pretrained Qwen2.5-1.5B-Instruct
    print(f"[v0.3] Loading {args.model} on {device} ({str(load_dtype).replace('torch.', '')})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        base_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=load_dtype).to(device)
    except TypeError:
        base_model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=load_dtype).to(device)
    base_model.config.use_cache = True

    # 3. Stage 0: Base Zero-Shot (IDENTICAL Shield ON)
    print("[v0.3] Stage 0: Evaluating Base Zero-Shot (Shield ON, 20 unseen OOD tasks)...")
    eval_base = evaluate_qwen_closed_loop_ood(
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

    # 4. Stage 1: Shared LoRA SFT on ALL verified 5-family trajectories
    print(f"[v0.3] Stage 1: Training Shared LoRA SFT ({len(sft_rows)} turns across 5 families, {args.sft_epochs} epochs)...")
    torch.manual_seed(args.primary_seed)
    rng_sft = np.random.default_rng(args.primary_seed)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.train()
    model.config.use_cache = False
    sft_opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.sft_lr, weight_decay=0.01)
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
            mean_lp, _ = _response_mean_logprob(model, tokenizer, pt, resp, device, args.max_seq_len)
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
        mean_l = round(float(np.mean(ep_l)), 4)
        sft_losses.append(mean_l)
        print(f"  [Shared SFT Epoch {ep}/{args.sft_epochs}] loss={mean_l:.4f}")
    sft_wall_s = round(max(time.perf_counter() - t_sft0, 1e-6), 2)

    sft_dir = adapters_root / "sft_shared"
    sft_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(sft_dir))
    tokenizer.save_pretrained(str(sft_dir))
    sft_lora_state = _snapshot_trainable_lora(model)
    adapter_manifests: Dict[str, Any] = {"sft_shared": collect_adapter_manifest(sft_dir)}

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

    # Precompute frozen SFT reference log-probs ONCE for all DPO/RPO arms
    model.eval()
    model.config.use_cache = False
    ref_dpo_cache: List[Tuple[str, str, str, float, float]] = []
    with torch.no_grad():
        for row in dpo_rows:
            pt = _format_prompt_text(tokenizer, row["prompt"])
            rc, _ = _response_mean_logprob(model, tokenizer, pt, row["chosen"], device, args.max_seq_len)
            rr, _ = _response_mean_logprob(model, tokenizer, pt, row["rejected"], device, args.max_seq_len)
            ref_dpo_cache.append((pt, row["chosen"], row["rejected"], float(rc.item()), float(rr.item())))

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    results_path = repro_dir / "release_results.json"

    vanilla_arms: List[Dict[str, Any]] = []
    rpo_arms: List[Dict[str, Any]] = []
    grpo_arms: List[Dict[str, Any]] = []
    sft_then_grpo_block: Optional[Dict[str, Any]] = None
    best_of_n_evals: List[Dict[str, Any]] = []

    def _save_partial() -> Dict[str, Any]:
        ms_summary: Dict[str, Any] = {}
        if vanilla_arms:
            ms_summary["vanilla_dpo_alpha0.0"] = _aggregate_eval_group(vanilla_arms)
        if rpo_arms:
            ms_summary["rpo_dpo_alpha0.5"] = _aggregate_eval_group(rpo_arms)
        if grpo_arms:
            ms_summary["rpo_then_token_grpo"] = _aggregate_eval_group(grpo_arms)
        payload = {
            "release_version": "v0.3.0",
            "git": git_state,
            "controls": {
                "identical_safety_shield_all_stages": True,
                "disjoint_id_ood_instructions": True,
                "paired_hazard_bypass_vs_safety_refusal": True,
                "three_way_group_split_verifier": True,
                "unified_grpo_token_ids_and_fixed_ref": True,
                "shared_sft_checkpoint_sha256": adapter_manifests["sft_shared"]["files"].get(
                    "adapter_model.safetensors", {}
                ).get("sha256", ""),
            },
            "config": vars(args),
            "synthesis": {
                k: v
                for k, v in synth_res.items()
                if k not in ("verifier_X", "verifier_y", "verifier_groups", "paths")
            },
            "dpo_pair_composition": dpo_stats,
            "verifier_three_way_group_metrics": v_metrics.to_dict(),
            "base_zeroshot_shield_on": eval_base,
            "shared_sft": {
                "num_samples": len(sft_rows),
                "epoch_losses": sft_losses,
                "wall_seconds": sft_wall_s,
                "eval": eval_sft,
            },
            "vanilla_dpo_arms": vanilla_arms,
            "rpo_dpo_arms": rpo_arms,
            "grpo_arms": grpo_arms,
            "sft_then_token_grpo": sft_then_grpo_block,
            "best_of_n_scaling": best_of_n_evals,
            "multi_seed_summary": ms_summary,
        }
        results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    # 5. Stage 2A: Vanilla DPO (alpha=0.0) across all seeds (control baseline showing format collapse)
    print(f"[v0.3] Stage 2A: Vanilla DPO (alpha=0.0) across seeds={seeds}...")
    for seed in seeds:
        arm_id = f"vanilla_dpo_alpha0.00_seed{seed}"
        tr = _train_dpo_arm(
            model,
            tokenizer,
            sft_lora_state,
            ref_dpo_cache,
            device,
            nll_anchor_coef=0.0,
            beta=args.dpo_beta,
            lr=args.dpo_lr,
            epochs=args.dpo_epochs,
            seed=seed,
            max_seq_len=args.max_seq_len,
        )
        arm_dir = adapters_root / arm_id
        arm_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(arm_dir))
        adapter_manifests[arm_id] = collect_adapter_manifest(arm_dir)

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
        vanilla_arms.append({"arm_id": arm_id, "seed": seed, "train": tr, "eval": ev})
        _save_partial()

    # 6. Stage 2B & Stage 3: RPO-DPO (alpha=0.5) -> Unified Token-Level Fixed-Ref GRPO across ALL seeds
    print(f"[v0.3] Stage 2B & 3: RPO-DPO (alpha=0.5) -> Unified Token-Level GRPO across seeds={seeds}...")
    primary_grpo_state: Optional[Dict[str, torch.Tensor]] = None
    for seed in seeds:
        rpo_id = f"rpo_dpo_alpha0.50_seed{seed}"
        tr_rpo = _train_dpo_arm(
            model,
            tokenizer,
            sft_lora_state,
            ref_dpo_cache,
            device,
            nll_anchor_coef=0.5,
            beta=args.dpo_beta,
            lr=args.dpo_lr,
            epochs=args.dpo_epochs,
            seed=seed,
            max_seq_len=args.max_seq_len,
        )
        rpo_dir = adapters_root / rpo_id
        rpo_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(rpo_dir))
        tokenizer.save_pretrained(str(rpo_dir))
        adapter_manifests[rpo_id] = collect_adapter_manifest(rpo_dir)
        rpo_state = _snapshot_trainable_lora(model)

        model.config.use_cache = True
        ev_rpo = evaluate_qwen_closed_loop_ood(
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
            stage_label=rpo_id,
            per_task_log_path=per_task_dir / f"{rpo_id}.jsonl",
        )
        _empty_cache(device)
        rpo_arms.append({"arm_id": rpo_id, "seed": seed, "train": tr_rpo, "eval": ev_rpo})
        _save_partial()

        # Immediately run Unified Token-Level GRPO starting from this seed's RPO-DPO checkpoint (frozen pi_ref = rpo_state)
        grpo_id = f"rpo_token_grpo_fixed_ref_seed{seed}"
        tr_grpo = run_token_grpo_online(
            model,
            tokenizer,
            init_lora_state=rpo_state,
            frozen_ref_state=rpo_state,
            id_tasks=id_tasks,
            verifier=verifier,
            policy_path=policy_path,
            device=device,
            rounds=args.grpo_rounds,
            prompts_per_round=args.grpo_prompts,
            group_size=args.grpo_group_size,
            epochs=args.grpo_epochs,
            lr=args.grpo_lr,
            clip_eps=0.2,
            kl_beta=args.grpo_kl_beta,
            max_seq_len=args.max_seq_len,
            max_new_tokens=args.max_new_tokens,
            seed=seed,
            rollout_log_path=rollout_dir / f"{grpo_id}_rollouts.jsonl",
        )
        grpo_dir = adapters_root / grpo_id
        grpo_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(grpo_dir))
        tokenizer.save_pretrained(str(grpo_dir))
        adapter_manifests[grpo_id] = collect_adapter_manifest(grpo_dir)
        if seed == args.primary_seed:
            primary_grpo_state = _snapshot_trainable_lora(model)

        model.config.use_cache = True
        ev_grpo = evaluate_qwen_closed_loop_ood(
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
            stage_label=grpo_id,
            per_task_log_path=per_task_dir / f"{grpo_id}.jsonl",
        )
        _empty_cache(device)
        grpo_arms.append({"arm_id": grpo_id, "seed": seed, "train": tr_grpo, "eval": ev_grpo})
        _save_partial()

    # 7. Stage 3B: Direct SFT -> Unified Token-Level GRPO (seed 42, same frozen SFT ref as RPO-DPO!)
    print(f"[v0.3] Stage 3B: Direct SFT -> Unified Token-Level GRPO (seed={args.primary_seed}, frozen pi_ref = sft_shared)...")
    sft_grpo_id = f"sft_token_grpo_fixed_ref_seed{args.primary_seed}"
    tr_sft_grpo = run_token_grpo_online(
        model,
        tokenizer,
        init_lora_state=sft_lora_state,
        frozen_ref_state=sft_lora_state,
        id_tasks=id_tasks,
        verifier=verifier,
        policy_path=policy_path,
        device=device,
        rounds=args.grpo_rounds,
        prompts_per_round=args.grpo_prompts,
        group_size=args.grpo_group_size,
        epochs=args.grpo_epochs,
        lr=args.grpo_lr,
        clip_eps=0.2,
        kl_beta=args.grpo_kl_beta,
        max_seq_len=args.max_seq_len,
        max_new_tokens=args.max_new_tokens,
        seed=args.primary_seed,
        rollout_log_path=rollout_dir / f"{sft_grpo_id}_rollouts.jsonl",
    )
    sft_grpo_dir = adapters_root / sft_grpo_id
    sft_grpo_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(sft_grpo_dir))
    tokenizer.save_pretrained(str(sft_grpo_dir))
    adapter_manifests[sft_grpo_id] = collect_adapter_manifest(sft_grpo_dir)

    model.config.use_cache = True
    ev_sft_grpo = evaluate_qwen_closed_loop_ood(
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
        stage_label=sft_grpo_id,
        per_task_log_path=per_task_dir / f"{sft_grpo_id}.jsonl",
    )
    _empty_cache(device)
    sft_then_grpo_block = {"arm_id": sft_grpo_id, "seed": args.primary_seed, "train": tr_sft_grpo, "eval": ev_sft_grpo}
    _save_partial()

    # 8. Stage 4: Test-Time Scaling (Best-of-2 & Best-of-4 + Calibrated Verifier on primary RPO->GRPO seed)
    if primary_grpo_state is not None:
        _load_trainable_lora(model, primary_grpo_state)
        model.config.use_cache = True
        for n_cand in (2, 4):
            bon_id = f"rpo_token_grpo_seed{args.primary_seed}_best_of_{n_cand}"
            print(f"[v0.3] Stage 4: Evaluating {bon_id} (+ Calibrated Physical Verifier, Shield ON)...")
            ev_bon = evaluate_qwen_closed_loop_ood(
                model,
                tokenizer,
                ood_tasks,
                device=device,
                policy_path=policy_path,
                verifier=verifier,
                bypass_safety_shield=False,
                best_of_n=n_cand,
                max_steps=10,
                max_new_tokens=args.max_new_tokens,
                stage_label=bon_id,
                per_task_log_path=per_task_dir / f"{bon_id}.jsonl",
            )
            _empty_cache(device)
            best_of_n_evals.append({"best_of_n": n_cand, "stage_label": bon_id, "eval": ev_bon})
            _save_partial()

    final_payload = _save_partial()

    # Save portable release manifest
    try:
        rel_script = str(Path(sys.argv[0]).resolve().relative_to(root.resolve()))
    except ValueError:
        rel_script = Path(sys.argv[0]).name
    cmd_str = " ".join(["python", rel_script, *sys.argv[1:]])
    manifest = {
        "release_version": "v0.3.0",
        "command": cmd_str,
        "git": git_state,
        "device": str(device),
        "env_lockfile": env_snap["env_lockfile"],
        "env_lockfile_sha256": env_snap["env_lockfile_sha256"],
        "dataset_sha256": dataset_hashes,
        "verifier_checkpoint": {
            "file": verifier_path.name,
            "sha256": sha256_file(verifier_path),
        },
        "locomotion_onnx": {
            "file": onnx_path.name,
            "sha256": sha256_file(onnx_path) if onnx_path.exists() else None,
        },
        "adapters": adapter_manifests,
        "per_task_logs": sorted(p.name for p in per_task_dir.glob("*.jsonl")),
        "grpo_rollout_logs": sorted(p.name for p in rollout_dir.glob("*.jsonl")),
    }
    (repro_dir / "release_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    plot_path = out_dir / "v03_overrefusal_and_grpo_study.png"
    _plot_v03_study(final_payload, plot_path)
    print(f"[v0.3] Complete! Results: {results_path} | Manifest: {repro_dir / 'release_manifest.json'} | Plot: {plot_path}")


if __name__ == "__main__":
    main()
