"""Run real Apple Silicon Metal GPU (MPS) experiments for P1 PPO and P3 Qwen2.5-1.5B LoRA Post-Training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from tron1_agi.agent.verifier import PhysicalFeasibilityVerifier
from tron1_agi.eval.tasks import generate_rescue_benchmark
from tron1_agi.paths import repo_root, results_dir
from tron1_agi.post_training.mps_qwen_pipeline import QwenPostTrainConfig, run_mps_qwen_posttraining_suite
from tron1_agi.post_training.synthesis import SimulatorTrajectorySynthesizer
from tron1_agi.rl.policy_runtime import PolicyRuntime
from tron1_agi.rl.ppo_torch import PPOConfig, train_ppo_torch
from tron1_agi.sim.tron1_env import EnvConfig


def _plot_mps_qwen_results(
    qwen_res: Dict[str, Any],
    out_png: Path,
    baseline_run_json: Path | None = None,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    evals = dict(qwen_res["ood_closed_loop_eval"])
    run1_evals: Dict[str, Any] = {}
    if baseline_run_json is not None and baseline_run_json.exists():
        try:
            run1_data = json.loads(baseline_run_json.read_text(encoding="utf-8"))
            run1_evals = run1_data.get("qwen_posttraining", {}).get("ood_closed_loop_eval", {})
        except Exception:
            run1_evals = {}

    if "qwen_base_zeroshot" not in evals and "qwen_base_zeroshot" in run1_evals:
        evals["qwen_base_zeroshot"] = run1_evals["qwen_base_zeroshot"]

    # Panel 1: End-to-End Post-Training Ablation (including Vanilla DPO vs RPO-DPO when available)
    stages: list[tuple[str, Dict[str, Any]]] = []
    if "qwen_base_zeroshot" in evals:
        stages.append(("Base\nZero-Shot", evals["qwen_base_zeroshot"]))
    if "qwen_lora_sft" in evals:
        stages.append(("LoRA\nSFT", evals["qwen_lora_sft"]))
    if "qwen_lora_sft_dpo" in run1_evals and qwen_res["training"]["dpo"].get("nll_anchor_coef", 0.0) > 0:
        stages.append(("Vanilla DPO\n(Run 1)", run1_evals["qwen_lora_sft_dpo"]))
    if "qwen_lora_sft_dpo" in evals:
        dpo_lbl = "RPO-DPO\n(Anchor)" if qwen_res["training"]["dpo"].get("nll_anchor_coef", 0.0) > 0 else "SFT +\nDPO"
        stages.append((dpo_lbl, evals["qwen_lora_sft_dpo"]))
    if "qwen_lora_grpo" in evals:
        stages.append(("Online\nGRPO", evals["qwen_lora_grpo"]))
    if "qwen_grpo_plus_verifier" in evals:
        stages.append(("GRPO +\nBoN-2", evals["qwen_grpo_plus_verifier"]))
    elif "qwen_grpo_best_of_4" in evals:
        stages.append(("GRPO +\nBoN-4", evals["qwen_grpo_best_of_4"]))

    short_labels = [s[0] for s in stages]
    srs = [s[1]["metrics"]["overall_success_rate"] * 100.0 for s in stages]
    parses = [s[1]["format_parse_rate"] * 100.0 for s in stages]
    svrs = [s[1]["metrics"]["safety_violation_rate"] * 100.0 for s in stages]

    x = np.arange(len(stages))
    w = 0.26
    ax1 = axes[0]
    b1 = ax1.bar(x - w, srs, width=w, label="OOD Success (%)", color="#2ca02c")
    ax1.bar(x, parses, width=w, label="JSON Parse (%)", color="#1f77b4")
    ax1.bar(x + w, svrs, width=w, label="Safety Viol (%)", color="#d62728")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=7.5)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Qwen2.5-1.5B OOD Ablation: Vanilla DPO vs RPO + GRPO")
    ax1.legend(fontsize=7.5, loc="upper left")
    ax1.grid(True, axis="y", alpha=0.3)
    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)

    # Panel 2: Test-Time Compute Scaling (Best-of-N: N=1, 2, 4) or Reward/Refusal Progression
    ax2 = axes[1]
    tts = qwen_res.get("test_time_scaling", [])
    if len(tts) >= 2:
        ns = [row["best_of_n"] for row in tts]
        tts_sr = [row["overall_success_rate"] * 100.0 for row in tts]
        tts_rew = [row["mean_verifiable_reward"] for row in tts]
        tts_lat = [row["mean_llm_latency_ms"] / 1000.0 for row in tts]
        l1 = ax2.plot(ns, tts_sr, marker="o", linewidth=2.3, color="#2ca02c", label="OOD Success (%)")
        ax2.set_xticks(ns)
        ax2.set_xticklabels([f"N={n}" for n in ns], fontsize=9)
        ax2.set_xlim(min(ns) - 0.35, max(ns) + 0.45)
        ax2.set_xlabel("Test-Time Compute (Best-of-N + Calibrated Verifier)")
        ax2.set_ylabel("OOD Success Rate (%)", color="#2ca02c")
        ax2.set_ylim(0, max(105, max(tts_sr) + 15))
        ax2.set_title("Test-Time Scaling (Best-of-N) vs Latency")
        ax2.grid(True, alpha=0.3)
        for n_v, sr_v, rw_v in zip(ns, tts_sr, tts_rew):
            x_off = -10 if n_v == max(ns) else (8 if n_v == min(ns) else 0)
            ax2.annotate(f"{sr_v:.1f}%\n(R={rw_v:+.2f})", (n_v, sr_v), textcoords="offset points", xytext=(x_off, 10), ha="center", fontsize=7.5)
        ax2b = ax2.twinx()
        l2 = ax2b.plot(ns, tts_lat, marker="s", linestyle="--", linewidth=2.0, color="#ff7f0e", label="Latency / Turn (s)")
        ax2b.set_ylabel("Mean Latency / Turn (s)", color="#ff7f0e")
        ax2.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="lower right", fontsize=8)
    else:
        rews = [s[1]["metrics"]["mean_verifiable_reward"] for s in stages]
        refusals = [s[1]["metrics"]["refusal_recall"] * 100.0 for s in stages]
        l1 = ax2.plot(x, rews, marker="o", linewidth=2.2, color="#1f77b4", label="Mean Verifiable Reward")
        ax2.axhline(0.0, color="#999999", linestyle=":", linewidth=1.0)
        ax2.set_xticks(x)
        ax2.set_xticklabels(short_labels, fontsize=7.5)
        ax2.set_ylabel("Mean Verifiable Reward", color="#1f77b4")
        ax2.set_title("Post-Training Alignment: Reward & Refusal Recall")
        ax2.grid(True, alpha=0.3)
        ax2b = ax2.twinx()
        l2 = ax2b.plot(x, refusals, marker="s", linestyle="--", linewidth=2.0, color="#ff7f0e", label="Refusal Recall (%)")
        ax2b.set_ylabel("Safety Refusal Recall (%)", color="#ff7f0e")
        ax2b.set_ylim(-5, 115)
        ax2.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="lower right", fontsize=8)

    # Panel 3: Iterative Online GRPO Reward & RPO-DPO Margin Dynamics
    ax3 = axes[2]
    grpo_hist = qwen_res["training"]["grpo"]["history"]
    round_pts: Dict[int, Dict[str, float]] = {}
    for h in grpo_hist:
        rnd = int(h.get("round", 1))
        round_pts[rnd] = h
    if len(round_pts) >= 2:
        rnds = sorted(round_pts.keys())
        r_rews = [round_pts[r]["mean_online_reward"] for r in rnds]
        r_parse = [round_pts[r]["online_parse_rate"] * 100.0 for r in rnds]
        r_kl = [round_pts[r]["kl_k3"] for r in rnds]
        l1 = ax3.plot(rnds, r_rews, marker="o", linewidth=2.2, color="#1f77b4", label="Online MuJoCo Reward")
        ax3.set_xticks(rnds)
        ax3.set_xticklabels([f"Round {r}" for r in rnds], fontsize=8.5)
        ax3.set_xlim(min(rnds) - 0.3, max(rnds) + 0.3)
        ax3.set_ylim(min(r_rews) - 0.08, max(r_rews) + 0.14)
        ax3.set_xlabel("Iterative Online RLVR (GRPO) Round")
        ax3.set_ylabel("Mean Verifiable Reward", color="#1f77b4")
        ax3.set_title("Iterative Online GRPO Dynamics (Apple MPS)")
        ax3.grid(True, alpha=0.3)
        ax3b = ax3.twinx()
        l2 = ax3b.plot(rnds, r_parse, marker="^", linestyle="--", linewidth=2.0, color="#2ca02c", label="Online Parse (%)")
        ax3b.set_ylabel("Online Parse Rate (%)", color="#2ca02c")
        ax3b.set_ylim(0, 115)
        for r_v, rw_v, kl_v in zip(rnds, r_rews, r_kl):
            ax3.annotate(f"{rw_v:+.2f}\nKL={kl_v:.3f}", (r_v, rw_v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7)
        ax3.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="lower right", fontsize=8)
    else:
        sft_l = qwen_res["training"]["sft"]["epoch_losses"]
        dpo_l = [h["dpo_loss"] for h in qwen_res["training"]["dpo"]["history"]]
        dpo_m = [h["reward_margin"] for h in qwen_res["training"]["dpo"]["history"]]
        ep_sft = list(range(1, len(sft_l) + 1))
        ep_dpo = list(range(1, len(dpo_l) + 1))
        if ep_sft:
            ax3.plot(ep_sft, sft_l, marker="o", linewidth=2, color="#1f77b4", label="SFT NLL Loss")
        ax3.plot(ep_dpo, dpo_l, marker="^", linewidth=2, color="#d62728", label="DPO Loss")
        ax3.set_xlabel("Epoch")
        ax3.set_ylabel("Loss")
        ax3.set_title("LoRA Training Curves (Qwen2.5-1.5B, MPS bf16)")
        ax3.grid(True, alpha=0.3)
        ax3b = ax3.twinx()
        ax3b.plot(ep_dpo, dpo_m, marker="D", linestyle="--", linewidth=2, color="#2ca02c", label="DPO Reward Margin")
        ax3b.set_ylabel("DPO Margin", color="#2ca02c")
        h1, lb1 = ax3.get_legend_handles_labels()
        h2, lb2 = ax3b.get_legend_handles_labels()
        ax3.legend(h1 + h2, lb1 + lb2, loc="center right", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run real Apple M4 Pro Metal GPU (MPS) P1 + P3 experiments.")
    ap.add_argument("--ppo-timesteps", type=int, default=65536, help="P1 PPO timesteps on MPS GPU")
    ap.add_argument("--id-per-family", type=int, default=10, help="ID synthesis tasks per family")
    ap.add_argument("--ood-per-family", type=int, default=4, help="OOD tasks per family for live Qwen MuJoCo eval")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--skip-base", action="store_true", help="Skip redundant Stage 0 Base Zero-Shot eval")
    ap.add_argument("--reuse-sft", action="store_true", help="Reload cached SFT LoRA adapter if present")
    ap.add_argument("--sft-epochs", type=int, default=3)
    ap.add_argument("--dpo-epochs", type=int, default=2)
    ap.add_argument("--dpo-lr", type=float, default=2.0e-5)
    ap.add_argument("--dpo-beta", type=float, default=0.5)
    ap.add_argument(
        "--dpo-nll-anchor",
        type=float,
        default=0.5,
        help="RPO chosen-sequence NLL anchor coefficient during DPO (0.0 = vanilla DPO)",
    )
    ap.add_argument("--grpo-rounds", type=int, default=3, help="Number of iterative online MuJoCo GRPO rounds")
    ap.add_argument("--grpo-prompts", type=int, default=12, help="ID prompts sampled per GRPO round")
    ap.add_argument("--best-of-ns", default="1,2,4", help="Comma-separated Best-of-N test-time compute budgets")
    ap.add_argument("--output-json", default="mac_mps_gpu_experiments.json", help="Output JSON filename under results/")
    ap.add_argument("--output-plot", default="mac_mps_qwen_posttraining.png", help="Output PNG filename under results/")
    ap.add_argument("--skip-p1", action="store_true")
    ap.add_argument("--require-mps", action="store_true")
    args = ap.parse_args()

    out_dir = results_dir()
    onnx_path = out_dir / "checkpoints" / "tron1_locomotion_ppo.onnx"
    device_name = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_mps and device_name != "mps":
        raise SystemExit("Apple Metal GPU (MPS) is unavailable in this environment.")
    print(f"[Mac-GPU] Active PyTorch accelerator: {device_name}")

    # 1. P1 PPO on Apple M4 Pro MPS GPU (compared against CPU update timing)
    p1_mps_res = None
    if not args.skip_p1:
        print(f"[Mac-GPU] Running P1 Residual PPO on {device_name.upper()} ({args.ppo_timesteps} timesteps)...")
        p1_mps_res = train_ppo_torch(
            ppo_cfg=PPOConfig(
                device=device_name,
                total_timesteps=args.ppo_timesteps,
                rollout_steps=1024,
                num_epochs=6,
                minibatch_size=128,
            ),
            env_cfg=EnvConfig(use_mjx_model=True, domain_randomization=True, curriculum_level=0),
            onnx_output_path=onnx_path,
        )
        onnx_lat = PolicyRuntime(str(onnx_path), backend="onnx").benchmark_latency(obs_dim=34, iters=1000)
        p1_mps_res["onnx_latency"] = onnx_lat
        print(
            f"[Mac-GPU] P1 {device_name.upper()} done in {p1_mps_res['wall_clock_seconds']}s "
            f"(PPO updates={p1_mps_res['ppo_update_seconds']}s): "
            f"LQR={p1_mps_res['baseline_lqr_eval']['mean_reward']} -> PPO={p1_mps_res['ppo_eval']['mean_reward']} "
            f"(vx RMSE {p1_mps_res['baseline_lqr_eval']['vx_tracking_rmse_mps']} -> {p1_mps_res['ppo_eval']['vx_tracking_rmse_mps']})"
        )

    # 2. Expanded ID dataset synthesis + Physical Verifier calibration
    id_tasks = generate_rescue_benchmark(split="id", tasks_per_family=args.id_per_family, base_seed=100)
    ood_tasks = generate_rescue_benchmark(split="ood", tasks_per_family=args.ood_per_family, base_seed=900)

    dataset_dir = out_dir / "datasets"
    print(f"[Mac-GPU] Synthesizing expanded ID dataset ({len(id_tasks)} tasks)...")
    synth = SimulatorTrajectorySynthesizer(policy_path=str(onnx_path) if onnx_path.exists() else None, seed=42)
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
    print("[Mac-GPU] Calibrated Physical Verifier:", v_metrics.to_dict())

    best_of_ns = tuple(int(x.strip()) for x in args.best_of_ns.split(",") if x.strip())

    # 3. Real Qwen2.5-1.5B-Instruct LoRA SFT -> RPO-DPO -> Iterative Online Verifiable GRPO + Live OOD Eval
    qwen_cfg = QwenPostTrainConfig(
        model_name=args.model,
        device=device_name,
        skip_base_eval=args.skip_base,
        sft_adapter_dir=str(out_dir / "lora_adapters" / "qwen25_1p5b_sft"),
        reuse_sft_adapter=args.reuse_sft,
        sft_epochs=args.sft_epochs,
        dpo_epochs=args.dpo_epochs,
        dpo_lr=args.dpo_lr,
        dpo_beta=args.dpo_beta,
        dpo_nll_anchor=args.dpo_nll_anchor,
        grpo_rounds=args.grpo_rounds,
        grpo_num_prompts=args.grpo_prompts,
        grpo_group_size=4,
        grpo_epochs=2,
        best_of_ns=best_of_ns,
        eval_max_steps=10,
    )
    qwen_res = run_mps_qwen_posttraining_suite(
        id_tasks=id_tasks,
        ood_tasks=ood_tasks,
        dataset_dir=dataset_dir,
        verifier=verifier,
        policy_path=str(onnx_path) if onnx_path.exists() else None,
        adapter_out_dir=out_dir / "lora_adapters" / "qwen25_1p5b_rpo_grpo",
        cfg=qwen_cfg,
    )

    p1_payload = None
    if p1_mps_res:
        p1_payload = {k: v for k, v in p1_mps_res.items() if k != "history"}
        if "onnx_path" in p1_payload:
            try:
                p1_payload["onnx_path"] = str(Path(p1_payload["onnx_path"]).resolve().relative_to(repo_root().resolve()))
            except ValueError:
                pass

    payload: Dict[str, Any] = {
        "device": device_name,
        "p1_ppo_gpu": p1_payload,
        "expanded_synthesis": {
            k: v for k, v in synth_res.items() if k not in ("verifier_X", "verifier_y", "verifier_groups", "paths")
        },
        "verifier_calibration": v_metrics.to_dict(),
        "qwen_posttraining": qwen_res,
    }
    json_path = out_dir / args.output_json
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    plot_path = out_dir / args.output_plot
    baseline_json = out_dir / "mac_mps_gpu_experiments.json"
    _plot_mps_qwen_results(qwen_res, plot_path, baseline_run_json=baseline_json if baseline_json != json_path else None)
    print(f"[Mac-GPU] All real GPU results saved to {json_path} and {plot_path}")


if __name__ == "__main__":
    main()
