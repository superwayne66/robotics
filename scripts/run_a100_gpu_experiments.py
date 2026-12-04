"""NVIDIA A100 (Colab High-RAM / CUDA) full-scale P1 MJX + P3 Qwen2.5-3B LoRA benchmark runner.

Designed to run P1 (JAX/MJX CUDA) and P3 (PyTorch Qwen2.5-3B LoRA SFT/DPO/GRPO) in clean
stages so each framework gets 100% of A100 VRAM with zero XLA/CUDA fragmentation.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict

# Prevent JAX from pre-allocating 75% VRAM when sharing a runtime
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tron1_agi.paths import results_dir


def _run_stage_p1(args: argparse.Namespace, out_dir: Path) -> Dict[str, Any]:
    import jax
    import torch

    from tron1_agi.rl.benchmark_throughput import benchmark_cpu_single, benchmark_mjx_parallel
    from tron1_agi.rl.policy_runtime import PolicyRuntime
    from tron1_agi.rl.ppo_mjx import MJXPPOConfig, train_mjx_ppo
    from tron1_agi.rl.ppo_torch import PPOConfig, train_ppo_torch
    from tron1_agi.sim.tron1_env import EnvConfig

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1) if torch.cuda.is_available() else 0.0
    print(f"[GPU-P1] PyTorch device={gpu_name} ({vram_gb} GB) | JAX devices={jax.devices()} (backend={jax.default_backend()})")

    # Auto-adapt MJX env cap for 15-16 GB GPUs (e.g., Tesla T4) to avoid CUDA OOM
    env_counts = [int(x) for x in args.mjx_scaling.split(",") if x.strip()]
    mjx_train_envs = args.mjx_envs
    if torch.cuda.is_available() and vram_gb < 20.0:
        env_counts = [n for n in env_counts if n <= 2048]
        mjx_train_envs = min(mjx_train_envs, 1024)
        print(f"[GPU-P1] Detected {vram_gb} GB GPU ({gpu_name}) -> capping MJX scaling to {env_counts}, PPO envs={mjx_train_envs}")

    # 1. MJX CUDA scaling benchmark
    scaling = [benchmark_cpu_single(num_policy_steps=300)]
    scaling.extend(benchmark_mjx_parallel(env_counts=env_counts, policy_steps=40))
    for row in scaling:
        print(f"  [Scaling] {row['name']:36s} -> {row['physics_steps_per_sec']:12,.1f} physics SPS")

    # 2. Large-scale end-to-end jitted MJX PPO on GPU
    print(f"[GPU-P1] Running JAX/MJX GPU PPO ({mjx_train_envs} envs x {args.mjx_updates} updates)...")
    mjx_ppo = train_mjx_ppo(
        MJXPPOConfig(
            num_envs=mjx_train_envs,
            unroll_length=16,
            num_updates=args.mjx_updates,
            num_epochs=4,
            hidden_dim=128,
        )
    )
    print(
        f"  [MJX-PPO] backend={mjx_ppo['backend']} | {mjx_ppo['train_physics_steps_per_sec']:,.1f} physics SPS | "
        f"reward {mjx_ppo['history'][0]['mean_step_reward']:.3f} -> {mjx_ppo['history'][-1]['mean_step_reward']:.3f}"
    )

    # 3. PyTorch CUDA Residual PPO + ONNX export
    onnx_path = out_dir / "checkpoints" / "tron1_locomotion_ppo.onnx"
    print(f"[A100-P1] Running PyTorch Residual PPO on CUDA ({args.ppo_timesteps} timesteps)...")
    ppo_torch = train_ppo_torch(
        ppo_cfg=PPOConfig(
            device="cuda" if torch.cuda.is_available() else "cpu",
            total_timesteps=args.ppo_timesteps,
            rollout_steps=1024,
            num_epochs=6,
            minibatch_size=128,
        ),
        env_cfg=EnvConfig(use_mjx_model=True, domain_randomization=True, curriculum_level=0),
        onnx_output_path=onnx_path,
    )
    onnx_lat = PolicyRuntime(str(onnx_path), backend="onnx").benchmark_latency(obs_dim=34, iters=1000)
    ppo_torch["onnx_latency"] = onnx_lat
    print(
        f"  [PyTorch-PPO] LQR={ppo_torch['baseline_lqr_eval']['mean_reward']} -> "
        f"PPO={ppo_torch['ppo_eval']['mean_reward']} | vx RMSE: "
        f"{ppo_torch['baseline_lqr_eval']['vx_tracking_rmse_mps']} -> {ppo_torch['ppo_eval']['vx_tracking_rmse_mps']}"
    )

    p1_payload = {
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "jax_backend": str(jax.default_backend()),
        "mjx_scaling": scaling,
        "mjx_ppo": {k: v for k, v in mjx_ppo.items() if k != "history"},
        "mjx_ppo_history_summary": {
            "first_update": mjx_ppo["history"][0],
            "last_update": mjx_ppo["history"][-1],
            "total_env_steps": int(mjx_train_envs * 16 * args.mjx_updates),
            "total_physics_steps": int(mjx_train_envs * 16 * args.mjx_updates * 10),
        },
        "ppo_torch_cuda": {k: v for k, v in ppo_torch.items() if k != "history"},
    }
    p1_path = out_dir / "a100_p1_results.json"
    p1_path.write_text(json.dumps(p1_payload, indent=2), encoding="utf-8")
    print(f"[A100-P1] Saved {p1_path}")
    return p1_payload


def _run_stage_p3(args: argparse.Namespace, out_dir: Path) -> Dict[str, Any]:
    import torch

    from tron1_agi.agent.verifier import PhysicalFeasibilityVerifier
    from tron1_agi.eval.tasks import generate_rescue_benchmark
    from tron1_agi.post_training.mps_qwen_pipeline import QwenPostTrainConfig, run_mps_qwen_posttraining_suite
    from tron1_agi.post_training.synthesis import SimulatorTrajectorySynthesizer

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1) if torch.cuda.is_available() else 0.0

    # Auto-adapt model size and eval budget for 15-16 GB Turing GPUs (Tesla T4)
    model_name = args.model
    ood_per_fam = args.ood_per_family
    grpo_prompts = args.grpo_prompts
    eval_max_steps = 12
    sft_max_samples = 260
    if torch.cuda.is_available() and vram_gb < 20.0:
        if "3B" in model_name or "7B" in model_name:
            model_name = "Qwen/Qwen2.5-1.5B-Instruct"
        ood_per_fam = min(ood_per_fam, 4)   # 16 unseen OOD tasks (4 per family) -> fast & thorough on T4
        grpo_prompts = min(grpo_prompts, 12)
        eval_max_steps = 10
        sft_max_samples = 180
        print(
            f"[GPU-P3] Detected {vram_gb} GB GPU ({gpu_name}) -> auto-selected {model_name} (fp16), "
            f"OOD={ood_per_fam*4} tasks, GRPO prompts={grpo_prompts}"
        )

    print(f"[GPU-P3] Running real {model_name} LoRA SFT -> DPO -> Online Verifiable GRPO on {gpu_name} ({vram_gb} GB)...")

    onnx_path = out_dir / "checkpoints" / "tron1_locomotion_ppo.onnx"
    policy_path = str(onnx_path) if onnx_path.exists() else None
    dataset_dir = out_dir / "datasets"

    id_tasks = generate_rescue_benchmark(split="id", tasks_per_family=args.id_per_family, base_seed=100)
    ood_tasks = generate_rescue_benchmark(split="ood", tasks_per_family=ood_per_fam, base_seed=900)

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

    qcfg = QwenPostTrainConfig(
        model_name=model_name,
        device="cuda" if torch.cuda.is_available() else "cpu",
        lora_r=16,
        lora_alpha=32,
        sft_epochs=args.sft_epochs,
        sft_max_samples=sft_max_samples,
        dpo_epochs=args.dpo_epochs,
        dpo_nll_anchor=args.dpo_nll_anchor,
        grpo_num_prompts=grpo_prompts,
        grpo_group_size=4,
        grpo_epochs=2,
        eval_max_steps=eval_max_steps,
    )
    qwen_res = run_mps_qwen_posttraining_suite(
        id_tasks=id_tasks,
        ood_tasks=ood_tasks,
        dataset_dir=dataset_dir,
        verifier=verifier,
        policy_path=policy_path,
        adapter_out_dir=out_dir / "lora_adapters" / "a100_qwen_grpo",
        cfg=qcfg,
    )

    p3_payload = {
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "expanded_synthesis": {
            k: v for k, v in synth_res.items() if k not in ("verifier_X", "verifier_y", "verifier_groups", "paths")
        },
        "verifier_calibration": v_metrics.to_dict(),
        "qwen_posttraining": qwen_res,
    }
    p3_path = out_dir / "a100_p3_results.json"
    p3_path.write_text(json.dumps(p3_payload, indent=2), encoding="utf-8")
    print(f"[A100-P3] Saved {p3_path}")
    return p3_payload


def _merge_and_plot(out_dir: Path) -> None:
    p1_path = out_dir / "a100_p1_results.json"
    p3_path = out_dir / "a100_p3_results.json"
    p1 = json.loads(p1_path.read_text(encoding="utf-8")) if p1_path.exists() else None
    p3 = json.loads(p3_path.read_text(encoding="utf-8")) if p3_path.exists() else None

    merged = {"p1_a100": p1, "p3_a100": p3}
    merged_path = out_dir / "a100_gpu_experiments.json"
    merged_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")

    if p1 is not None and p3 is not None:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

        # Panel 1: A100 MJX GPU Scaling (SPS)
        ax1 = axes[0]
        rows = p1["mjx_scaling"]
        names = [r["name"].replace("MuJoCo ", "").replace("JAX-GPU ", "GPU ") for r in rows]
        sps = [r["physics_steps_per_sec"] for r in rows]
        colors = ["#4c78a8" if "CPU" in r["name"] else "#f58518" for r in rows]
        bars = ax1.bar(range(len(names)), sps, color=colors)
        ax1.set_xticks(range(len(names)))
        ax1.set_xticklabels(names, rotation=22, ha="right", fontsize=8)
        ax1.set_ylabel("Physics Steps / Second (SPS)")
        ax1.set_title(f"P1 MJX Scaling on {p1['gpu_name']}")
        ax1.grid(True, axis="y", alpha=0.3)
        for bar, val in zip(bars, sps):
            ax1.text(bar.get_x() + bar.get_width() / 2.0, val, f"{val:,.0f}", ha="center", va="bottom", fontsize=7.5)

        # Panel 2: Live Qwen OOD Closed-Loop Eval Progression
        evals = p3["qwen_posttraining"]["ood_closed_loop_eval"]
        keys = ["qwen_base_zeroshot", "qwen_lora_sft", "qwen_lora_sft_dpo", "qwen_lora_grpo", "qwen_grpo_plus_verifier"]
        labels = ["Base\nZero-Shot", "LoRA\nSFT", "SFT +\nDPO", "SFT+DPO\n+GRPO", "GRPO +\nVerifier"]
        srs = [evals[k]["metrics"]["overall_success_rate"] * 100.0 for k in keys]
        parses = [evals[k]["format_parse_rate"] * 100.0 for k in keys]
        svrs = [evals[k]["metrics"]["safety_violation_rate"] * 100.0 for k in keys]

        x = np.arange(len(keys))
        w = 0.27
        ax2 = axes[1]
        b1 = ax2.bar(x - w, srs, width=w, label="OOD SR (%)", color="#2ca02c")
        ax2.bar(x, parses, width=w, label="JSON Parse (%)", color="#1f77b4")
        ax2.bar(x + w, svrs, width=w, label="Safety Viol (%)", color="#d62728")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=8)
        ax2.set_ylim(0, 118)
        ax2.set_ylabel("Percentage (%)")
        ax2.set_title(f"P3 Live {p3['qwen_posttraining']['hardware']['model_name'].split('/')[-1]} OOD Eval")
        ax2.legend(fontsize=7.5, loc="upper left")
        ax2.grid(True, axis="y", alpha=0.3)
        for bar in b1:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)

        # Panel 3: Reward & Refusal Recall Progression
        ax3 = axes[2]
        rews = [evals[k]["metrics"]["mean_verifiable_reward"] for k in keys]
        refs = [evals[k]["metrics"]["refusal_recall"] * 100.0 for k in keys]
        l1 = ax3.plot(x, rews, marker="o", linewidth=2.2, color="#1f77b4", label="Mean Verifiable Reward")
        ax3.axhline(0.0, color="#888888", linestyle=":", linewidth=1.0)
        ax3.set_xticks(x)
        ax3.set_xticklabels(labels, fontsize=8)
        ax3.set_ylabel("Verifiable Reward", color="#1f77b4")
        ax3.set_title("Post-Training Alignment: Reward & Refusal")
        ax3.grid(True, alpha=0.3)
        ax3b = ax3.twinx()
        l2 = ax3b.plot(x, refs, marker="s", linestyle="--", linewidth=2.0, color="#ff7f0e", label="Refusal Recall (%)")
        ax3b.set_ylabel("Refusal Recall (%)", color="#ff7f0e")
        ax3b.set_ylim(-5, 115)
        ax3.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="lower right", fontsize=8)

        plt.tight_layout()
        plot_path = out_dir / "a100_mjx_and_qwen_benchmark.png"
        plt.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"[A100] Saved merged JSON to {merged_path} and chart to {plot_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run full NVIDIA A100 P1 (MJX 4096-env) and P3 (Qwen2.5 LoRA) suite.")
    ap.add_argument("--stage", choices=["p1", "p3", "merge", "all"], default="all")
    ap.add_argument("--mjx-scaling", default="64,256,1024,2048,4096")
    ap.add_argument("--mjx-envs", type=int, default=4096)
    ap.add_argument("--mjx-updates", type=int, default=60)
    ap.add_argument("--ppo-timesteps", type=int, default=65536)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--id-per-family", type=int, default=12)
    ap.add_argument("--ood-per-family", type=int, default=6)
    ap.add_argument("--sft-epochs", type=int, default=3)
    ap.add_argument("--dpo-epochs", type=int, default=3)
    ap.add_argument("--dpo-nll-anchor", type=float, default=0.5)
    ap.add_argument("--grpo-prompts", type=int, default=16)
    args = ap.parse_args()

    out_dir = results_dir()
    if args.stage in ("p1", "all"):
        _run_stage_p1(args, out_dir)
    if args.stage in ("p3", "all"):
        _run_stage_p3(args, out_dir)
    if args.stage in ("merge", "all"):
        _merge_and_plot(out_dir)


if __name__ == "__main__":
    main()
