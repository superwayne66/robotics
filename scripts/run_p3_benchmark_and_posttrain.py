"""One-command P3 runner: trajectory synthesis, Verifier calibration, OOD ablations, GRPO smoke, and plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tron1_agi.agent.planner import EmbodiedReasoningPlanner, PlannerMode
from tron1_agi.agent.verifier import PhysicalFeasibilityVerifier
from tron1_agi.eval.failure_analysis import FailureModeAnalyzer
from tron1_agi.eval.judge import EpisodeOutcome, VerifiableSimulatorJudge
from tron1_agi.eval.tasks import generate_rescue_benchmark
from tron1_agi.harness.backend import MuJoCoSimBackend
from tron1_agi.paths import results_dir
from tron1_agi.post_training.synthesis import SimulatorTrajectorySynthesizer, run_episode
from tron1_agi.post_training.train_vlm import run_post_training_smoke


def _plot_p3_ablation(ablation_results: Dict[str, Dict[str, Any]], verifier_metrics: Dict[str, float], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    modes = list(ablation_results.keys())
    labels = ["Base\nZero-Shot", "ReAct +\nSafety Shield", "SFT +\nVerifier", "Post-Trained\n+ Self-Correct"]
    srs = [ablation_results[m]["metrics"]["overall_success_rate"] * 100.0 for m in modes]
    svrs = [ablation_results[m]["metrics"]["safety_violation_rate"] * 100.0 for m in modes]
    spls = [ablation_results[m]["metrics"]["mean_spl"] * 100.0 for m in modes]

    # Panel 1: OOD Success Rate vs Safety Violation Rate
    x = np.arange(len(modes))
    w = 0.27
    ax1 = axes[0]
    b1 = ax1.bar(x - w, srs, width=w, label="Success Rate (%)", color="#2ca02c")
    b2 = ax1.bar(x, spls, width=w, label="SPL (%)", color="#1f77b4")
    b3 = ax1.bar(x + w, svrs, width=w, label="Safety Violation (%)", color="#d62728")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("OOD Rescue Benchmark Ablation (24 Unseen Tasks)")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(True, axis="y", alpha=0.3)
    for bars in (b1, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7)

    # Panel 2: Per-Family Success Rate (Base vs Full Post-Trained)
    ax2 = axes[1]
    families = ["semantic_nav", "terrain_adapt", "self_correction", "safety_refusal"]
    fam_labels = ["Semantic\nNav", "Terrain\nAdapt", "Self-\nCorrection", "Safety\nRefusal"]
    base_fam = [ablation_results[modes[0]]["metrics"]["by_family"][f]["success_rate"] * 100.0 for f in families]
    full_fam = [ablation_results[modes[-1]]["metrics"]["by_family"][f]["success_rate"] * 100.0 for f in families]
    xf = np.arange(len(families))
    ax2.bar(xf - 0.18, base_fam, width=0.35, label="Base Zero-Shot", color="#9ecae1")
    ax2.bar(xf + 0.18, full_fam, width=0.35, label="Post-Trained + Verifier", color="#08519c")
    ax2.set_xticks(xf)
    ax2.set_xticklabels(fam_labels, fontsize=8)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Success Rate (%)")
    ax2.set_title("Per-Task-Family OOD Generalization")
    ax2.legend(fontsize=8)
    ax2.grid(True, axis="y", alpha=0.3)

    # Panel 3: Verifier Calibration & Failure Mode Reduction
    ax3 = axes[2]
    cal_names = ["ROC-AUC", "Pairwise\nAcc", "ECE\nBefore", "ECE\nAfter", "Brier\nBefore", "Brier\nAfter"]
    cal_vals = [
        verifier_metrics["roc_auc"],
        verifier_metrics["pairwise_accuracy"],
        verifier_metrics["ece_before_cal"],
        verifier_metrics["ece_after_cal"],
        verifier_metrics["brier_before_cal"],
        verifier_metrics["brier_after_cal"],
    ]
    cal_colors = ["#1f77b4", "#2ca02c", "#ff9896", "#2ca02c", "#ff9896", "#2ca02c"]
    bars3 = ax3.bar(range(len(cal_names)), cal_vals, color=cal_colors)
    ax3.set_xticks(range(len(cal_names)))
    ax3.set_xticklabels(cal_names, fontsize=8)
    ax3.set_ylim(0, 1.15)
    ax3.set_ylabel("Score (Higher AUC/Acc, Lower ECE/Brier)")
    ax3.set_title(f"Physical Verifier Calibration (T={verifier_metrics['optimal_temperature']:.2f})")
    ax3.grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars3, cal_vals):
        ax3.text(bar.get_x() + bar.get_width() / 2.0, val + 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run P3 synthesis, Verifier calibration, OOD ablation, and GRPO smoke.")
    ap.add_argument("--tasks-per-family", type=int, default=6, help="Number of tasks per family in ID and OOD splits")
    ap.add_argument("--policy", default=None, help="Optional ONNX locomotion policy path")
    args = ap.parse_args()

    out_dir = results_dir()
    dataset_dir = out_dir / "datasets"
    default_onnx = out_dir / "checkpoints" / "tron1_locomotion_ppo.onnx"
    policy_path = args.policy or (str(default_onnx) if default_onnx.exists() else None)

    id_tasks = generate_rescue_benchmark(split="id", tasks_per_family=args.tasks_per_family, base_seed=100)
    ood_tasks = generate_rescue_benchmark(split="ood", tasks_per_family=args.tasks_per_family, base_seed=900)

    print(f"[P3] Step 1: Synthesizing trajectories across {len(id_tasks)} ID tasks...")
    synth = SimulatorTrajectorySynthesizer(policy_path=policy_path, seed=42)
    synth_res = synth.synthesize(id_tasks, dataset_dir)
    print(
        f"[P3] Synthesized SFT={synth_res['num_sft_samples']}, DPO={synth_res['num_dpo_pairs']}, "
        f"GRPO={synth_res['num_grpo_prompts']}, Verifier transitions={synth_res['verifier_samples']}"
    )

    print("[P3] Step 2: Training & temperature-calibrating PhysicalFeasibilityVerifier (3-way task-group split)...")
    verifier = PhysicalFeasibilityVerifier()
    v_metrics = verifier.fit(
        synth_res["verifier_X"],
        synth_res["verifier_y"],
        groups=synth_res["verifier_groups"],
        cal_fraction=0.20,
        test_fraction=0.20,
        seed=42,
    )
    verifier_path = out_dir / "checkpoints" / "physical_verifier.json"
    verifier.save(verifier_path)
    print("[P3] Verifier metrics:", v_metrics.to_dict())

    print("[P3] Step 3: Validating SFT / DPO / Verifiable-Reward GRPO post-training pipeline (smoke)...")
    smoke_res = run_post_training_smoke(dataset_dir)
    print("[P3] Post-training smoke:", smoke_res)

    print(f"[P3] Step 4: Running OOD ablation across {len(ood_tasks)} unseen scenarios...")
    judge = VerifiableSimulatorJudge()
    backend = MuJoCoSimBackend(policy_path=policy_path, seed=900)
    ablation_configs = [
        (PlannerMode.BASE_ZEROSHOT, None, True),
        (PlannerMode.REACT_SHIELD, None, False),
        (PlannerMode.SFT_VERIFIER, verifier, False),
        (PlannerMode.POSTTRAINED_SELF_CORRECT, verifier, False),
    ]

    ablation_results: Dict[str, Dict[str, Any]] = {}
    try:
        for mode, ver, bypass_shield in ablation_configs:
            planner = EmbodiedReasoningPlanner(mode=mode, verifier=ver)
            outcomes: List[EpisodeOutcome] = []
            for task in ood_tasks:
                out_ep, _recs = run_episode(backend, task, planner, judge, bypass_safety_shield=bypass_shield)
                outcomes.append(out_ep)
            agg = judge.aggregate(outcomes)
            taxonomy = FailureModeAnalyzer.summarize_taxonomy(outcomes)
            ablation_results[mode.value] = {
                "metrics": agg,
                "failure_taxonomy": taxonomy,
            }
            print(
                f"  -> {mode.value:24s} | SR={agg['overall_success_rate']*100:5.1f}% "
                f"| SPL={agg['mean_spl']*100:5.1f}% | SafetyViol={agg['safety_violation_rate']*100:5.1f}% "
                f"| RefusalRecall={agg['refusal_recall']*100:5.1f}% | Reward={agg['mean_verifiable_reward']:+.3f}"
            )
    finally:
        backend.close()

    summary = {
        "synthesis": {k: v for k, v in synth_res.items() if k not in ("verifier_X", "verifier_y", "verifier_groups", "paths")},
        "verifier_calibration": v_metrics.to_dict(),
        "post_training_smoke": smoke_res,
        "ood_ablation": ablation_results,
    }
    json_path = out_dir / "p3_benchmark_and_posttrain.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_path = out_dir / "p3_ood_ablation_and_verifier.png"
    _plot_p3_ablation(ablation_results, v_metrics.to_dict(), plot_path)
    print(f"[P3] Saved results to {json_path} and {plot_path}")


if __name__ == "__main__":
    main()
