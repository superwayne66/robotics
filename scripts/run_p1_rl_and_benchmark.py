"""One-command P1 runner: PPO locomotion training, ONNX export, MJX PPO smoke, and throughput benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tron1_agi.paths import results_dir
from tron1_agi.rl.benchmark_throughput import run_full_throughput_benchmark
from tron1_agi.rl.ppo_mjx import MJXPPOConfig, train_mjx_ppo
from tron1_agi.rl.ppo_torch import PPOConfig, train_ppo_torch
from tron1_agi.sim.mjx_env import HAS_MJX
from tron1_agi.sim.tron1_env import EnvConfig


def _plot_p1_results(ppo_res: dict, bench_res: dict, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: PPO training curve (velocity error & mean step reward)
    hist = ppo_res["history"]
    xs = [h["timesteps"] / 1000.0 for h in hist]
    ys_rew = [h["mean_step_reward"] for h in hist]
    ys_err = [h["mean_abs_vx_err"] for h in hist]

    ax1 = axes[0]
    l1 = ax1.plot(xs, ys_rew, marker="o", markersize=3.5, linewidth=1.8, color="#1f77b4", label="Mean Step Reward")
    # Mark curriculum transitions (Level 0 -> 1 -> 2)
    prev_lvl = hist[0]["curriculum_level"]
    for h in hist[1:]:
        if h["curriculum_level"] != prev_lvl:
            x_tr = h["timesteps"] / 1000.0
            ax1.axvline(x_tr, color="#7f7f7f", linestyle=":", linewidth=1.2)
            ax1.text(x_tr + 0.5, max(ys_rew), f"L{h['curriculum_level']}", fontsize=8, color="#555555", va="top")
            prev_lvl = h["curriculum_level"]

    ax1.set_xlabel("Environment Timesteps (k)")
    ax1.set_ylabel("Mean Step Reward", color="#1f77b4")
    ax1.set_title("P1 TRON1 Residual PPO Curriculum Training")
    ax1.grid(True, alpha=0.3)

    ax1b = ax1.twinx()
    l2 = ax1b.plot(xs, ys_err, marker="s", markersize=3.5, linestyle="--", linewidth=1.5, color="#d62728", alpha=0.85, label="Mean |vx Error| (m/s)")
    ax1b.set_ylabel("Mean |vx Error| (m/s)", color="#d62728")
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=8, framealpha=0.9)

    # Right: Simulation Throughput Scaling (Physics SPS)
    ax2 = axes[1]
    rows = bench_res["simulation_scaling"]
    names = [r["name"].replace("MuJoCo ", "").replace("MultiProc ", "MP ") for r in rows]
    sps = [r["physics_steps_per_sec"] for r in rows]
    colors = ["#4c78a8" if "MJX" not in r["name"] else "#f58518" for r in rows]
    bars = ax2.bar(range(len(names)), sps, color=colors)
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax2.set_ylabel("Physics Steps / Second (SPS)")
    ax2.set_title("P1 MuJoCo CPU vs MJX (JAX) Throughput")
    ax2.grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars, sps):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val, f"{val:,.0f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run P1 TRON1 RL training, ONNX export, and MJX throughput benchmark.")
    ap.add_argument("--timesteps", type=int, default=32768, help="PyTorch PPO timesteps")
    ap.add_argument("--mjx-envs", type=int, default=64, help="Parallel MJX envs for JAX PPO run")
    ap.add_argument("--mjx-updates", type=int, default=6, help="JAX/MJX PPO updates")
    args = ap.parse_args()

    out_dir = results_dir()
    onnx_path = out_dir / "checkpoints" / "tron1_locomotion_ppo.onnx"

    print(f"[P1] Training PyTorch PPO on TRON1 ({args.timesteps} timesteps)...")
    ppo_res = train_ppo_torch(
        ppo_cfg=PPOConfig(total_timesteps=args.timesteps, rollout_steps=1024, num_epochs=6, minibatch_size=128),
        env_cfg=EnvConfig(use_mjx_model=True, domain_randomization=True, curriculum_level=0),
        onnx_output_path=onnx_path,
    )
    print("[P1] Baseline LQR eval:", ppo_res["baseline_lqr_eval"])
    print("[P1] Trained PPO eval :", ppo_res["ppo_eval"])

    mjx_ppo_res = None
    if HAS_MJX:
        print(f"[P1] Running JAX/MJX end-to-end jitted PPO ({args.mjx_envs} envs, {args.mjx_updates} updates)...")
        mjx_ppo_res = train_mjx_ppo(
            MJXPPOConfig(num_envs=args.mjx_envs, unroll_length=16, num_updates=args.mjx_updates)
        )
        print(
            f"[P1] MJX PPO throughput: {mjx_ppo_res['train_physics_steps_per_sec']:,.0f} physics SPS "
            f"(backend={mjx_ppo_res['backend']})"
        )

    print("[P1] Running MuJoCo CPU vs MJX throughput + ONNX inference latency benchmark...")
    bench_res = run_full_throughput_benchmark(
        onnx_path=str(onnx_path),
        cpu_procs=[4, 8],
        mjx_env_counts=[64, 256],
    )
    print("[P1] ONNX latency:", bench_res["onnx_inference_latency"])

    summary = {
        "ppo_torch": ppo_res,
        "ppo_mjx": mjx_ppo_res,
        "throughput_and_latency": bench_res,
    }
    json_path = out_dir / "p1_rl_benchmark.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_path = out_dir / "p1_rl_and_throughput.png"
    _plot_p1_results(ppo_res, bench_res, plot_path)
    print(f"[P1] Saved results to {json_path} and {plot_path}")


if __name__ == "__main__":
    main()
