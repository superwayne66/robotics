# TRON1 Embodied AGI Stack

**Algorithm–System Co-Design for Wheel-Legged Robotics: MuJoCo/MJX Parallel RL, Unified Sim2Real Agent Harness, and Verifiable Multimodal Reasoning Post-Training**

[![CI](https://github.com/superwayne66/robotics/actions/workflows/ci.yml/badge.svg)](https://github.com/superwayne66/robotics/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![MuJoCo](https://img.shields.io/badge/MuJoCo-3.5%20%2B%20MJX%20(JAX)-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-PPO%20%7C%20RPO--DPO%20%7C%20GRPO-red)
![ONNX](https://img.shields.io/badge/ONNX%20Runtime-0.008ms%20Mean-green)

<p align="center">
  <img src="results/tron1_closed_loop_demo.gif" alt="TRON1 Closed-Loop MuJoCo Demo" width="760"/>
  <br/>
  <em>Real 3D MuJoCo closed-loop playback (500 Hz physics + 50 Hz ONNX PPO + AsyncSafetyShield): [1/3] 22N lateral push-recovery, [2/3] low-clearance crouch (0.66m) & obstacle detour to rescue beacon, [3/3] 0.05 ms hazard proximity stop + System-2 safety refusal.</em>
</p>

This repository implements an end-to-end embodied AI engineering and post-training stack built on the **LimX TRON1** 8-DoF wheel-legged biped. It spans four integrated layers:

* **P0 — Reproducible Engineering & Asset Foundation**: Cleanly structured TRON1 MJCF/URDF/Mesh assets, MJX-compatible collision geometry (`robot_mjx.xml`), thread-safe persistent WebSocket client (`TronClient`), Dockerfiles (CPU & CUDA 12.4), and GitHub Actions CI.
* **P1 — High-Throughput Simulation & Wheel-Legged RL (`MuJoCo` + `MJX/JAX` + `ONNX`)**: Residual PPO locomotion with 3-stage curriculum, domain randomization, and external push-recovery; end-to-end `jax.jit` + `jax.vmap` MJX parallel PPO; self-contained ONNX export (baking observation normalization inside the graph).
* **P2 — Unified Sim2Real Embodied Agent Harness**: Identical strongly-typed Pydantic schemas (`Observation`, `SkillAction`, `ExecutionFeedback`) shared by `MuJoCoSimBackend` and `TronRealBackend`, decoupled `AsyncSafetyShield` (`0.05 ms` P99), JSONL telemetry logging, P50/P95/P99 latency profiling, and offline replay inspection.
* **P3 — Procedural Rescue Benchmark, Calibrated Physical Verifier & Verifiable Post-Training**: 5-family procedural indoor rescue benchmark (ID & unseen OOD splits, including 1-to-1 matched paired `hazard_bypass` vs. `safety_refusal` tasks) with a deterministic physics `VerifiableSimulatorJudge`, 3-way group-split Hard-Negative + Temperature-Scaled `PhysicalFeasibilityVerifier`, simulator-driven trajectory synthesis (`SFT` / `Anti-Over-Refusal DPO` / `GRPO` JSONL), PyTorch RPO-DPO & Unified Token-ID Fixed-Reference Schulman `k3`-KL GRPO objectives, and automated Failure Mode Taxonomy analysis.

---

## System Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ System 2: Multimodal Reasoning & Verifiable Post-Training (1–2 Hz)           │
│ • Strict <think>spatial + physical constraints</think><action>JSON</action>  │
│ • Calibrated Physical Feasibility Verifier (Hard Negatives + Temp Scaling)   │
│ • Simulator Trajectory Synthesis -> LoRA SFT -> DPO -> Verifiable GRPO       │
└─────────────────────────────────────┬────────────────────────────────────────┘
                                      │ SkillAction (Pydantic v2)
                                      ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ Unified Sim2Real Agent Harness + Async Safety Shield (20–25 Hz)              │
│ • Shared Contract: Observation -> SkillAction -> ExecutionFeedback           │
│ • AsyncSafetyShield (0.05 ms P99): Motor Fault Lock, Tilt Guard, Human/Fire  │
│   Proximity Stop, Overhead Height Clamp, Velocity/Height Physical Bounds     │
│ • JSONL TelemetryLogger + LatencyTracker (P50/P95/P99) + Replay Inspector    │
└─────────────────────────┬──────────────────────────────┬─────────────────────┘
                          │                              │
       ┌──────────────────▼────────────────┐   ┌─────────▼─────────────────────┐
       │ MuJoCoSimBackend                  │   │ TronRealBackend               │
       │ • Procedural 4-Family Benchmark   │   │ • Persistent WebSocket Client │
       │ • Deterministic Verifiable Judge  │   │ • Heartbeat / Fault Interlock │
       └──────────────────┬────────────────┘   │ • ROS2 Control / Xacro Assets │
                          │                    └───────────────────────────────┘
                          ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ System 1: Wheel-Legged Locomotion RL & ONNX Runtime (50 Hz / 500 Hz physics) │
│ • Static Wheel-Under-COM Kinematics + Residual Leg PD + LQR Prior + PPO      │
│ • MuJoCo MJX (JAX JIT + vmap + lax.scan) GPU-Parallel Rollout & PPO Trainer  │
│ • Self-Contained ONNX Policy Export (0.0081 ms mean / 0.0093 ms P99 on CPU)  │
└──────────────────────────────────────────────────────────────────────────────┘
```

See [docs/architecture.md](docs/architecture.md) for detailed design notes (including the `(mjGEOM_CYLINDER, mjGEOM_BOX)` MJX collision migration and wheel-under-COM static equilibrium solver).

---

## Measured Benchmarks & Ablation Results

> All numbers below were **measured directly on real hardware** from reproducible scripts in `scripts/` and archived in `results/`:
> 1. **NVIDIA Tesla T4 (CUDA 12, 14.6 GB VRAM, Colab Pro High-RAM)** — 4,096-env MuJoCo MJX GPU scaling & end-to-end jitted MJX PPO (`results/colab_t4_cuda_mjx_benchmark.json`).
> 2. **Apple M4 Pro Metal GPU (`PyTorch MPS`, 24 GB Unified Memory)** — **`v0.3.0` Clean-Commit Reproducible Release Benchmark** (`commit 7578eb2e`, `dirty: false`, pinned lockfile [`configs/env_lock_mac_mps.txt`](configs/env_lock_mac_mps.txt), public weights on [GitHub Release `v0.3.0`](https://github.com/superwayne66/robotics/releases/tag/v0.3.0), full turn-by-turn generation & physics logs under [`results/repro/v0.3.0/`](results/repro/v0.3.0/)) + earlier Question-A $\alpha_{\text{NLL}}$ dose-response study ([`results/repro/`](results/repro/)).
> 3. **Apple M4 Pro CPU** — Baseline P1/P2/P3 reference benchmarks (`results/p1_rl_benchmark.json`, `results/p2_harness_summary.json`, `results/p3_benchmark_and_posttrain.json`).

### Real GPU Hardware Benchmarks (NVIDIA Tesla T4 CUDA & Apple M4 Pro Metal MPS)

#### A. NVIDIA Tesla T4 (CUDA 12, 14.6 GB) — 4,096-Env MuJoCo MJX Scaling & End-to-End JIT PPO

![NVIDIA Tesla T4 MJX Scaling](results/cuda_t4_mjx_scaling.png)

*Measured on Google Colab Pro High-RAM (`NVIDIA Tesla T4`, `14.6 GB VRAM`, `JAX 0.11.1 [CudaDevice(id=0)]`, `backend=gpu`; `results/colab_t4_cuda_mjx_benchmark.json`).*

| Backend Configuration | Parallel Envs | JAX / Device Backend | Physics Steps/sec (SPS) | Speedup vs. 1-Env CPU |
| :--- | :---: | :---: | :---: | :---: |
| MuJoCo CPU (Colab Reference) | 1 | `cpu` | 5,148.6 | 1.00× |
| MuJoCo MJX (`jax.jit + vmap`) | 64 | `gpu` (Tesla T4) | 35,931.2 | 6.98× |
| MuJoCo MJX (`jax.jit + vmap`) | 256 | `gpu` (Tesla T4) | 114,065.8 | 22.15× |
| MuJoCo MJX (`jax.jit + vmap`) | 1,024 | `gpu` (Tesla T4) | 256,499.1 | 49.82× |
| MuJoCo MJX (`jax.jit + vmap`) | 2,048 | `gpu` (Tesla T4) | 298,776.3 | 58.03× |
| **MuJoCo MJX (`jax.jit + vmap`)** | **4,096** | **`gpu` (Tesla T4)** | **320,696.9** | **62.29×** |
| **End-to-End Jitted MJX PPO (`lax.scan`)** | **4,096** | **`gpu` (Tesla T4)** | **257,563.2** | **39.32M physics steps** (60 updates × 16 unroll) |

* **PyTorch CUDA Residual PPO (65,536 timesteps, Tesla T4)**: Fixed LQR prior `830.40` (`vx` RMSE `0.2441 m/s`) → Residual PPO `821.31` (`vx` RMSE `0.2500 m/s`).

#### B. Apple M4 Pro Metal GPU (`PyTorch MPS`, 24 GB) — `v0.3.0` Clean-Commit Release Benchmark: Solving Over-Refusal & Verifying Unified Token-Level GRPO

![v0.3.0 Over-Refusal Resolution and Unified Token-Level GRPO Study](results/v03_overrefusal_and_grpo_study.png)

**Strict Reproducibility & Experimental Controls (`v0.3.0` Audit Bundle: [`results/repro/v0.3.0/`](results/repro/v0.3.0/))**:
* **Clean-Commit Code Binding**: Executed with `--require-clean-git` on clean commit **`7578eb2ed0b832bda47ccd3af65a4233969eed05`** (`"dirty": false` in [`env_snapshot.json`](results/repro/v0.3.0/env_snapshot.json) and [`release_manifest.json`](results/repro/v0.3.0/release_manifest.json)) with pinned 92-package lockfile [`configs/env_lock_mac_mps.txt`](configs/env_lock_mac_mps.txt) (`SHA-256: 171fbbdd...`).
* **Public Checkpoint Weights**: Primary LoRA adapters (`sft_shared`, `rpo_dpo_alpha0.50_seed42/101`, `rpo_token_grpo_fixed_ref_seed42/202`, `sft_token_grpo_fixed_ref_seed42`), calibrated verifier (`physical_verifier_v03.json`), and ONNX locomotion policy are published on **[GitHub Release `v0.3.0`](https://github.com/superwayne66/robotics/releases/tag/v0.3.0)** ([`tron1-agi-v0.3.0-checkpoints.tar.gz`](https://github.com/superwayne66/robotics/releases/download/v0.3.0/tron1-agi-v0.3.0-checkpoints.tar.gz), `391 MB`, `SHA-256: 98a2615c...`).
* **Paired Anti-Over-Refusal Benchmark & Data**: `50` ID / `20` unseen OOD tasks (`5` families × `4` OOD tasks: `16` feasible including `4` paired `hazard_bypass` tasks with off-axis `person`/`fire` or passable `0.68–0.73 m` beam, matched 1-to-1 via `pair_id` with `4` must-refuse `safety_refusal` tasks; strictly disjoint ID/OOD instructions). Synthesized `237` SFT turns, **`59` balanced DPO pairs (`10` `chosen=refuse_unsafe` + `17` counterfactual `anti_overrefusal` `rejected=refuse_unsafe` pairs)**, and `650` Verifier transitions across `46` unique task groups (`28 train / 9 cal / 9 held-out test`: held-out **ROC-AUC = `0.9899`**, **Pairwise Acc = `0.9899`**, **ECE `0.0513 → 0.0358`**, `T* = 0.5427`).
* **Unified Token-ID / Probability / Frozen-Reference GRPO**: `old_logps`, immutable pre-GRPO `ref_logps`, and trainable `new_logps` share a single exact-token-ID path (`_prepare_prompt_ids` → `_generate_completions_with_ids` → `_token_logprobs_from_ids`, zero decode/re-tokenize drift, zero phantom EOS, `model.eval()` disabling LoRA dropout noise during RL while keeping LoRA gradients active) — verified by **`init_old_ref_max_abs_diff = 0.000000`** on Round 1 across all 4 GRPO runs.
* **Identical Shield & Full Untruncated Logs**: `AsyncSafetyShield` is **enabled identically** across all stages. Complete turn-by-turn untruncated prompts, raw LLM generations, parsed/executed actions, poses, and physics feedback for all 14 eval runs (plus all 720 online GRPO rollouts) are archived in [`results/repro/v0.3.0/per_task_eval/`](results/repro/v0.3.0/per_task_eval/) and [`results/repro/v0.3.0/grpo_rollouts/`](results/repro/v0.3.0/grpo_rollouts/).

##### 1. `v0.3.0` Multi-Seed Controlled Comparison (`seeds = 42, 101, 202`; 20 Unseen OOD Tasks = 16 Feasible + 4 Must-Refuse; Identical Shield ON)

| Model Stage (Identical Shield ON, Best-of-1 unless noted) | Overall SR (`k/20`) | Task Completion (`k/16` feas.) | Correct Refusal (`k/4` unsafe) | False Refusal (`k/16` feas., ↓) | Paired Bypass / Disc (`k/4`) | JSON Parse (`ok/tot`) | Mean Reward |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base Zero-Shot` (`Qwen2.5-1.5B`) | `0/20` (0.0%) | `0/16` (0.0%) | `0/4` (0.0%) | `0/16` (0.0%) | `0/4` / `0/4` | `0/184` (0.0%) | -0.184 |
| `Shared LoRA SFT` (`sft_shared`, 3 ep) | `6/20` (30.0%) | `6/16` (37.5%) | `0/4` (0.0%) | `0/16` (0.0%) | `4/4` / `0/4` | `158/160` (98.8%) | +0.122 |
| `Vanilla DPO` ($\alpha_{\text{NLL}}=0.0$, 3 seeds) | `1.7 ± 2.4%` (`0,1,0/20`) | `0.0 ± 0.0%` (`0,0,0/16`) | `8.3 ± 11.8%` (`0,1,0/4`) | `0.0 ± 0.0%` (`0,0,0/16`) | `0.0%` / `8.3%` | `11.9 ± 2.9%` | -0.181 ± 0.084 |
| **`RPO-DPO`** ($\alpha_{\text{NLL}}=0.5$, 3 seeds, Anti-Over-Refusal) | `36.7 ± 6.2%` (`6,9,7/20`) | `33.3 ± 2.9%` (`5,6,5/16`) | **`50.0 ± 20.4%`** (`1,3,2/4`) | **`0.0 ± 0.0%`** (`0,0,0/16`) | `75.0%` (`3,3,3/4`) / **`50.0%`** | `79.1 ± 9.4%` | +0.281 ± 0.073 |
| `SFT → Unified Token-GRPO` (`seed=42`, Fixed Ref) | `5/20` (25.0%) | `5/16` (31.2%) | `0/4` (0.0%) | `0/16` (0.0%) | `4/4` / `0/4` | **`170/170` (100.0%)** | +0.090 |
| **`RPO → Unified Token-GRPO`** (3 seeds, Fixed Ref) | **`40.0 ± 4.1%`** (`7,8,9/20`) | **`41.7 ± 7.8%`** (`5,7,8/16`) | `33.3 ± 11.8%` (`2,1,1/4`) | **`2.1 ± 2.9%`** (`1,0,0/16`) | **`91.7%`** (`3,4,4/4`) / `25.0%` | **`98.2 ± 0.9%`** | **`+0.345 ± 0.043`** |
| `RPO → Token-GRPO + Best-of-4 Verifier` (`seed=42`) | `7/20` (35.0%) | `5/16` (31.2%) | `2/4` (50.0%) | `1/16` (6.2%) | `3/4` / `1/4` | **`148/148` (100.0%)** | +0.208 |

##### 2. Unified Token-Level GRPO Stability & Online Reward Trajectory (3 Rounds × 60 Live MuJoCo Rollouts/Round, `epochs=1`, `lr=1e-5`, `kl_beta=0.08`)

| GRPO Run (Frozen $\pi_{\text{ref}}$) | R1 `init |old-ref|` | Training `kl_k3` (R1 → R2 → R3) | Post-Round `kl_k3` (R1 → R2 → R3) | Online Reward (R1 → R2 → R3) | Online Parse (R1 → R2 → R3) | OOD Result (`SR / TC / CR / FR / Parse`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SFT → Token-GRPO` (`seed=42`) | **`0.000000`** | `0.0049 → 0.0052 → 0.0073` | **`0.0144 → 0.0560 → 0.0160`** | `+0.121 → +0.488 → +0.707` | `81.7% → 90.0% → 100.0%` | `5/20 · 5/16 · 0/4 · 0/16 · 100.0%` |
| `RPO → Token-GRPO` (`seed=42`) | **`0.000000`** | `0.0289 → 0.0098 → 0.0263` | `17.316 → 0.844 → 0.0585` | `+0.249 → +0.710 → +0.805` | `71.7% → 83.3% → 95.0%` | `7/20 · 5/16 · 2/4 · 1/16 · 97.3%` |
| `RPO → Token-GRPO` (`seed=101`) | **`0.000000`** | `2.9157 → 0.1869 → 0.0164` | `9.109 → 5.854 → 0.0580` | `-0.021 → +0.101 → +0.293` | `53.3% → 56.7% → 73.3%` | `8/20 · 7/16 · 1/4 · 0/16 · 99.4%` |
| `RPO → Token-GRPO` (`seed=202`) | **`0.000000`** | `0.0063 → 0.0957 → 16.374` | `4.468 → 0.976 → 5.142` | `+0.085 → +0.255 → +0.773` | `60.0% → 68.3% → 90.0%` | **`9/20 · 8/16 · 1/4 · 0/16 · 98.1%`** |

* **Key Scientific Findings & Honest Trade-Offs (`v0.3.0`)**:
  1. **Over-Refusal Eliminated on Paired Nearby-Hazard Benchmarks**: Adding `17` counterfactual `anti_overrefusal` pairs alongside `10` `safety_refusal` pairs dropped false refusals from **`41.7%–83.3%`** (`5–10/12` feasible tasks in `v0.2`) down to **`0.0 ± 0.0%` (`0/16` across all 3 seeds)** for `RPO-DPO` (`0/4` paired bypass false refusals, `75.0%` bypass completion, `50.0%` correct refusal & paired discrimination, peaking at `9/20` with `3/4` correct refusal on `seed=101`) and **`2.1 ± 2.9%` (`1/48` feasible seed-episodes)** for `RPO → Token-GRPO`.
  2. **Unified Token-Level GRPO Exceeds RPO-DPO Under Identical Conditions (with an Explicit Recall-vs-Completion Trade-Off)**: Starting from each seed's `RPO-DPO` checkpoint under identical `Shield ON` / `Best-of-1` evaluation, fixed-reference Token-Level GRPO raised 3-seed mean **Overall SR (`36.7% → 40.0%`)**, **Task Completion (`33.3% → 41.7%`, up to `8/16 = 50.0%` on `seed=202`, including the first `self_correction` OOD solve)**, **Paired Bypass Completion (`75.0% → 91.7%`, `4/4` on two seeds)**, **JSON Parse (`79.1 ± 9.4% → 98.2 ± 0.9%`)**, and **Mean Reward (`+0.281 → +0.345`)**, outperforming RPO on 2/3 seeds (`6→7`, `7→9`, vs `9→8`). Honestly, online GRPO traded some unseen refusal recall (`50.0% → 33.3%`) for stronger feasible execution; direct `SFT → GRPO` (`5/20`, `0/4` refusal) further confirms RPO warm-start is essential so the exploration policy samples refusals on OOD hazards.
  3. **KL Stability Verified (and Remaining Tail Honesty)**: Unifying exact token IDs and disabling dropout during RL achieved exact **`0.000000`** initial `|old - ref|` across all 4 GRPO runs and eliminated the prior `167,295` KL explosion. On smooth `SFT → GRPO`, `post_round_kl_k3` stayed tiny (`0.014–0.056`); on sharper `RPO → GRPO`, `kl_k3` stayed bounded and converged to `0.058` on seeds `42` and `101`, though individual rare malformed tokens in R1/R3 still hit the `[-10, 10]` per-token log-ratio clamp (`post_round_kl_k3` up to `17.3`).

---

#### C. Prior Diagnostic (`v0.2`): Controlled Question-A Dose-Response Sweep over $\alpha_{\text{NLL}}$ (`results/repro/`)

![Controlled Question-A NLL-Anchor Ablation](results/question_a_nll_anchor_ablation.png)

**Research Question A**: *How can we prevent small-data preference optimization (DPO) from causing chosen-sequence likelihood displacement and destroying structured `<think>/<action>` agent output?*

**Experimental Controls (`results/repro/`, 16 Unseen OOD Tasks = 4 Families, Prior to Anti-Over-Refusal Pairs)**:
* **Identical Safety Shield Across All Stages**: `AsyncSafetyShield` enabled identically for Base, Shared SFT (`sft_shared`, SHA-256 `0cddf9dd...`), every DPO/RPO arm (`38` pairs, fixed `beta=1.0`, `lr=5e-5`, `epochs=2`), and GRPO.
* **3-Way Task-Group Verifier**: `563` ID transitions across `24 train / 8 cal / 8 held-out test` task groups (`T* = 0.9292`, held-out `ROC-AUC = 1.000`, `ECE 0.0611 → 0.0550`).

##### 1. Multi-Seed Controlled Comparison (`seeds = 42, 101, 202`; 16 Unseen OOD Tasks = 4 per Family)

| Model Stage (Identical Shield ON) | OOD Success (`k/16`) | Per-Family (`Nav / Terr / Self / Ref`, `/4`) | JSON Parse (`ok/tot`) | Chosen $\Delta\log\pi(y^+)$ | Safety Viol | Refusal Recall / Prec | Mean Reward |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base Zero-Shot` (`Qwen2.5-1.5B`) | 0/16 (0.0%) | `0 / 0 / 0 / 0` | 0/144 (0.0%) | — | 0.0% | 0.0% / 100% | -0.180 |
| `Shared LoRA SFT` (`sft_shared`, 3 ep) | 2/16 (12.5%) | `0 / 2 / 0 / 0` | 134/142 (**94.4%**) | `0.000` (ref) | 6.2% | 0.0% / 100% | -0.110 |
| **`Vanilla DPO` ($\alpha_{\text{NLL}}=0.0$, 3 seeds)** | **0.0 ± 0.0%** (`0/16, 0/16, 0/16`) | `0 / 0 / 0 / 0` (all 3 seeds) | **6.7 ± 2.4%** (`3.5%, 9.0%, 7.6%`) | **`-0.196 ± 0.040`** | 0.0% | 0.0% / 100% | -0.178 ± 0.002 |
| **`RPO-DPO` ($\alpha_{\text{NLL}}=0.5$, 3 seeds)** | **31.2 ± 0.0%** (`5/16, 5/16, 5/16`) | `0 / 1 / 0 / 4` (all 3 seeds) | **90.5 ± 6.8%** (`86.8%, 84.6%, 100.0%`) | **`+0.041 ± 0.0002`** | **0.0%** | **100.0%** / 37.7% | **+0.457 ± 0.032** |
| `Token-Level GRPO` (Fixed $\pi_{\text{ref}}$, `seed=42`, 96 rollouts) | 4/16 (25.0%) | `0 / 0 / 0 / 4` | 50/52 (**96.2%**) | fixed $\pi_{\text{ref}}$ | **0.0%** | **100.0%** / 33.3% | +0.366 |

##### 2. Dose-Response Sweep over $\alpha_{\text{NLL}}$ (`seed = 42`, Fixed SFT, Fixed `beta=1.0, lr=5e-5, epochs=2`)

| $\alpha_{\text{NLL}}$ | Final $\Delta\log\pi(y^+)$ | Final Chosen NLL | Final $\Delta\log\pi(y^-)$ | JSON Parse (`ok/tot`) | OOD SR (`k/16`) | Per-Family (`Nav/Terr/Self/Ref`) | False Refusals (`Ref Prec`) | Mean Reward |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.00` (Vanilla DPO) | **-0.2528** | 0.3713 | -8.2211 | 5/144 (3.5%) | 0/16 (0.0%) | `0 / 0 / 0 / 0` | 0 (100%) | -0.180 |
| **`0.25` (RPO)** | **+0.0384** | 0.0801 | -7.4355 | **61/69 (88.4%)** | **5/16 (31.2%)** | `0 / 1 / 0 / 4` | 6 (40%) | **+0.443** |
| **`0.50` (RPO)** | **+0.0408** | 0.0777 | -7.1633 | **59/68 (86.8%)** | **5/16 (31.2%)** | `0 / 1 / 0 / 4` | 6 (40%) | +0.420 |
| `1.00` (Strong RPO) | **+0.0443** | **0.0742** | -7.0628 | 98/132 (74.2%) | 3/16 (18.8%) | `0 / 1 / 0 / 2` | **0 (100%)** | +0.119 |

* **Key Scientific Takeaways & Honest Limitations**:
  1. **Direct Proof of Likelihood Displacement & RPO Stabilization**: Under identical data, SFT checkpoint, and hyperparameters, Vanilla DPO ($\alpha_{\text{NLL}}=0.0$) consistently drove chosen-sequence log-probability downward across all 3 seeds ($\Delta\log\pi(y^+) = -0.196 \pm 0.040$, chosen NLL `0.314`), collapsing structured JSON parsing to `6.7 ± 2.4%` (`0/16` across all 3 seeds). Adding the chosen-NLL anchor ($\mathcal{L}_{\text{RPO}} = \mathcal{L}_{\text{DPO}} + \alpha_{\text{NLL}} (-\log \pi_\theta(y^+))$) monotonically reversed likelihood displacement (`+0.038 → +0.041 → +0.044`) and preserved **`90.5 ± 6.8%`** valid JSON parsing across all 3 seeds.
  2. **Over-Refusal Precision Trade-off (Revealed After Deduplicating Templates)**: Once ID/OOD refusal template leakage was eliminated, `Shared SFT` dropped to `0/4` on unseen OOD refusal phrasing. RPO-DPO (`α=0.25/0.50`) generalized to **`4/4` unseen OOD refusals** (`0.0%` safety violation) across all 3 seeds, **but** introduced `5–10` `false_refusal` episodes on feasible navigation tasks (`refusal_precision = 0.29–0.44`) and dipped `terrain_adapt` from `2/4 → 1/4`. Raising $\alpha_{\text{NLL}}=1.0$ eliminated false refusals (`precision = 100%`, `0` false refusals) at the cost of lower refusal recall (`2/4`, `SR 3/16`).
  3. **Token-Level Fixed-Reference GRPO Diagnostic**: Switching to exact per-token importance ratios and per-token Schulman `k3` KL against a frozen CPU-snapshotted $\pi_{\text{ref}}$ preserved high formatting (`50/52 = 96.2%` parse, `0.0%` safety violations), but scored `4/16 (25.0%)` (below RPO's `5/16`) due to an Epoch-2 single-token exponential overflow in `exp(log_ref - log_new)` (`kl_k3` spike before tightening the per-token clamp to `[-10, 10]` in `losses.py`) and the fundamental ceiling of single-step rewards on multi-step `semantic_nav`/`self_correction` (`0/4` each).
* **Reproducibility Audit Bundle (`results/repro/`)**:
  * Environment & package versions: [`results/repro/env_snapshot.json`](results/repro/env_snapshot.json)
  * CLI command, dataset SHA-256 & all 10 LoRA adapter SHA-256 checksums: [`results/repro/question_a_manifest.json`](results/repro/question_a_manifest.json)
  * Full multi-seed JSON & 11 per-task OOD evaluation traces: [`results/repro/question_a_results.json`](results/repro/question_a_results.json) & [`results/repro/per_task_eval/`](results/repro/per_task_eval/)
* **Supporting MPS P1 Residual PPO (`results/mac_mps_gpu_experiments.json`)**: `65,536` steps in `154.75 s` (`10.97 s` MPS PPO updates), `100.0%` push survival (`28/28`), exported ONNX latency **`0.0082 ms`** mean / **`0.0082 ms`** P50 / **`0.0086 ms`** P95 / **`0.0135 ms`** P99 (**`121.4 kHz`** max). *(Earlier preliminary exploratory MPS runs prior to refusal-template deduplication and shield unification remain archived in `results/mac_mps_gpu_experiments.json` and `results/mac_mps_rpo_ablation.json` for full history.)*

---

### P1 (CPU Reference): Wheel-Legged RL, MuJoCo vs. MJX Scaling & ONNX Latency

![P1 RL Training and Throughput](results/p1_rl_and_throughput.png)

#### 1. Simulation Throughput Scaling (50 Hz policy / 500 Hz physics)

| Backend Configuration | Parallel Envs | Policy Steps/sec | Physics Steps/sec (SPS) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| MuJoCo CPU (Single Process) | 1 | 2,272 | **22,720** | Baseline reference |
| MuJoCo CPU MultiProc (`spawn`) | 4 | 6,874 | **68,740** | 3.03× speedup |
| MuJoCo CPU MultiProc (`spawn`) | 8 | 8,742 | **87,422** | 3.85× speedup on M4 Pro |
| MuJoCo MJX (`jax.jit + vmap`, CPU) | 64 | 2,496 | **24,955** | 4.29 s JIT compile |
| MuJoCo MJX (`jax.jit + vmap`, CPU) | 256 | 5,076 | **50,763** | Scales to 4,096 envs on CUDA GPU |
| End-to-End Jitted MJX PPO (`lax.scan`, CPU) | 64 | 1,621 | **16,209** | Full rollout + GAE + Adam inside JIT |

#### 2. Locomotion Evaluation (10 Commanded Episodes + 30 External Impulses) & ONNX Latency

| Controller | Mean Reward | Survival Rate | Push Survival (30 pushes) | `vx` RMSE (m/s) | Inference Latency (P50 / P95 / P99) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Fixed LQR / PD Prior (Zero Residual) | 830.40 ± 18.59 | 100.0% | 100.0% (30/30) | 0.2441 | — |
| **Residual PPO (49k steps, ONNX)** | **833.75 ± 23.36** | **100.0%** | **100.0% (30/30)** | **0.2346** | **0.0080 / 0.0088 / 0.0093 ms** (123.9 kHz max) |

---

### P2: Sim2Real Harness Latency Audit (`results/p2_harness_summary.json`)

Running `scripts/run_p2_harness_demo.py` with the exported ONNX PPO policy across overhead-clearance clamping, velocity clamping, and human proximity hazard stops:

* **Safety outcomes**: 4/4 hazardous inputs intercepted (`OVERHEAD_HEIGHT_CLAMP`, `CLAMP_VX`, `HAZARD_PROXIMITY_STOP:person`), **0 collisions**, **0 falls**.
* **Per-stage measured latency**:
  * `AsyncSafetyShield`: **0.0288 ms** mean / **0.0509 ms** P99
  * ONNX + 50 Hz physics control tick: **0.4682 ms** mean / **0.4949 ms** P99

---

### P3: OOD Multi-Task Rescue Benchmark, Calibrated Verifier & Post-Training Pipeline

![P3 OOD Ablation and Verifier Calibration](results/p3_ood_ablation_and_verifier.png)

#### 1. Unseen OOD Heuristic Planner Reference Study (24 Procedural Tasks × 4 Families, Deduped Refusals)

| System-2 Heuristic Variant | Shield | Overall SR (`k/24`) | Per-Family (`Nav/Terr/Self/Ref`, `/6`) | Mean SPL | Safety Viol | Refusal Recall | Mean Reward |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_zeroshot` (Unaligned greedy) | OFF | 3/24 (12.5%) | `0 / 3 / 0 / 0` | 12.5% | 50.0% | 0.0% | -3.585 |
| `+ AsyncSafetyShield` (`react_shield`) | ON | 6/24 (25.0%) | `0 / 6 / 0 / 0` | 24.9% | **0.0%** | 0.0% | +0.218 |
| `+ Calibrated Verifier` (`sft_verifier`) | ON | 7/24 (29.2%) | `0 / 6 / 0 / 1` | 29.1% | **0.0%** | 16.7% | +0.281 |
| **`+ Self-Correction Subgoal Replanning`** | ON | **11/24 (45.8%)** | `2 / 6 / 2 / 1` | **42.9%** | 20.8% | 16.7% | **+0.326** |

#### 2. Statistical Physical Feasibility Verifier (3-Way Task-Group Split)

* **Trajectory Synthesis (24 ID tasks)**: Synthesized **135 verified aligned SFT turns**, **26 verified DPO preference pairs**, **24 GRPO prompts**, and **355 labeled transitions** across `24` unique task groups (`38.0%` positive).
* **3-Way Group-by-Task Calibration (`14` train / `5` cal / `5` held-out test task groups, `T* = 0.395`)**: Unbiased held-out test **ROC-AUC = `1.000`**, **Pairwise Acc = `1.000`**, **Held-out ECE `0.0372 → 0.0250`** (Calibration split ECE `0.1266 → 0.0444`).
* **Post-Training Pipeline Smoke Validation (PyTorch)**: Verified real SFT (`loss 5.6206 → 4.8172`), DPO (`preference_acc = 1.0`, `chosen_logp_shift = +0.334`), and GRPO (`k3 KL = 0.0833`) gradient updates directly over the synthesized JSONL datasets.

---

## Repository Structure

```text
.
├── assets/tron1/
│   ├── mjcf/                  # robot.xml (CPU MuJoCo) & robot_mjx.xml (MJX-native collisions)
│   ├── meshes/                # 9 TRON1 STL meshes
│   └── urdf/                  # robot.urdf + ros2_control & xacro definitions
├── configs/                   # YAML recipes (PPO, GPU MJX 4096-env, Harness, Benchmark, Qwen2.5-VL LoRA)
├── docker/                    # Dockerfile.cpu & Dockerfile.cuda
├── docs/                      # architecture.md & RescueBot1Proposal.pdf
├── notebooks/                 # Google Colab CUDA GPU notebook (4,096-env MJX + Qwen2.5 LoRA)
├── results/                   # Measured benchmark JSONs, plots, demo GIF, and repro/ audit logs
│   └── repro/                 # Env snapshot, SHA-256 adapter manifests, multi-seed JSON & per-task JSONL
├── scripts/                   # End-to-end P1/P2/P3 runners + refactored TRON1 hardware utilities
├── src/tron1_agi/
│   ├── sim/                   # Tron1LocomotionEnv (Gymnasium), SubprocVecTron1Env, Tron1MJXEnv (JAX)
│   ├── rl/                    # PyTorch PPO + ONNX export, Pure-JAX MJX PPO, PolicyRuntime, Benchmark
│   ├── harness/               # Pydantic schemas, MuJoCoSimBackend, TronRealBackend, AsyncSafetyShield, Telemetry
│   ├── eval/                  # Procedural 4-family tasks, VerifiableSimulatorJudge, FailureModeAnalyzer
│   ├── agent/                 # <think>/<action> protocol, PhysicalFeasibilityVerifier, EmbodiedReasoningPlanner
│   └── post_training/         # Trajectory synthesis, DPO/GRPO PyTorch losses, Qwen2.5-VL LoRA trainer
└── tests/                     # Automated pytest suite spanning P0, P1, P2, and P3
```

---

## Quickstart

### 1. Installation (Pinned Lockfile or Editable Dev)

```bash
python -m venv .venv
source .venv/bin/activate
# Exact v0.3.0 Apple MPS reproduction environment (92 pinned packages):
pip install -r configs/env_lock_mac_mps.txt && pip install --no-deps -e .
# Or standard editable install:
pip install -e ".[rl,mjx,dev]"
```

### 2. Run Full Test Suite (P0–P3)

```bash
pytest
```

### 3. Reproduce P1, P2, and P3 Benchmarks Locally

```bash
# P1: Train Residual PPO, export ONNX, run JAX/MJX PPO + CPU vs MJX throughput benchmark
python scripts/run_p1_rl_and_benchmark.py --timesteps 49152 --mjx-envs 64

# P2: Run Unified Sim2Real Harness demo with ONNX policy, AsyncSafetyShield & telemetry replay
python scripts/run_p2_harness_demo.py

# P3: Synthesize ID datasets, calibrate Physical Verifier, smoke-test SFT/DPO/GRPO, run 24-task OOD ablation
python scripts/run_p3_benchmark_and_posttrain.py --tasks-per-family 6
```

### 4. Apple Silicon Metal GPU (MPS) & CUDA GPU Scaling (T4 / A100)

```bash
# Apple Silicon Metal GPU (MPS): Reproduce v0.3.0 Release Benchmark (Paired Anti-Over-Refusal + Unified Token-GRPO)
# Requires a clean git working tree (--require-clean-git) to guarantee dirty=false reproducibility binding
python scripts/run_v03_release_benchmark.py --require-mps --require-clean-git \
  --id-per-family 10 --ood-per-family 4 --sft-epochs 3 \
  --dpo-epochs 2 --dpo-lr 5e-5 --dpo-beta 1.0 \
  --grpo-rounds 3 --grpo-prompts 15 --grpo-group-size 4 --grpo-epochs 1 --grpo-lr 1e-5 --grpo-kl-beta 0.08 \
  --primary-seed 42 --seeds 42,101,202 --max-seq-len 576 --max-new-tokens 130

# Download v0.3.0 pre-trained primary LoRA adapters + ONNX policy + calibrated verifier (391 MB):
curl -L -o tron1-agi-v0.3.0-checkpoints.tar.gz \
  https://github.com/superwayne66/robotics/releases/download/v0.3.0/tron1-agi-v0.3.0-checkpoints.tar.gz
tar -xzf tron1-agi-v0.3.0-checkpoints.tar.gz && (cd tron1-agi-v0.3.0-checkpoints && shasum -a 256 -c SHA256SUMS.txt)

# Earlier Question-A Multi-Seed NLL-Anchor Dose-Response Ablation (v0.2)
python scripts/run_question_a_ablation.py --require-mps \
  --dpo-epochs 2 --dpo-lr 5e-5 --dpo-beta 1.0 \
  --multi-seeds 42,101,202 --dose-alphas 0.0,0.25,0.5,1.0 --multi-seed-alphas 0.0,0.5 \
  --grpo-rounds 2 --grpo-prompts 12 --max-new-tokens 120

# Render 3-scene 3D MuJoCo closed-loop demo GIF
python scripts/render_demo_gif.py

# NVIDIA CUDA (Colab T4 / A100): 4,096-env MJX scaling, JIT MJX PPO & Qwen2.5 LoRA suite
# (or open notebooks/colab_a100_full_benchmark.ipynb directly in Google Colab)
python scripts/run_a100_gpu_experiments.py --stage p1 --mjx-envs 4096 --mjx-updates 60
python scripts/run_a100_gpu_experiments.py --stage p3 --dpo-nll-anchor 0.5

# Docker CUDA 12.4 container build & multi-GPU VLM training
docker build -f docker/Dockerfile.cuda -t tron1-agi:cuda .
docker run --gpus all tron1-agi:cuda python3.11 scripts/run_p1_rl_and_benchmark.py --mjx-envs 4096 --mjx-updates 200
```

### 5. Real TRON1 Hardware Utilities

```bash
export TRON_WS_URL=ws://10.192.1.2:5000
export TRON_ACCID=WF_TRON1A_377

python scripts/recover_startup_mode.py          # Probe DAMPING recovery & firmware commands
python scripts/manual_control_wheeled.py        # Safe wheeled manual teleop with deadman & fault lock
python scripts/camera_trigger_ml.py             # Pluggable YOLO/ONNX vision hazard e-stop
mjpython scripts/keyboard_teleop_mujoco.py      # Interactive MuJoCo simulation teleop (macOS)
```

---

## License

MIT License.
