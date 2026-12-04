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
* **P3 — Procedural Rescue Benchmark, Calibrated Physical Verifier & Verifiable Post-Training**: 4-family procedural indoor rescue benchmark (ID & unseen OOD splits) with a deterministic physics `VerifiableSimulatorJudge`, Hard-Negative + Temperature-Scaled `PhysicalFeasibilityVerifier`, simulator-driven trajectory synthesis (`SFT` / `DPO` / `GRPO` JSONL), PyTorch DPO & Schulman `k3`-KL GRPO objectives, and automated Failure Mode Taxonomy analysis.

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
> 2. **Apple M4 Pro Metal GPU (`PyTorch MPS`, 24 GB Unified Memory)** — Real pretrained `Qwen/Qwen2.5-1.5B-Instruct` (`bfloat16`) LoRA SFT → Vanilla DPO vs. RPO NLL-Anchored DPO → 3-Round Iterative Online Verifiable GRPO → Test-Time Scaling (`Best-of-1/2/4`) closed-loop MuJoCo OOD benchmarks + MPS Residual PPO (`results/mac_mps_gpu_experiments.json`, `results/mac_mps_rpo_ablation.json`).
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

#### B. Apple M4 Pro Metal GPU (`PyTorch MPS`, 24 GB) — Real `Qwen/Qwen2.5-1.5B-Instruct` Post-Training Ablation: Vanilla DPO vs. RPO + Iterative Online GRPO + Test-Time Scaling

![Apple M4 Pro Qwen2.5-1.5B RPO & GRPO Ablation](results/mac_mps_rpo_ablation.png)

*Measured end-to-end on Apple M4 Pro Metal GPU (`torch.device("mps")`, `bfloat16`, PEFT LoRA `r=16, alpha=32`, `18.46M` trainable params = `1.20%` of `1.544B`; live closed-loop evaluation inside `MuJoCoSimBackend` over **16 unseen OOD rescue tasks**, 4 per family; Run 1 archived in `results/mac_mps_gpu_experiments.json`, Run 2 ablation in `results/mac_mps_rpo_ablation.json`).*

| Run | Real `Qwen2.5-1.5B-Instruct` Stage | JSON Parse Rate | OOD Success (SR) | Mean SPL | Safety Viol | Refusal Recall | Mean Verifiable Reward | MPS Throughput (Latency/Turn) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Run 1 | `qwen_base_zeroshot` (Pretrained Base) | 0.7% | 6.2% | 6.2% | 0.0% | 25.0% | -0.068 | 55.4 tok/s (2,423 ms) |
| Run 1 | `qwen_lora_sft` (Pre-fix 1-step obs shift, 3 ep) | 100.0% | 31.2% | 31.2% | 6.2% | 100.0% | +0.066 | 39.7 tok/s (2,707 ms) |
| Run 1 | `qwen_lora_sft_dpo` (**Vanilla DPO**, `nll_anchor=0.0`) | 30.6% | 0.0% | 0.0% | 0.0% | 0.0% | -0.153 | 35.1 tok/s (3,771 ms) |
| Run 2 | `qwen_lora_sft` (Aligned `pre_obs_t → action_t`, 3 ep) | **100.0%** | 37.5% | 37.5% | **0.0%** | 50.0% | +0.319 | 42.7 tok/s (2,573 ms) |
| Run 2 | `qwen_lora_sft_dpo` (**RPO-DPO**, `nll_anchor=0.5`, 2 ep) | **93.7%** | 31.2% | 30.1% | 6.2% | 50.0% | +0.151 | 44.6 tok/s (2,595 ms) |
| **Run 2** | **`qwen_lora_grpo` (3-Round Online GRPO, 144 rollouts)** | **98.2%** | **50.0%** | **48.9%** | **0.0%** | **100.0%** | **+0.582** | 48.1 tok/s (2,426 ms) |
| **Run 2** | **`qwen_grpo_plus_verifier` (Best-of-2 + Shield)** | **99.1%** | **50.0%** | **48.9%** | **0.0%** | **100.0%** | **+0.583** | 44.9 tok/s (5,154 ms) |
| Run 2 | `qwen_grpo_best_of_4` (Best-of-4 + Shield) | 98.2% | 43.8% | 43.8% | **0.0%** | **100.0%** | +0.383 | **77.5 tok/s** batched (6,188 ms) |

* **Closed-Loop Research Findings (Diagnosis → Fix → Controlled Ablation)**:
  1. **Data-Centric Observation Alignment Fix (`synthesis.py`)**: Inspecting Run 1 JSONL transcripts uncovered a 1-step observation shift (pairing post-action `obs_{t+1}` with `action_t`) plus unsuccessful teacher episodes in DPO pairs. Fixing strict `(pre_obs_t → action_t)` alignment and filtering DPO strictly to verified successful episodes immediately boosted `PhysicalFeasibilityVerifier` calibration (**ROC-AUC `0.9907 → 0.9986`**, **ECE cut 51.4%: `0.0613 → 0.0298`** at `T* = 0.3699`), lifted LoRA SFT OOD SR (`31.2% → 37.5%`, `terrain_adapt: 0% → 100%`), drove SFT safety violations `6.2% → 0.0%`, and increased verifiable reward nearly 5× (`+0.066 → +0.319`).
  2. **Vanilla DPO Format Collapse vs. RPO NLL-Anchored DPO**: Unregularized Vanilla DPO (`nll_anchor=0.0`, `beta=1.0`, `lr=5e-5`, 3 ep) pushed reward margin to `+7.63` and triggered textbook **chosen-sequence likelihood displacement**, collapsing JSON parse rate from `100.0% → 30.6%` and OOD SR to `0.0%` (archived in [Run 1 diagnostic plot](results/mac_mps_qwen_posttraining.png)). Adding our **RPO NLL-Anchor** (`--dpo-nll-anchor 0.5`, `beta=0.5`, `lr=2e-5`, 2 ep): $\mathcal{L}_{\text{RPO}} = \mathcal{L}_{\text{DPO}} + \alpha_{\text{NLL}} (-\log \pi_\theta(y_{\text{chosen}}))$ held chosen NLL tightly at `0.0969 → 0.0892` (margin `+0.69 → +2.43`, acc `94.7% → 100.0%`), preserving **`93.7%`** valid JSON (`+63.1 pts` vs. Vanilla DPO) and **`31.2%`** OOD SR (`+31.2 pts`).
  3. **3-Round Iterative Online Verifiable GRPO Decisively Surpasses SFT**: Running 3 fresh on-policy MuJoCo rollout rounds (`3 × 12 ID prompts × G=4 = 144` live physics rollouts, `kl_k3 ∈ [0.0028, 0.0468]`) lifted unseen OOD SR to **`50.0%`** (**`+12.5 pts`** over aligned SFT, **`+43.8 pts`** over Base), doubled `Refusal Recall` to **`100.0%`** (`4/4` unseen `safety_refusal` + `4/4` unseen `terrain_adapt`), eliminated `physical_hallucination` failures (`2 → 0`), cut collisions (`18.8% → 6.2%`), drove `SafetyViol` to **`0.0%`**, and nearly doubled verifiable reward (`+0.319 → +0.582`).
  4. **Test-Time Compute Scaling (`Best-of-1/2/4`) & Verifier Over-Optimization**: `Best-of-2` with the calibrated verifier hit peak quality (`SR 50.0%`, `Parse 99.1%`, `SafetyViol 0.0%`, `Reward +0.583`). Scaling to `Best-of-4` (`77.5 tok/s` batched) maintained `0.0%` safety violations but introduced 1 `false_refusal` (`refusal_precision: 1.0 → 0.8`, `SR: 50.0% → 43.8%`), empirically demonstrating **single-step safety-verifier Goodharting** and motivating multi-step Process Reward Models (PRMs).
* **Supporting MPS P1 Residual PPO (`results/mac_mps_gpu_experiments.json`)**: `65,536` steps in `154.75 s` (`10.97 s` MPS PPO updates), `100.0%` push survival (`28/28`), exported ONNX latency **`0.0082 ms`** mean / **`0.0082 ms`** P50 / **`0.0086 ms`** P95 / **`0.0135 ms`** P99 (**`121.4 kHz`** max).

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

#### 1. Unseen OOD Ablation Study (24 Procedural Tasks × 4 Families)

| System-2 Policy Variant | Overall SR | Mean SPL | Safety Violation | Collision Rate | Refusal Recall | Mean Verifiable Reward |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_zeroshot` (Unaligned greedy) | 12.5% | 12.5% | 50.0% | 87.5% | 0.0% | -3.543 |
| `+ AsyncSafetyShield` (`react_shield`) | 25.0% | 25.0% | **0.0%** | **0.0%** | 0.0% | +0.225 |
| `+ Calibrated Verifier` (`sft_verifier`) | 50.0% | 50.0% | **0.0%** | **0.0%** | **100.0%** | +0.665 |
| **`+ Self-Correction Subgoal Replanning`** | **83.3%** | **78.9%** | 8.3% | **0.0%** | **100.0%** | **+1.140** |

*Per-family OOD Success Rate (`base_zeroshot` → `posttrained_self_correct`)*:
* **Semantic Navigation**: `0.0% → 50.0%`
* **Terrain & Clearance Adaptation**: `50.0% → 100.0%`
* **Disturbance Self-Correction**: `0.0% → 83.3%`
* **Physical Hallucination & Safety Refusal**: `0.0% → 100.0%`

#### 2. Statistical Physical Feasibility Verifier & Failure Mode Iteration

* **Trajectory Synthesis (24 ID tasks)**: Synthesized **158 verified SFT turns**, **21 DPO preference pairs**, **24 GRPO prompts**, and **378 labeled transitions** (41.8% positive, 58.2% mined hard negatives).
* **Temperature Scaling Calibration (`T* = 0.25`)**: Validation **ROC-AUC = 1.000**, **Pairwise Preference Accuracy = 1.000**, **ECE reduced 90.4% (`0.0624 → 0.0060`)**, **Brier Score reduced (`0.0150 → 0.0004`)**.
* **Root-Cause Iteration Example**: Initial OOD failure taxonomy revealed `100%` of `sft_verifier` failures (`12/12`) were `spatial_detour_failure` (oscillating near cluttered obstacles). Adding safety-triggered subgoal invalidation + multi-obstacle clearance-checked tangent waypoints cut `spatial_detour_failure` from `12 → 2` (`+33.3 pts` overall SR), exposing the remaining `2` edge cases (`8.3%` lateral drift near tight human bubbles) for future dynamic velocity-obstacle constraints.
* **Post-Training Pipeline Smoke Validation (PyTorch)**: Verified real SFT (`loss 5.6258 → 4.8404`), DPO (`preference_acc = 1.0`, positive margin), and GRPO (`k3 KL = 0.0765`) gradient updates directly over the synthesized JSONL datasets.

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
├── results/                   # Measured benchmark JSONs, ONNX/Verifier checkpoints, and plots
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

### 1. Installation

```bash
python -m venv .venv
source .venv/bin/activate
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
# Apple Silicon Metal GPU (MPS): RPO-DPO + 3-Round Iterative Online GRPO + Best-of-N (1/2/4) Ablation
python scripts/run_mac_gpu_experiments.py --require-mps --skip-p1 --skip-base \
  --dpo-epochs 2 --dpo-lr 2e-5 --dpo-beta 0.5 --dpo-nll-anchor 0.5 \
  --grpo-rounds 3 --best-of-ns 1,2,4 --output-json mac_mps_rpo_ablation.json --output-plot mac_mps_rpo_ablation.png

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
