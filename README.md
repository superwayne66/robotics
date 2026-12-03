# TRON1 Embodied AGI Stack

**Algorithm–System Co-Design for Wheel-Legged Robotics: MuJoCo/MJX Parallel RL, Unified Sim2Real Agent Harness, and Verifiable Multimodal Reasoning Post-Training**

[![CI](https://github.com/superwayne66/robotics/actions/workflows/ci.yml/badge.svg)](https://github.com/superwayne66/robotics/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![MuJoCo](https://img.shields.io/badge/MuJoCo-3.5%20%2B%20MJX%20(JAX)-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-PPO%20%7C%20DPO%20%7C%20GRPO-red)
![ONNX](https://img.shields.io/badge/ONNX%20Runtime-0.009ms%20P99-green)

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

> All numbers below were **measured directly on Apple M4 Pro (24 GB, CPU backend)** from reproducible scripts in `scripts/` and archived in `results/`. CUDA multi-thousand-env MJX and Qwen2.5-VL-3B/7B LoRA GPU configs are provided separately under `configs/` and `docker/Dockerfile.cuda`.

### P1: Wheel-Legged RL, MuJoCo vs. MJX Scaling & ONNX Latency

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

### 4. GPU Cluster Scaling (CUDA 12.4 — A100 / RTX 4090)

```bash
# Build CUDA container with JAX[cuda12] + MJX + Transformers/PEFT/TRL
docker build -f docker/Dockerfile.cuda -t tron1-agi:cuda .

# Scale MJX PPO to 4,096 parallel environments
docker run --gpus all tron1-agi:cuda python3.11 scripts/run_p1_rl_and_benchmark.py --mjx-envs 4096 --mjx-updates 200

# Run Qwen2.5-VL-3B/7B LoRA Post-Training (SFT -> DPO -> Verifiable GRPO)
python -m tron1_agi.post_training.train_vlm --config configs/post_training_qwen25vl.yaml --stage sft
python -m tron1_agi.post_training.train_vlm --config configs/post_training_qwen25vl.yaml --stage dpo
python -m tron1_agi.post_training.train_vlm --config configs/post_training_qwen25vl.yaml --stage grpo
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
