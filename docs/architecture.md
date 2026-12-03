# System Architecture — TRON1 Embodied AGI Stack

## 1. Design Philosophy: Algorithm–System Co-Design

Modern embodied AGI systems fail most frequently at the **boundaries** between high-level reasoning, perception/safety, and low-level physical control. This repository unifies all four layers of the stack into a single reproducible codebase designed around LimX **TRON1** (an 8-DoF wheel-legged biped):

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  System 2: Multimodal Reasoning & Post-Training (1–2 Hz)                   │
│  • Protocol: <think>spatial + physical constraints</think><action>JSON     │
│  • Best-of-N Physical Feasibility Verifier (Hard Negative + Temp Scaling)  │
│  • Post-Training: Simulator Trajectory Synthesis -> SFT -> DPO -> GRPO     │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │ SkillAction (Pydantic v2 Schema)
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  Unified Sim2Real Agent Harness + Async Safety Shield (20–25 Hz)           │
│  • Identical Observation / Action / ExecutionFeedback across Sim & Real    │
│  • AsyncSafetyShield (<0.5 ms): Fault Lock, Tilt Guard, Human/Fire Stop,   │
│    Overhead Clearance Clamp, Velocity/Height Bounds                        │
│  • TelemetryLogger (JSONL) + LatencyTracker (P50/P95/P99) + Replay Audit   │
└──────────────────────────┬──────────────────────────┬──────────────────────┘
                           │                          │
        ┌──────────────────▼───────────────┐   ┌──────▼──────────────────────┐
        │ MuJoCoSimBackend                 │   │ TronRealBackend             │
        │ • Procedural Rescue Benchmark    │   │ • Persistent WebSocket      │
        │ • Deterministic Verifiable Judge │   │ • Heartbeat / Fault Latch   │
        └──────────────────┬───────────────┘   │ • ROS2 / Firmware Probing   │
                           │                   └─────────────────────────────┘
                           ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  System 1: Wheel-Legged Locomotion RL & Deployment (50 Hz / 500 Hz phys)   │
│  • Residual Leg PD + Wheeled Inverted-Pendulum LQR Prior + PPO Residual    │
│  • MuJoCo MJX (JAX JIT + vmap + lax.scan) GPU-Parallel Simulation          │
│  • Self-Contained ONNX Export (Observation Normalization Baked In)         │
└────────────────────────────────────────────────────────────────────────────┘
```

## 2. MJX Physics & Collision Engineering (`robot.xml` → `robot_mjx.xml`)

Standard MuJoCo CPU accepts arbitrary `(cylinder, box)` and `(cylinder, cylinder)` collision pairs, whereas **MuJoCo MJX** restricts broadphase/narrowphase contacts to GPU-friendly primitives. Migrating TRON1 to MJX required:

1. **Primitive conversion**: Converting leg collision cylinders to `capsule` geoms and wheel cylinders (`r = 0.127 m`) to `sphere` geoms while preserving exact link masses, inertia tensors, joint axes, and torque limits (`±80 N·m` legs, `±40 N·m` wheels).
2. **Bitmask contact isolation**: Assigning `contype="1" conaffinity="2"` to the ground plane and `contype="2" conaffinity="1"` to robot links, removing redundant internal collision checks to maximize GPU steps/second.
3. **Solver tuning**: Configuring `solver="Newton" iterations="4" ls_iterations="4"` with `timestep="0.002"` and `eulerdamp="disable"`.
4. **Static Wheel-Under-COM Equilibrium**: Solving forward kinematics for exact wheel-COM longitudinal alignment (`hip_L = +0.25 rad`, `knee_L = +0.60 rad`, mirrored right leg, `base_z = 0.795 m`), aligning `wheel_x = -0.0011 m` with `subtree_com_x = -0.0011 m`.

## 3. Sim2Real Decoupling & Control Rate Separation

* **500 Hz Physics / Hardware Loop**: Low-level motor torque / PD stability.
* **50 Hz System-1 Policy Loop**: ONNX Runtime locomotion policy (`< 1 ms` P99 latency) tracking `[vx, wz, target_height]` and absorbing external velocity impulses.
* **25 Hz Async Safety Shield**: Independent deterministic safety monitor enforcing hardware motor fault locks, tilt recovery, human/fire proximity emergency stop, and overhead height clamping regardless of System-2 latency.
* **1–2 Hz System-2 Reasoning Loop**: Multimodal planner emitting structured `<think>...</think><action>...</action>` skills verified by a calibrated physical feasibility model before dispatch.

## 4. Verifiable Simulator Post-Training Loop

Rather than training on open-loop text annotations, every rollout executes inside `MuJoCoSimBackend` and is scored by `VerifiableSimulatorJudge`:

1. **ID Trajectory Synthesis & Rejection Sampling**: Collect verified positive trajectories (including disturbance recovery and safety refusal) and mine **Hard Negatives** from unaligned rollouts (`sft_trajectories.jsonl`, `dpo_preference_pairs.jsonl`, `grpo_prompts.jsonl`).
2. **Calibrated Physical Feasibility Verifier**: Trained with 2-stage Hard Negative Mining + post-hoc **Temperature Scaling** (optimizing validation NLL), measured by ROC-AUC, Pairwise Preference Accuracy, Brier Score, and ECE.
3. **SFT → DPO → GRPO**: Supports LoRA post-training of `Qwen2.5-VL-3B/7B-Instruct` with group-relative advantage normalization and Schulman unbiased `k3` KL regularization against the SFT reference policy.
4. **OOD Ablation & Failure Mode Taxonomy**: Evaluates on unseen layouts across 4 task families and automatically categorizes failures (`physical_hallucination`, `safety_violation`, `balance_or_recovery_failure`, `false_refusal`, `spatial_detour_failure`).
