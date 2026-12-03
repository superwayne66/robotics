"""P3 tests: procedural tasks, Verifiable Judge, protocol parser, Verifier calibration, DPO/GRPO losses."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from tron1_agi.agent.planner import EmbodiedReasoningPlanner, PlannerMode
from tron1_agi.agent.protocol import format_reasoning_response, parse_reasoning_response
from tron1_agi.agent.verifier import PhysicalFeasibilityVerifier
from tron1_agi.eval.failure_analysis import FailureMode, FailureModeAnalyzer
from tron1_agi.eval.judge import VerifiableSimulatorJudge
from tron1_agi.eval.tasks import generate_rescue_benchmark
from tron1_agi.harness.backend import MuJoCoSimBackend
from tron1_agi.harness.schema import SkillAction, SkillType
from tron1_agi.post_training.losses import (
    compute_dpo_loss,
    compute_grpo_advantages,
    compute_grpo_loss,
)
from tron1_agi.post_training.synthesis import SimulatorTrajectorySynthesizer, run_episode
from tron1_agi.post_training.train_vlm import run_post_training_smoke


def test_reasoning_protocol_roundtrip_and_error_recovery():
    act = SkillAction(skill=SkillType.MOVE_VEL, vx=0.4, wz=-0.2, target_height=0.68, reason="avoid overhang")
    text = format_reasoning_response("Low beam ahead, lowering height to 0.68m.", act)
    parsed = parse_reasoning_response(text)
    assert parsed.parse_ok
    assert parsed.action.skill == SkillType.MOVE_VEL
    assert parsed.action.target_height == 0.68
    assert "Low beam" in parsed.thought

    bad = parse_reasoning_response("<think>broken</think><action>{not json}</action>")
    assert not bad.parse_ok
    assert bad.action.skill == SkillType.SAFE_STOP


def test_dpo_and_grpo_losses_exact_properties():
    # DPO loss decreases when chosen beats rejected over reference
    pol_c = torch.tensor([-1.0, -0.8], requires_grad=True)
    pol_r = torch.tensor([-2.5, -2.0], requires_grad=True)
    ref_c = torch.tensor([-1.5, -1.2])
    ref_r = torch.tensor([-1.5, -1.2])
    dpo_loss, metrics = compute_dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=0.1)
    assert dpo_loss.item() > 0.0
    assert metrics["preference_acc"] == 1.0
    assert "nll_anchor_loss" in metrics
    dpo_loss.backward()
    assert pol_c.grad is not None and torch.all(torch.isfinite(pol_c.grad))
    vanilla_grad_c = pol_c.grad.detach().clone()

    # RPO NLL-anchored DPO adds chosen-NLL penalty and pushes chosen logp upward more strongly
    pol_c_rpo = torch.tensor([-1.0, -0.8], requires_grad=True)
    pol_r_rpo = torch.tensor([-2.5, -2.0], requires_grad=True)
    rpo_loss, rpo_metrics = compute_dpo_loss(
        pol_c_rpo, pol_r_rpo, ref_c, ref_r, beta=0.1, nll_anchor_coef=0.5
    )
    expected_rpo = dpo_loss.detach().item() + 0.5 * rpo_metrics["nll_anchor_loss"]
    assert abs(rpo_loss.item() - expected_rpo) < 1e-5
    rpo_loss.backward()
    assert pol_c_rpo.grad is not None and torch.all(torch.isfinite(pol_c_rpo.grad))
    assert pol_r_rpo.grad is not None and torch.all(torch.isfinite(pol_r_rpo.grad))
    assert torch.all(pol_c_rpo.grad < vanilla_grad_c)

    # GRPO group-relative advantages have zero mean per group
    rewards = torch.tensor([1.0, 0.0, -1.0, 0.0, 2.0, 2.0, 0.0, 0.0])
    adv = compute_grpo_advantages(rewards, group_size=4)
    assert adv.shape == rewards.shape
    assert torch.allclose(adv[:4].mean(), torch.tensor(0.0), atol=1e-5)
    assert torch.allclose(adv[4:].mean(), torch.tensor(0.0), atol=1e-5)

    # GRPO k3 KL is zero when new == ref
    logps = torch.tensor([-1.0, -1.2, -0.8, -1.5], requires_grad=True)
    grpo_loss, g_metrics = compute_grpo_loss(logps, logps.detach(), logps.detach(), adv[:4])
    assert abs(g_metrics["kl_k3"]) < 1e-6
    grpo_loss.backward()
    assert logps.grad is not None and torch.all(torch.isfinite(logps.grad))


def test_p3_end_to_end_synthesis_verifier_and_posttrain_smoke(tmp_path: Path):
    id_tasks = generate_rescue_benchmark(split="id", tasks_per_family=2, base_seed=100)
    assert len(id_tasks) == 8

    synth = SimulatorTrajectorySynthesizer(seed=42)
    res = synth.synthesize(id_tasks, tmp_path / "datasets")
    assert res["num_sft_samples"] > 0
    assert res["num_dpo_pairs"] > 0
    assert res["verifier_samples"] >= 16

    verifier = PhysicalFeasibilityVerifier()
    v_metrics = verifier.fit(res["verifier_X"], res["verifier_y"], val_fraction=0.25, seed=42)
    assert 0.0 <= v_metrics.roc_auc <= 1.0
    assert 0.25 <= v_metrics.optimal_temperature <= 5.0
    saved = verifier.save(tmp_path / "verifier.json")
    reloaded = PhysicalFeasibilityVerifier.load(saved)
    assert reloaded.temperature == verifier.temperature

    smoke = run_post_training_smoke(tmp_path / "datasets")
    assert smoke["sft_loss_end"] <= smoke["sft_loss_start"]

    # Verify OOD evaluation and failure taxonomy on a small OOD sample
    ood_tasks = generate_rescue_benchmark(split="ood", tasks_per_family=1, base_seed=900)
    backend = MuJoCoSimBackend(seed=900)
    judge = VerifiableSimulatorJudge()
    planner = EmbodiedReasoningPlanner(mode=PlannerMode.POSTTRAINED_SELF_CORRECT, verifier=reloaded)
    outcomes = [run_episode(backend, t, planner, judge)[0] for t in ood_tasks]
    backend.close()
    tax = FailureModeAnalyzer.summarize_taxonomy(outcomes)
    assert tax["total_episodes"] == 4
    assert FailureMode.SUCCESS.value in tax["counts"]
