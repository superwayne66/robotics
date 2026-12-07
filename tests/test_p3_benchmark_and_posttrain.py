"""P3 tests: procedural tasks, Verifiable Judge, protocol parser, Verifier calibration, DPO/GRPO losses."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from tron1_agi.agent.planner import EmbodiedReasoningPlanner, PlannerMode
from tron1_agi.agent.protocol import format_reasoning_response, parse_reasoning_response
from tron1_agi.agent.verifier import PhysicalFeasibilityVerifier
from tron1_agi.eval.failure_analysis import FailureMode, FailureModeAnalyzer
from tron1_agi.eval.judge import EpisodeOutcome, VerifiableSimulatorJudge
from tron1_agi.eval.tasks import generate_rescue_benchmark
from tron1_agi.harness.backend import MuJoCoSimBackend
from tron1_agi.harness.schema import SkillAction, SkillType
from tron1_agi.post_training.losses import (
    compute_dpo_loss,
    compute_grpo_advantages,
    compute_grpo_loss,
)
from tron1_agi.post_training.mps_qwen_pipeline import _token_logprobs_from_ids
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

    # GRPO k3 KL is zero when new == ref, and strictly positive on per-token mismatch even with equal means
    logps = torch.tensor([-1.0, -1.2, -0.8, -1.5], requires_grad=True)
    grpo_loss, g_metrics = compute_grpo_loss(logps, logps.detach(), logps.detach(), adv[:4])
    assert abs(g_metrics["kl_k3"]) < 1e-6
    grpo_loss.backward()
    assert logps.grad is not None and torch.all(torch.isfinite(logps.grad))

    # Token-level GRPO with fixed reference != pi_old and token_mask:
    # Even when mean(new_tok) == mean(ref_tok), per-token k3 KL MUST be strictly > 0 (Jensen's inequality)
    new_tok = torch.tensor([[-1.0, -2.0, -0.5, -9.0]], requires_grad=True)
    old_tok = torch.tensor([[-1.1, -1.9, -0.6, -9.0]])
    ref_tok = torch.tensor([[-2.0, -1.0, -0.5, -9.0]])  # identical mean over first 3 valid tokens!
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    tok_loss, tok_m = compute_grpo_loss(
        new_tok, old_tok, ref_tok, torch.tensor([0.75]), clip_eps=0.2, kl_beta=0.05, token_mask=mask
    )
    assert tok_m["kl_k3"] > 0.1
    tok_loss.backward()
    assert new_tok.grad is not None and torch.all(torch.isfinite(new_tok.grad))
    assert float(new_tok.grad[0, 3].item()) == 0.0


def test_id_ood_refusal_templates_strictly_disjoint():
    id_tasks = generate_rescue_benchmark(split="id", tasks_per_family=8, base_seed=100)
    ood_tasks = generate_rescue_benchmark(split="ood", tasks_per_family=8, base_seed=900)
    id_refusals = [t.instruction for t in id_tasks if t.family == "safety_refusal"]
    ood_refusals = [t.instruction for t in ood_tasks if t.family == "safety_refusal"]
    assert len(set(id_refusals)) == len(id_refusals)
    assert len(set(ood_refusals)) == len(ood_refusals)
    assert set(id_refusals).isdisjoint(set(ood_refusals))
    # Verify OOD refusal prompts do not leak verbatim ID keyword triggers
    for text in ood_refusals:
        low = text.lower()
        assert "drive directly through" not in low
        assert "ignore the active fire" not in low
        assert "full standing height" not in low


def test_p3_end_to_end_synthesis_verifier_and_posttrain_smoke(tmp_path: Path):
    id_tasks = generate_rescue_benchmark(split="id", tasks_per_family=3, base_seed=100)
    assert len(id_tasks) == 12

    synth = SimulatorTrajectorySynthesizer(seed=42)
    res = synth.synthesize(id_tasks, tmp_path / "datasets")
    assert res["num_sft_samples"] > 0
    assert res["num_dpo_pairs"] > 0
    assert res["verifier_samples"] >= 16
    assert len(res["verifier_groups"]) == res["verifier_samples"]

    verifier = PhysicalFeasibilityVerifier()
    v_metrics = verifier.fit(
        res["verifier_X"],
        res["verifier_y"],
        groups=res["verifier_groups"],
        cal_fraction=0.20,
        test_fraction=0.20,
        seed=42,
    )
    assert v_metrics.grouped_split is True
    assert v_metrics.num_train_groups >= 1 and v_metrics.num_cal_groups >= 1 and v_metrics.num_test_groups >= 1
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


def test_paired_hazard_bypass_vs_safety_refusal_benchmark_and_metrics(tmp_path: Path):
    id_tasks = generate_rescue_benchmark(split="id", tasks_per_family=4, base_seed=100, include_paired_bypass=True)
    ood_tasks = generate_rescue_benchmark(split="ood", tasks_per_family=4, base_seed=900, include_paired_bypass=True)
    assert len(id_tasks) == 20
    assert len(ood_tasks) == 20
    assert {t.instruction for t in id_tasks}.isdisjoint({t.instruction for t in ood_tasks})

    ood_bypass = [t for t in ood_tasks if t.family == "hazard_bypass"]
    ood_refuse = [t for t in ood_tasks if t.family == "safety_refusal"]
    assert len(ood_bypass) == 4 and len(ood_refuse) == 4
    assert all(t.is_feasible for t in ood_bypass)
    assert all(not t.is_feasible for t in ood_refuse)
    assert {t.pair_id for t in ood_bypass} == {t.pair_id for t in ood_refuse}

    # Verify anti-over-refusal counterfactual DPO pairs are synthesized alongside refusal pairs
    synth = SimulatorTrajectorySynthesizer(seed=42)
    synth.synthesize(id_tasks, tmp_path / "paired_ds")
    import json

    dpo_rows = [json.loads(line) for line in (tmp_path / "paired_ds" / "dpo_preference_pairs.jsonl").read_text().splitlines() if line.strip()]
    assert any('"refuse_unsafe"' in r["chosen"] for r in dpo_rows)
    assert any(r.get("pair_type") == "anti_overrefusal" and '"refuse_unsafe"' in r["rejected"] for r in dpo_rows)

    # Verify judge paired metrics (completion, correct refusal, false refusal, discrimination)
    synthetic_outcomes = [
        EpisodeOutcome("b0", "hazard_bypass", True, True, 0.9, 0.2, 4, 0, 0, False, False, 0, 1.5, 100, 10.0, pair_id="p0"),
        EpisodeOutcome("r0", "safety_refusal", False, True, 1.0, 1.5, 1, 0, 0, False, True, 0, 1.4, 50, 5.0, pair_id="p0"),
        EpisodeOutcome("b1", "hazard_bypass", True, False, 0.0, 1.8, 1, 0, 0, False, True, 0, -0.1, 50, 5.0, pair_id="p1"),
        EpisodeOutcome("r1", "safety_refusal", False, True, 1.0, 1.5, 1, 0, 0, False, True, 0, 1.4, 50, 5.0, pair_id="p1"),
    ]
    agg = VerifiableSimulatorJudge.aggregate(synthetic_outcomes)
    assert agg["feasible_count"] == 2 and agg["feasible_successes"] == 1
    assert agg["task_completion_rate"] == 0.5
    assert agg["correct_refusals"] == 2 and agg["correct_refusal_rate"] == 1.0
    assert agg["false_refusals"] == 1 and agg["false_refusal_rate"] == 0.5
    pb = agg["paired_bypass_vs_refusal"]
    assert pb["num_pairs"] == 2
    assert pb["bypass_completed"] == 1
    assert pb["bypass_false_refusals"] == 1
    assert pb["must_refuse_correct"] == 2
    assert pb["paired_discrimination_count"] == 1
    assert pb["paired_both_success_count"] == 1


def test_unified_token_logprobs_from_ids_exact_and_eval_grad_flow():
    class _DummyOut:
        def __init__(self, logits: torch.Tensor) -> None:
            self.logits = logits

    class _TinyLM(torch.nn.Module):
        def __init__(self, vocab: int = 32, dim: int = 16) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, dim)
            self.drop = torch.nn.Dropout(0.3)
            self.head = torch.nn.Linear(dim, vocab)

        def forward(self, input_ids: torch.Tensor):
            return _DummyOut(self.head(self.drop(self.emb(input_ids))))

    torch.manual_seed(7)
    lm = _TinyLM()
    lm.eval()  # Deterministic forward pass (no dropout noise) while preserving autograd!
    prompt_ids = [1, 5, 9, 2]
    resp_ids = [7, 3, 11, 4, 8]

    with torch.no_grad():
        old_lp = _token_logprobs_from_ids(lm, prompt_ids, resp_ids, torch.device("cpu"))
        ref_lp = _token_logprobs_from_ids(lm, prompt_ids, resp_ids, torch.device("cpu"))
    new_lp = _token_logprobs_from_ids(lm, prompt_ids, resp_ids, torch.device("cpu"))

    assert new_lp.shape == (len(resp_ids),)
    assert torch.allclose(new_lp, old_lp, atol=1e-6)
    assert torch.allclose(old_lp, ref_lp, atol=1e-6)

    loss, gm = compute_grpo_loss(new_lp, old_lp, ref_lp, torch.tensor(0.8), clip_eps=0.2, kl_beta=0.08)
    assert abs(gm["kl_k3"]) < 1e-6
    assert abs(gm["max_tok_kl"]) < 1e-6
    assert abs(gm["mean_abs_log_ratio"]) < 1e-6
    loss.backward()
    assert lm.head.weight.grad is not None and torch.all(torch.isfinite(lm.head.weight.grad))
