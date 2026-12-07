"""Verified PyTorch objectives for DPO/RPO and Token-Level Verifiable-Reward GRPO."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    nll_anchor_coef: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Direct Preference Optimization (Rafailov et al.) with optional RPO NLL anchor.

    Adding ``nll_anchor_coef * (-policy_chosen_logps).mean()`` (Pang et al., Iterative
    Reasoning Preference Optimization / RPO) anchors chosen-sequence likelihood to
    mitigate likelihood displacement (negative ``chosen_logp_shift``) and structured-output
    format collapse on small preference datasets.

    Note: ``policy_*_logps`` and ``ref_*_logps`` may be length-normalized mean log-probs
    (SimPO/RPO convention) or sequence sums, provided policy and ref use the exact same
    convention and ``beta`` is scaled accordingly.
    """
    chosen_logratios = policy_chosen_logps - ref_chosen_logps
    rejected_logratios = policy_rejected_logps - ref_rejected_logps
    logits = beta * (chosen_logratios - rejected_logratios)
    dpo_term = -F.logsigmoid(logits).mean()
    nll_anchor = (-policy_chosen_logps).mean()
    loss = dpo_term + nll_anchor_coef * nll_anchor if nll_anchor_coef > 0.0 else dpo_term

    with torch.no_grad():
        chosen_r = (beta * chosen_logratios).mean().item()
        rejected_r = (beta * rejected_logratios).mean().item()
        chosen_shift = chosen_logratios.mean().item()
        rejected_shift = rejected_logratios.mean().item()
        acc = (logits > 0).float().mean().item()
    return loss, {
        "dpo_loss": float(loss.detach().item()),
        "dpo_pref_loss": float(dpo_term.detach().item()),
        "nll_anchor_loss": float(nll_anchor.detach().item()),
        "chosen_logp_shift": float(chosen_shift),
        "rejected_logp_shift": float(rejected_shift),
        "chosen_reward": float(chosen_r),
        "rejected_reward": float(rejected_r),
        "reward_margin": float(chosen_r - rejected_r),
        "preference_acc": float(acc),
    }


def compute_grpo_advantages(
    rewards: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Group-Relative Policy Optimization (GRPO) advantage normalization without a critic.

    Reshapes flat rewards ``(B * G,)`` into ``(B, G)`` and computes ``(r - mean_g) / (std_g + eps)``.
    Zero-variance groups naturally produce zero advantages.
    """
    if rewards.numel() % group_size != 0:
        raise ValueError(f"rewards length ({rewards.numel()}) must be divisible by group_size ({group_size}).")
    grouped = rewards.view(-1, group_size)
    mean = grouped.mean(dim=-1, keepdim=True)
    std = grouped.std(dim=-1, unbiased=False, keepdim=True)
    adv = (grouped - mean) / (std + eps)
    return adv.reshape_as(rewards)


def compute_grpo_loss(
    new_logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
    token_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Token-level GRPO clipped surrogate objective with unbiased per-token k3 KL to fixed reference.

    Accepts per-token log-probabilities ``(T,)`` (single response) or ``(B, T)`` (batched responses
    with optional binary ``token_mask``), as well as legacy 1-D ``(B,)`` vectors.
    ``advantages`` may be scalar, ``(B,)``, ``(B, 1)``, or broadcastable to ``new_logps``.
    ``ref_logps`` MUST be computed from a fixed frozen reference policy ``pi_ref`` (not ``pi_old``).
    """
    if advantages.ndim == 1 and new_logps.ndim == 2 and advantages.shape[0] == new_logps.shape[0]:
        adv = advantages.unsqueeze(-1)
    else:
        adv = advantages

    log_ratio = new_logps - old_logps
    ratio = torch.exp(torch.clamp(log_ratio, -20.0, 20.0))

    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    pg_per_tok = -torch.minimum(unclipped, clipped)

    # Non-negative per-token Schulman k3 KL estimator:
    # D_KL(pi_new || pi_ref) ≈ exp(log_ref - log_new) - (log_ref - log_new) - 1
    # Clamp per-token log-diff to [-10, 10] to prevent single-token exp() overflow on outlier tokens.
    log_ref_diff = torch.clamp(ref_logps - new_logps, -10.0, 10.0)
    kl_per_tok = torch.exp(log_ref_diff) - log_ref_diff - 1.0

    if token_mask is not None:
        mask = token_mask.to(dtype=new_logps.dtype)
        denom = torch.clamp(mask.sum(), min=1.0)
        pg_loss = (pg_per_tok * mask).sum() / denom
        kl_k3 = (kl_per_tok * mask).sum() / denom
        with torch.no_grad():
            clip_frac = ((((ratio - 1.0).abs() > clip_eps).to(dtype=new_logps.dtype) * mask).sum() / denom).item()
            valid_kl = kl_per_tok[mask > 0.5]
            max_tok_kl = float(valid_kl.max().item()) if valid_kl.numel() > 0 else 0.0
            mean_abs_log_ratio = float((log_ratio.abs() * mask).sum().item() / denom.item())
    else:
        pg_loss = pg_per_tok.mean()
        kl_k3 = kl_per_tok.mean()
        with torch.no_grad():
            clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean().item()
            max_tok_kl = float(kl_per_tok.max().item()) if kl_per_tok.numel() > 0 else 0.0
            mean_abs_log_ratio = float(log_ratio.abs().mean().item())

    total_loss = pg_loss + kl_beta * kl_k3
    return total_loss, {
        "grpo_loss": float(total_loss.detach().item()),
        "pg_loss": float(pg_loss.detach().item()),
        "kl_k3": float(kl_k3.detach().item()),
        "max_tok_kl": float(max_tok_kl),
        "mean_abs_log_ratio": float(mean_abs_log_ratio),
        "clip_frac": float(clip_frac),
    }
