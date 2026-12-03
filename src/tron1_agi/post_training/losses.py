"""Verified PyTorch objectives for DPO and DeepSeek-style Verifiable-Reward GRPO."""

from __future__ import annotations

from typing import Dict, Tuple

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
    Reasoning Preference Optimization / RPO) prevents chosen-sequence likelihood
    displacement and structured-output format collapse on small preference datasets.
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
        acc = (logits > 0).float().mean().item()
    return loss, {
        "dpo_loss": float(loss.detach().item()),
        "dpo_pref_loss": float(dpo_term.detach().item()),
        "nll_anchor_loss": float(nll_anchor.detach().item()),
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

    Reshapes flat rewards `(B * G,)` into `(B, G)` and computes `(r - mean_g) / (std_g + eps)`.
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
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """GRPO clipped surrogate objective with unbiased k3 KL penalty to reference policy."""
    log_ratio = new_logps - old_logps
    ratio = torch.exp(torch.clamp(log_ratio, -20.0, 20.0))

    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    pg_loss = -torch.minimum(unclipped, clipped).mean()

    # Non-negative Schulman k3 KL estimator: exp(log_ref - log_new) - (log_ref - log_new) - 1
    log_ref_diff = torch.clamp(ref_logps - new_logps, -20.0, 20.0)
    kl_k3 = (torch.exp(log_ref_diff) - log_ref_diff - 1.0).mean()

    total_loss = pg_loss + kl_beta * kl_k3
    with torch.no_grad():
        clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean().item()
    return total_loss, {
        "grpo_loss": float(total_loss.detach().item()),
        "pg_loss": float(pg_loss.detach().item()),
        "kl_k3": float(kl_k3.detach().item()),
        "clip_frac": float(clip_frac),
    }
