"""Simulator-driven trajectory synthesis and SFT/DPO/GRPO post-training modules."""

from tron1_agi.post_training.losses import (
    compute_dpo_loss,
    compute_grpo_advantages,
    compute_grpo_loss,
)
from tron1_agi.post_training.synthesis import SimulatorTrajectorySynthesizer, run_episode

__all__ = [
    "SimulatorTrajectorySynthesizer",
    "compute_dpo_loss",
    "compute_grpo_advantages",
    "compute_grpo_loss",
    "run_episode",
]
