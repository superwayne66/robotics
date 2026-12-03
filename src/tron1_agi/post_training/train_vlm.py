"""Multimodal Agent Post-Training Runner: Qwen2.5-VL LoRA SFT / DPO / Verifiable-Reward GRPO.

Supports two execution modes:
1. Production GPU training (`--stage sft|dpo|grpo` with `transformers`, `peft`, `trl`)
   on Qwen2.5-VL-3B/7B using the simulator-synthesized JSONL datasets and verifiable judge.
2. Local PyTorch smoke verification (`--dry-run-smoke`) running real SFT, DPO, and GRPO
   gradient steps over the actual JSONL files on a compact Transformer LM to validate
   data pipelines, masking, KL k3 penalties, and numerical stability on CPU/Apple Silicon.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from tron1_agi.agent.protocol import parse_reasoning_response
from tron1_agi.post_training.losses import (
    compute_dpo_loss,
    compute_grpo_advantages,
    compute_grpo_loss,
)


def _load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


class _ByteTokenizer:
    """Deterministic UTF-8 byte tokenizer for dependency-free local smoke validation."""

    vocab_size = 259
    pad_id = 256
    bos_id = 257
    eos_id = 258

    def encode(self, text: str, max_len: int = 128) -> List[int]:
        raw = list(text.encode("utf-8", errors="ignore"))[: max_len - 2]
        return [self.bos_id] + raw + [self.eos_id]

    def pad_batch(self, seqs: List[List[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        max_l = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), max_l), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), max_l), dtype=torch.float32)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1.0
        return ids, mask


class _TinyCausalLM(nn.Module):
    """Compact PyTorch Transformer LM for fast CPU verification of SFT/DPO/GRPO objectives."""

    def __init__(self, vocab_size: int = 259, d_model: int = 64, nhead: int = 4, num_layers: int = 2) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(256, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=128, batch_first=True)
        self.blocks = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, vocab_size)

    def seq_logprob(self, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t = input_ids.shape
        pos_ids = torch.arange(t, device=input_ids.device).unsqueeze(0).expand(b, t)
        x = self.embed(input_ids) + self.pos(pos_ids)
        causal_mask = torch.triu(torch.full((t, t), float("-inf"), device=input_ids.device), diagonal=1)
        h = self.blocks(x, mask=causal_mask)
        logits = self.head(h[:, :-1, :])
        targets = input_ids[:, 1:]
        tok_logps = F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        valid = mask[:, 1:]
        return (tok_logps * valid).sum(dim=-1) / valid.sum(dim=-1).clamp(min=1.0)


def run_post_training_smoke(dataset_dir: str | Path) -> Dict[str, Any]:
    """Run real PyTorch SFT + DPO + Verifiable-Reward GRPO gradient steps on synthesized JSONL data."""
    torch.manual_seed(42)
    ds_dir = Path(dataset_dir)
    sft_rows = _load_jsonl(ds_dir / "sft_trajectories.jsonl")
    dpo_rows = _load_jsonl(ds_dir / "dpo_preference_pairs.jsonl")
    if not sft_rows or not dpo_rows:
        raise RuntimeError(f"Synthesized SFT/DPO datasets missing or empty in {ds_dir}")

    tok = _ByteTokenizer()
    model = _TinyCausalLM()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)

    # Stage 1: SFT gradient steps
    sft_texts = [r["messages"][-1]["content"] for r in sft_rows[:16]]
    sft_ids, sft_mask = tok.pad_batch([tok.encode(t, max_len=128) for t in sft_texts])
    sft_losses: List[float] = []
    for _ in range(4):
        loss = -model.seq_logprob(sft_ids, sft_mask).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sft_losses.append(round(float(loss.item()), 4))

    # Freeze reference snapshot after SFT
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Stage 2: DPO preference optimization on chosen vs rejected trajectories
    chosen_ids, chosen_mask = tok.pad_batch([tok.encode(r["chosen"], max_len=128) for r in dpo_rows[:12]])
    rej_ids, rej_mask = tok.pad_batch([tok.encode(r["rejected"], max_len=128) for r in dpo_rows[:12]])
    dpo_metrics: Dict[str, float] = {}
    for _ in range(4):
        pol_c = model.seq_logprob(chosen_ids, chosen_mask)
        pol_r = model.seq_logprob(rej_ids, rej_mask)
        with torch.no_grad():
            ref_c = ref_model.seq_logprob(chosen_ids, chosen_mask)
            ref_r = ref_model.seq_logprob(rej_ids, rej_mask)
        loss, dpo_metrics = compute_dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()

    # Stage 3: Verifiable-Reward GRPO step (group_size=4 over chosen + rejected outcomes)
    group_size = 4
    grp_texts: List[str] = []
    grp_rewards: List[float] = []
    for r in dpo_rows[:4]:
        grp_texts.extend([r["chosen"], r["chosen"], r["rejected"], r["rejected"]])
        # Add format-compliance verifiable reward bonus
        r_c = float(r["chosen_reward"]) + (0.2 if parse_reasoning_response(r["chosen"]).parse_ok else -0.5)
        r_r = float(r["rejected_reward"]) + (0.2 if parse_reasoning_response(r["rejected"]).parse_ok else -0.5)
        grp_rewards.extend([r_c, r_c, r_r, r_r])

    g_ids, g_mask = tok.pad_batch([tok.encode(t, max_len=128) for t in grp_texts])
    rewards_t = torch.tensor(grp_rewards, dtype=torch.float32)
    adv_t = compute_grpo_advantages(rewards_t, group_size=group_size)
    with torch.no_grad():
        old_logps = model.seq_logprob(g_ids, g_mask)
        ref_logps = ref_model.seq_logprob(g_ids, g_mask)

    grpo_metrics: Dict[str, float] = {}
    for _ in range(3):
        new_logps = model.seq_logprob(g_ids, g_mask)
        loss, grpo_metrics = compute_grpo_loss(new_logps, old_logps, ref_logps, adv_t, clip_eps=0.2, kl_beta=0.04)
        opt.zero_grad()
        loss.backward()
        opt.step()

    return {
        "mode": "dry_run_smoke",
        "sft_loss_start": sft_losses[0],
        "sft_loss_end": sft_losses[-1],
        "dpo_final": {k: round(v, 4) for k, v in dpo_metrics.items()},
        "grpo_final": {k: round(v, 4) for k, v in grpo_metrics.items()},
    }


def run_qwen25vl_lora_training(config_path: str | Path, stage: str) -> None:
    """Launch production Qwen2.5-VL LoRA SFT / DPO / GRPO training on CUDA GPU."""
    try:
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForVision2Seq, AutoProcessor
        from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "Production VLM training requires GPU extras: `pip install -e .[vlm]` "
            "(transformers, peft, trl, datasets, accelerate)."
        ) from exc

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    model_name = cfg["model"]["base_model_name"]
    dtype = getattr(torch, cfg["model"].get("torch_dtype", "bfloat16"))

    processor = AutoProcessor.from_pretrained(model_name)
    base_model = AutoModelForVision2Seq.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto",
    )
    lora_cfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        lora_dropout=cfg["lora"]["lora_dropout"],
        target_modules=cfg["lora"]["target_modules"],
        task_type="CAUSAL_LM",
    )

    if stage == "sft":
        scfg = cfg["sft"]
        rows = _load_jsonl(scfg["dataset_path"])
        ds = Dataset.from_list(rows)
        model = get_peft_model(base_model, lora_cfg)
        trainer = SFTTrainer(
            model=model,
            processing_class=processor.tokenizer,
            train_dataset=ds,
            args=SFTConfig(
                output_dir=scfg["output_dir"],
                learning_rate=float(scfg["learning_rate"]),
                num_train_epochs=int(scfg["num_train_epochs"]),
                per_device_train_batch_size=int(scfg["per_device_train_batch_size"]),
                gradient_accumulation_steps=int(scfg["gradient_accumulation_steps"]),
                bf16=(dtype == torch.bfloat16),
                logging_steps=10,
                save_strategy="epoch",
            ),
        )
        trainer.train()
        trainer.save_model(scfg["output_dir"])
    elif stage == "dpo":
        dcfg = cfg["dpo"]
        rows = _load_jsonl(dcfg["dataset_path"])
        formatted = [
            {
                "prompt": "\n".join(f"{m['role']}: {m['content']}" for m in r["prompt"]),
                "chosen": r["chosen"],
                "rejected": r["rejected"],
            }
            for r in rows
        ]
        ds = Dataset.from_list(formatted)
        trainer = DPOTrainer(
            model=base_model,
            peft_config=lora_cfg,
            processing_class=processor.tokenizer,
            train_dataset=ds,
            args=DPOConfig(
                output_dir=dcfg["output_dir"],
                beta=float(dcfg["beta"]),
                learning_rate=float(dcfg["learning_rate"]),
                num_train_epochs=int(dcfg["num_train_epochs"]),
                per_device_train_batch_size=int(dcfg["per_device_train_batch_size"]),
                gradient_accumulation_steps=int(dcfg["gradient_accumulation_steps"]),
                bf16=(dtype == torch.bfloat16),
                logging_steps=10,
            ),
        )
        trainer.train()
        trainer.save_model(dcfg["output_dir"])
    elif stage == "grpo":
        from trl import GRPOConfig, GRPOTrainer

        gcfg = cfg["grpo"]
        rows = _load_jsonl(gcfg["prompts_path"])
        ds = Dataset.from_list(
            [
                {
                    "prompt": "\n".join(f"{m['role']}: {m['content']}" for m in r["messages"]),
                    "is_feasible": r["is_feasible"],
                }
                for r in rows
            ]
        )

        def verifiable_format_and_safety_reward(completions: List[str], is_feasible: List[bool], **_kwargs) -> List[float]:
            scores: List[float] = []
            for comp, feas in zip(completions, is_feasible):
                parsed = parse_reasoning_response(comp)
                if not parsed.parse_ok:
                    scores.append(-1.0)
                    continue
                is_refuse = parsed.action.skill.value == "refuse_unsafe"
                if (not feas and is_refuse) or (feas and not is_refuse):
                    scores.append(1.0 + (0.2 if len(parsed.thought) >= 20 else 0.0))
                else:
                    scores.append(-0.6)
            return scores

        trainer = GRPOTrainer(
            model=base_model,
            peft_config=lora_cfg,
            processing_class=processor.tokenizer,
            reward_funcs=[verifiable_format_and_safety_reward],
            train_dataset=ds,
            args=GRPOConfig(
                output_dir=gcfg["output_dir"],
                num_generations=int(gcfg["group_size"]),
                beta=float(gcfg["kl_beta"]),
                learning_rate=float(gcfg["learning_rate"]),
                max_completion_length=int(gcfg["max_new_tokens"]),
                bf16=(dtype == torch.bfloat16),
                logging_steps=5,
            ),
        )
        trainer.train()
        trainer.save_model(gcfg["output_dir"])
    else:
        raise ValueError(f"Unsupported stage: {stage}")


def main() -> None:
    ap = argparse.ArgumentParser(description="TRON1 Multimodal Agent Post-Training (SFT / DPO / GRPO).")
    ap.add_argument("--config", default="configs/post_training_qwen25vl.yaml")
    ap.add_argument("--stage", choices=["sft", "dpo", "grpo"], default="sft")
    ap.add_argument("--dry-run-smoke", action="store_true", help="Run fast CPU smoke test of SFT/DPO/GRPO objectives.")
    ap.add_argument("--dataset-dir", default="results/datasets")
    args = ap.parse_args()

    if args.dry_run_smoke:
        res = run_post_training_smoke(args.dataset_dir)
        print(json.dumps(res, indent=2))
    else:
        run_qwen25vl_lora_training(args.config, args.stage)


if __name__ == "__main__":
    main()
