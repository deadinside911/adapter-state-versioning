"""
Train one knowledge update as a small LoRA adapter on top of the frozen base.

"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from llmdb.config import Settings
from llmdb.config import settings as default_settings


@dataclass
class KnowledgeUpdate:
    """A unit of new information. ``texts`` are plain training strings
    (e.g. facts, Q/A pairs rendered as text)."""

    name: str
    texts: list[str]


@dataclass
class TrainResult:
    adapter_dir: Path
    seconds: float
    steps: int
    final_loss: float


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_adapter(
    update: KnowledgeUpdate,
    out_dir: str | Path,
    cfg: Settings = default_settings,
    epochs: int = 3,
    lr: float = 2e-4,
    max_len: int = 256,
) -> TrainResult:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = pick_device()
    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model, torch_dtype=torch.float32
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=list(cfg.lora_target_modules),
            task_type="CAUSAL_LM",
        ),
    ).to(device)
    model.train()

    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
    start, steps, loss_val = time.perf_counter(), 0, float("nan")
    for _ in range(epochs):
        for text in update.texts:
            batch = tok(
                text, return_tensors="pt", truncation=True, max_length=max_len
            ).to(device)
            loss = model(**batch, labels=batch["input_ids"]).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            steps, loss_val = steps + 1, loss.item()

    out = Path(out_dir)
    model.save_pretrained(out)
    return TrainResult(out, time.perf_counter() - start, steps, loss_val)
