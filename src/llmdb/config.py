"""Project-wide defaults. Override via environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    # Small open-weight model that runs on a laptop (CPU / Apple MPS / CUDA).
    base_model: str = field(
        default_factory=lambda: os.environ.get(
            "LLMDB_BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"
        )
    )

    # Where adapter weights and the version manifest live.
    store_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("LLMDB_STORE_DIR", "store"))
    )

    # LoRA hyperparameters for each knowledge update.
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")


settings = Settings()
