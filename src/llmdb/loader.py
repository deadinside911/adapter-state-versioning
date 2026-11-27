"""Materialise a Snapshot as a runnable model: frozen base + adapters 1..k.

The base model is loaded once; each adapter is loaded under its own name and
the snapshot's adapters are activated together (their LoRA deltas are summed).

Requires the ``ml`` extra: ``uv sync --extra ml``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from llmdb.config import Settings
from llmdb.config import settings as default_settings
from llmdb.registry import AdapterRegistry, Snapshot

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


class SnapshotLoader:
    def __init__(self, registry: AdapterRegistry, cfg: Settings = default_settings):
        self.registry = registry
        self.cfg = cfg
        self._base: Any = None
        self._peft: Any = None
        self._loaded: set[str] = set()
        self.tokenizer: Any = None

    def _ensure_base(self) -> None:
        if self._base is not None:
            return

        from llmdb.training import pick_device

        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.base_model)
        self._base = AutoModelForCausalLM.from_pretrained(
            self.cfg.base_model, torch_dtype=torch.float32
        ).to(pick_device())
        self._base.eval()

    def activate(self, snap: Snapshot) -> Iterator[Any]:
        """Yield a model whose active adapters are exactly ``snap.adapters``.

        Not safe for concurrent use with different snapshots on the same
        loader; give each agent/thread its own loader or serialise calls.
        """
        self._ensure_base()
        if not snap.adapters:
            if self._peft is None:
                yield self._base
            else:
                with self._peft.disable_adapter():
                    yield self._peft
            return

        names = []
        for rec in snap.adapters:
            name = f"v{rec.version}"
            path = str(self.registry.resolve(rec))
            if self._peft is None:
                self._peft = PeftModel.from_pretrained(
                    self._base, path, adapter_name=name
                )
            elif name not in self._loaded:
                self._peft.load_adapter(path, adapter_name=name)
            self._loaded.add(name)
            names.append(name)

        # LoraModel.set_adapter accepts a list -> all listed adapters active at once.
        self._peft.base_model.set_adapter(names)
        self._peft.eval()
        yield self._peft
