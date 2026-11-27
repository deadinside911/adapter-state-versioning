"""agent.py
A minimal agent that pins a snapshot before it starts reasoning.

Every task runs against one consistent version of the model, even if writers
commit new adapters mid-task. Requires the ``ml`` extra for ``generate``.
"""

from __future__ import annotations

from dataclasses import dataclass

from llmdb.loader import SnapshotLoader
from llmdb.registry import AdapterRegistry, Snapshot


@dataclass
class AgentResult:
    agent: str
    pinned_version: int
    head_at_finish: int
    answer: str

    @property
    def stale(self) -> bool:
        """True if a writer committed while this agent was reasoning (read-write overlap)."""
        return self.head_at_finish > self.pinned_version


class Agent:
    def __init__(
        self, name: str, registry: AdapterRegistry, loader: SnapshotLoader | None = None
    ):
        self.name = name
        self.registry = registry
        self.loader = loader or SnapshotLoader(registry)

    def pin(self, version: int | None = None) -> Snapshot:
        return self.registry.snapshot(version)

    def run(
        self, prompt: str, version: int | None = None, max_new_tokens: int = 64
    ) -> AgentResult:
        snap = self.pin(version)  # fetch latest adapter stack *before* reasoning
        with self.loader.activate(snap) as model:
            tok = self.loader.tokenizer
            inputs = tok(prompt, return_tensors="pt").to(model.device)
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
            answer = tok.decode(
                out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )
        return AgentResult(self.name, snap.version, self.registry.head, answer)
