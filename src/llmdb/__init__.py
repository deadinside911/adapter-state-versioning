"""llmdb: MVCC for LLM parametric memory via Adapter-Stack Versioning (ASV).

A frozen base model plus an ordered stack of LoRA adapters. Snapshot ``k`` is
the base model with adapters ``1..k`` applied. Readers pin a snapshot; writers
append new adapters on top; rollback skips adapters.
"""

from llmdb.registry import AdapterRecord, AdapterRegistry, ConflictError, Snapshot

__all__ = ["AdapterRecord", "AdapterRegistry", "ConflictError", "Snapshot"]
__version__ = "0.1.0"
