# MVCC in LLMs

## Applications

Multi-agent systems

## Plan

### For parametric memory using Adapter-Stack Versioning (ASV)

1. Keep a frozen base model.
2. Every knowledge update is trained as a small LoRA adapter
3. Adapters are kept as an ordered stack: v1, v2, v3, and so on.
4. A snapshot at version k is the base model + adapters 1-k. A reader pins a version and sees a consistent model while writers keep adding new adapters on top.
5. Rollback means dropping or skipping adapters.

and then benchmark it

1. How many writers are updating at once
2. How often readers and writers collide
3. The compute cost of training many adapters
4. How different the knowledge is between versions

### Implementation

1. Use an open-weight model as the base model
2. Decide how much context/new information is needed for a knowledge update, and then train LoRA adapater
3. Apply the LoRA adapter based on version. In a multi-agent system, before the agent starts its reasoning, ask it to fetch the latest LoRA adapter
4. Benchmark and report

## Project layout

```
src/llmdb/
  registry.py          # MVCC core: version stack, snapshots, commit/skip/rollback (pure Python)
  training.py          # train one KnowledgeUpdate -> LoRA adapter (PEFT)
  loader.py            # Snapshot -> base model with adapters 1..k active
  agent.py             # agent pins the latest snapshot before reasoning
  config.py            # base model, store dir, LoRA hyperparameters
  cli.py               # `llmdb status`, `llmdb bench`
  bench/concurrency.py # benchmarks 1 & 2 (writers, reader/writer collisions)
tests/
```

Each adapter is stored under `store/adapters/vNNNN/`, and `store/manifest.json` holds
the version stack. A commit takes a file lock and replaces the manifest atomically.
Writers can pass `expected_head` for optimistic concurrency: if another writer
committed first, the commit raises `ConflictError`. Rollback marks adapters as
skipped instead of deleting them.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Base model defaults to `Qwen/Qwen2.5-0.5B-Instruct`
(override with `LLMDB_BASE_MODEL`).

```bash
uv sync                 # core + dev tools (no ML deps)
uv sync --extra ml      # add torch / transformers / peft for training & inference
uv run pytest
uv run llmdb bench      # registry concurrency benchmarks (no model needed)
uv run llmdb status     # show the adapter stack
```

## Status

- [x] Version registry with snapshots, optimistic commits, skip/rollback
- [x] Concurrency benchmarks (writers, read/write collisions) on dummy adapters
- [ ] Decide knowledge-update granularity and dataset
- [ ] End-to-end: train adapters, load stacked snapshots, run agents
- [ ] Compute-cost benchmark (training many adapters)
- [ ] Knowledge-drift benchmark (difference between versions)
