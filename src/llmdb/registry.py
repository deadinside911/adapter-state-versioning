"""
The version store: an ordered, append-only stack of LoRA adapters.

This module is pure Python (no ML dependencies) so the MVCC logic can be
tested and benchmarked independently of model training.
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


class ConflictError(RuntimeError):
    """A writer's expected head no longer matches the store (write-write conflict)."""


@dataclass(frozen=True)
class AdapterRecord:
    version: int
    path: str  # relative to store_dir
    created_at: float
    skipped: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Snapshot:
    """An immutable view of the model: base + every non-skipped adapter <= version."""

    version: int
    adapters: tuple[AdapterRecord, ...]

    @property
    def adapter_paths(self) -> list[str]:
        return [a.path for a in self.adapters]


class AdapterRegistry:
    def __init__(self, store_dir: str | os.PathLike[str]):
        self.root = Path(store_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "adapters").mkdir(exist_ok=True)
        self._manifest = self.root / "manifest.json"
        self._lockfile = self.root / ".lock"
        if not self._manifest.exists():
            self._write({"head": 0, "versions": []})

    # ------------------------------------------------------------------ io
    def _locked(self) -> Iterator[None]:
        with open(self._lockfile, "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def _read(self) -> dict[str, Any]:
        return json.loads(self._manifest.read_text())

    def _write(self, data: dict[str, Any]) -> None:
        # Atomic replace so readers never observe a half-written manifest.
        fd, tmp = tempfile.mkstemp(dir=self.root, suffix=".tmp")
        with os.fdopen(fd, "w") as fh:
            json.dump(data, fh, indent=2)
        os.replace(tmp, self._manifest)

    def _records(self, data: dict[str, Any]) -> list[AdapterRecord]:
        return [AdapterRecord(**v) for v in data["versions"]]

    # ---------------------------------------------------------------- reads
    @property
    def head(self) -> int:
        return self._read()["head"]

    def records(self) -> list[AdapterRecord]:
        return self._records(self._read())

    def snapshot(self, version: int | None = None) -> Snapshot:
        """Pin a version (default: latest). Readers hold this for their whole task."""
        data = self._read()
        head = data["head"]
        version = head if version is None else version
        if not 0 <= version <= head:
            raise ValueError(f"version {version} out of range [0, {head}]")
        adapters = tuple(
            r for r in self._records(data) if r.version <= version and not r.skipped
        )
        return Snapshot(version=version, adapters=adapters)

    def resolve(self, record: AdapterRecord) -> Path:
        return self.root / record.path

    # --------------------------------------------------------------- writes
    def commit(
        self,
        adapter_dir: str | os.PathLike[str],
        meta: dict[str, Any] | None = None,
        expected_head: int | None = None,
    ) -> AdapterRecord:
        """Append a trained adapter as the next version.

        If ``expected_head`` is given, the commit fails with ConflictError when
        another writer committed first (optimistic concurrency control).
        """
        with self._locked():
            data = self._read()
            if expected_head is not None and data["head"] != expected_head:
                raise ConflictError(
                    f"expected head {expected_head}, found {data['head']}"
                )
            version = data["head"] + 1
            rel = f"adapters/v{version:04d}"
            shutil.copytree(adapter_dir, self.root / rel)
            record = AdapterRecord(
                version=version, path=rel, created_at=time.time(), meta=meta or {}
            )
            data["versions"].append(asdict(record))
            data["head"] = version
            self._write(data)
            return record

    def skip(self, version: int, skipped: bool = True) -> None:
        """Exclude (or re-include) one adapter from all snapshots."""
        with self._locked():
            data = self._read()
            for v in data["versions"]:
                if v["version"] == version:
                    v["skipped"] = skipped
                    self._write(data)
                    return
            raise KeyError(version)

    def rollback(self, to_version: int) -> None:
        """Skip every adapter above ``to_version``. History is kept, not deleted."""
        with self._locked():
            data = self._read()
            for v in data["versions"]:
                if v["version"] > to_version:
                    v["skipped"] = True
            self._write(data)
