"""Registry-level concurrency benchmarks. No model needed: adapters are dummy dirs,
and training/reasoning time is simulated with sleeps."""

from __future__ import annotations

import random
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from llmdb.registry import AdapterRegistry, ConflictError


def _dummy_adapter(tmp: Path, tag: str) -> Path:
    d = tmp / tag
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_config.json").write_text("{}")
    return d


@dataclass
class WriterStats:
    writers: int
    commits: int
    conflicts: int
    seconds: float

    @property
    def conflict_rate(self) -> float:
        total = self.commits + self.conflicts
        return self.conflicts / total if total else 0.0


def writers(n_writers: int, updates_per_writer: int = 5, train_s: float = 0.01) -> WriterStats:
    """N writers each 'train' then commit with optimistic concurrency, retrying on conflict."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        reg = AdapterRegistry(tmp_p / "store")
        lock = threading.Lock()
        commits = conflicts = 0

        def work(wid: int) -> None:
            nonlocal commits, conflicts
            for i in range(updates_per_writer):
                while True:
                    base = reg.head
                    time.sleep(train_s * random.uniform(0.5, 1.5))  # simulated training
                    try:
                        reg.commit(_dummy_adapter(tmp_p, f"w{wid}-{i}-{time.time_ns()}"),
                                   meta={"writer": wid}, expected_head=base)
                        with lock:
                            commits += 1
                        break
                    except ConflictError:
                        with lock:
                            conflicts += 1

        start = time.perf_counter()
        threads = [threading.Thread(target=work, args=(w,)) for w in range(n_writers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return WriterStats(n_writers, commits, conflicts, time.perf_counter() - start)


@dataclass
class CollisionStats:
    readers: int
    writers: int
    reads: int
    stale_reads: int

    @property
    def stale_rate(self) -> float:
        return self.stale_reads / self.reads if self.reads else 0.0


def collisions(n_readers: int, n_writers: int, duration_s: float = 1.0,
               reason_s: float = 0.02, train_s: float = 0.05) -> CollisionStats:
    """Readers pin a snapshot, 'reason', then check whether head moved underneath them."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        reg = AdapterRegistry(tmp_p / "store")
        stop = threading.Event()
        lock = threading.Lock()
        reads = stale = 0

        def reader() -> None:
            nonlocal reads, stale
            while not stop.is_set():
                snap = reg.snapshot()
                time.sleep(reason_s)
                moved = reg.head > snap.version
                with lock:
                    reads += 1
                    stale += moved

        def writer(wid: int) -> None:
            i = 0
            while not stop.is_set():
                time.sleep(train_s)
                reg.commit(_dummy_adapter(tmp_p, f"w{wid}-{i}"))
                i += 1

        threads = [threading.Thread(target=reader) for _ in range(n_readers)]
        threads += [threading.Thread(target=writer, args=(w,)) for w in range(n_writers)]
        for t in threads:
            t.start()
        time.sleep(duration_s)
        stop.set()
        for t in threads:
            t.join()
        return CollisionStats(n_readers, n_writers, reads, stale)
