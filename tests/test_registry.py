import pytest

from llmdb.registry import AdapterRegistry, ConflictError


@pytest.fixture
def reg(tmp_path):
    return AdapterRegistry(tmp_path / "store")


@pytest.fixture
def adapter(tmp_path):
    d = tmp_path / "adapter"
    d.mkdir()
    (d / "adapter_config.json").write_text("{}")
    return d


def test_empty_store(reg):
    assert reg.head == 0
    snap = reg.snapshot()
    assert snap.version == 0 and snap.adapters == ()


def test_commit_appends_versions(reg, adapter):
    for _ in range(3):
        reg.commit(adapter)
    assert reg.head == 3
    assert [a.version for a in reg.snapshot().adapters] == [1, 2, 3]
    assert (reg.root / "adapters/v0002/adapter_config.json").exists()


def test_pinned_snapshot_is_stable(reg, adapter):
    reg.commit(adapter)
    pinned = reg.snapshot()
    reg.commit(adapter)
    assert pinned.version == 1 and len(pinned.adapters) == 1
    assert reg.snapshot(1).adapter_paths == pinned.adapter_paths


def test_snapshot_at_old_version(reg, adapter):
    for _ in range(4):
        reg.commit(adapter)
    assert [a.version for a in reg.snapshot(2).adapters] == [1, 2]
    with pytest.raises(ValueError):
        reg.snapshot(5)


def test_optimistic_conflict(reg, adapter):
    reg.commit(adapter, expected_head=0)
    with pytest.raises(ConflictError):
        reg.commit(adapter, expected_head=0)


def test_skip_and_rollback(reg, adapter):
    for _ in range(4):
        reg.commit(adapter)
    reg.skip(2)
    assert [a.version for a in reg.snapshot().adapters] == [1, 3, 4]
    reg.rollback(1)
    assert [a.version for a in reg.snapshot().adapters] == [1]
    # New writes after rollback sit on top of the surviving stack.
    reg.commit(adapter)
    assert [a.version for a in reg.snapshot().adapters] == [1, 5]


def test_persists_across_instances(tmp_path, adapter):
    AdapterRegistry(tmp_path / "s").commit(adapter, meta={"topic": "x"})
    rec = AdapterRegistry(tmp_path / "s").records()[0]
    assert rec.version == 1 and rec.meta == {"topic": "x"}
