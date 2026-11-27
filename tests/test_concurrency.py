from llmdb.bench import concurrency


def test_concurrent_writers_lose_no_commits():
    s = concurrency.writers(n_writers=4, updates_per_writer=3, train_s=0.001)
    assert s.commits == 12


def test_no_stale_reads_without_writers():
    s = concurrency.collisions(n_readers=2, n_writers=0, duration_s=0.2)
    assert s.reads > 0 and s.stale_reads == 0
