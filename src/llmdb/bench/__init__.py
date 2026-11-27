"""Benchmarks for Adapter-Stack Versioning.

1. concurrency.writers     - throughput / conflicts vs. number of concurrent writers
2. concurrency.collisions  - how often readers' pinned snapshots go stale mid-task
3. cost                    - compute cost of training many adapters        (TODO)
4. drift                   - knowledge difference between versions          (TODO)
"""
