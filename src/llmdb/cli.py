"""Command-line entry point: ``uv run llmdb <command>``."""

from __future__ import annotations

import argparse

from llmdb.config import settings


def cmd_status(args: argparse.Namespace) -> None:
    from llmdb.registry import AdapterRegistry

    reg = AdapterRegistry(args.store)
    print(f"store: {reg.root}  head: v{reg.head}  base model: {settings.base_model}")
    for r in reg.records():
        flag = " (skipped)" if r.skipped else ""
        print(f"  v{r.version}  {r.path}{flag}  {r.meta}")


def cmd_bench(args: argparse.Namespace) -> None:
    from llmdb.bench import concurrency

    print("writers  commits  conflicts  conflict_rate  seconds")
    for n in (1, 2, 4, 8):
        s = concurrency.writers(n)
        print(
            f"{n:>7}  {s.commits:>7}  {s.conflicts:>9}  {s.conflict_rate:>13.2f}  {s.seconds:>7.2f}"
        )
    print()
    print("readers  writers  reads  stale  stale_rate")
    for w in (0, 1, 2, 4):
        s = concurrency.collisions(n_readers=4, n_writers=w)
        print(
            f"{s.readers:>7}  {s.writers:>7}  {s.reads:>5}  {s.stale_reads:>5}  {s.stale_rate:>10.2f}"
        )


def main() -> None:
    argument_parser = argparse.ArgumentParser(
        prog="ASV-LLMDB", description="MVCC for LLMs via adapter state versioning"
    )
    argument_parser.add_argument(
        "--store", default=str(settings.store_dir), help="adapter store directory"
    )
    sub = argument_parser.add_subparsers(required=True)
    sub.add_parser("status", help="show the version stack").set_defaults(
        func=cmd_status
    )
    sub.add_parser("bench", help="run registry concurrency benchmarks").set_defaults(
        func=cmd_bench
    )
    args = argument_parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
