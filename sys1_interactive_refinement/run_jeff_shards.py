"""Orchestrate compact, detached-safe, resumable subprocess shards for `jeff_engine`."""

from __future__ import annotations

import argparse
import subprocess
import sys

from .jeff_engine import merge_pool_split
from .paths import CACHE_DIR, CODE_DIR
from .tasks import POOLS

SHARD_PLAN = {
    ("ohsumed_6", "fit"): 1,
    ("ohsumed_6", "dev"): 1,
    ("ohsumed_6", "test"): 1,
    ("ng20_10", "fit"): 2,
    ("ng20_10", "dev"): 1,
    ("ng20_10", "test"): 2,
    ("bills_20", "fit"): 3,
    ("bills_20", "dev"): 2,
    ("bills_20", "test"): 3,
}


def run_splits(splits: list[str], pools: list[str]) -> None:
    env_py = sys.executable
    for pid in pools:
        for sp in splits:
            merged = CACHE_DIR / "jeff" / pid / f"{sp}_merged.npz"
            if merged.exists():
                print(f"[run_jeff_shards] Already merged: {merged}", flush=True)
                continue
            K = SHARD_PLAN[(pid, sp)]
            for k in range(K):
                cmd = [
                    env_py,
                    "-m",
                    "sys1_interactive_refinement.jeff_engine",
                    "--pool",
                    pid,
                    "--split",
                    sp,
                    "--shard",
                    str(k),
                    "--num-shards",
                    str(K),
                ]
                if k == K - 1:
                    cmd.append("--merge-if-complete")
                subprocess.run(
                    cmd,
                    check=True,
                    cwd=str(CODE_DIR.parent),
                )
            merge_pool_split(pid, sp, K)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="fit,dev")
    ap.add_argument("--pools", default="ohsumed_6,ng20_10,bills_20")
    args = ap.parse_args()
    run_splits(
        [s.strip() for s in args.splits.split(",") if s.strip()],
        [p.strip() for p in args.pools.split(",") if p.strip()],
    )


if __name__ == "__main__":
    main()
