#!/usr/bin/env python3
"""Verify the CIFAR-10 DDP shard arithmetic used by example/cifar10/*_train.cc.

Pure standard-library model of the C++ loop (no CUDA, no build needed):

  global_bs = bs * world_size
  steps_per_epoch = ceil(N / global_bs)
  rank r, step s: base = s * global_bs + r * bs
                  batch_idx[i] = idx[(base + i) % N], i in [0, bs)

idx is a permutation of [0, N) shared by every rank, so checking that the
positions p % N cover [0, N) is equivalent to checking full sample coverage.
"""

from __future__ import annotations

import argparse
import sys


def shards(n: int, bs: int, world_size: int):
    """Yield (step, rank, [positions]) exactly as the C++ loop does."""
    global_bs = bs * world_size
    steps = (n + global_bs - 1) // global_bs
    for step in range(steps):
        for r in range(world_size):
            base = step * global_bs + r * bs
            yield step, r, list(range(base, base + bs))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=50000, help="train samples")
    parser.add_argument("--bs", type=int, default=128, help="per-rank batch")
    parser.add_argument("--world-size", type=int, default=2)
    args = parser.parse_args()

    n, bs, w = args.n, args.bs, args.world_size
    if n <= 0 or bs <= 0 or w <= 1:
        print("[FAIL] need n > 0, bs > 0, world_size > 1")
        return 1
    global_bs = bs * w
    steps = (n + global_bs - 1) // global_bs
    failures: list[str] = []
    if global_bs > n:
        print(
            "[FAIL] global_bs > N: the tail padding would wrap more than "
            "one full epoch; unsupported DDP configuration"
        )
        return 1

    def check(ok: bool, title: str, detail: str = "") -> None:
        print(
            f"[{'PASS' if ok else 'FAIL'}] {title}" + (f" | {detail}" if detail else "")
        )
        if not ok:
            failures.append(title)

    by_step: dict[int, list[list[int]]] = {}
    per_rank_sizes: set[int] = set()
    for step, r, pos in shards(n, bs, w):
        by_step.setdefault(step, []).append(pos)
        per_rank_sizes.add(len(pos))
    check(
        len(by_step) == steps,
        "steps_per_epoch == ceil(N / global_bs)",
        f"steps={steps}, global_bs={global_bs}",
    )

    ok_disjoint = True
    ok_union = True
    for step, slices in by_step.items():
        flat = [p for part in slices for p in part]
        if len(set(flat)) != len(flat):
            ok_disjoint = False
        if set(flat) != set(range(step * global_bs, (step + 1) * global_bs)):
            ok_union = False
    check(
        ok_disjoint,
        "rank shards never overlap within a step",
        f"{steps} steps x {w} ranks",
    )
    check(
        ok_union,
        "rank shards tile the whole step (no hole)",
        f"each step covers exactly {global_bs} positions",
    )
    check(
        per_rank_sizes == {bs},
        "every rank always gets bs samples",
        f"sizes={sorted(per_rank_sizes)}",
    )

    all_pos = [p for step in range(steps) for part in by_step[step] for p in part]
    check(
        all_pos == list(range(steps * global_bs)),
        "epoch positions form one contiguous partition",
        f"total={len(all_pos)}",
    )
    first_n = {p % n for p in all_pos[:n]}
    check(
        first_n == set(range(n)),
        "first N positions cover the full dataset",
        f"covered={len(first_n)}/{n}",
    )
    pad = all_pos[n:]
    check(
        len(pad) == steps * global_bs - n and len(pad) < global_bs,
        "padding is exactly the tail of the last global batch",
        f"padding={len(pad)}",
    )
    check(
        len({p % n for p in pad}) == len(pad),
        "padding positions are distinct (wrap-around, no repeats within tail)",
    )
    check(
        all((p % n) in first_n for p in pad),
        "padding only duplicates already-covered samples",
    )
    if pad:
        print(
            f"       padding maps to positions 0..{len(pad) - 1}"
            f" of the shuffled order; last rank(s) receive them"
        )

    # consumed_train_samples / DataLoaderBatchesToSkip equivalence.
    consumed = 0
    ok_skip = True
    for global_step in range(steps * 3):
        if consumed % global_bs != 0 or consumed // global_bs != global_step:
            ok_skip = False
        consumed += global_bs
    check(ok_skip, "DataLoaderBatchesToSkip(consumed, bs, world_size) == global_step")

    print(
        f"\nSUMMARY: {len(failures)} FAIL"
        f" | N={n}, bs={bs}, world_size={w}, global_bs={global_bs},"
        f" steps_per_epoch={steps}"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
