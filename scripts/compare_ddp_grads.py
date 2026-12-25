#!/usr/bin/env python3
"""Compare two rank grad dumps produced by --dump_grad_dir / --dump_grad_step.

Dump format (see DumpGrads in example/cifar10/train.cc), repeated per param:
  uint32 name_len, name bytes, uint64 numel, numel * float32 (little endian)

After DDP's kAvg allreduce both ranks must hold identical gradients; this
script reports the max absolute/relative error and enforces <= 1e-5.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path


def read_dump(path: Path) -> list[tuple[str, tuple[float, ...]]]:
    data = path.read_bytes()
    out: list[tuple[str, tuple[float, ...]]] = []
    off = 0
    while off < len(data):
        if off + 4 > len(data):
            raise ValueError(f"truncated name length at {off}: {path}")
        (name_len,) = struct.unpack_from("<I", data, off)
        off += 4
        name = data[off : off + name_len].decode("utf-8")
        off += name_len
        (numel,) = struct.unpack_from("<Q", data, off)
        off += 8
        values = struct.unpack_from(f"<{numel}f", data, off)
        off += 4 * numel
        out.append((name, values))
    if off != len(data):
        raise ValueError(f"trailing bytes at {off}: {path}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank0", type=Path, help="grad_rank_0.bin")
    parser.add_argument("rank1", type=Path, help="grad_rank_1.bin")
    parser.add_argument("--threshold", type=float, default=1e-5)
    args = parser.parse_args()

    a, b = read_dump(args.rank0), read_dump(args.rank1)
    if [n for n, _ in a] != [n for n, _ in b]:
        print("[FAIL] parameter name/order mismatch between ranks")
        return 1
    worst: list[tuple[float, float, str]] = []
    for (name, va), (_, vb) in zip(a, b):
        if len(va) != len(vb):
            print(f"[FAIL] numel mismatch: {name} {len(va)} vs {len(vb)}")
            return 1
        diff = max((abs(x - y) for x, y in zip(va, vb)), default=0.0)
        scale = max((max(abs(x), abs(y)) for x, y in zip(va, vb)), default=0.0)
        rel = diff / scale if scale > 0 else 0.0
        worst.append((diff, rel, name))
    worst.sort(reverse=True)
    max_abs = worst[0][0] if worst else 0.0
    max_rel = max(w[1] for w in worst) if worst else 0.0
    print(f"tensors={len(a)}, elements={sum(len(v) for _, v in a)}")
    print(
        f"max_abs_diff={max_abs:.3e}, max_rel_diff={max_rel:.3e},"
        f" threshold={args.threshold:.3e}"
    )
    for diff, rel, name in worst[:5]:
        print(f"  {name}: abs={diff:.3e} rel={rel:.3e}")
    ok = max_abs <= args.threshold
    print(f"[{'PASS' if ok else 'FAIL'}] allreduce gradient error")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
