#!/usr/bin/env python3
"""Compare a single-GPU baseline log with a DDP rank-0 log.

Parses the existing train.cc lines:
  === epoch N done === train_loss=... train_acc=...% time=...s
  === test accuracy: ...% ===

Reports epoch-time speedup (acceptance: >= 1.5), loss drift and accuracy
drop. Use the rank-0 log for the DDP side (both ranks print the same epoch
metrics thanks to the kAvg allreduce in train.cc).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

EPOCH = re.compile(
    r"=== epoch (\d+) done ===.*?train_loss=([\d.eE+-]+)"
    r".*?train_acc=([\d.eE+-]+)%.*?time=([\d.eE+-]+)s"
)
ACC = re.compile(r"=== test accuracy:\s*([\d.eE+-]+)%\s*===")


def parse(path: Path) -> tuple[dict[int, tuple[float, float, float]], list[float]]:
    epochs: dict[int, tuple[float, float, float]] = {}
    accs: list[float] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = EPOCH.search(line)
        if m:
            epochs[int(m.group(1))] = (
                float(m.group(2)),
                float(m.group(3)),
                float(m.group(4)),
            )
        m = ACC.search(line)
        if m:
            accs.append(float(m.group(1)))
    return epochs, accs


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="single-GPU log")
    parser.add_argument("ddp", type=Path, help="DDP rank-0 log")
    parser.add_argument(
        "--skip-epochs", type=int, default=1, help="ignore the first N epochs (warm-up)"
    )
    parser.add_argument("--min-speedup", type=float, default=1.5)
    parser.add_argument(
        "--max-acc-drop",
        type=float,
        default=0.0,
        help="allowed test accuracy drop in percentage points",
    )
    parser.add_argument("--max-loss-diff", type=float, default=1e-5)
    args = parser.parse_args()

    base_epochs, base_acc = parse(args.baseline)
    ddp_epochs, ddp_acc = parse(args.ddp)
    common = sorted(set(base_epochs) & set(ddp_epochs))
    common = [e for e in common if e >= args.skip_epochs]
    if not common:
        print("[FAIL] no comparable epoch lines found")
        return 1
    base_t = mean([base_epochs[e][2] for e in common])
    ddp_t = mean([ddp_epochs[e][2] for e in common])
    speedup = base_t / ddp_t if ddp_t > 0 else 0.0
    base_loss = mean([base_epochs[e][0] for e in common])
    ddp_loss = mean([ddp_epochs[e][0] for e in common])
    loss_diff = abs(base_loss - ddp_loss)
    base_a = max(base_acc) if base_acc else 0.0
    ddp_a = max(ddp_acc) if ddp_acc else 0.0
    acc_drop = max(0.0, base_a - ddp_a)

    print(f"epochs={common}, baseline_time={base_t:.3f}s, ddp_time={ddp_t:.3f}s")
    print(f"speedup={speedup:.3f} (min {args.min_speedup})")
    print(f"train_loss: {base_loss:.6f} vs {ddp_loss:.6f}, diff={loss_diff:.3e}")
    print(f"test_acc: {base_a:.3f}% vs {ddp_a:.3f}%, drop={acc_drop:.3f}pp")
    ok = (
        speedup >= args.min_speedup
        and acc_drop <= args.max_acc_drop
        and loss_diff <= args.max_loss_diff
    )
    print(f"[{'PASS' if ok else 'FAIL'}] speedup / accuracy / loss")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
