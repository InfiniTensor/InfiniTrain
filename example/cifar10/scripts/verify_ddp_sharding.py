"""Verify DDP sample shard logs: disjoint across ranks and full union coverage."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Set


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify DDP data sharding logs")
    parser.add_argument("--total_samples", type=int, default=50000)
    parser.add_argument("--files", nargs="+", required=True)
    args = parser.parse_args()

    rank_sets: Dict[str, Set[int]] = {}
    for file_path in args.files:
        indices: Set[int] = set()
        for line in Path(file_path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for token in line.replace(",", " ").split():
                idx = int(token)
                if idx in indices:
                    raise AssertionError(f"Duplicate index {idx} within {file_path}")
                indices.add(idx)
        rank_sets[file_path] = indices
        print(f"{file_path}: {len(indices)} unique samples")

    names = list(rank_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = rank_sets[names[i]] & rank_sets[names[j]]
            if overlap:
                raise AssertionError(
                    f"Overlap between {names[i]} and {names[j]}: "
                    f"{len(overlap)} samples (e.g. {sorted(overlap)[:5]})"
                )

    union_all: Set[int] = set().union(*rank_sets.values())
    expected = set(range(args.total_samples))
    if union_all != expected:
        missing = expected - union_all
        extra = union_all - expected
        raise AssertionError(
            f"Coverage mismatch: missing={len(missing)}, extra={len(extra)}"
        )
    print(
        f"PASS: {len(names)} ranks cover all {args.total_samples} samples "
        f"with zero overlap."
    )


if __name__ == "__main__":
    main()
