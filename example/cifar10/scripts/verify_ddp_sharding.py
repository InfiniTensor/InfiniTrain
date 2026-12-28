"""Verify DDP sample shard logs: equal length, full union, minimal padding."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Set


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify DDP data sharding logs")
    parser.add_argument("--total_samples", type=int, default=50000)
    parser.add_argument("--files", nargs="+", required=True)
    args = parser.parse_args()

    num_ranks = len(args.files)
    expected_per_rank = (args.total_samples + num_ranks - 1) // num_ranks
    expected_padding = expected_per_rank * num_ranks - args.total_samples

    rank_sets: Dict[str, Set[int]] = {}
    rank_lists: Dict[str, List[int]] = {}
    for file_path in args.files:
        indices: Set[int] = set()
        ordered: List[int] = []
        for line in Path(file_path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for token in line.replace(",", " ").split():
                idx = int(token)
                if idx in indices:
                    raise AssertionError(f"Duplicate index {idx} within {file_path}")
                indices.add(idx)
                ordered.append(idx)
        if len(ordered) != expected_per_rank:
            raise AssertionError(
                f"Shard length mismatch in {file_path}: got {len(ordered)}, "
                f"expected {expected_per_rank}"
            )
        rank_sets[file_path] = indices
        rank_lists[file_path] = ordered
        print(f"{file_path}: {len(ordered)} unique samples")

    total_emitted = sum(len(v) for v in rank_lists.values())
    union_all: Set[int] = set().union(*rank_sets.values())
    expected = set(range(args.total_samples))
    if union_all != expected:
        missing = expected - union_all
        extra = union_all - expected
        raise AssertionError(
            f"Coverage mismatch: missing={len(missing)}, extra={len(extra)}"
        )

    overlap_total = total_emitted - len(union_all)
    if overlap_total != expected_padding:
        raise AssertionError(
            f"Unexpected cross-rank overlap: got {overlap_total}, "
            f"expected {expected_padding} wrap-around padding samples"
        )

    if expected_padding == 0:
        names = list(rank_sets.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                overlap = rank_sets[names[i]] & rank_sets[names[j]]
                if overlap:
                    raise AssertionError(
                        f"Overlap between {names[i]} and {names[j]}: "
                        f"{len(overlap)} samples (e.g. {sorted(overlap)[:5]})"
                    )

    print(
        f"PASS: {num_ranks} ranks each have {expected_per_rank} samples, "
        f"covering all {args.total_samples} samples with "
        f"{expected_padding} wrap-around padding."
    )


if __name__ == "__main__":
    main()
