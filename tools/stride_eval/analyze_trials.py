"""Audit paired training trials, including the warmup loss history.

The limit is a diagnostic reference for our synthetic data. This script
does not replace the repository's loss or throughput comparisons.
"""

import argparse
import csv
import io
import itertools
import json
import math
from pathlib import Path
import statistics

from benchmark import parse, summary


def analyze(folder, limit=None):
    meta = json.loads((folder / "metadata.json").read_text())
    config = meta["config"]
    warmup, steps = int(config["warmup"]), int(config["steps"])
    rounds = meta["rounds"]
    tags = list(meta["binaries"])
    if warmup < 0 or steps < 1 or config["bf16"] not in ("0", "1"):
        raise ValueError("Invalid step count or precision")
    if not {"candidate", "baseline"} <= set(tags):
        raise ValueError("Need both candidate and baseline")
    if set(tags) - {"baseline", "candidate", "reference"}:
        raise ValueError("Unexpected trial variant")
    if (
        "reference" in tags
        and meta["binaries"]["reference"] != meta["binaries"]["candidate"]
    ):
        raise ValueError("Reference attention must use the candidate binary")
    if not meta.get("end_utc") or len(meta["order"]) != rounds or rounds < 1:
        raise ValueError("Incomplete experiment")
    if limit is None:
        limit = 1e-2 if int(config["bf16"]) else 1e-5
    if not math.isfinite(limit) or limit < 0:
        raise ValueError("Invalid absolute loss tolerance")
    samples = {tag: [] for tag in tags}
    losses = {tag: [] for tag in tags}
    timed = {tag: [] for tag in tags}
    for rnd, order in enumerate(meta["order"]):
        if sorted(order) != sorted(tags):
            raise ValueError("Each variant must appear exactly once in a round")
        for tag in tags:
            path = folder / f"{rnd:02d}-{tag}.csv"
            raw = path.read_text()
            got, rows = parse(raw, warmup, steps)
            if got != config:
                raise ValueError(f"Configuration mismatch in {path.name}")
            samples[tag].extend(rows)
            timed[tag].append(statistics.median(r["ms"] for r in rows))
            losses[tag].append(
                [
                    float(r[2])
                    for r in csv.reader(io.StringIO(raw))
                    if r and r[0] == "step"
                ]
            )
    by_step = []
    for i in range(warmup + steps):
        point = {"update": i + 1, "warmup": i < warmup}
        base = [trial[i] for trial in losses["baseline"]]
        for tag in tags:
            series = [trial[i] for trial in losses[tag]]
            diffs = [abs(x - y) for x, y in zip(series, base)]
            point[tag] = dict(
                mean=statistics.mean(series),
                minimum=min(series),
                maximum=max(series),
                max_paired_delta=max(diffs),
                outside_limit=sum(delta > limit for delta in diffs),
            )
        by_step.append(point)

    def pair(a, b):
        gains = [100 * (1 - x / y) for x, y in zip(timed[a], timed[b])]
        return {
            "candidate": a,
            "control": b,
            "rounds_faster": sum(v > 0 for v in gains),
            "round_gains_pct": gains,
            "median_time_reduction_pct": 100
            * (
                1
                - statistics.median(x["ms"] for x in samples[a])
                / statistics.median(x["ms"] for x in samples[b])
            ),
        }

    variants = {}
    for tag in tags:
        outside = [p["update"] for p in by_step if p[tag]["outside_limit"]]
        variants[tag] = dict(
            timing=summary(samples[tag]),
            max_paired_delta=max(p[tag]["max_paired_delta"] for p in by_step),
            first_10_max_delta=max(p[tag]["max_paired_delta"] for p in by_step[:10]),
            first_update_outside_limit=outside[0] if outside else None,
            outside_limit=sum(p[tag]["outside_limit"] for p in by_step),
            max_within_variant_range=max(
                p[tag]["maximum"] - p[tag]["minimum"] for p in by_step
            ),
        )
    return dict(
        rounds=rounds,
        updates_per_round=warmup + steps,
        diagnostic_limit=limit,
        timing_excludes_warmup=True,
        variants=variants,
        comparisons=[
            pair(a, b)
            for a, b in itertools.permutations(tags, 2)
            if a != "baseline" and b != "candidate"
        ],
        steps=by_step,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--limit", type=float)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.directory, args.limit)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["variants"], indent=2))
