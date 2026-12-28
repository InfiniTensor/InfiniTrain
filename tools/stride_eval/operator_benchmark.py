"""Collect repeated, paired FP32 operator timings from two checkouts."""

import argparse
import csv
import io
import json
import math
from pathlib import Path
import statistics
import subprocess

from benchmark import digest


def run(binary, path):
    p = subprocess.run([binary], capture_output=True, text=True, timeout=600)
    path.with_suffix(".csv").write_text(p.stdout)
    path.with_suffix(".log").write_text(p.stderr)
    p.check_returncode()
    records = {}
    for row in csv.reader(io.StringIO(p.stdout)):
        if not row or row[0] != "operator":
            continue
        _, label, count, us = row
        if label in records or int(count) != 1024 or not 0 < float(us) < math.inf:
            raise ValueError(f"invalid result {row!r}")
        records[label] = float(us)
    if len(records) != 17:
        raise ValueError("incomplete operator measurement")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("expected positive trial count")
    args.output.mkdir(parents=True, exist_ok=False)
    paths = {"baseline": args.baseline.resolve(), "candidate": args.candidate.resolve()}
    trials = {k: [] for k in paths}
    order = []
    for r in range(args.rounds):
        order.append(list(paths)[:: -1 if r % 2 else 1])
        for name in order[-1]:
            values = run(paths[name], args.output / f"{r:02d}-{name}")
            trials[name].append(values)
    table = {}
    for op in trials["baseline"][0]:
        a, b = (statistics.median(t[op] for t in trials[k]) for k in paths)
        table[op] = dict(baseline_us=a, candidate_us=b, reduction_pct=100 * (1 - b / a))
        print(f"{op:<23} {a:8.3f} {b:8.3f} {100*(1-b/a):+6.2f}%")
    report = dict(
        warmup=64,
        iterations=1024,
        order=order,
        binaries={k: digest(v) for k, v in paths.items()},
        summary=table,
        trials=trials,
    )
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
