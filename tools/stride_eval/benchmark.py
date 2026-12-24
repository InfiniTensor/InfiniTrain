"""Interleaved training trials. Timing runs have no profiler or feedback I/O."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
from datetime import datetime, timezone


def digest(binary):
    return hashlib.sha256(binary.read_bytes()).hexdigest()


def parse(text, warmup, steps):
    lines = list(csv.reader(io.StringIO(text)))
    configs = [row for row in lines if row and row[0] == "config"]
    if len(configs) != 1:
        raise ValueError("Expected a single config header")
    config = dict(item.split("=", 1) for item in configs[0][1:])
    data = []
    for row in lines:
        if not row or row[0] != "step":
            continue
        values = list(map(float, row[1:]))
        if len(values) != 6 or not all(map(math.isfinite, values)) or values[2] <= 0:
            raise ValueError(f"Invalid step: {row!r}")
        data.append(
            dict(
                zip(
                    ("step", "loss", "ms", "tps", "peak_used_mb", "peak_reserved_mb"),
                    values,
                )
            )
        )
    if [row["step"] for row in data] != list(range(-warmup, steps)):
        raise ValueError("Missing or duplicate training steps")
    return config, data[warmup:]


def summary(data):
    ms = [row["ms"] for row in data]
    return dict(
        samples=len(data),
        median_ms=statistics.median(ms),
        mean_ms=statistics.mean(ms),
        p90_ms=sorted(ms)[math.ceil(len(ms) * 0.90) - 1],
        last_loss=data[-1]["loss"],
        tokens_per_s=sum(r["tps"] * r["ms"] for r in data) / sum(ms),
        peak_used_mb=max(r["peak_used_mb"] for r in data),
        peak_reserved_mb=max(r["peak_reserved_mb"] for r in data),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument(
        "--ablate",
        action="store_true",
        help="also run the composition on the candidate binary",
    )
    args = parser.parse_args()
    if args.rounds < 1 or args.warmup < 0 or args.steps < 1:
        parser.error("expected positive trials and steps, and nonnegative warmup")
    args.output.mkdir(parents=True, exist_ok=False)
    settings = dict(
        os.environ,
        STRIDE_WARMUP=str(args.warmup),
        STRIDE_STEPS=str(args.steps),
        STRIDE_FORCE_DENSE="0",
        STRIDE_FEEDBACK="0",
        STRIDE_REFERENCE_ATTENTION="0",
    )
    binaries = {
        "baseline": args.baseline.resolve(),
        "candidate": args.candidate.resolve(),
    }
    if args.ablate:
        binaries["reference"] = binaries["candidate"]
    metadata = dict(
        start_utc=datetime.now(timezone.utc).isoformat(),
        platform=platform.platform(),
        binaries={k: digest(v) for k, v in binaries.items()},
        environment={k: v for k, v in settings.items() if k.startswith("STRIDE_")},
        rounds=args.rounds,
        order=[],
        config=None,
    )
    all_rows = {k: [] for k in binaries}
    trials = {k: [] for k in binaries}
    labels = list(binaries)
    for r in range(args.rounds):
        # Rotate to balance thermal position, reverse every complete cycle.
        shift = r % len(labels)
        order = labels[shift:] + labels[:shift]
        if (r // len(labels)) % 2 and len(labels) > 2:
            order.reverse()
        metadata["order"].append(order)
        for label in order:
            base = args.output / f"{r:02d}-{label}"
            env = dict(
                settings, STRIDE_REFERENCE_ATTENTION=str(int(label == "reference"))
            )
            proc = subprocess.run(
                [binaries[label]], env=env, capture_output=True, text=True, timeout=900
            )
            base.with_suffix(".csv").write_text(proc.stdout)
            base.with_suffix(".log").write_text(proc.stderr)
            proc.check_returncode()
            config, data = parse(proc.stdout, args.warmup, args.steps)
            if metadata["config"] is None:
                metadata["config"] = config
            if config != metadata["config"]:
                raise ValueError("Mismatched baseline and candidate configuration")
            all_rows[label].extend(data)
            trials[label].append(summary(data))
            print(
                f"{r:02d} {label} {trials[label][-1]['median_ms']:.3f} ms", flush=True
            )
            (args.output / "metadata.json").write_text(
                json.dumps(metadata, indent=2) + "\n"
            )
    metadata["end_utc"] = datetime.now(timezone.utc).isoformat()
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    result = {}
    for label, rows in all_rows.items():
        stats = summary(rows)
        errors = [
            abs(a["loss"] - b["loss"]) for a, b in zip(rows, all_rows["baseline"])
        ]
        stats["max_abs_loss_delta"] = max(errors)
        stats["median_gain_pct"] = 100 * (
            1 - stats["median_ms"] / result.get("baseline", stats)["median_ms"]
        )
        stats["mean_gain_pct"] = 100 * (
            1 - stats["mean_ms"] / result.get("baseline", stats)["mean_ms"]
        )
        stats["paired_wins"] = sum(
            a["median_ms"] < b["median_ms"]
            for a, b in zip(trials[label], trials["baseline"])
        )
        result[label] = stats
    (args.output / "summary.json").write_text(
        json.dumps({"summary": result, "trials": trials}, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
