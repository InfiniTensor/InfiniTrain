"""Resolve Nsight's Kernel2 events in the exact graph intervals used for timing."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3


def resolve(path, data):
    if hashlib.sha256(path.read_bytes()).hexdigest() != data["database_sha256"]:
        raise ValueError(f"Different trace for {path.name}")
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        names = {}
        for dev, start, end, stream, full in db.execute(
            """SELECT k.deviceId,k.start,k.end,k.streamId,d.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
            JOIN StringIds AS s ON k.shortName=s.id
            JOIN StringIds AS d ON k.demangledName=d.id
            WHERE k.graphNodeId>0 AND s.value='Kernel2'"""
        ):
            key = str(dev), start, end, stream
            if key in names:
                raise ValueError(f"Ambiguous Kernel2 match: {key}")
            names[key] = full
    finally:
        db.close()
    events = {}
    for dev, steps in data["devices"].items():
        events[dev] = [
            [a, b, s, names[dev, a, b, s]]
            for rows in steps
            for a, b, s, name in rows
            if name == "Kernel2"
        ]
    return dict(database_sha256=data["database_sha256"], events=events)


def summarize(trace, data, details):
    if (
        details["database_sha256"] != data["database_sha256"]
        or details["events"].keys() != data["devices"].keys()
    ):
        raise ValueError(f"Different trace metadata for {trace}")
    records = []
    for dev, steps in sorted(data["devices"].items()):
        expected = [
            [a, b, s] for rows in steps for a, b, s, name in rows if name == "Kernel2"
        ]
        actual = details["events"][dev]
        if [row[:3] for row in actual] != expected:
            raise ValueError(f"Different Kernel2 events for {trace} rank {dev}")
        counts = Counter()
        nanos = Counter()
        for start, end, stream, name in actual:
            counts[name] += 1
            nanos[name] += end - start
        for name, ns in sorted(nanos.items(), key=lambda item: (-item[1], item[0])):
            records.append(
                dict(
                    trace=trace,
                    rank=dev,
                    steps=len(steps),
                    demangled=name,
                    calls=counts[name],
                    total_ns=ns,
                    mean_ms=ns / len(steps) / 1e6,
                )
            )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path, nargs="+")
    parser.add_argument(
        "--intervals",
        type=Path,
        help="folder containing compact intervals, defaults to trace folder",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for path in args.sqlite:
        base = (args.intervals or path.parent) / path.stem
        data = json.loads(
            gzip.decompress(base.with_suffix(".intervals.json.gz").read_bytes())
        )
        details = resolve(path, data)
        rows = summarize(path.stem, data, details)
        dst = args.output / (path.stem + ".kernel2.json.gz")
        with dst.open("xb") as f:
            f.write(
                gzip.compress(
                    json.dumps(details, separators=(",", ":")).encode(), mtime=0
                )
            )
        for dev in sorted(data["devices"]):
            dev_rows = [r for r in rows if r["rank"] == dev]
            print(
                path.name,
                dev,
                len(dev_rows),
                "variants",
                sum(r["calls"] for r in dev_rows),
                "calls",
                sum(r["mean_ms"] for r in dev_rows),
                "ms/replay",
            )


if __name__ == "__main__":
    main()
