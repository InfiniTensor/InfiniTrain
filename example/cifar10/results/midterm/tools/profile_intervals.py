"""Extract the last 14 native graph replays. No CUDA profiler is needed to check the compact intervals."""

import argparse
import gzip
import hashlib
import json
import sqlite3
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path


def extract(path, steps):
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    groups = defaultdict(list)
    for dev, cid, start, end, stream, name in db.execute("""
        SELECT k.deviceId, k.correlationId,k.start,k.end,k.streamId,s.value
        FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
        JOIN StringIds AS s ON k.shortName=s.id WHERE k.graphNodeId>0"""):
        groups[dev, cid].append((start, end, stream, name))
    for kind in ("MEMCPY", "MEMSET"):
        for dev, cid, start, end, stream in db.execute(
            f"SELECT deviceId,correlationId,start,end,streamId FROM CUPTI_ACTIVITY_KIND_{kind} WHERE graphNodeId>0"
        ):
            if (dev, cid) in groups:
                groups[dev, cid].append((start, end, stream, kind))
    result = {}
    for dev in (0, 1):
        cids = sorted(
            (cid for d, cid in groups if d == dev), key=lambda c: min(groups[dev, c])[0]
        )[-steps:]
        if len(cids) != steps:
            raise ValueError(f"device {dev}, expected {steps} replays, got {len(cids)}")
        result[str(dev)] = [sorted(groups[dev, c]) for c in cids]
    return dict(
        database_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), devices=result
    )


def span(intervals):
    total = 0
    end = 0
    for a, b in sorted(intervals):
        total += max(0, b - max(end, a))
        end = max(end, b)
    return total


def marked(name):
    return "nccl" in name.lower()


def summarize(rows):
    out = {}
    for dev, calls in rows["devices"].items():
        names = Counter()
        per_step = []
        for step in calls:

            def intervals(choose):
                return [(a, b) for a, b, _, name in step if choose(name)]

            def measure(choose):
                return span(intervals(choose))

            for a, b, _, name in step:
                names[name] += b - a
            reduction = intervals(lambda k: marked(k) and "AllReduce" in k)
            broadcast = intervals(lambda k: marked(k) and "Broadcast" in k)
            compute = intervals(
                lambda k: not marked(k) and k not in ("MEMCPY", "MEMSET")
            )
            if not reduction or not broadcast:
                raise ValueError("NCCL kernels missing")
            overlap = span(compute) + span(reduction) - span(compute + reduction)
            data = dict(
                graph=(max(b for _, b, _, _ in step) - step[0][0]),
                allreduce=span(reduction),
                broadcast=span(broadcast),
                nccl=measure(marked),
                compute=span(compute),
                overlap=overlap,
                allreduce_without_compute=span(reduction) - overlap,
                optimizer=measure(lambda k: "Sgd" in k or "SGD" in k),
                copies=measure(lambda k: k in ("MEMCPY", "MEMSET")),
            )
            per_step.append({k: v / 1e6 for k, v in data.items()})
        fields = {k: st.median([s[k] for s in per_step]) for k in per_step[0]}
        out[dev] = dict(
            steps=len(calls),
            allreduce_calls=len(reduction),
            broadcast_calls=len(broadcast),
            median_ms=fields,
            mean_kernel_ms={k: v / len(calls) / 1e6 for k, v in names.most_common()},
            samples=per_step,
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, nargs="+")
    p.add_argument("--steps", type=int, default=14)
    a = p.parse_args()
    for orig in a.source:
        if orig.suffix == ".sqlite":
            data = extract(orig.resolve(), a.steps)
            base = orig.with_suffix("")
            base.with_suffix(".intervals.json.gz").write_bytes(
                gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
            )
        else:
            data = json.loads(gzip.decompress(orig.read_bytes()))
            base = orig.parent / orig.name.removesuffix(".intervals.json.gz")
        result = summarize(data)
        base.with_suffix(".profile.json").write_text(
            json.dumps(result, indent=1, allow_nan=False) + "\n"
        )
        for dev, r in result.items():
            print(
                base.name,
                dev,
                r["allreduce_calls"],
                *(f"{k}={v:.3f}" for k, v in r["median_ms"].items()),
            )


if __name__ == "__main__":
    main()
