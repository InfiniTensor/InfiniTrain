"""Measure adjacent full training replays in a single-rank Nsight Systems trace."""

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import median


def has_graph_records(db):
    return bool(
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_GRAPH_TRACE'"
        ).fetchone()
        and db.execute(
            "SELECT 1 FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE LIMIT 1"
        ).fetchone()
    )


def intervals(db, batch, batches, skip):
    # Restrict to one process and the initial full batches. Tail and evaluation
    # launches have different copy sizes and must not enter the sample.
    source = "GRAPH_TRACE" if has_graph_records(db) else "KERNEL"
    launches = db.execute(
        f"""
        SELECT r.globalTid, r.start, r.end, min(k.start), max(k.end), count(*)
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        JOIN StringIds s ON r.nameId=s.id
        JOIN CUPTI_ACTIVITY_KIND_{source} k ON k.correlationId=r.correlationId
            AND k.globalPid=(r.globalTid & ~16777215)
        WHERE s.value LIKE 'cudaGraphLaunch%'
        GROUP BY r.globalTid, r.correlationId ORDER BY r.start LIMIT ?
        """,
        (batches,),
    ).fetchall()
    if len(launches) != batches or len({(r[0], r[5]) for r in launches}) != 1:
        raise ValueError("Expected consecutive full replays from one CUDA thread")
    tid = launches[0][0]
    copies = db.execute(
        """
        SELECT r.start, m.start, m.end, m.copyKind, m.bytes
        FROM CUPTI_ACTIVITY_KIND_MEMCPY m
        JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId=m.correlationId
            AND m.globalPid=(r.globalTid & ~16777215)
        JOIN StringIds s ON r.nameId=s.id
        WHERE r.globalTid=? AND coalesce(m.graphNodeId,0)=0
          AND s.value LIKE 'cudaMemcpyAsync%' AND r.start >= ? ORDER BY r.start
        """,
        (tid, launches[0][1]),
    ).fetchall()
    # One scalar per replay, submitted in training order. A delayed CPU can
    # enqueue a read even after the next graph has finished. Do not attribute
    # that copy to a different step, or silently drop the delayed pair.
    losses = [
        (host, start, end)
        for host, start, end, kind, size in copies
        if kind == 2 and size == 4
    ]
    if len(losses) < batches - 1:
        raise ValueError("Incomplete loss trace")
    prep, reports = [], []
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='NVTX_EVENTS'").fetchone():
        for name, records in (("PrepareBatch", prep), ("ReportStep", reports)):
            records.extend(
                db.execute(
                    """SELECT start,end FROM NVTX_EVENTS
                       WHERE globalTid=? AND text=? ORDER BY start""",
                    (tid, f"phase/{name}"),
                )
            )
        if reports and len(reports) < batches - 1:
            raise ValueError("Incomplete report trace")
    for i in range(skip, batches - 1):
        a, b = launches[i : i + 2]
        # Match inputs to their CPU submission and loss to the completed
        # replay. Selecting by GPU start alone would discard gap copies.
        row = defaultdict(list)
        for host, start, end, kind, size in copies:
            if a[1] <= host < b[1] and kind == 1:
                if size == batch * 3 * 32 * 32 * 4:
                    row["images_h2d"].append((start, end))
                if size == batch * 8:
                    row["labels_h2d"].append((start, end))
        host, start, end = losses[i]
        if host < a[1] or (i + 2 < batches and host >= launches[i + 2][1]):
            raise ValueError(f"Unexpected loss submission for step {i + 1}")
        row["loss_d2h"].append((start, end))
        if prep:
            row["prepare_cpu"] = [(x, y) for x, y in prep if a[1] <= x < b[1]]
        if reports:
            row["report_cpu"].append(reports[i])
        yield a, b, row


def summarize(db, batch, batches, skip):
    gaps, leads = [], []
    entered = 0
    counts = defaultdict(int)
    durations = defaultdict(list)
    previous = None
    two_ahead = 0
    for i, (a, b, row) in enumerate(intervals(db, batch, batches, 0)):
        if i < skip:
            previous = a
            continue
        gaps.append(b[3] - a[4])
        entered += b[1] < a[4]
        leads.append(a[4] - b[2])
        for name in (
            "images_h2d",
            "labels_h2d",
            "loss_d2h",
            "prepare_cpu",
            "report_cpu",
        ):
            if name.endswith("_cpu") and name not in row:
                continue
            if len(row[name]) != 1:
                raise ValueError(f"Expected one {name} for pair {skip + len(gaps)}")
            start, end = row[name][0]
            durations[name].append(end - start)
            graph = b if name in ("loss_d2h", "report_cpu") else a
            covered = graph[3] <= start < end <= graph[4]
            if (
                name == "prepare_cpu"
                and previous
                and previous[3] <= start < end <= previous[4]
            ):
                two_ahead += 1
                covered = True
            counts[name] += covered
        previous = a
    return dict(
        window="graph" if has_graph_records(db) else "kernels",
        pairs=len(gaps),
        entered_early=entered,
        submitted_early=sum(x > 0 for x in leads),
        median_lead_us=median(leads) / 1000,
        median_gap_us=median(gaps) / 1000,
        max_gap_us=max(gaps) / 1000,
        inside_replay=counts,
        median_duration_us={
            name: median(values) / 1000 for name, values in durations.items()
        },
        prepared_two_ahead=two_ahead,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--full-batches", type=int, default=48)
    parser.add_argument("--skip", type=int, default=3)
    args = parser.parse_args()
    if args.batch < 1 or not 0 <= args.skip <= args.full_batches - 2:
        parser.error("Require a positive batch size and at least two retained steps")
    with sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True) as db:
        report = summarize(db, args.batch, args.full_batches, args.skip)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
