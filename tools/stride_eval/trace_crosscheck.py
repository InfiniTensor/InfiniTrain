"""Check NVTX measurements against CUDA runtime launch correlation.

One Nsight Systems SQLite export per single-process executable. Report
both GPU timestamp containment and CPU-launch attribution. Never move
events across boundaries silently.
"""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3


def inspect(db, label, expected):
    intervals = db.execute(
        "SELECT start,end FROM NVTX_EVENTS WHERE text=? ORDER BY start", (label,)
    ).fetchall()
    if (
        len(intervals) != expected
        or any(a is None or b is None or a >= b for a, b in intervals)
        or any(a[1] > b[0] for a, b in zip(intervals, intervals[1:]))
    ):
        raise ValueError(f"Unexpected {label} ranges")
    tables = {
        r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
        raise ValueError("Kernel table missing")
    (nproc,) = db.execute(
        "SELECT count(DISTINCT globalPid) FROM CUPTI_ACTIVITY_KIND_KERNEL"
    ).fetchone()
    if nproc != 1:
        raise ValueError("Expected one profiled process")
    trials = [dict() for _ in intervals]
    for name in ("KERNEL", "MEMCPY", "MEMSET"):
        table = f"CUPTI_ACTIVITY_KIND_{name}"
        if table not in tables:
            # Nsight omits empty activity tables. Mark unavailable explicitly.
            for trial in trials:
                trial[name.lower()] = None
            continue
        sql = (
            "SELECT d.rowid, d.start, d.end, r.start, r.end, d.correlationId "
            f"FROM {table} d LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r "
            "ON d.correlationId=r.correlationId"
        )
        events = db.execute(sql).fetchall()
        if len({x[0] for x in events}) != len(events):
            raise ValueError("Ambiguous runtime correlation")
        for trial, (start, end) in zip(trials, intervals, strict=True):
            contained = launched = overlap = 0
            differences = []
            for _, begin, stop, issue, returned, corr in events:
                inside = begin >= start and stop <= end
                attributed = issue is not None and issue >= start and returned <= end
                contained += int(inside)
                launched += int(attributed)
                overlap += int(begin < end and stop > start)
                if inside != attributed:
                    differences.append(
                        dict(
                            correlation_id=corr,
                            gpu_start_rel_ns=begin - start,
                            gpu_end_minus_range_end_ns=stop - end,
                            contained=inside,
                            launched=attributed,
                        )
                    )
            trial[name.lower()] = dict(
                contained=contained,
                launched=launched,
                overlap=overlap,
                differences=differences,
            )
    return trials


def analyze(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        is_view = db.execute(
            "SELECT count(*) FROM NVTX_EVENTS WHERE text='views'"
        ).fetchone()[0]
        if not is_view:
            return {"measured_step": inspect(db, "measured_step", 5)}
        view = inspect(db, "views", 1)
        control = inspect(db, "dense/neg", 1)
        if not db.execute(
            "SELECT a.end<=b.start FROM NVTX_EVENTS a JOIN NVTX_EVENTS b "
            "ON a.text='views' AND b.text='dense/neg'"
        ).fetchone()[0]:
            raise ValueError("Expected a dense control after the views")
        if control[0]["kernel"]["launched"] != 1024:
            raise ValueError("Expected 1024 control launches")
        return {"views": view, "dense/neg": control}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sqlite", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if len({f.name for f in args.sqlite}) != len(args.sqlite):
        p.error("expected unique trace names")
    report = {f.name: analyze(f) for f in args.sqlite}
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(report, target, indent=2)
        target.write("\n")


if __name__ == "__main__":
    main()
