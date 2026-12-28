"""Summarize all GPU work inside completed measured_step NVTX ranges."""

import argparse
import collections
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
import statistics

# Match both old operators and replacement kernels. A join moves values,
# even if it also combines three gradients. Address tables are counted apart.
MOVEMENT = re.compile(
    r"Slice|Narrow|Transpose|Permute|CopyStrided|Contiguous|JoinThree|Split|Chunk|"
    r"RepeatInterleave|Concat|Stack|Reorder|Gather|Scatter|CopyKernel"
)


def analyze(path, label="measured_step"):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return summarize(db, path.name, label)


def summarize(db, filename, label):
    rows = db.execute(
        "SELECT start,end FROM NVTX_EVENTS WHERE text=? ORDER BY start",
        (label,),
    ).fetchall()
    if (
        not rows
        or any(a is None or b is None or a >= b for a, b in rows)
        or any(a[1] > b[0] for a, b in zip(rows, rows[1:]))
    ):
        raise ValueError(f"Need non-overlapping completed {label} ranges")
    names = {
        x[0] for x in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    if label == "views":
        # An empty view range is meaningful only if the immediately following
        # dense control captured GPU work in this very same trace.
        if len(rows) != 1:
            raise ValueError("Expected one view interval per trace")
        control = db.execute(
            "SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN NVTX_EVENTS n "
            "ON k.start>=n.start AND k.end<=n.end WHERE n.text='dense/neg' "
            "AND n.start>=?",
            (rows[0][1],),
        ).fetchone()[0]
        if not control:
            raise RuntimeError("No CUDA control work in the view trace")
    steps = []
    for start, end in rows:
        kernels = {}
        for name, calls, ns in db.execute(
            "SELECT s.value, count(*), sum(k.end-k.start) "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName "
            "WHERE k.start>=? AND k.end<=? GROUP BY s.value ORDER BY s.value",
            (start, end),
        ):
            kernels[name] = {"calls": calls, "us": ns / 1000}
        if not kernels and label != "views":
            raise RuntimeError("Profile contains no in-range CUDA kernels")
        moves = {k: v for k, v in kernels.items() if MOVEMENT.search(k)}
        transfers = collections.defaultdict(lambda: {"calls": 0, "bytes": 0})
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in names:
            for kind, count, size in db.execute(
                "SELECT copyKind,count(*),sum(bytes) FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                "WHERE start>=? AND end<=? GROUP BY copyKind",
                (start, end),
            ):
                transfer_kind = {1: "H2D", 2: "D2H", 8: "D2D", 10: "P2P"}.get(
                    kind, f"kind{kind}"
                )
                transfers[transfer_kind] = {"calls": count, "bytes": size}
        steps.append(
            {
                "kernels": kernels,
                "movement": sorted(moves),
                "move_calls": sum(x["calls"] for x in moves.values()),
                "move_us": sum(x["us"] for x in moves.values()),
                "address_tables": kernels.get("BatchPointers", {}).get("calls", 0),
                "kernel_calls": sum(x["calls"] for x in kernels.values()),
                "kernel_us": sum(x["us"] for x in kernels.values()),
                "transfers": dict(transfers),
                "range_ns": [start, end],
            }
        )
    summary = {
        key: statistics.mean(s[key] for s in steps)
        for key in (
            "move_calls",
            "move_us",
            "address_tables",
            "kernel_calls",
            "kernel_us",
        )
    }
    summary["mean_d2d_calls"] = statistics.mean(
        step["transfers"].get("D2D", {}).get("calls", 0) for step in steps
    )
    if label == "views":
        summary["dense_control_kernels"] = control
    return {"file": filename, "summary": summary, "steps": steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path, nargs="+", help="baseline then variants")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--range", choices=["measured_step", "views"], default="measured_step"
    )
    args = parser.parse_args()
    result = [analyze(path, args.range) for path in args.sqlite]
    baseline = result[0]["summary"]["move_calls"]
    for run in result:
        s = run["summary"]
        if baseline:
            s["movement_reduction_pct"] = 100 * (1 - s["move_calls"] / baseline)
        print(run["file"], len(run["steps"]), json.dumps(s))
    args.output.write_text(
        json.dumps(
            {"range": args.range, "movement_filter": MOVEMENT.pattern, "runs": result},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
