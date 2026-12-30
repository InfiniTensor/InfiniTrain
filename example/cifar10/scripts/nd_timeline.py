"""Summarize a CUPTI trace from Nsight Systems SQLite in a native Perfetto timeline."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
import json
from pathlib import Path
import re
import sqlite3

from perfetto.protos.perfetto.trace import perfetto_trace_pb2 as proto

# Nsight globalTid contains the 24-bit OS thread ID below the global process ID.
TID_MASK = (1 << 24) - 1
STEP = re.compile(r"step/(\d+)/rank/(\d+)$")
GPU_TABLES = {
    "Kernel": ("CUPTI_ACTIVITY_KIND_KERNEL", "shortName,demangledName,0"),
    "Memcpy": ("CUPTI_ACTIVITY_KIND_MEMCPY", "copyKind,0,bytes"),
    "Memset": ("CUPTI_ACTIVITY_KIND_MEMSET", "value,0,bytes"),
}


@dataclass(frozen=True)
class Span:
    id: int
    start: int
    end: int
    tid: int
    name: str
    step: int = 0
    rank: int = 0


class IntervalIndex:
    """NVTX push/pop ranges on a thread may nest. Prefer the innermost match."""

    def __init__(self, ranges, nested=False):
        self.spans = sorted(ranges, key=lambda x: (x.start, -x.end))
        self.starts = [r.start for r in self.spans]
        self.parents = []
        stack = []
        for i, r in enumerate(self.spans):
            while stack and self.spans[stack[-1]].end <= r.start:
                stack.pop()
            self.parents.append(stack[-1] if stack and nested else -1)
            stack.append(i)

    def at(self, t):
        i = bisect_right(self.starts, t) - 1
        while i >= 0:
            r = self.spans[i]
            if t < r.end:
                return r
            i = self.parents[i]
        return None


def indexes(spans, nested=False):
    per_thread = defaultdict(list)
    for span in spans:
        per_thread[span.tid].append(span)
    return {tid: IntervalIndex(rs, nested) for tid, rs in per_thread.items()}


def annotations(db, tables, first, count):
    if "NVTX_EVENTS" not in tables:
        return [], [], []
    sql = """
        SELECT n.rowid, n.start, n.end, n.globalTid, coalesce(n.text,s.value)
        FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
        WHERE n.end > n.start AND EXISTS (
          SELECT 1 FROM NVTX_EVENTS d WHERE d.eventType = 75 AND d.text = 'InfiniTrain'
          AND (d.globalTid >> 24) = (n.globalTid >> 24) AND d.domainId = n.domainId)
        ORDER BY n.start
    """
    ranges = [Span(*row) for row in db.execute(sql)]
    steps, phases, ops, ranks = [], [], [], set()
    for r in ranges:
        m = STEP.fullmatch(r.name)
        if m:
            step, rank = map(int, m.groups())
            ranks.add(rank)
            if first <= step < first + count:
                steps.append(Span(r.id, r.start, r.end, r.tid, r.name, step, rank))
        elif r.name.startswith("phase/"):
            phases.append(Span(r.id, r.start, r.end, r.tid, r.name[6:]))
        else:
            ops.append(r)
    required = list(range(first, first + count))
    for rank in ranks:
        if sorted(r.step for r in steps if r.rank == rank) != required:
            raise ValueError(
                f"Rank {rank} does not have exactly one marker for each requested step {first}..{first + count - 1}"
            )
    return steps, phases, ops


def process_windows(db, tables):
    """Find each GPU process's captured time range without inferring training steps."""
    bounds = {}
    for table, _ in GPU_TABLES.values():
        if table not in tables:
            continue
        sql = f"SELECT globalPid, min(start), max(end) FROM {table} WHERE end > start GROUP BY globalPid"
        for pid, lo, hi in db.execute(sql):
            if pid in bounds:
                lo, hi = min(bounds[pid][0], lo), max(bounds[pid][1], hi)
            bounds[pid] = lo, hi
    for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if table not in tables:
            continue
        sql = f"SELECT (globalTid >> 24) << 24 AS pid, min(start), max(end) FROM {table} GROUP BY pid"
        for pid, lo, hi in db.execute(sql):
            if pid in bounds:
                bounds[pid] = min(bounds[pid][0], lo), max(bounds[pid][1], hi)
    os_pids = (
        dict(db.execute("SELECT globalPid,pid FROM PROCESSES"))
        if "PROCESSES" in tables
        else {}
    )
    return [
        Span(
            pid,
            lo,
            hi,
            pid,
            "CUDA capture",
            rank=os_pids.get(pid, (pid >> 24) & TID_MASK),
        )
        for pid, (lo, hi) in sorted(bounds.items())
    ]


@dataclass(frozen=True)
class Launch:
    tid: int
    correlation: int
    start: int
    end: int
    name: str
    step: Span
    phase: Span | None
    op: Span | None


@dataclass(frozen=True)
class Activity:
    start: int
    end: int
    device: int
    context: int
    stream: int
    correlation: int
    kind: str
    name: str
    full_name: str
    nbytes: int
    step: Span
    launch: Launch | None


def gpu_activities(db, tables, steps, phases, ops, marked):
    step_index, phase_index, op_index = (
        indexes(steps),
        indexes(phases),
        indexes(ops, nested=True),
    )
    empty = IntervalIndex([])
    pid_steps = {r.tid & ~TID_MASK: step_index[r.tid] for r in steps}
    if not steps:
        raise ValueError("No CUPTI kernel, memcpy, or memset records in the capture.")
    lo, hi = min(r.start for r in steps), max(r.end for r in steps)
    launches = defaultdict(list)
    for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if table not in tables:
            continue
        q = f"""SELECT a.globalTid,a.correlationId,a.start,a.end,s.value FROM {table} a
                JOIN StringIds s ON a.nameId=s.id WHERE a.start >= ? AND a.start < ?"""
        for tid, corr, start, end, name in db.execute(q, (lo, hi)):
            step = (
                step_index.get(tid, empty)
                if marked
                else pid_steps.get(tid & ~TID_MASK, empty)
            ).at(start)
            if step and corr:
                launches[(tid & ~TID_MASK, corr)].append(
                    Launch(
                        tid,
                        corr,
                        start,
                        end,
                        name,
                        step,
                        phase_index.get(tid, empty).at(start),
                        op_index.get(tid, empty).at(start),
                    )
                )
    names = dict(db.execute("SELECT id,value FROM StringIds"))
    kinds = (
        dict(db.execute("SELECT id,label FROM ENUM_CUDA_MEMCPY_OPER"))
        if "ENUM_CUDA_MEMCPY_OPER" in tables
        else {}
    )
    activities = []
    for kind, (table, columns) in GPU_TABLES.items():
        if table not in tables:
            continue
        q = f"""SELECT start,end,deviceId,contextId,streamId,correlationId,globalPid,{columns}
                FROM {table} WHERE start >= ? AND start < ? AND end > start"""
        for start, end, device, ctx, stream, corr, pid, key, full, nbytes in db.execute(
            q, (lo, hi)
        ):
            if pid not in pid_steps:
                continue
            candidates = launches.get((pid, corr), ())
            # Driver/runtime wrappers can report the same correlation. The innermost
            # preceding call is the most specific source on that host thread.
            launch = max(
                (x for x in candidates if x.start <= start),
                key=lambda x: x.start,
                default=None,
            )
            step = launch.step if launch else pid_steps[pid].at(start)
            if not step:
                continue
            if kind == "Kernel":
                name, full_name = names[key], names[full]
            elif kind == "Memcpy":
                name = full_name = "Memcpy " + kinds.get(key, str(key))
            else:
                name = full_name = "Memset"
            activities.append(
                Activity(
                    start,
                    end,
                    device,
                    ctx,
                    stream,
                    corr,
                    kind,
                    name,
                    full_name,
                    nbytes or 0,
                    step,
                    launch,
                )
            )
    if not activities:
        raise ValueError(
            "No GPU activities in the selected steps. Check CUDA tracing and the input database."
        )
    return sorted(activities, key=lambda a: (a.start, a.end))


def union_ns(events):
    total = 0
    right = -1
    for e in sorted(events, key=lambda a: a.start):
        total += max(0, e.end - max(right, e.start))
        right = max(right, e.end)
    return total


class Timeline:
    def __init__(self):
        self.trace = proto.Trace()
        self.packets = []
        self.next_track = 1

    def track(self, name, parent=0):
        uid = self.next_track
        self.next_track += 1
        descriptor = self.trace.packet.add().track_descriptor
        descriptor.uuid, descriptor.name = uid, name
        descriptor.parent_uuid = parent
        descriptor.sibling_order_rank = uid
        descriptor.child_ordering = proto.TrackDescriptor.EXPLICIT
        return uid

    def span(
        self,
        track,
        name,
        start,
        end,
        category,
        args=None,
        flow_ids=(),
        terminates=False,
    ):
        if end <= start:
            return
        for t, typ in [
            (start, proto.TrackEvent.TYPE_SLICE_BEGIN),
            (end, proto.TrackEvent.TYPE_SLICE_END),
        ]:
            packet = proto.TracePacket(timestamp=t, trusted_packet_sequence_id=1)
            event = packet.track_event
            event.type, event.track_uuid = typ, track
            if typ == proto.TrackEvent.TYPE_SLICE_BEGIN:
                event.name = name
                event.categories.append(category)
                for key, value in (args or {}).items():
                    annotation = event.debug_annotations.add(name=key)
                    if isinstance(value, int):
                        annotation.int_value = value
                    elif isinstance(value, float):
                        annotation.double_value = value
                    else:
                        annotation.string_value = str(value)
                if flow_ids:
                    (
                        event.terminating_flow_ids if terminates else event.flow_ids
                    ).extend(flow_ids)
            # Close the previous slice before opening the next at a shared timestamp.
            self.packets.append((t, typ == proto.TrackEvent.TYPE_SLICE_BEGIN, packet))

    def save(self, path):
        self.trace.packet.extend(
            p for _, _, p in sorted(self.packets, key=lambda row: row[:2])
        )
        path.write_bytes(self.trace.SerializeToString())


def stats(records):
    return {
        "activities": len(records),
        "kernels": sum(e.kind == "Kernel" for e in records),
        "active_ns": union_ns(records),
        "sum_activity_ns": sum(e.end - e.start for e in records),
        "copy_bytes": sum(e.nbytes for e in records if e.kind == "Memcpy"),
    }


def lane_for(ends, start):
    for i, end in enumerate(ends):
        if end <= start:
            return i
    return len(ends)


def activity_group(e):
    if e.kind != "Kernel":
        return e.name
    return "NCCL kernel" if e.name.lower().startswith("nccl") else "Kernel"


def convert(steps, phases, records, title, out, marked):
    view = Timeline()
    root = view.track(title)
    groups = defaultdict(list)
    for event in records:
        groups[event.step.id].append(event)
    phase_names = {x.id: x.name for x in phases}
    summary = []
    tracks = {}
    children = {}

    def lane(parent, name):
        key = (parent, name)
        if key not in children:
            children[key] = view.track(name, parent)
        return children[key]

    flows = defaultdict(list)
    next_flow = 1
    overview = "Training steps · wall time" if marked else "CUDA capture"
    group_names = [overview]
    if marked:
        group_names += ["CPU phases · NVTX", "GPU phases · activity envelope"]
    detail_name = "GPU operators" if marked else "GPU activity classes"
    group_names += [detail_name, "CUPTI · GPU streams", "CUDA launch APIs"]
    for rank in sorted({r.rank for r in steps}):
        owner = f"Rank {rank}" if marked else f"PID {rank}"
        parent = lane(root, owner)
        for name in group_names:
            tracks[rank, name] = lane(parent, f"{owner} · {name}")
    for step in sorted(steps, key=lambda r: (r.rank, r.step)):
        es = groups[step.id]
        if not es:
            raise ValueError(f"No GPU records on rank {step.rank}, step {step.step}")

        def track(name):
            return tracks[step.rank, name]

        totals = stats(es)
        identity = (
            {"rank": step.rank, "step": step.step} if marked else {"pid": step.rank}
        )
        step_info = {
            **identity,
            **totals,
            "wall_ns": step.end - step.start,
            "gpu_ids": sorted({e.device for e in es}),
        }
        if marked:
            step_info["unattributed"] = sum(
                not e.launch or not e.launch.phase for e in es
            )
        else:
            step_info["activity_classes"] = dict(Counter(activity_group(e) for e in es))
            step_info["without_cuda_api"] = sum(e.launch is None for e in es)
        summary.append(step_info)
        view.span(
            track(overview),
            f"Step {step.step}" if marked else "CUDA capture",
            step.start,
            step.end,
            "step" if marked else "capture",
            {
                **totals,
                **identity,
                "wall_ns": step.end - step.start,
            },
        )
        for r in phases:
            if r.tid == step.tid and step.start <= r.start < step.end:
                view.span(
                    track("CPU phases · NVTX"),
                    r.name,
                    r.start,
                    r.end,
                    "host_phase",
                    {"step": step.step, "nvtx_id": r.id},
                )
        by_device = defaultdict(list)
        for e in es:
            by_device[e.device].append(e)
        phase_stats = []
        for device, subset in sorted(by_device.items()):
            if not marked:
                continue
            by_phase = defaultdict(list)
            for e in subset:
                phase = e.launch.phase if e.launch else None
                by_phase[phase.id if phase else 0].append(e)
            phase_ends = []
            for phase_id, items in sorted(
                by_phase.items(), key=lambda pair: pair[1][0].start
            ):
                name = phase_names.get(phase_id, "Unattributed")
                start, end = items[0].start, max(x.end for x in items)
                row = {
                    "phase": name,
                    "device": device,
                    "span_ns": end - start,
                    **stats(items),
                }
                phase_stats.append(row)
                i = lane_for(phase_ends, start)
                if i == len(phase_ends):
                    phase_ends.append(0)
                phase_ends[i] = end
                parent = track("GPU phases · activity envelope")
                target = (
                    parent
                    if len(by_device) == 1 and i == 0
                    else lane(parent, f"GPU {device} · lane {i+1}")
                )
                view.span(
                    target,
                    name,
                    start,
                    end,
                    "gpu_phase",
                    {**row, "step": step.step, "nvtx_id": phase_id},
                )
        if marked:
            step_info["phases"] = phase_stats
        streams = defaultdict(list)
        for e in es:
            streams[e.device, e.context, e.stream].append(e)
        for (dev, ctx, sid), stream_events in sorted(streams.items()):
            label = f"GPU {dev} · context {ctx} · stream {sid}"
            kernel_track = lane(track("CUPTI · GPU streams"), label)
            op_track = lane(track(detail_name), label)

            def op_key(e):
                if not marked:
                    return (0, 0, activity_group(e))
                phase = e.launch.phase if e.launch else None
                op = e.launch.op if e.launch else None
                return (
                    phase.id if phase else 0,
                    op.id if op else 0,
                    op.name if op else (phase.name if phase else "Unattributed"),
                )

            # One envelope for consecutive work issued by the same invocation on
            # this stream. Repeated instances of Conv2d retain separate IDs.
            for (phase_id, op_id, name), block in groupby(stream_events, key=op_key):
                batch = list(block)
                details = dict(identity)
                if marked:
                    details.update(
                        phase=phase_names.get(phase_id, "Unattributed"),
                        nvtx_id=op_id or phase_id,
                    )
                view.span(
                    op_track,
                    name,
                    batch[0].start,
                    max(e.end for e in batch),
                    "gpu_operator" if marked else "gpu_activity_class",
                    {**details, **stats(batch)},
                )
            for e in stream_events:
                a = e.launch
                args = {
                    **identity,
                    "device": dev,
                    "context": ctx,
                    "stream": sid,
                    "cupti_correlation_id": e.correlation,
                    "full_name": e.full_name,
                    "raw_start_ns": e.start,
                    "raw_end_ns": e.end,
                }
                if marked:
                    args["phase"] = a.phase.name if a and a.phase else "Unattributed"
                if a and a.op:
                    args.update(operator=a.op.name, nvtx_id=a.op.id)
                if e.kind != "Kernel":
                    args["bytes"] = e.nbytes
                event_flows = ()
                if a:
                    event_flows = (next_flow,)
                    flows[a].append(next_flow)
                    next_flow += 1
                view.span(
                    kernel_track,
                    e.name,
                    e.start,
                    e.end,
                    e.kind,
                    args,
                    event_flows,
                    True,
                )
    # Nsight aligns the timestamps. Correlations connect host launches to GPU
    # activities. Runtime/driver calls may nest, so give overlapping calls lanes.
    api_ends = defaultdict(list)
    for a, activity_flows in sorted(flows.items(), key=lambda pair: pair[0].start):
        ends = api_ends[a.tid]
        i = lane_for(ends, a.start)
        if i == len(ends):
            ends.append(0)
        ends[i] = a.end
        name = f"Host TID {a.tid & TID_MASK}" + (f" · nested {i}" if i else "")
        tr = lane(tracks[a.step.rank, "CUDA launch APIs"], name)
        view.span(
            tr,
            a.name,
            a.start,
            a.end,
            "cuda_api",
            {
                "cupti_correlation_id": a.correlation,
                **({"step": a.step.step} if marked else {"pid": a.step.rank}),
            },
            activity_flows,
        )
    view.save(out)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--title", default="InfiniTrain ND Timeline")
    parser.add_argument(
        "--first-step", type=int, help="first annotated step (default 11)"
    )
    parser.add_argument(
        "--steps", type=int, help="number of annotated steps (default 3)"
    )
    args = parser.parse_args()
    first = 11 if args.first_step is None else args.first_step
    count = 3 if args.steps is None else args.steps
    if min(count, first) < 1:
        parser.error("step numbers and counts must be positive")
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        tables = {
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        steps, phases, ops = annotations(db, tables, first, count)
        marked = bool(steps)
        if not marked:
            if args.first_step is not None or args.steps is not None:
                parser.error(
                    "Step selection requires InfiniTrain NVTX step markers. Omit --first-step and --steps for the full CUDA capture."
                )
            steps, phases, ops = process_windows(db, tables), [], []
        records = gpu_activities(db, tables, steps, phases, ops, marked)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        summary = convert(steps, phases, records, args.title, args.output, marked)
    document = {
        "source": args.database.name,
        "mode": "training_steps" if marked else "cuda_capture",
        "activity_counts": dict(Counter(r.kind for r in records)),
    }
    if marked:
        document.update(first_step=first, step_count=count, ranks=summary)
    else:
        document["processes"] = summary
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(document, indent=2) + "\n"
    )
    units = "rank-steps" if marked else "processes"
    print(f"{args.output}: {len(records)} GPU activities, {len(steps)} {units}")


if __name__ == "__main__":
    main()
