#!/usr/bin/env python3
"""Compare movement kernel counts across three transparent calibres.

Calibre 1: Legacy movement op names (SliceForward, SliceBackward,
           TransposeForward, TransposeBackward).
Calibre 2: All logical/replacement movement ops (Calibre 1 +
           RepeatInterleave*, Stack*, Concat*, Split*, StridedCopy,
           ContiguousCopy + LayoutFeedback materialization/write-back events).
Calibre 3 (hardware trace): Physical GPU stream kernel + H2D/D2D memcpy counts
           from MetaX mcTracer JSON (or .json.gz) traces.

Fail-closed guarantees:
- Exits non-zero if baseline count is zero, files/tags are missing, or
  Calibre-1 / Calibre-2 reduction is below --min-reduction (default 0.90).
- If --candidate-stderr is passed with --require-feedback-log, the file MUST
  exist, contain completed finite training step records, and carry explicit
  [LayoutFeedbackStatus] enabled=1 instrumentation markers.
- If --baseline-trace or --candidate-trace is passed, BOTH must exist, contain
  positive non-empty GPU stream compute activity, have positive baseline
  physical movement kernels, and meet --min-reduction.
"""

import argparse
import gzip
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

CAL1_OPS = {
    "SliceForward",
    "SliceBackward",
    "TransposeForward",
    "TransposeBackward",
}
CAL2_EXTRA_OPS = {
    "RepeatInterleaveForward",
    "RepeatInterleaveBackward",
    "StackForward",
    "StackBackward",
    "ConcatForward",
    "ConcatBackward",
    "SplitForward",
    "SplitBackward",
    "StridedCopy",
    "ContiguousCopy",
}
ROW_RE = re.compile(
    r"^(\S+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+(\d+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s*$"
)
STEP_LOSS_RE = re.compile(r"\bstep\s+(\d+)/(\d+)\s+\|\s+train loss\s+(\S+)")
FEEDBACK_SUMMARY_RE = re.compile(r"\[LayoutFeedbackSummary\]\s+total=(\d+)")


def parse_profiler_report(path: Path, tag: str) -> dict:
    """Parse one Profiler report section (e.g. Step_1)."""
    if not path.exists():
        raise FileNotFoundError(f"Profiler report not found: {path}")
    counts: dict[str, int] = {}
    dev_us: dict[str, int] = {}
    host_us: dict[str, int] = {}
    peak_mb = None
    in_tag = False
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if line.startswith("Tag: "):
                in_tag = line == f"Tag: {tag}"
                continue
            if not in_tag:
                continue
            if line.startswith("Peak Device Memory Usage:"):
                m = re.search(r"(\d+)\s*MB", line)
                if m:
                    peak_mb = int(m.group(1))
                continue
            m = ROW_RE.match(line)
            if m:
                name = m.group(1)
                counts[name] = int(m.group(2))
                host_us[name] = int(m.group(3))
                dev_us[name] = int(m.group(5))
    if not counts:
        raise ValueError(f"Tag {tag!r} not found or empty in {path}")
    return {
        "counts": counts,
        "dev_us": dev_us,
        "host_us": host_us,
        "peak_mb": peak_mb,
        "total_dispatches": sum(counts.values()),
        "total_dev_us": sum(dev_us.values()),
        "total_host_us": sum(host_us.values()),
    }


def count_feedback_events(stderr_path: Path | None) -> tuple[int, bool, bool]:
    """Count [LayoutFeedback] lines in candidate stderr.

    Returns (count, completed_training_steps, instrumentation_enabled).
    Raises FileNotFoundError if a path was supplied but does not exist.
    """
    if stderr_path is None:
        return 0, False, False
    if not stderr_path.exists():
        raise FileNotFoundError(f"Candidate stderr log not found: {stderr_path}")
    total = 0
    reported_total: int | None = None
    instrumentation_enabled = False
    completed_steps: set[int] = set()
    expected_total: int | None = None
    with open(stderr_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if "[LayoutFeedback]" in line:
                total += 1
                instrumentation_enabled = True
            if "[LayoutFeedbackStatus] enabled=1" in line:
                instrumentation_enabled = True
            sm = FEEDBACK_SUMMARY_RE.search(line)
            if sm:
                reported_total = int(sm.group(1))
                instrumentation_enabled = True
            m = STEP_LOSS_RE.search(line)
            if m:
                step_id, step_total = int(m.group(1)), int(m.group(2))
                try:
                    loss_val = float(m.group(3))
                except ValueError as exc:
                    raise ValueError(
                        f"Non-numeric loss in {stderr_path}: {m.group(3)}"
                    ) from exc
                if not math.isfinite(loss_val):
                    raise ValueError(f"Non-finite loss in {stderr_path}: {m.group(3)}")
                completed_steps.add(step_id)
                expected_total = step_total
    if reported_total is not None and reported_total != total:
        raise ValueError(
            f"LayoutFeedback summary mismatch in {stderr_path}: "
            f"lines={total}, summary={reported_total}"
        )
    steps_ok = (
        bool(completed_steps)
        and expected_total is not None
        and expected_total > 0
        and expected_total in completed_steps
    )
    return total, steps_ok, instrumentation_enabled


def _load_json_maybe_gz(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Trace file not found: {path}")
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def parse_mctracer(trace_path: Path, steps: int) -> dict:
    """Parse physical stream movement kernels and HTOD memcpys from mcTracer."""
    if steps <= 0:
        raise ValueError(f"trace_steps must be positive, got {steps}")
    data = _load_json_maybe_gz(trace_path)
    events = data.get("traceEvents", data) if isinstance(data, dict) else data
    if not isinstance(events, list):
        raise ValueError(f"Invalid trace format in {trace_path}")
    stream_ev = [
        e
        for e in events
        if isinstance(e, dict) and e.get("cat") == "1" and e.get("ph") == "X"
    ]
    if not stream_ev:
        raise ValueError(f"mcTracer trace has zero GPU stream events: {trace_path}")
    cats: Counter[str] = Counter()
    gpu_kernel_events = 0
    for e in stream_ev:
        low = str(e.get("name", "")).lower()
        pid = e.get("pid")
        if pid == 2:
            gpu_kernel_events += 1
            if "sliceforward" in low:
                cats["SliceForwardKernel"] += 1
            elif "slicebackward" in low:
                cats["SliceBackwardKernel"] += 1
            elif "transposeforward" in low or "transposebackward" in low:
                cats["TransposeKernel"] += 1
            elif "repeatinterleaveforward" in low:
                cats["RepeatInterleaveForwardKernel"] += 1
            elif "repeatinterleavebackward" in low:
                cats["RepeatInterleaveBackwardKernel"] += 1
            elif "stackforward" in low:
                cats["StackForwardKernel"] += 1
            elif "stackbackward" in low:
                cats["StackBackwardKernel"] += 1
            elif "concatforward" in low:
                cats["ConcatForwardKernel"] += 1
            elif "concatbackward" in low:
                cats["ConcatBackwardKernel"] += 1
            elif "splitforward" in low:
                cats["SplitForwardKernel"] += 1
            elif "splitbackward" in low:
                cats["SplitBackwardKernel"] += 1
            elif "stridedcopy" in low or "contiguous" in low:
                cats["StridedCopyOrContiguousKernel"] += 1
            elif "fillkernel" in low:
                cats["FillKernel"] += 1
            elif "mcblas" in low or "mck_" in low:
                cats["mcBLAS_GEMM"] += 1
        elif pid == 3:
            if "memcpy htod(device,device)" in low:
                cats["memcpy_HTOD_metadata"] += 1
                cats["memcpy_HTOD"] += 1
            elif "memcpy htod" in low:
                cats["memcpy_HTOD"] += 1
            elif "memcpy d" in low:
                cats["memcpy_D2D_or_D2H"] += 1
    movement_keys = (
        "SliceForwardKernel",
        "SliceBackwardKernel",
        "TransposeKernel",
        "RepeatInterleaveForwardKernel",
        "RepeatInterleaveBackwardKernel",
        "StackForwardKernel",
        "StackBackwardKernel",
        "ConcatForwardKernel",
        "ConcatBackwardKernel",
        "SplitForwardKernel",
        "SplitBackwardKernel",
        "StridedCopyOrContiguousKernel",
    )
    explicit_phys = sum(cats[k] for k in movement_keys)
    non_movement_kernels = gpu_kernel_events - explicit_phys
    if gpu_kernel_events <= 0 or non_movement_kernels <= 0:
        raise ValueError(
            f"mcTracer trace lacks non-movement GPU compute kernels: {trace_path}"
        )
    return {
        "file": str(trace_path),
        "steps": steps,
        "total_stream_events": len(stream_ev),
        "gpu_kernel_events": gpu_kernel_events,
        "non_movement_gpu_kernels": non_movement_kernels,
        "explicit_movement_kernels_total": explicit_phys,
        "explicit_movement_kernels_per_step": round(explicit_phys / steps, 2),
        "memcpy_htod_metadata_total": cats["memcpy_HTOD_metadata"],
        "memcpy_htod_total": cats["memcpy_HTOD"],
        "memcpy_htod_per_step": round(cats["memcpy_HTOD"] / steps, 2),
        "breakdown": dict(cats),
    }


def summarize_report(rep: dict, feedback_events: int) -> dict:
    c = rep["counts"]
    d = rep["dev_us"]
    cal1_cnt = sum(c.get(op, 0) for op in CAL1_OPS)
    cal1_dev_ms = sum(d.get(op, 0) for op in CAL1_OPS) / 1000.0
    cal2_ops = CAL1_OPS | CAL2_EXTRA_OPS
    cal2_profiler_cnt = sum(c.get(op, 0) for op in cal2_ops)
    # Conservative upper bound: add feedback_events on top of profiler counts so
    # untracked span-copy fallbacks cannot hide movement work.
    cal2_cnt = cal2_profiler_cnt + feedback_events
    cal2_dev_ms = sum(d.get(op, 0) for op in cal2_ops) / 1000.0
    return {
        "cal1_count": cal1_cnt,
        "cal1_dev_ms": round(cal1_dev_ms, 3),
        "cal1_dev_pct": round(
            100.0 * cal1_dev_ms * 1000.0 / max(rep["total_dev_us"], 1), 2
        ),
        "cal2_profiler_count": cal2_profiler_cnt,
        "cal2_count": cal2_cnt,
        "cal2_dev_ms": round(cal2_dev_ms, 3),
        "cal2_dev_pct": round(
            100.0 * cal2_dev_ms * 1000.0 / max(rep["total_dev_us"], 1), 2
        ),
        "feedback_events": feedback_events,
        "total_dispatches": rep["total_dispatches"],
        "total_dev_ms": round(rep["total_dev_us"] / 1000.0, 3),
        "peak_mb": rep["peak_mb"],
        "per_op": {op: c.get(op, 0) for op in sorted(cal2_ops) if c.get(op, 0) > 0},
    }


def evaluate_kernel_counts(
    baseline_report: Path,
    candidate_report: Path,
    tag: str = "Step_1",
    candidate_stderr: Path | None = None,
    baseline_trace: Path | None = None,
    candidate_trace: Path | None = None,
    trace_steps: int = 2,
    min_reduction: float = 0.90,
    require_trace: bool = False,
    require_feedback_log: bool = False,
) -> dict:
    """Evaluate movement-kernel reduction across Calibres 1, 2, and (optional) 3."""
    if bool(baseline_trace) != bool(candidate_trace):
        raise ValueError(
            "Both --baseline-trace and --candidate-trace must be supplied together"
        )
    if require_trace and not (baseline_trace and candidate_trace):
        raise ValueError("Calibre-3 hardware traces are required but not provided")
    if require_feedback_log and candidate_stderr is None:
        raise ValueError("Candidate stderr log is required for feedback verification")

    base = summarize_report(parse_profiler_report(baseline_report, tag), 0)
    cand_fb, steps_confirmed, fb_enabled = count_feedback_events(candidate_stderr)
    if require_feedback_log:
        if not steps_confirmed:
            raise ValueError(
                f"Candidate stderr log {candidate_stderr} lacks completed "
                f"training step records"
            )
        if not fb_enabled:
            raise ValueError(
                f"Candidate stderr log {candidate_stderr} lacks "
                f"LayoutFeedback instrumentation confirmation"
            )
    cand = summarize_report(parse_profiler_report(candidate_report, tag), cand_fb)

    if base["cal1_count"] <= 0 or base["cal2_count"] <= 0:
        raise ValueError("Baseline movement count must be positive")
    if cand["total_dispatches"] <= cand["cal2_profiler_count"]:
        raise ValueError("Candidate profiler report lacks non-movement compute ops")

    cal1_red = 1.0 - cand["cal1_count"] / base["cal1_count"]
    cal2_red = 1.0 - cand["cal2_count"] / base["cal2_count"]
    passed = cal1_red >= min_reduction and cal2_red >= min_reduction

    result: dict = {
        "tag": tag,
        "baseline": base,
        "candidate": cand,
        "feedback_log_confirmed": steps_confirmed and fb_enabled,
        "cal1_reduction": round(cal1_red, 6),
        "cal2_reduction": round(cal2_red, 6),
        "min_reduction": min_reduction,
        "pass": passed,
    }

    if baseline_trace and candidate_trace:
        t_base = parse_mctracer(baseline_trace, trace_steps)
        t_cand = parse_mctracer(candidate_trace, trace_steps)
        if t_base["explicit_movement_kernels_total"] <= 0:
            raise ValueError("Baseline mcTracer has zero explicit movement kernels")
        phys_red = (
            1.0
            - t_cand["explicit_movement_kernels_total"]
            / t_base["explicit_movement_kernels_total"]
        )
        cal3_pass = phys_red >= min_reduction
        result["cal3_mctracer"] = {
            "baseline": t_base,
            "candidate": t_cand,
            "explicit_physical_reduction": round(phys_red, 6),
            "pass": cal3_pass,
        }
        result["pass"] = result["pass"] and cal3_pass

    return result


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Compare InfiniTrain movement kernel counts"
    )
    ap.add_argument("--baseline-report", type=Path, required=True)
    ap.add_argument("--candidate-report", type=Path, required=True)
    ap.add_argument("--tag", default="Step_1")
    ap.add_argument("--candidate-stderr", type=Path, default=None)
    ap.add_argument("--baseline-trace", type=Path, default=None)
    ap.add_argument("--candidate-trace", type=Path, default=None)
    ap.add_argument("--trace-steps", type=int, default=2)
    ap.add_argument("--min-reduction", type=float, default=0.90)
    ap.add_argument("--require-trace", action="store_true")
    ap.add_argument("--require-feedback-log", action="store_true")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    try:
        result = evaluate_kernel_counts(
            baseline_report=args.baseline_report,
            candidate_report=args.candidate_report,
            tag=args.tag,
            candidate_stderr=args.candidate_stderr,
            baseline_trace=args.baseline_trace,
            candidate_trace=args.candidate_trace,
            trace_steps=args.trace_steps,
            min_reduction=args.min_reduction,
            require_trace=args.require_trace,
            require_feedback_log=args.require_feedback_log,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    base = result["baseline"]
    cand = result["candidate"]
    print(
        f"[{args.tag}] Calibre-1: {base['cal1_count']} -> {cand['cal1_count']} "
        f"({result['cal1_reduction'] * 100:.2f}% reduction, "
        f"dev {base['cal1_dev_ms']} -> {cand['cal1_dev_ms']} ms)"
    )
    print(
        f"[{args.tag}] Calibre-2: {base['cal2_count']} -> {cand['cal2_count']} "
        f"(incl. {cand['feedback_events']} LayoutFeedback, "
        f"{result['cal2_reduction'] * 100:.2f}% reduction, "
        f"dev {base['cal2_dev_ms']} -> {cand['cal2_dev_ms']} ms)"
    )
    if "cal3_mctracer" in result:
        tb = result["cal3_mctracer"]["baseline"]
        tc = result["cal3_mctracer"]["candidate"]
        print(
            f"[mcTracer] Calibre-3 explicit physical kernels: "
            f"{tb['explicit_movement_kernels_per_step']}/step -> "
            f"{tc['explicit_movement_kernels_per_step']}/step "
            f"({result['cal3_mctracer']['explicit_physical_reduction'] * 100:.2f}% "
            f"reduction); metadata HTOD memcpy: "
            f"{tb['memcpy_htod_metadata_total']} -> "
            f"{tc['memcpy_htod_metadata_total']}"
        )
    print("GATE G8 VERDICT:", "PASS" if result["pass"] else "FAIL")
    sys.exit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
