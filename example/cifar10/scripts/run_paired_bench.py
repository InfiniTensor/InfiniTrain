"""B1 paired A/B benchmark harness and statistical gate evaluator.

Implements the Track 2-2 B1 measurement protocol:
  - Captures repo provenance (git HEAD SHA, dirty diff SHA-256) and host/runtime
    versions (Python, PyTorch, CUDA/cuDNN, CPU/GPU) into the output artifact.
  - Alternates baseline (A) and candidate (B) runs over N pairs (default 5) to
    cancel thermal/frequency drift.
  - Parses structured JSONL metric records emitted by each run, rejects runs
    with non-finite metrics or unexpected skipped steps, and evaluates the B1
    keep gate:
      * median throughput gain >= min_gain (default 3%)
      * median throughput gain > baseline relative noise
      * paired improvements >= ceil(min_win_ratio * pairs) (default 4/5)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shlex
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def capture_provenance(repo_dir: Path | None = None) -> dict[str, Any]:
    """Collect reproducible repo and runtime environment metadata."""
    cwd = str(repo_dir) if repo_dir is not None else None
    git_sha = "unknown"
    dirty_diff_sha256 = "clean"
    try:
        sha_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
        if sha_proc.returncode == 0:
            git_sha = sha_proc.stdout.strip()
        diff_proc = subprocess.run(
            ["git", "diff", "--no-ext-diff"],
            cwd=cwd,
            capture_output=True,
            check=False,
        )
        if diff_proc.returncode == 0 and diff_proc.stdout:
            dirty_diff_sha256 = hashlib.sha256(diff_proc.stdout).hexdigest()
    except OSError:
        pass

    env_info: dict[str, Any] = {
        "git_sha": git_sha,
        "dirty_diff_sha256": dirty_diff_sha256,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "infini_allow_tf32": os.environ.get("INFINI_ALLOW_TF32"),
        "infini_conv2d_algo": os.environ.get("INFINI_CONV2D_ALGO"),
        "infini_conv2d_workspace_mb": os.environ.get("INFINI_CONV2D_WORKSPACE_MB"),
    }

    try:
        import torch

        env_info["torch_version"] = torch.__version__
        env_info["torch_cuda_version"] = torch.version.cuda
        env_info["cudnn_version"] = (
            torch.backends.cudnn.version() if torch.cuda.is_available() else None
        )
        env_info["gpu_name"] = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        )
    except Exception:  # pragma: no cover - torch optional in pure eval mode
        env_info["torch_version"] = None

    return env_info


def evaluate_paired_runs(
    baseline_values: list[float],
    candidate_values: list[float],
    *,
    higher_is_better: bool = True,
    min_gain: float = 0.03,
    min_win_ratio: float = 0.8,
    max_baseline_noise: float = 0.05,
) -> dict[str, Any]:
    """Compute paired A/B statistics and evaluate the B1 keep/reject gate."""
    if not baseline_values or not candidate_values:
        raise ValueError("baseline_values and candidate_values must be non-empty")
    if len(baseline_values) != len(candidate_values):
        raise ValueError(
            f"Pair count mismatch: baseline={len(baseline_values)} "
            f"vs candidate={len(candidate_values)}"
        )

    for label, vals in (("baseline", baseline_values), ("candidate", candidate_values)):
        for i, v in enumerate(vals):
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"Non-positive or non-finite {label}[{i}]={v!r}")

    n_pairs = len(baseline_values)
    base_med = float(statistics.median(baseline_values))
    cand_med = float(statistics.median(candidate_values))
    base_min, base_max = float(min(baseline_values)), float(max(baseline_values))
    cand_min, cand_max = float(min(candidate_values)), float(max(candidate_values))

    base_rel_range = (base_max - base_min) / base_med
    cand_rel_range = (cand_max - cand_min) / cand_med

    paired_ratios = [
        (c / b) if higher_is_better else (b / c)
        for b, c in zip(baseline_values, candidate_values)
    ]
    paired_gains = [r - 1.0 for r in paired_ratios]
    median_ratio = statistics.median(paired_ratios)
    median_gain = median_ratio - 1.0
    wins = sum(1 for r in paired_ratios if r > 1.0)
    required_wins = math.ceil(min_win_ratio * n_pairs)

    gain_ok = median_gain >= min_gain
    above_noise_ok = median_gain > base_rel_range
    wins_ok = wins >= required_wins
    noisy_baseline = base_rel_range > max_baseline_noise

    if gain_ok and above_noise_ok and wins_ok:
        verdict = "KEEP"
    elif noisy_baseline and not above_noise_ok:
        verdict = "NOISY_DIAGNOSE"
    else:
        verdict = "REJECT"

    return {
        "pairs": n_pairs,
        "higher_is_better": higher_is_better,
        "baseline": {
            "values": baseline_values,
            "median": base_med,
            "min": base_min,
            "max": base_max,
            "rel_range": base_rel_range,
        },
        "candidate": {
            "values": candidate_values,
            "median": cand_med,
            "min": cand_min,
            "max": cand_max,
            "rel_range": cand_rel_range,
        },
        "paired_ratios": paired_ratios,
        "paired_gains": paired_gains,
        "median_ratio": median_ratio,
        "median_gain": median_gain,
        "wins": wins,
        "required_wins": required_wins,
        "checks": {
            "min_gain_ok": gain_ok,
            "above_baseline_noise_ok": above_noise_ok,
            "wins_ok": wins_ok,
            "noisy_baseline": noisy_baseline,
        },
        "thresholds": {
            "min_gain": min_gain,
            "min_win_ratio": min_win_ratio,
            "max_baseline_noise": max_baseline_noise,
        },
        "verdict": verdict,
        "keep": verdict == "KEEP",
    }


def _validated_metric(record: dict[str, Any], metric_key: str) -> float:
    """Allow legacy metric-only rows, but reject incomplete training runs."""
    if not isinstance(record, dict):
        raise ValueError("Expected a JSON object per benchmark run")
    for key in ("finite_ok", "param_updated"):
        if key in record and record[key] is not True:
            raise ValueError(f"Invalid benchmark flag: {key}={record[key]!r}")
    keys = ("bench_steps", "updated_steps", "skipped_steps")
    if any(key in record for key in keys):
        counts = [record.get(key) for key in keys]
        if any(type(n) is not int for n in counts):
            raise ValueError(f"Incomplete or invalid benchmark step counts: {counts}")
        steps, updated, skipped = counts
        if steps <= 0 or updated != steps or skipped != 0:
            raise ValueError(f"Expected all timed steps to update: {counts}")
    keys_to_check = [metric_key]
    if "last_loss" in record:
        keys_to_check.append("last_loss")
    for key in keys_to_check:
        value = record.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Missing or non-finite {key}={value!r}")
    if record[metric_key] <= 0:
        raise ValueError(f"Non-positive {metric_key}={record[metric_key]!r}")
    return float(record[metric_key])


def _check_timing(records: list[dict[str, Any]]) -> None:
    for key in ("bench_steps", "warmup_steps"):
        if any(row.get(key) != records[0].get(key) for row in records):
            raise ValueError(f"Inconsistent {key} across paired runs")


def _execute_bench_command(
    cmd_template: str,
    jsonl_path: Path,
    cwd: Path | None,
    metric_key: str = "images_per_sec",
) -> dict[str, Any]:
    """Run one benchmark invocation and parse the last JSONL record it wrote."""
    if jsonl_path.exists():
        jsonl_path.unlink()
    rendered = cmd_template.replace("{jsonl}", str(jsonl_path))
    argv = shlex.split(rendered)
    proc = subprocess.run(
        argv,
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Benchmark command exited {proc.returncode}: {rendered}\n"
            f"stdout: {proc.stdout[-500:]}\nstderr: {proc.stderr[-500:]}"
        )
    if not jsonl_path.exists():
        raise FileNotFoundError(
            f"Benchmark command did not write JSONL output to {jsonl_path}: {rendered}"
        )
    lines = [
        line.strip()
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        raise ValueError(f"Empty JSONL output from command: {rendered}")
    record = json.loads(lines[-1])
    _validated_metric(record, metric_key)
    return record


def run_paired_commands(
    cmd_a: str,
    cmd_b: str,
    *,
    pairs: int = 5,
    metric_key: str = "images_per_sec",
    higher_is_better: bool = True,
    min_gain: float = 0.03,
    min_win_ratio: float = 0.8,
    max_baseline_noise: float = 0.05,
    cwd: Path | None = None,
) -> dict[str, Any]:
    """Execute alternating A/B benchmark pairs (AB, BA, AB, ...) and evaluate."""
    if pairs <= 0:
        raise ValueError(f"pairs must be > 0, got {pairs}")
    records_a: list[dict[str, Any]] = []
    records_b: list[dict[str, Any]] = []
    values_a: list[float] = []
    values_b: list[float] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for pair_idx in range(pairs):
            order = ("A", "B") if (pair_idx % 2 == 0) else ("B", "A")
            pair_res: dict[str, dict[str, Any]] = {}
            for side in order:
                cmd = cmd_a if side == "A" else cmd_b
                out_path = tmp_dir / f"pair_{pair_idx}_{side}.jsonl"
                pair_res[side] = _execute_bench_command(cmd, out_path, cwd, metric_key)
            records_a.append(pair_res["A"])
            records_b.append(pair_res["B"])
            _check_timing([records_a[0], pair_res["A"], pair_res["B"]])
            values_a.append(float(pair_res["A"][metric_key]))
            values_b.append(float(pair_res["B"][metric_key]))

    stats = evaluate_paired_runs(
        values_a,
        values_b,
        higher_is_better=higher_is_better,
        min_gain=min_gain,
        min_win_ratio=min_win_ratio,
        max_baseline_noise=max_baseline_noise,
    )
    return {
        "provenance": capture_provenance(cwd),
        "metric_key": metric_key,
        "cmd_a": cmd_a,
        "cmd_b": cmd_b,
        "records_a": records_a,
        "records_b": records_b,
        "evaluation": stats,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run or evaluate B1 paired A/B vision benchmarks."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser(
        "run",
        help="Run alternating A/B commands (use {jsonl} placeholder for JSONL output path).",
    )
    p_run.add_argument("--cmd-a", required=True, help="Baseline (A) command template.")
    p_run.add_argument("--cmd-b", required=True, help="Candidate (B) command template.")
    p_run.add_argument("--pairs", type=int, default=5)
    p_run.add_argument("--metric-key", default="images_per_sec")
    p_run.add_argument("--lower-is-better", action="store_true")
    p_run.add_argument("--min-gain", type=float, default=0.03)
    p_run.add_argument("--min-win-ratio", type=float, default=0.8)
    p_run.add_argument("--max-baseline-noise", type=float, default=0.05)
    p_run.add_argument("--cwd", type=Path, default=None)
    p_run.add_argument("--json-out", type=Path, default=None)

    p_eval = sub.add_parser(
        "eval",
        help="Evaluate pre-collected paired JSONL files for baseline (A) and candidate (B).",
    )
    p_eval.add_argument("--jsonl-a", type=Path, required=True)
    p_eval.add_argument("--jsonl-b", type=Path, required=True)
    p_eval.add_argument("--metric-key", default="images_per_sec")
    p_eval.add_argument("--lower-is-better", action="store_true")
    p_eval.add_argument("--min-gain", type=float, default=0.03)
    p_eval.add_argument("--min-win-ratio", type=float, default=0.8)
    p_eval.add_argument("--max-baseline-noise", type=float, default=0.05)
    p_eval.add_argument("--json-out", type=Path, default=None)

    return parser.parse_args()


def _load_metric_series(
    path: Path, metric_key: str
) -> tuple[list[float], dict[str, Any]]:
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        raise ValueError(f"Empty JSONL file: {path}")
    records = [json.loads(line) for line in lines]
    values = [_validated_metric(rec, metric_key) for rec in records]
    _check_timing(records)
    return values, records[0]


def main() -> None:
    args = parse_args()
    higher_is_better = not args.lower_is_better
    if args.command == "run":
        report = run_paired_commands(
            args.cmd_a,
            args.cmd_b,
            pairs=args.pairs,
            metric_key=args.metric_key,
            higher_is_better=higher_is_better,
            min_gain=args.min_gain,
            min_win_ratio=args.min_win_ratio,
            max_baseline_noise=args.max_baseline_noise,
            cwd=args.cwd,
        )
        ev = report["evaluation"]
    else:
        vals_a, first_a = _load_metric_series(args.jsonl_a, args.metric_key)
        vals_b, first_b = _load_metric_series(args.jsonl_b, args.metric_key)
        _check_timing([first_a, first_b])
        ev = evaluate_paired_runs(
            vals_a,
            vals_b,
            higher_is_better=higher_is_better,
            min_gain=args.min_gain,
            min_win_ratio=args.min_win_ratio,
            max_baseline_noise=args.max_baseline_noise,
        )
        report = {
            "provenance": capture_provenance(),
            "metric_key": args.metric_key,
            "jsonl_a": str(args.jsonl_a),
            "jsonl_b": str(args.jsonl_b),
            "evaluation": ev,
        }

    print(
        f"[PAIRED BENCH] verdict={ev['verdict']} pairs={ev['pairs']} "
        f"base_med={ev['baseline']['median']:.2f} "
        f"(range {ev['baseline']['min']:.2f}..{ev['baseline']['max']:.2f}, "
        f"rel_noise={ev['baseline']['rel_range']*100:.2f}%) | "
        f"cand_med={ev['candidate']['median']:.2f} "
        f"(range {ev['candidate']['min']:.2f}..{ev['candidate']['max']:.2f}) | "
        f"median_gain={ev['median_gain']*100:+.2f}% wins={ev['wins']}/{ev['pairs']}"
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    sys.exit(0 if ev["keep"] else 1)


if __name__ == "__main__":
    main()
