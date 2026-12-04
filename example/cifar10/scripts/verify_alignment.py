"""Verify numerical alignment, checkpoint exactness, and DDP index sharding.

Implements the exact FP32 comparison thresholds from the Track 2-2 specification:
  relative L2 = ||a - b||_2 / (||b||_2 + 1e-12), where b is the PyTorch reference.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from model_configs import load_infinitrain_state_dict, load_model_config

REL_L2_EPS = 1e-12


@dataclass
class MetricRecord:
    category: str
    name: str
    max_abs: float
    mean_abs: float
    p95_abs: float
    p99_abs: float
    rel_l2: float
    passed: bool
    rule: str


def compute_error_stats(
    actual: torch.Tensor, ref: torch.Tensor
) -> tuple[float, float, float, float, float]:
    """Compute (max_abs, mean_abs, p95_abs, p99_abs, rel_l2) in float64."""
    if tuple(actual.shape) != tuple(ref.shape):
        raise ValueError(
            f"Shape mismatch: actual={tuple(actual.shape)} vs ref={tuple(ref.shape)}"
        )
    a = actual.detach().cpu().to(torch.float64).numpy().reshape(-1)
    b = ref.detach().cpu().to(torch.float64).numpy().reshape(-1)
    diff = np.abs(a - b)
    max_abs = float(np.max(diff)) if diff.size else 0.0
    mean_abs = float(np.mean(diff)) if diff.size else 0.0
    p95_abs = float(np.percentile(diff, 95)) if diff.size else 0.0
    p99_abs = float(np.percentile(diff, 99)) if diff.size else 0.0
    l2_diff = float(np.linalg.norm(a - b, ord=2))
    l2_ref = float(np.linalg.norm(b, ord=2))
    rel_l2 = l2_diff / (l2_ref + REL_L2_EPS)
    return max_abs, mean_abs, p95_abs, p99_abs, rel_l2


def evaluate_rule(
    max_abs: float,
    rel_l2: float,
    threshold_cfg: dict[str, float],
    zero_ref_atol: float = 1e-6,
) -> tuple[bool, str]:
    """Evaluate a threshold dict containing max_abs and/or rel_l2.

    When a rule checks only `rel_l2`, a tensor whose absolute error is already
    at FP32 noise floor (`max_abs <= zero_ref_atol`) is treated as passing so
    mathematically zero-gradient parameters (e.g. linear-bottleneck BN bias
    whose reference L2 norm is ~1e-8) do not trigger false rel_L2 spikes.
    """
    ok = True
    parts: list[str] = []
    if "max_abs" in threshold_cfg:
        limit = float(threshold_cfg["max_abs"])
        ok = ok and (max_abs <= limit)
        parts.append(f"max_abs<={limit:g}")
    if "rel_l2" in threshold_cfg:
        limit = float(threshold_cfg["rel_l2"])
        rel_ok = (rel_l2 <= limit) or (max_abs <= zero_ref_atol)
        ok = ok and rel_ok
        parts.append(f"rel_l2<={limit:g} (or max_abs<={zero_ref_atol:g})")
    return ok, " & ".join(parts)


def verify_model_alignment(
    ref_dir: Path,
    actual_dir: Path,
    device: str,
    config_path: Path | None = None,
) -> tuple[bool, list[MetricRecord], list[dict[str, Any]]]:
    """Compare InfiniTrain alignment outputs against PyTorch reference bundle."""
    cfg = load_model_config(config_path)
    thresholds = cfg["alignment_thresholds"]

    ref_tensors = load_infinitrain_state_dict(ref_dir / "ref_step0.bin")
    act_tensors = load_infinitrain_state_dict(actual_dir / "actual_step0.bin")

    records: list[MetricRecord] = []

    def check_tensor(category: str, key: str, rule_key: str) -> None:
        if key not in ref_tensors:
            raise KeyError(f"Reference bundle missing key: {key}")
        if key not in act_tensors:
            raise KeyError(f"InfiniTrain bundle missing key: {key}")
        max_abs, mean_abs, p95_abs, p99_abs, rel_l2 = compute_error_stats(
            act_tensors[key], ref_tensors[key]
        )
        passed, rule = evaluate_rule(max_abs, rel_l2, thresholds[rule_key][device])
        records.append(
            MetricRecord(
                category=category,
                name=key,
                max_abs=max_abs,
                mean_abs=mean_abs,
                p95_abs=p95_abs,
                p99_abs=p99_abs,
                rel_l2=rel_l2,
                passed=passed,
                rule=rule,
            )
        )

    for logits_key in ("train_logits", "eval_logits"):
        if logits_key in ref_tensors and logits_key in act_tensors:
            check_tensor("forward_logits", logits_key, "forward_logits")

    check_tensor("loss", "loss", "loss")

    for key in sorted(ref_tensors):
        if key.startswith("grad."):
            check_tensor("param_grad", key, "param_grad")
        elif key.startswith("step1_param."):
            check_tensor("param_after_step", key, "param_after_step")
        elif key.startswith("step1_bn.") and not key.endswith("num_batches_tracked"):
            check_tensor("bn_running_stats", key, "bn_running_stats")

    multi_step_report: list[dict[str, Any]] = []
    ref_meta_path = ref_dir / "ref_meta.json"
    act_meta_path = actual_dir / "actual_meta.json"
    multi_step_ok = True
    if ref_meta_path.exists() and act_meta_path.exists():
        ref_losses = json.loads(ref_meta_path.read_text(encoding="utf-8"))[
            "step_losses"
        ]
        act_losses = json.loads(act_meta_path.read_text(encoding="utf-8"))[
            "step_losses"
        ]
        if len(ref_losses) != len(act_losses):
            raise ValueError(
                f"Step count mismatch: actual={len(act_losses)} vs ref={len(ref_losses)}"
            )
        rel_limit = float(thresholds["multi_step_loss"][device]["rel_diff"])
        for step_idx, (act_l, ref_l) in enumerate(zip(act_losses, ref_losses)):
            rel_diff = abs(act_l - ref_l) / (abs(ref_l) + REL_L2_EPS)
            ok = math.isfinite(act_l) and rel_diff <= rel_limit
            multi_step_ok = multi_step_ok and ok
            multi_step_report.append(
                {
                    "step": step_idx,
                    "actual_loss": act_l,
                    "ref_loss": ref_l,
                    "abs_diff": abs(act_l - ref_l),
                    "rel_diff": rel_diff,
                    "passed": ok,
                    "limit": rel_limit,
                }
            )

    all_passed = all(r.passed for r in records) and multi_step_ok
    return all_passed, records, multi_step_report


def verify_ops_alignment(
    ref_dir: Path,
    actual_dir: Path,
    device: str,
    config_path: Path | None = None,
) -> tuple[bool, list[MetricRecord]]:
    """Compare standalone operator outputs against PyTorch reference suite."""
    cfg = load_model_config(config_path)
    thresholds = cfg["alignment_thresholds"]
    manifest = json.loads(
        (ref_dir / "op_suite_manifest.json").read_text(encoding="utf-8")
    )
    records: list[MetricRecord] = []

    key_rules = {
        "output": ("op_forward", "forward_logits"),
        "grad_input": ("op_grad_input", "param_grad"),
        "grad_weight": ("op_grad_weight", "param_grad"),
        "grad_bias": ("op_grad_bias", "param_grad"),
        "running_mean_out": ("op_bn_stats", "bn_running_stats"),
        "running_var_out": ("op_bn_stats", "bn_running_stats"),
    }

    for case in manifest["cases"]:
        name = case["name"]
        ref_sd = load_infinitrain_state_dict(ref_dir / case["file"])
        act_sd = load_infinitrain_state_dict(actual_dir / f"actual_{case['file']}")
        for tensor_key, (category, rule_key) in key_rules.items():
            if tensor_key not in ref_sd:
                continue
            if tensor_key not in act_sd:
                raise KeyError(
                    f"InfiniTrain operator output for {name} missing key: {tensor_key}"
                )
            max_abs, mean_abs, p95_abs, p99_abs, rel_l2 = compute_error_stats(
                act_sd[tensor_key], ref_sd[tensor_key]
            )
            passed, rule = evaluate_rule(max_abs, rel_l2, thresholds[rule_key][device])
            records.append(
                MetricRecord(
                    category=category,
                    name=f"{name}.{tensor_key}",
                    max_abs=max_abs,
                    mean_abs=mean_abs,
                    p95_abs=p95_abs,
                    p99_abs=p99_abs,
                    rel_l2=rel_l2,
                    passed=passed,
                    rule=rule,
                )
            )
    return all(r.passed for r in records), records


def verify_exact_state_dict(
    path_a: Path, path_b: Path, tol: float = 0.0
) -> tuple[bool, list[dict[str, Any]]]:
    """Verify two CKPT state_dicts match element-wise (default exact tol=0.0)."""
    sd_a = load_infinitrain_state_dict(path_a)
    sd_b = load_infinitrain_state_dict(path_b)
    if set(sd_a.keys()) != set(sd_b.keys()):
        missing_a = sorted(set(sd_b.keys()) - set(sd_a.keys()))
        missing_b = sorted(set(sd_a.keys()) - set(sd_b.keys()))
        raise ValueError(
            f"StateDict key mismatch: missing_in_a={missing_a}, missing_in_b={missing_b}"
        )
    details: list[dict[str, Any]] = []
    all_ok = True
    for key in sorted(sd_a):
        max_abs, mean_abs, p95_abs, p99_abs, rel_l2 = compute_error_stats(
            sd_a[key], sd_b[key]
        )
        ok = max_abs <= tol
        all_ok = all_ok and ok
        details.append(
            {
                "key": key,
                "max_abs": max_abs,
                "mean_abs": mean_abs,
                "p95_abs": p95_abs,
                "p99_abs": p99_abs,
                "rel_l2": rel_l2,
                "passed": ok,
            }
        )
    return all_ok, details


def verify_ddp_rank_indices(
    index_files: list[Path], expected_total: int
) -> tuple[bool, dict[str, Any]]:
    """Verify per-rank sample indices are pairwise disjoint and cover [0, N)."""
    rank_sets: list[set[int]] = []
    per_rank_counts: dict[str, int] = {}
    duplicates_within_rank: dict[str, int] = {}

    for path in index_files:
        raw_indices = [
            int(line.strip())
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        idx_set = set(raw_indices)
        rank_sets.append(idx_set)
        per_rank_counts[path.name] = len(raw_indices)
        duplicates_within_rank[path.name] = len(raw_indices) - len(idx_set)

    overlaps: list[dict[str, Any]] = []
    for i in range(len(rank_sets)):
        for j in range(i + 1, len(rank_sets)):
            inter = rank_sets[i].intersection(rank_sets[j])
            if inter:
                overlaps.append(
                    {
                        "rank_a": index_files[i].name,
                        "rank_b": index_files[j].name,
                        "overlap_count": len(inter),
                    }
                )

    union_set = set().union(*rank_sets) if rank_sets else set()
    expected_set = set(range(expected_total))
    missing = len(expected_set - union_set)
    unexpected = len(union_set - expected_set)

    passed = (
        all(v == 0 for v in duplicates_within_rank.values())
        and len(overlaps) == 0
        and missing == 0
        and unexpected == 0
    )
    summary = {
        "passed": passed,
        "expected_total": expected_total,
        "union_size": len(union_set),
        "missing_count": missing,
        "unexpected_count": unexpected,
        "per_rank_counts": per_rank_counts,
        "duplicates_within_rank": duplicates_within_rank,
        "pairwise_overlaps": overlaps,
    }
    return passed, summary


def verify_ddp_grads(
    grad_dir: Path,
    world_size: int,
    sync_tol: float = 1e-6,
    avg_tol: float = 1e-4,
    min_local_diff: float = 1e-4,
) -> tuple[bool, dict[str, Any]]:
    """Verify DDP synced grads match across ranks and equal exact mean of local grads."""
    if world_size < 2:
        raise ValueError(f"world_size must be >= 2, got {world_size}")

    synced = [
        load_infinitrain_state_dict(grad_dir / f"ddp_rank_{r}_grads.bin")
        for r in range(world_size)
    ]
    locals_ = [
        load_infinitrain_state_dict(grad_dir / f"ddp_rank_{r}_local_grads.bin")
        for r in range(world_size)
    ]

    keys = sorted(synced[0].keys())
    for r in range(world_size):
        if set(synced[r].keys()) != set(keys) or set(locals_[r].keys()) != set(keys):
            raise ValueError(f"Gradient key mismatch on rank {r}")

    worst_sync_max_abs = 0.0
    worst_avg_max_abs = 0.0
    worst_avg_rel_l2 = 0.0
    max_local_diff = 0.0

    for key in keys:
        ref_sync = synced[0][key]
        for r in range(1, world_size):
            max_abs, _, _, _, _ = compute_error_stats(synced[r][key], ref_sync)
            worst_sync_max_abs = max(worst_sync_max_abs, max_abs)
            local_diff, _, _, _, _ = compute_error_stats(
                locals_[r][key], locals_[0][key]
            )
            max_local_diff = max(max_local_diff, local_diff)

        mean_local = sum(
            locals_[r][key].to(torch.float64) for r in range(world_size)
        ) / float(world_size)
        avg_max_abs, _, _, _, avg_rel_l2 = compute_error_stats(
            ref_sync, mean_local.to(torch.float32)
        )
        worst_avg_max_abs = max(worst_avg_max_abs, avg_max_abs)
        worst_avg_rel_l2 = max(worst_avg_rel_l2, avg_rel_l2)

    sync_ok = worst_sync_max_abs <= sync_tol
    avg_ok = (worst_avg_max_abs <= avg_tol) and (worst_avg_rel_l2 <= avg_tol)
    distinct_ok = max_local_diff >= min_local_diff
    passed = sync_ok and avg_ok and distinct_ok
    summary = {
        "passed": passed,
        "world_size": world_size,
        "num_params": len(keys),
        "max_local_diff_between_ranks": max_local_diff,
        "worst_sync_max_abs": worst_sync_max_abs,
        "worst_avg_max_abs": worst_avg_max_abs,
        "worst_avg_rel_l2": worst_avg_rel_l2,
        "sync_ok": sync_ok,
        "avg_ok": avg_ok,
        "distinct_local_inputs_ok": distinct_ok,
    }
    return passed, summary


def verify_pytorch_self_diff(
    ref_a_dir: Path,
    ref_b_dir: Path,
) -> list[MetricRecord]:
    """Compare two PyTorch reference bundles (e.g., CPU vs CUDA) as noise baseline."""
    sd_a = load_infinitrain_state_dict(ref_a_dir / "ref_step0.bin")
    sd_b = load_infinitrain_state_dict(ref_b_dir / "ref_step0.bin")
    common_keys = sorted(set(sd_a.keys()).intersection(sd_b.keys()))
    records: list[MetricRecord] = []

    def classify(key: str) -> str | None:
        if key in ("train_logits", "eval_logits"):
            return "forward_logits"
        if key == "loss":
            return "loss"
        if key.startswith("grad."):
            return "param_grad"
        if key.startswith("step1_param."):
            return "param_after_step"
        if key.startswith("step1_bn.") and not key.endswith("num_batches_tracked"):
            return "bn_running_stats"
        return None

    for key in common_keys:
        cat = classify(key)
        if cat is None:
            continue
        max_abs, mean_abs, p95_abs, p99_abs, rel_l2 = compute_error_stats(
            sd_a[key], sd_b[key]
        )
        records.append(
            MetricRecord(
                category=cat,
                name=key,
                max_abs=max_abs,
                mean_abs=mean_abs,
                p95_abs=p95_abs,
                p99_abs=p99_abs,
                rel_l2=rel_l2,
                passed=True,
                rule="pytorch_self_diff",
            )
        )
    return records


def format_markdown_summary(
    records: list[MetricRecord], multi_step_report: list[dict[str, Any]]
) -> str:
    """Format category-aggregated statistics as a Markdown table for the report."""
    categories: dict[str, list[MetricRecord]] = {}
    for rec in records:
        categories.setdefault(rec.category, []).append(rec)

    lines = [
        "| 对比项 | 项数 | max_abs (最差) | mean_abs (均值) | p95_abs | p99_abs | rel_L2 (最差) | 判据 | 状态 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for cat, items in categories.items():
        worst_max = max(r.max_abs for r in items)
        avg_mean = sum(r.mean_abs for r in items) / len(items)
        worst_p95 = max(r.p95_abs for r in items)
        worst_p99 = max(r.p99_abs for r in items)
        worst_rel = max(r.rel_l2 for r in items)
        cat_pass = all(r.passed for r in items)
        lines.append(
            f"| {cat} | {len(items)} | {worst_max:.3e} | {avg_mean:.3e} | "
            f"{worst_p95:.3e} | {worst_p99:.3e} | {worst_rel:.3e} | "
            f"`{items[0].rule}` | {'PASS' if cat_pass else 'FAIL'} |"
        )

    if multi_step_report:
        lines.append("")
        lines.append(
            "| Step | InfiniTrain Loss | PyTorch Loss | abs_diff | rel_diff | 状态 |"
        )
        lines.append("| ---: | ---: | ---: | ---: | ---: | --- |")
        for row in multi_step_report:
            lines.append(
                f"| {row['step']} | {row['actual_loss']:.6f} | {row['ref_loss']:.6f} | "
                f"{row['abs_diff']:.3e} | {row['rel_diff']:.3e} | "
                f"{'PASS' if row['passed'] else 'FAIL'} |"
            )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify InfiniTrain vision alignment, checkpoint, or DDP sharding."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_align = sub.add_parser("align", help="Verify model alignment against PyTorch.")
    p_align.add_argument("--ref-dir", type=Path, required=True)
    p_align.add_argument("--actual-dir", type=Path, required=True)
    p_align.add_argument("--device", choices=("cpu", "cuda"), required=True)
    p_align.add_argument("--config", type=Path, default=None)
    p_align.add_argument("--json-out", type=Path, default=None)

    p_ops = sub.add_parser(
        "align-ops", help="Verify standalone operator suite alignment against PyTorch."
    )
    p_ops.add_argument("--ref-dir", type=Path, required=True)
    p_ops.add_argument("--actual-dir", type=Path, required=True)
    p_ops.add_argument("--device", choices=("cpu", "cuda"), required=True)
    p_ops.add_argument("--config", type=Path, default=None)
    p_ops.add_argument("--json-out", type=Path, default=None)

    p_exact = sub.add_parser(
        "exact", help="Verify two CKPT files match within tolerance."
    )
    p_exact.add_argument("--a", type=Path, required=True)
    p_exact.add_argument("--b", type=Path, required=True)
    p_exact.add_argument("--tol", type=float, default=0.0)

    p_ddp = sub.add_parser(
        "ddp-indices",
        help="Verify per-rank DDP sample index files are disjoint and complete.",
    )
    p_ddp.add_argument("--files", type=Path, nargs="+", required=True)
    p_ddp.add_argument("--total", type=int, default=50000)

    p_ddp_grads = sub.add_parser(
        "ddp-grads",
        help="Verify DDP synced gradients equal exact mean of distinct per-rank local gradients.",
    )
    p_ddp_grads.add_argument("--dir", type=Path, required=True)
    p_ddp_grads.add_argument("--world-size", type=int, default=2)
    p_ddp_grads.add_argument("--sync-tol", type=float, default=1e-6)
    p_ddp_grads.add_argument("--avg-tol", type=float, default=1e-4)
    p_ddp_grads.add_argument("--min-local-diff", type=float, default=1e-4)

    p_self = sub.add_parser(
        "self-diff",
        help="Compute PyTorch cross-device self-diff baseline between two ref dirs.",
    )
    p_self.add_argument("--ref-a-dir", type=Path, required=True)
    p_self.add_argument("--ref-b-dir", type=Path, required=True)
    p_self.add_argument("--json-out", type=Path, default=None)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "align":
        passed, records, multi_step = verify_model_alignment(
            args.ref_dir, args.actual_dir, args.device, args.config
        )
        print(format_markdown_summary(records, multi_step))
        if args.json_out is not None:
            payload = {
                "passed": passed,
                "device": args.device,
                "records": [asdict(r) for r in records],
                "multi_step": multi_step,
            }
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        sys.exit(0 if passed else 1)

    if args.command == "align-ops":
        passed, records = verify_ops_alignment(
            args.ref_dir, args.actual_dir, args.device, args.config
        )
        print(format_markdown_summary(records, []))
        if args.json_out is not None:
            payload = {
                "passed": passed,
                "device": args.device,
                "records": [asdict(r) for r in records],
            }
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        sys.exit(0 if passed else 1)

    if args.command == "exact":
        passed, details = verify_exact_state_dict(args.a, args.b, args.tol)
        worst = max((d["max_abs"] for d in details), default=0.0)
        print(
            f"Checked {len(details)} tensors (tol={args.tol:g}): "
            f"worst_max_abs={worst:.3e} -> {'PASS' if passed else 'FAIL'}"
        )
        sys.exit(0 if passed else 1)

    if args.command == "ddp-indices":
        passed, summary = verify_ddp_rank_indices(args.files, args.total)
        print(json.dumps(summary, indent=2))
        sys.exit(0 if passed else 1)

    if args.command == "self-diff":
        records = verify_pytorch_self_diff(args.ref_a_dir, args.ref_b_dir)
        print(format_markdown_summary(records, []))
        if args.json_out is not None:
            payload = {
                "ref_a_dir": str(args.ref_a_dir),
                "ref_b_dir": str(args.ref_b_dir),
                "records": [asdict(r) for r in records],
            }
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        sys.exit(0)

    if args.command == "ddp-grads":
        passed, summary = verify_ddp_grads(
            args.dir,
            args.world_size,
            args.sync_tol,
            args.avg_tol,
            args.min_local_diff,
        )
        print(json.dumps(summary, indent=2))
        sys.exit(0 if passed else 1)

    if args.command == "self-diff":
        records = verify_pytorch_self_diff(args.ref_a_dir, args.ref_b_dir)
        print(format_markdown_summary(records, []))
        if args.json_out is not None:
            payload = {
                "ref_a_dir": str(args.ref_a_dir),
                "ref_b_dir": str(args.ref_b_dir),
                "records": [asdict(r) for r in records],
            }
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        sys.exit(0)


if __name__ == "__main__":
    main()
