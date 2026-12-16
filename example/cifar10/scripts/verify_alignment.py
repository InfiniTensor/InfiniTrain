"""Verify numerical alignment, checkpoint exactness, and DDP index sharding.

Implements the exact FP32 comparison thresholds from the Track 2-2 specification:
  relative L2 = ||a - b||_2 / (||b||_2 + 1e-12), where b is the PyTorch reference.

Official strict thresholds govern the default `passed` result and CLI exit code:
  - exit 0: all official strict checks passed
  - exit 1: complete comparison finished, one or more strict numeric checks failed
  - exit 2: structural/runtime/input error (missing file/key, shape mismatch,
            empty sequence, or non-finite values)

Engineering near-zero tolerance (`max_abs <= zero_ref_atol` on rel_l2-only rules)
is reported separately (`engineering_passed`, `near_zero_ref`, `ref_l2`) and never
overrides the strict official pass/fail decision.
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

from model_configs import (
    build_model,
    describe_state_dict,
    load_infinitrain_state_dict,
    load_model_config,
)

REL_L2_EPS = 1e-12
DEFAULT_ZERO_REF_ATOL = 1e-6


@dataclass(frozen=True)
class ErrorStats:
    max_abs: float
    mean_abs: float
    p50_abs: float
    p95_abs: float
    p99_abs: float
    rel_l2: float
    ref_l2: float
    actual_l2: float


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
    p50_abs: float = 0.0
    ref_l2: float = 0.0
    actual_l2: float = 0.0
    engineering_passed: bool = False
    engineering_rule: str = ""
    near_zero_ref: bool = False


def compute_detailed_error_stats(actual: torch.Tensor, ref: torch.Tensor) -> ErrorStats:
    """Compute validated FP64 error statistics and norms between actual and ref."""
    if tuple(actual.shape) != tuple(ref.shape):
        raise ValueError(
            f"Shape mismatch: actual={tuple(actual.shape)} vs ref={tuple(ref.shape)}"
        )
    if actual.numel() == 0 or ref.numel() == 0:
        raise ValueError(
            f"Empty tensor is not allowed: actual={tuple(actual.shape)}, ref={tuple(ref.shape)}"
        )
    a_t = actual.detach().cpu().to(torch.float64)
    b_t = ref.detach().cpu().to(torch.float64)
    if not bool(torch.isfinite(a_t).all()):
        raise ValueError("Non-finite value (NaN/Inf) detected in actual tensor")
    if not bool(torch.isfinite(b_t).all()):
        raise ValueError("Non-finite value (NaN/Inf) detected in reference tensor")

    a = a_t.numpy().reshape(-1)
    b = b_t.numpy().reshape(-1)
    diff = np.abs(a - b)
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))
    p50_abs = float(np.percentile(diff, 50))
    p95_abs = float(np.percentile(diff, 95))
    p99_abs = float(np.percentile(diff, 99))
    l2_diff = float(np.linalg.norm(a - b, ord=2))
    ref_l2 = float(np.linalg.norm(b, ord=2))
    actual_l2 = float(np.linalg.norm(a, ord=2))
    rel_l2 = l2_diff / (ref_l2 + REL_L2_EPS)

    vals = (
        max_abs,
        mean_abs,
        p50_abs,
        p95_abs,
        p99_abs,
        rel_l2,
        ref_l2,
        actual_l2,
    )
    if not all(math.isfinite(v) and v >= 0.0 for v in vals):
        raise ValueError(f"Computed non-finite or negative error stats: {vals}")

    return ErrorStats(
        max_abs=max_abs,
        mean_abs=mean_abs,
        p50_abs=p50_abs,
        p95_abs=p95_abs,
        p99_abs=p99_abs,
        rel_l2=rel_l2,
        ref_l2=ref_l2,
        actual_l2=actual_l2,
    )


def compute_error_stats(
    actual: torch.Tensor, ref: torch.Tensor
) -> tuple[float, float, float, float, float]:
    """Compute (max_abs, mean_abs, p95_abs, p99_abs, rel_l2) in float64."""
    stats = compute_detailed_error_stats(actual, ref)
    return (
        stats.max_abs,
        stats.mean_abs,
        stats.p95_abs,
        stats.p99_abs,
        stats.rel_l2,
    )


def evaluate_rule(
    max_abs: float,
    rel_l2: float,
    threshold_cfg: dict[str, float],
    zero_ref_atol: float = DEFAULT_ZERO_REF_ATOL,
    *,
    allow_zero_ref_atol: bool = False,
) -> tuple[bool, str]:
    """Evaluate a threshold dict containing max_abs and/or rel_l2.

    By default (`allow_zero_ref_atol=False`), enforces the strict official
    thresholds with zero engineering override. When `allow_zero_ref_atol=True`
    on a `rel_l2`-only rule, also treats `max_abs <= zero_ref_atol` as passing
    for diagnostic separation of mathematically zero-gradient tensors.
    """
    if not threshold_cfg:
        raise ValueError("threshold_cfg must contain at least one threshold")
    if not (
        math.isfinite(max_abs)
        and math.isfinite(rel_l2)
        and max_abs >= 0.0
        and rel_l2 >= 0.0
    ):
        return False, "invalid_nonfinite_or_negative_metric"

    ok = True
    parts: list[str] = []
    has_max_abs = "max_abs" in threshold_cfg
    if has_max_abs:
        limit = float(threshold_cfg["max_abs"])
        ok = ok and (max_abs <= limit)
        parts.append(f"max_abs<={limit:g}")
    if "rel_l2" in threshold_cfg:
        limit = float(threshold_cfg["rel_l2"])
        if allow_zero_ref_atol and not has_max_abs:
            rel_ok = (rel_l2 <= limit) or (max_abs <= zero_ref_atol)
            parts.append(f"rel_l2<={limit:g} (or max_abs<={zero_ref_atol:g})")
        else:
            rel_ok = rel_l2 <= limit
            parts.append(f"rel_l2<={limit:g}")
        ok = ok and rel_ok
    return ok, " & ".join(parts)


def _extract_expected_schema_keys(
    ref_meta: dict[str, Any], cfg: dict[str, Any]
) -> tuple[list[str], list[str]]:
    """Derive expected parameter names and BN running-stat names from metadata."""
    schema = ref_meta.get("state_dict_schema")
    if schema is None:
        model_name = ref_meta.get("model")
        if model_name in cfg.get("models", {}):
            schema = describe_state_dict(build_model(str(model_name), cfg))

    if schema is None:
        raise ValueError(
            "ref_meta.json must contain 'state_dict_schema' or a known 'model' name"
        )
    if not isinstance(schema, list) or not schema:
        raise ValueError("ref_meta.json 'state_dict_schema' must be a non-empty list")

    param_names: list[str] = []
    bn_stat_names: list[str] = []
    for entry in schema:
        if not isinstance(entry, dict) or "key" not in entry or "kind" not in entry:
            raise ValueError(f"Invalid state_dict_schema entry: {entry!r}")
        key = str(entry["key"])
        kind = str(entry["kind"])
        if kind == "parameter":
            param_names.append(key)
        elif kind == "buffer" and (
            key.endswith("running_mean") or key.endswith("running_var")
        ):
            bn_stat_names.append(key)
    if not param_names:
        raise ValueError("Model schema contains zero parameters")
    return sorted(param_names), sorted(bn_stat_names)


def verify_model_alignment(
    ref_dir: Path,
    actual_dir: Path,
    device: str,
    config_path: Path | None = None,
    zero_ref_atol: float = DEFAULT_ZERO_REF_ATOL,
) -> tuple[bool, list[MetricRecord], list[dict[str, Any]]]:
    """Compare InfiniTrain alignment outputs against PyTorch reference bundle.

    Enforces complete key coverage (logits, loss, all model params/grads/BN stats,
    and multi-step loss traces) and uses strict official thresholds for `passed`.
    """
    cfg = load_model_config(config_path)
    thresholds = cfg["alignment_thresholds"]

    ref_meta_path = ref_dir / "ref_meta.json"
    act_meta_path = actual_dir / "actual_meta.json"
    if not ref_meta_path.exists():
        raise FileNotFoundError(f"Missing reference metadata: {ref_meta_path}")
    if not act_meta_path.exists():
        raise FileNotFoundError(f"Missing InfiniTrain metadata: {act_meta_path}")

    ref_meta = json.loads(ref_meta_path.read_text(encoding="utf-8"))
    act_meta = json.loads(act_meta_path.read_text(encoding="utf-8"))

    ref_tensors = load_infinitrain_state_dict(ref_dir / "ref_step0.bin")
    act_tensors = load_infinitrain_state_dict(actual_dir / "actual_step0.bin")

    expected_params, expected_bn_stats = _extract_expected_schema_keys(ref_meta, cfg)
    expected_required_keys = (
        ["train_logits", "eval_logits", "loss"]
        + [f"grad.{p}" for p in expected_params]
        + [f"step1_param.{p}" for p in expected_params]
        + [f"step1_bn.{b}" for b in expected_bn_stats]
    )

    missing_ref = [k for k in expected_required_keys if k not in ref_tensors]
    missing_act = [k for k in expected_required_keys if k not in act_tensors]
    if missing_ref:
        raise KeyError(
            f"Reference bundle missing {len(missing_ref)} required key(s): "
            f"{missing_ref[:10]}"
        )
    if missing_act:
        raise KeyError(
            f"InfiniTrain bundle missing {len(missing_act)} required key(s): "
            f"{missing_act[:10]}"
        )

    def _tracked_keys(sd: dict[str, torch.Tensor]) -> set[str]:
        return {
            k
            for k in sd
            if k in ("train_logits", "eval_logits", "loss")
            or k.startswith("grad.")
            or k.startswith("step1_param.")
            or (k.startswith("step1_bn.") and not k.endswith("num_batches_tracked"))
        }

    extra_ref = sorted(_tracked_keys(ref_tensors) - set(expected_required_keys))
    extra_act = sorted(_tracked_keys(act_tensors) - set(expected_required_keys))
    if extra_ref or extra_act:
        raise ValueError(
            f"Unexpected alignment keys vs schema: extra_ref={extra_ref[:10]}, "
            f"extra_act={extra_act[:10]}"
        )

    records: list[MetricRecord] = []

    def check_tensor(category: str, key: str, rule_key: str) -> None:
        stats = compute_detailed_error_stats(act_tensors[key], ref_tensors[key])
        rule_cfg = thresholds[rule_key][device]
        strict_passed, strict_rule = evaluate_rule(
            stats.max_abs,
            stats.rel_l2,
            rule_cfg,
            zero_ref_atol=zero_ref_atol,
            allow_zero_ref_atol=False,
        )
        eng_passed, eng_rule = evaluate_rule(
            stats.max_abs,
            stats.rel_l2,
            rule_cfg,
            zero_ref_atol=zero_ref_atol,
            allow_zero_ref_atol=True,
        )
        records.append(
            MetricRecord(
                category=category,
                name=key,
                max_abs=stats.max_abs,
                mean_abs=stats.mean_abs,
                p50_abs=stats.p50_abs,
                p95_abs=stats.p95_abs,
                p99_abs=stats.p99_abs,
                rel_l2=stats.rel_l2,
                ref_l2=stats.ref_l2,
                actual_l2=stats.actual_l2,
                passed=strict_passed,
                rule=strict_rule,
                engineering_passed=eng_passed,
                engineering_rule=eng_rule,
                near_zero_ref=(not strict_passed and eng_passed),
            )
        )

    for logits_key in ("train_logits", "eval_logits"):
        check_tensor("forward_logits", logits_key, "forward_logits")

    check_tensor("loss", "loss", "loss")

    for param_name in expected_params:
        check_tensor("param_grad", f"grad.{param_name}", "param_grad")
    for param_name in expected_params:
        check_tensor(
            "param_after_step", f"step1_param.{param_name}", "param_after_step"
        )
    for bn_name in expected_bn_stats:
        check_tensor("bn_running_stats", f"step1_bn.{bn_name}", "bn_running_stats")

    if "step_losses" not in ref_meta or "step_losses" not in act_meta:
        raise KeyError("Metadata missing 'step_losses'")
    ref_losses = ref_meta["step_losses"]
    act_losses = act_meta["step_losses"]
    if (
        not isinstance(ref_losses, list)
        or not isinstance(act_losses, list)
        or not ref_losses
        or not act_losses
    ):
        raise ValueError("step_losses must be non-empty lists in both ref and actual")
    if "num_steps" in ref_meta:
        expected_steps = int(ref_meta["num_steps"])
        if expected_steps <= 0 or len(ref_losses) != expected_steps:
            raise ValueError(
                f"Reference step_losses length ({len(ref_losses)}) != num_steps ({expected_steps})"
            )
    if len(ref_losses) != len(act_losses):
        raise ValueError(
            f"Step count mismatch: actual={len(act_losses)} vs ref={len(ref_losses)}"
        )

    multi_step_report: list[dict[str, Any]] = []
    multi_step_ok = True
    rel_limit = float(thresholds["multi_step_loss"][device]["rel_diff"])
    for step_idx, (act_raw, ref_raw) in enumerate(zip(act_losses, ref_losses)):
        act_l = float(act_raw)
        ref_l = float(ref_raw)
        if not math.isfinite(ref_l):
            raise ValueError(
                f"Non-finite reference loss at step {step_idx}: {ref_raw!r}"
            )
        if not math.isfinite(act_l):
            raise ValueError(f"Non-finite actual loss at step {step_idx}: {act_raw!r}")
        abs_diff = abs(act_l - ref_l)
        rel_diff = abs_diff / (abs(ref_l) + REL_L2_EPS)
        ok = rel_diff <= rel_limit
        trend_ok = True
        if multi_step_report:
            prev = multi_step_report[-1]
            actual_delta = act_l - prev["actual_loss"]
            ref_delta = ref_l - prev["ref_loss"]
            trend_ok = (actual_delta > 0) == (ref_delta > 0) and (actual_delta < 0) == (
                ref_delta < 0
            )
        multi_step_ok = multi_step_ok and ok and trend_ok
        multi_step_report.append(
            {
                "step": step_idx,
                "actual_loss": act_l,
                "ref_loss": ref_l,
                "abs_diff": abs_diff,
                "rel_diff": rel_diff,
                "trend_passed": trend_ok,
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
    zero_ref_atol: float = DEFAULT_ZERO_REF_ATOL,
) -> tuple[bool, list[MetricRecord]]:
    """Compare standalone operator outputs against PyTorch reference suite."""
    cfg = load_model_config(config_path)
    thresholds = cfg["alignment_thresholds"]
    manifest_path = ref_dir / "op_suite_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing operator suite manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = manifest.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("op_suite_manifest.json must contain a non-empty 'cases' list")

    records: list[MetricRecord] = []

    key_rules = {
        "output": ("op_forward", "forward_logits"),
        "grad_input": ("op_grad_input", "param_grad"),
        "grad_weight": ("op_grad_weight", "param_grad"),
        "grad_bias": ("op_grad_bias", "param_grad"),
        "running_mean_out": ("op_bn_stats", "bn_running_stats"),
        "running_var_out": ("op_bn_stats", "bn_running_stats"),
    }

    for case in cases:
        name = case["name"]
        ref_sd = load_infinitrain_state_dict(ref_dir / case["file"])
        act_sd = load_infinitrain_state_dict(actual_dir / f"actual_{case['file']}")
        checked_in_case = 0
        for tensor_key, (category, rule_key) in key_rules.items():
            if tensor_key not in ref_sd:
                continue
            if tensor_key not in act_sd:
                raise KeyError(
                    f"InfiniTrain operator output for {name} missing key: {tensor_key}"
                )
            stats = compute_detailed_error_stats(act_sd[tensor_key], ref_sd[tensor_key])
            rule_cfg = thresholds[rule_key][device]
            strict_passed, strict_rule = evaluate_rule(
                stats.max_abs,
                stats.rel_l2,
                rule_cfg,
                zero_ref_atol=zero_ref_atol,
                allow_zero_ref_atol=False,
            )
            eng_passed, eng_rule = evaluate_rule(
                stats.max_abs,
                stats.rel_l2,
                rule_cfg,
                zero_ref_atol=zero_ref_atol,
                allow_zero_ref_atol=True,
            )
            records.append(
                MetricRecord(
                    category=category,
                    name=f"{name}.{tensor_key}",
                    max_abs=stats.max_abs,
                    mean_abs=stats.mean_abs,
                    p50_abs=stats.p50_abs,
                    p95_abs=stats.p95_abs,
                    p99_abs=stats.p99_abs,
                    rel_l2=stats.rel_l2,
                    ref_l2=stats.ref_l2,
                    actual_l2=stats.actual_l2,
                    passed=strict_passed,
                    rule=strict_rule,
                    engineering_passed=eng_passed,
                    engineering_rule=eng_rule,
                    near_zero_ref=(not strict_passed and eng_passed),
                )
            )
            checked_in_case += 1
        if checked_in_case == 0:
            raise ValueError(
                f"Operator case {name!r} had zero comparable reference tensors"
            )

    if not records:
        raise ValueError("Operator suite produced zero comparison records")
    return all(r.passed for r in records), records


def verify_exact_state_dict(
    path_a: Path, path_b: Path, tol: float = 0.0
) -> tuple[bool, list[dict[str, Any]]]:
    """Verify two CKPT state_dicts match element-wise (default exact tol=0.0)."""
    sd_a = load_infinitrain_state_dict(path_a)
    sd_b = load_infinitrain_state_dict(path_b)
    if not sd_a:
        raise ValueError(f"StateDict is empty: {path_a}")
    if set(sd_a.keys()) != set(sd_b.keys()):
        missing_a = sorted(set(sd_b.keys()) - set(sd_a.keys()))
        missing_b = sorted(set(sd_a.keys()) - set(sd_b.keys()))
        raise ValueError(
            f"StateDict key mismatch: missing_in_a={missing_a}, missing_in_b={missing_b}"
        )
    details: list[dict[str, Any]] = []
    all_ok = True
    for key in sorted(sd_a):
        stats = compute_detailed_error_stats(sd_a[key], sd_b[key])
        ok = stats.max_abs <= tol
        all_ok = all_ok and ok
        details.append(
            {
                "key": key,
                "max_abs": stats.max_abs,
                "mean_abs": stats.mean_abs,
                "p50_abs": stats.p50_abs,
                "p95_abs": stats.p95_abs,
                "p99_abs": stats.p99_abs,
                "rel_l2": stats.rel_l2,
                "ref_l2": stats.ref_l2,
                "passed": ok,
            }
        )
    return all_ok, details


def verify_ddp_rank_indices(
    index_files: list[Path], expected_total: int
) -> tuple[bool, dict[str, Any]]:
    """Verify per-rank sample indices are pairwise disjoint and cover [0, N)."""
    if expected_total < 0:
        raise ValueError(f"expected_total must be >= 0, got {expected_total}")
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
    if not keys:
        raise ValueError("DDP gradient bundles are empty")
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
            sync_stats = compute_detailed_error_stats(synced[r][key], ref_sync)
            worst_sync_max_abs = max(worst_sync_max_abs, sync_stats.max_abs)
            local_stats = compute_detailed_error_stats(locals_[r][key], locals_[0][key])
            max_local_diff = max(max_local_diff, local_stats.max_abs)

        mean_local = sum(
            locals_[r][key].to(torch.float64) for r in range(world_size)
        ) / float(world_size)
        avg_stats = compute_detailed_error_stats(ref_sync, mean_local.to(torch.float32))
        worst_avg_max_abs = max(worst_avg_max_abs, avg_stats.max_abs)
        worst_avg_rel_l2 = max(worst_avg_rel_l2, avg_stats.rel_l2)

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
    if not common_keys:
        raise ValueError("No common keys found between reference bundles")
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
        stats = compute_detailed_error_stats(sd_a[key], sd_b[key])
        records.append(
            MetricRecord(
                category=cat,
                name=key,
                max_abs=stats.max_abs,
                mean_abs=stats.mean_abs,
                p50_abs=stats.p50_abs,
                p95_abs=stats.p95_abs,
                p99_abs=stats.p99_abs,
                rel_l2=stats.rel_l2,
                ref_l2=stats.ref_l2,
                actual_l2=stats.actual_l2,
                passed=True,
                rule="pytorch_self_diff",
                engineering_passed=True,
                engineering_rule="pytorch_self_diff",
                near_zero_ref=False,
            )
        )
    return records


def diagnose_layer_trace(
    ref_trace_path: Path,
    actual_trace_path: Path,
    *,
    fwd_atol: float = 1e-4,
    grad_rel_tol: float = 1e-3,
    boundary_eps: float = 1e-4,
) -> dict[str, Any]:
    """Compare per-layer forward activations, ReLU/ReLU6 masks, and backward grads.

    Pinpoints the first forward divergence layer and first activation sign-flip
    across ReLU (0) or ReLU6 (0, 6) boundaries.
    """
    ref_sd = load_infinitrain_state_dict(ref_trace_path)
    act_sd = load_infinitrain_state_dict(actual_trace_path)
    common = sorted(set(ref_sd.keys()).intersection(act_sd.keys()))
    if not common:
        raise ValueError("Layer trace bundles have zero common keys")

    missing_in_act = sorted(set(ref_sd.keys()) - set(act_sd.keys()))
    missing_in_ref = sorted(set(act_sd.keys()) - set(ref_sd.keys()))

    layer_rows: list[dict[str, Any]] = []
    first_fwd_div: dict[str, Any] | None = None
    first_mask_flip: dict[str, Any] | None = None
    first_grad_div: dict[str, Any] | None = None

    for key in common:
        ref_t = ref_sd[key]
        act_t = act_sd[key]
        stats = compute_detailed_error_stats(act_t, ref_t)

        row: dict[str, Any] = {
            "name": key,
            "shape": list(ref_t.shape),
            "max_abs": stats.max_abs,
            "mean_abs": stats.mean_abs,
            "p50_abs": stats.p50_abs,
            "p95_abs": stats.p95_abs,
            "p99_abs": stats.p99_abs,
            "rel_l2": stats.rel_l2,
            "ref_l2": stats.ref_l2,
        }

        if key.startswith("fwd."):
            a_f = act_t.detach().cpu().to(torch.float64)
            r_f = ref_t.detach().cpu().to(torch.float64)
            # Legacy traces may have named ReLUs but no type suffix.
            flips_zero = flips_six = 0
            if key.endswith((":ReLU", ".relu")):
                flips_zero = int(((a_f > 0.0) != (r_f > 0.0)).sum().item())
            elif key.endswith((":ReLU6", ".relu6")):
                a_active = (a_f > 0.0) & (a_f < 6.0)
                r_active = (r_f > 0.0) & (r_f < 6.0)
                flips_six = int((a_active != r_active).sum().item())
            near_zero = int((r_f.abs() < boundary_eps).sum().item())
            near_six = int(((r_f - 6.0).abs() < boundary_eps).sum().item())
            row.update(
                {
                    "relu_mask_flips": flips_zero,
                    "relu6_mask_flips": flips_six,
                    "ref_near_zero_count": near_zero,
                    "ref_near_six_count": near_six,
                    "ref_min_abs": float(r_f.abs().min().item()),
                }
            )
            if first_fwd_div is None and stats.max_abs > fwd_atol:
                first_fwd_div = row
            if first_mask_flip is None and (flips_zero > 0 or flips_six > 0):
                first_mask_flip = row
        elif key.startswith("bwd."):
            # The last divergent forward call is first in reverse order.
            if stats.rel_l2 > grad_rel_tol:
                first_grad_div = row

        layer_rows.append(row)

    return {
        "num_compared": len(layer_rows),
        "missing_in_actual": missing_in_act,
        "missing_in_ref": missing_in_ref,
        "first_forward_divergence": first_fwd_div,
        "first_activation_mask_flip": first_mask_flip,
        "first_backward_divergence": first_grad_div,
        "layers": layer_rows,
    }


def summarize_records(
    records: list[MetricRecord], multi_step_report: list[dict[str, Any]]
) -> dict[str, Any]:
    """Build structured strict vs engineering summary statistics per category."""
    categories: dict[str, list[MetricRecord]] = {}
    for rec in records:
        categories.setdefault(rec.category, []).append(rec)

    cat_summary: dict[str, Any] = {}
    for cat, items in categories.items():
        strict_pass_cnt = sum(1 for r in items if r.passed)
        eng_pass_cnt = sum(1 for r in items if r.engineering_passed)
        near_zero_cnt = sum(1 for r in items if r.near_zero_ref)
        use_rel = "rel_l2" in items[0].rule and "max_abs" not in items[0].rule
        worst_item = max(items, key=lambda r: r.rel_l2 if use_rel else r.max_abs)
        cat_summary[cat] = {
            "count": len(items),
            "strict_passed_count": strict_pass_cnt,
            "engineering_passed_count": eng_pass_cnt,
            "strict_passed": strict_pass_cnt == len(items),
            "engineering_passed": eng_pass_cnt == len(items),
            "near_zero_ref_count": near_zero_cnt,
            "max_abs_worst": max(r.max_abs for r in items),
            "mean_abs_avg": sum(r.mean_abs for r in items) / len(items),
            "p50_abs_worst": max(r.p50_abs for r in items),
            "p95_abs_worst": max(r.p95_abs for r in items),
            "p99_abs_worst": max(r.p99_abs for r in items),
            "rel_l2_worst": max(r.rel_l2 for r in items),
            "worst_layer": worst_item.name,
            "rule": items[0].rule,
            "engineering_rule": items[0].engineering_rule,
        }

    trend_ok = all(row["trend_passed"] for row in multi_step_report)
    multi_step_ok = trend_ok and all(row["passed"] for row in multi_step_report)
    strict_passed = all(r.passed for r in records) and multi_step_ok
    engineering_passed = all(r.engineering_passed for r in records) and multi_step_ok
    near_zero_overrides = [r.name for r in records if r.near_zero_ref]

    return {
        "strict_passed": strict_passed,
        "engineering_passed": engineering_passed,
        "multi_step_passed": multi_step_ok,
        "trend_passed": trend_ok,
        "total_records": len(records),
        "strict_passed_records": sum(1 for r in records if r.passed),
        "engineering_passed_records": sum(1 for r in records if r.engineering_passed),
        "near_zero_ref_override_count": len(near_zero_overrides),
        "near_zero_ref_overrides": near_zero_overrides,
        "categories": cat_summary,
    }


def format_markdown_summary(
    records: list[MetricRecord], multi_step_report: list[dict[str, Any]]
) -> str:
    """Format category-aggregated strict vs engineering stats as a Markdown table."""
    summary = summarize_records(records, multi_step_report)
    lines = [
        "| 对比项 | 严格通过 | 工程容差 | max_abs (最差) | mean_abs (均值) | p50_abs | p95_abs | p99_abs | rel_L2 (最差) | 最差层 | 严格判据 | 严格状态 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for cat, info in summary["categories"].items():
        lines.append(
            f"| {cat} | {info['strict_passed_count']}/{info['count']} | "
            f"{info['engineering_passed_count']}/{info['count']} | "
            f"{info['max_abs_worst']:.3e} | {info['mean_abs_avg']:.3e} | "
            f"{info['p50_abs_worst']:.3e} | {info['p95_abs_worst']:.3e} | "
            f"{info['p99_abs_worst']:.3e} | {info['rel_l2_worst']:.3e} | "
            f"`{info['worst_layer']}` | `{info['rule']}` | "
            f"{'PASS' if info['strict_passed'] else 'FAIL'} |"
        )

    if multi_step_report:
        lines.append("")
        lines.append(
            "| Step | InfiniTrain Loss | PyTorch Loss | abs_diff | rel_diff | 偏差 | 趋势 |"
        )
        lines.append("| ---: | ---: | ---: | ---: | ---: | --- | --- |")
        for row in multi_step_report:
            lines.append(
                f"| {row['step']} | {row['actual_loss']:.6f} | {row['ref_loss']:.6f} | "
                f"{row['abs_diff']:.3e} | {row['rel_diff']:.3e} | "
                f"{'PASS' if row['passed'] else 'FAIL'} | "
                f"{'PASS' if row['trend_passed'] else 'FAIL'} |"
            )

    if summary["near_zero_ref_override_count"] > 0:
        lines.append("")
        lines.append(
            f"Note: {summary['near_zero_ref_override_count']} record(s) failed strict "
            "rel_l2 while satisfying engineering near-zero tolerance "
            f"(max_abs <= {DEFAULT_ZERO_REF_ATOL:g}); official verdict remains strict."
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
    p_align.add_argument("--zero-ref-atol", type=float, default=DEFAULT_ZERO_REF_ATOL)
    p_align.add_argument("--json-out", type=Path, default=None)

    p_ops = sub.add_parser(
        "align-ops", help="Verify standalone operator suite alignment against PyTorch."
    )
    p_ops.add_argument("--ref-dir", type=Path, required=True)
    p_ops.add_argument("--actual-dir", type=Path, required=True)
    p_ops.add_argument("--device", choices=("cpu", "cuda"), required=True)
    p_ops.add_argument("--config", type=Path, default=None)
    p_ops.add_argument("--zero-ref-atol", type=float, default=DEFAULT_ZERO_REF_ATOL)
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

    p_trace = sub.add_parser(
        "diagnose-trace",
        help="Compare per-layer trace bundles to pinpoint first divergence & ReLU flips.",
    )
    p_trace.add_argument("--ref-trace", type=Path, required=True)
    p_trace.add_argument("--actual-trace", type=Path, required=True)
    p_trace.add_argument("--fwd-atol", type=float, default=1e-4)
    p_trace.add_argument("--grad-rel-tol", type=float, default=1e-3)
    p_trace.add_argument("--json-out", type=Path, default=None)

    return parser.parse_args()


def _run_command(args: argparse.Namespace) -> int:
    if args.command == "align":
        passed, records, multi_step = verify_model_alignment(
            args.ref_dir,
            args.actual_dir,
            args.device,
            args.config,
            zero_ref_atol=args.zero_ref_atol,
        )
        summary = summarize_records(records, multi_step)
        print(format_markdown_summary(records, multi_step))
        if args.json_out is not None:
            payload = {
                "passed": passed,
                "strict_passed": summary["strict_passed"],
                "engineering_passed": summary["engineering_passed"],
                "device": args.device,
                "summary": summary,
                "records": [asdict(r) for r in records],
                "multi_step": multi_step,
            }
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0 if passed else 1

    if args.command == "align-ops":
        passed, records = verify_ops_alignment(
            args.ref_dir,
            args.actual_dir,
            args.device,
            args.config,
            zero_ref_atol=args.zero_ref_atol,
        )
        summary = summarize_records(records, [])
        print(format_markdown_summary(records, []))
        if args.json_out is not None:
            payload = {
                "passed": passed,
                "strict_passed": summary["strict_passed"],
                "engineering_passed": summary["engineering_passed"],
                "device": args.device,
                "summary": summary,
                "records": [asdict(r) for r in records],
            }
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0 if passed else 1

    if args.command == "exact":
        passed, details = verify_exact_state_dict(args.a, args.b, args.tol)
        worst = max((d["max_abs"] for d in details), default=0.0)
        print(
            f"Checked {len(details)} tensors (tol={args.tol:g}): "
            f"worst_max_abs={worst:.3e} -> {'PASS' if passed else 'FAIL'}"
        )
        return 0 if passed else 1

    if args.command == "ddp-indices":
        passed, summary = verify_ddp_rank_indices(args.files, args.total)
        print(json.dumps(summary, indent=2))
        return 0 if passed else 1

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
        return 0

    if args.command == "ddp-grads":
        passed, summary = verify_ddp_grads(
            args.dir,
            args.world_size,
            args.sync_tol,
            args.avg_tol,
            args.min_local_diff,
        )
        print(json.dumps(summary, indent=2))
        return 0 if passed else 1

    if args.command == "diagnose-trace":
        report = diagnose_layer_trace(
            args.ref_trace,
            args.actual_trace,
            fwd_atol=args.fwd_atol,
            grad_rel_tol=args.grad_rel_tol,
        )
        print(json.dumps(report, indent=2))
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 0

    raise ValueError(f"Unsupported command: {args.command}")


def main() -> None:
    args = parse_args()
    try:
        rc = _run_command(args)
    except (
        FileNotFoundError,
        KeyError,
        ValueError,
        EOFError,
        json.JSONDecodeError,
        OSError,
    ) as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
    sys.exit(rc)


if __name__ == "__main__":
    main()
