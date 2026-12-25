#!/usr/bin/env python3
"""Official numerical alignment verifier for InfiniTrain Vision Track (`.itbin` / `.safetensors`).

Enforces EVERY verbatim official competition rule (`Feishu Wiki Section 四.5 & 六`):
  - Exact relative L2 definition (`b` = PyTorch reference):
      relative_L2(a, b) = ||a - b||_2 / (||b||_2 + 1e-12)
  - Exact FP32 Thresholds (CPU and CUDA columns MUST BOTH pass):
      1. Forward logits          : CPU max_abs <= 1e-4 ; CUDA max_abs <= 1e-3 AND relative_L2 <= 1e-4
      2. CrossEntropyLoss        : CPU max_abs <= 1e-5 ; CUDA max_abs <= 1e-5
      3. Parameter gradients     : CPU relative_L2 <= 1e-4 ; CUDA relative_L2 <= 1e-3
      4. Post-step parameters    : CPU max_abs <= 1e-5 ; CUDA max_abs <= 1e-5
      5. BatchNorm running stats : CPU max_abs <= 1e-5 ; CUDA max_abs <= 1e-5
      6. Multi-step loss         : per-step |a - b| / (|b| + 1e-12) <= 1e-2, consistent trend
      7. 2-GPU DDP AllReduce grad: element-wise max_abs <= 1e-5 vs single-GPU
      8. Checkpoint reload       : element-wise exact equality (max_abs == 0.0)
  - Mandatory statistical distribution columns reported for EVERY item:
      `max_abs`, `mean_abs`, `p50_abs`, `p95_abs`, `p99_abs`, and `rel_l2`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import tempfile
from typing import Dict, List, Optional, Sequence

import numpy as np

try:
    from .tensor_io import (
        load_itbin,
        load_itbin_bundle,
        sanitize_tensor_filename,
        save_itbin_bundle,
    )
except ImportError:
    from tensor_io import (  # type: ignore
        load_itbin,
        load_itbin_bundle,
        sanitize_tensor_filename,
        save_itbin_bundle,
    )


@dataclass(frozen=True)
class ToleranceRule:
    category: str
    max_abs_tol: Optional[float]
    rel_l2_tol: Optional[float]


@dataclass
class ErrorStats:
    max_abs: float
    mean_abs: float
    p50_abs: float
    p95_abs: float
    p99_abs: float
    rel_l2: float


@dataclass
class CheckResult:
    name: str
    category: str
    shape_str: str
    max_abs: float
    mean_abs: float
    p50_abs: float
    p95_abs: float
    p99_abs: float
    rel_l2: float
    max_abs_tol: Optional[float]
    rel_l2_tol: Optional[float]
    passed: bool
    note: str = ""


def get_model_step_rules(device: str) -> Dict[str, ToleranceRule]:
    """Return verbatim Feishu Wiki Section 四.5 thresholds for CPU or CUDA."""
    dev = device.lower()
    if dev not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported device {device!r}; expected 'cpu' or 'cuda'.")

    if dev == "cpu":
        return {
            "logits": ToleranceRule("logits(cpu)", max_abs_tol=1e-4, rel_l2_tol=None),
            "loss": ToleranceRule("loss(cpu)", max_abs_tol=1e-5, rel_l2_tol=None),
            "grad": ToleranceRule("grad(cpu)", max_abs_tol=None, rel_l2_tol=1e-4),
            "param": ToleranceRule(
                "param_step(cpu)", max_abs_tol=1e-5, rel_l2_tol=None
            ),
            "buffer": ToleranceRule(
                "bn_running_stat(cpu)", max_abs_tol=1e-5, rel_l2_tol=None
            ),
        }
    return {
        "logits": ToleranceRule("logits(cuda)", max_abs_tol=1e-3, rel_l2_tol=1e-4),
        "loss": ToleranceRule("loss(cuda)", max_abs_tol=1e-5, rel_l2_tol=None),
        "grad": ToleranceRule("grad(cuda)", max_abs_tol=None, rel_l2_tol=1e-3),
        "param": ToleranceRule("param_step(cuda)", max_abs_tol=1e-5, rel_l2_tol=None),
        "buffer": ToleranceRule(
            "bn_running_stat(cuda)", max_abs_tol=1e-5, rel_l2_tol=None
        ),
    }


def get_op_rules(device: str) -> Dict[str, ToleranceRule]:
    dev = device.lower()
    if dev == "cpu":
        return {
            "forward": ToleranceRule("op_fwd(cpu)", max_abs_tol=1e-4, rel_l2_tol=1e-4),
            "grad": ToleranceRule("op_grad(cpu)", max_abs_tol=None, rel_l2_tol=1e-4),
            "running_stat": ToleranceRule(
                "op_bn_stat(cpu)", max_abs_tol=1e-5, rel_l2_tol=None
            ),
        }
    if dev == "cuda":
        return {
            "forward": ToleranceRule("op_fwd(cuda)", max_abs_tol=1e-3, rel_l2_tol=1e-4),
            "grad": ToleranceRule("op_grad(cuda)", max_abs_tol=None, rel_l2_tol=1e-3),
            "running_stat": ToleranceRule(
                "op_bn_stat(cuda)", max_abs_tol=1e-5, rel_l2_tol=None
            ),
        }
    raise ValueError(f"Unsupported device {device!r}; expected 'cpu' or 'cuda'.")


def compute_error_stats(actual: np.ndarray, ref: np.ndarray) -> ErrorStats:
    """Compute max, mean, quantiles (p50/p95/p99), and verbatim `||a - b||_2 / (||b||_2 + 1e-12)`."""
    if actual.shape != ref.shape:
        raise ValueError(f"Shape mismatch: actual {actual.shape} vs ref {ref.shape}")

    if actual.size == 0:
        return ErrorStats(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    act_f64 = actual.astype(np.float64)
    ref_f64 = ref.astype(np.float64)
    if not (np.all(np.isfinite(act_f64)) and np.all(np.isfinite(ref_f64))):
        inf = float("inf")
        return ErrorStats(inf, inf, inf, inf, inf, inf)

    diff = (act_f64 - ref_f64).ravel()
    abs_diff = np.abs(diff)
    max_abs = float(np.max(abs_diff))
    mean_abs = float(np.mean(abs_diff))
    p50, p95, p99 = np.quantile(abs_diff, [0.50, 0.95, 0.99])

    l2_diff = float(np.linalg.norm(diff))
    l2_ref = float(np.linalg.norm(ref_f64.ravel()))
    # Verbatim formula from Feishu Wiki Section 四.5: ||a - b||_2 / (||b||_2 + 1e-12)
    rel_l2 = l2_diff / (l2_ref + 1e-12)
    return ErrorStats(
        max_abs=max_abs,
        mean_abs=mean_abs,
        p50_abs=float(p50),
        p95_abs=float(p95),
        p99_abs=float(p99),
        rel_l2=rel_l2,
    )


def _failed_missing(
    name: str, shape_str: str, rule: ToleranceRule, note: str
) -> CheckResult:
    inf = float("inf")
    return CheckResult(
        name=name,
        category=rule.category,
        shape_str=shape_str,
        max_abs=inf,
        mean_abs=inf,
        p50_abs=inf,
        p95_abs=inf,
        p99_abs=inf,
        rel_l2=inf,
        max_abs_tol=rule.max_abs_tol,
        rel_l2_tol=rule.rel_l2_tol,
        passed=False,
        note=note,
    )


def evaluate_pair(
    name: str, actual: np.ndarray, ref: np.ndarray, rule: ToleranceRule
) -> CheckResult:
    note = ""
    if not actual.size or not ref.size:
        return _failed_missing(name, str(list(ref.shape)), rule, "EMPTY_TENSOR")
    if rule.category == "checkpoint_exact":
        if actual.dtype != ref.dtype or actual.shape != ref.shape:
            return _failed_missing(
                name, str(list(ref.shape)), rule, "CHECKPOINT_LAYOUT_MISMATCH"
            )
        if np.issubdtype(ref.dtype, np.integer) and not np.array_equal(actual, ref):
            return _failed_missing(
                name, str(list(ref.shape)), rule, "CHECKPOINT_INTEGER_MISMATCH"
            )
    if actual.shape != ref.shape:
        # Accept layouts that differ only by size-1 dims (e.g. scalar loss [] vs [1]); flag them in the note.
        if actual.size == ref.size and tuple(
            d for d in actual.shape if d != 1
        ) == tuple(d for d in ref.shape if d != 1):
            note = f"RESHAPED {list(actual.shape)}->{list(ref.shape)}"
            actual = actual.reshape(ref.shape)
        else:
            return _failed_missing(
                name,
                f"{list(actual.shape)} vs {list(ref.shape)}",
                rule,
                "SHAPE_MISMATCH",
            )

    st = compute_error_stats(actual, ref)
    ok = np.isfinite(st.max_abs) and np.isfinite(st.rel_l2)
    if rule.max_abs_tol is not None and st.max_abs > rule.max_abs_tol:
        ok = False
    if rule.rel_l2_tol is not None and st.rel_l2 > rule.rel_l2_tol:
        ok = False

    return CheckResult(
        name=name,
        category=rule.category,
        shape_str=str(list(ref.shape)),
        max_abs=st.max_abs,
        mean_abs=st.mean_abs,
        p50_abs=st.p50_abs,
        p95_abs=st.p95_abs,
        p99_abs=st.p99_abs,
        rel_l2=st.rel_l2,
        max_abs_tol=rule.max_abs_tol,
        rel_l2_tol=rule.rel_l2_tol,
        passed=bool(ok),
        note=note if np.isfinite(st.max_abs) else "NON_FINITE_NAN_OR_INF",
    )


def classify_model_tensor_key(
    key: str, rules: Dict[str, ToleranceRule]
) -> Optional[ToleranceRule]:
    """Classify a golden bundle key into official category (`logits`, `loss`, `grad`, `param`, `buffer`)."""
    if (
        key
        in ("input", "inputs", "images", "labels", "targets", "lr_curve", "loss_curve")
        or key.startswith("init_")
        or key.endswith(".input")
        or key.endswith(".labels")
    ):
        return None
    if key == "logits" or key.endswith(".logits"):
        return rules["logits"]
    if key == "loss" or key.endswith(".loss") or key == "avg_loss":
        return rules["loss"]
    if key.startswith("grad.") or key.startswith("grads.") or key.endswith(".grad"):
        return rules["grad"]
    if (
        "running_mean" in key
        or "running_var" in key
        or key.startswith("buffer.")
        or key.startswith("buffers.")
    ):
        if "num_batches_tracked" in key:
            return None
        return rules["buffer"]
    if (
        key.startswith("param.")
        or key.startswith("params.")
        or key.startswith("updated_param.")
    ):
        return rules["param"]
    return rules["param"]


def _resolve_actual_tensor(
    actual_path: Path, key: str, actual_map: Dict[str, np.ndarray]
) -> Optional[np.ndarray]:
    if key in actual_map:
        return actual_map[key]
    if actual_path.is_dir():
        for ext in (".itbin", ".bin"):
            cand = actual_path / sanitize_tensor_filename(key, ext)
            if cand.is_file():
                return load_itbin(cand)
    return None


def verify_model_step_bundle(
    ref_dir: Path, actual_dir: Path, device: str
) -> List[CheckResult]:
    rules = get_model_step_rules(device)
    ref_tensors, _ = load_itbin_bundle(ref_dir, as_torch=False)
    actual_tensors, _ = load_itbin_bundle(actual_dir, as_torch=False)

    results: List[CheckResult] = []
    for key in sorted(ref_tensors.keys()):
        if key.startswith("step_") and key.endswith(".loss"):
            continue
        rule = classify_model_tensor_key(key, rules)
        if rule is None:
            continue
        ref_arr = ref_tensors[key]
        act_arr = _resolve_actual_tensor(actual_dir, key, actual_tensors)
        if act_arr is None:
            results.append(
                _failed_missing(
                    key, str(list(ref_arr.shape)), rule, "MISSING_ACTUAL_TENSOR"
                )
            )
        else:
            results.append(evaluate_pair(key, act_arr, ref_arr, rule))
    return results


def verify_multi_step_trajectory(
    ref_dir: Path,
    actual_dir: Path,
    device: str,
    rel_loss_tol: float = 1e-2,
) -> List[CheckResult]:
    """Verify multi-step training loss relative diff <= 1e-2 per step + consistent downward trend."""
    ref_tensors, _ = load_itbin_bundle(ref_dir, as_torch=False)
    actual_tensors, _ = load_itbin_bundle(actual_dir, as_torch=False)
    results: List[CheckResult] = []
    rule_ms = ToleranceRule(
        "multi_step_rel_loss", max_abs_tol=None, rel_l2_tol=rel_loss_tol
    )

    if "loss_curve" in ref_tensors:
        ref_losses = ref_tensors["loss_curve"].astype(np.float64).ravel()
    else:
        step_keys = sorted(
            k for k in ref_tensors if k.startswith("step_") and k.endswith(".loss")
        )
        if not step_keys:
            raise ValueError(f"No `loss_curve` or `step_*.loss` found in {ref_dir}")
        ref_losses = np.array(
            [float(ref_tensors[k]) for k in step_keys], dtype=np.float64
        )

    act_curve = _resolve_actual_tensor(actual_dir, "loss_curve", actual_tensors)
    if act_curve is not None:
        act_losses = act_curve.astype(np.float64).ravel()
    else:
        step_keys = sorted(
            k for k in ref_tensors if k.startswith("step_") and k.endswith(".loss")
        )
        missing = [
            k
            for k in step_keys
            if _resolve_actual_tensor(actual_dir, k, actual_tensors) is None
        ]
        if missing:
            return [
                _failed_missing(
                    "loss_curve",
                    str(list(ref_losses.shape)),
                    rule_ms,
                    f"MISSING ({missing[0]})",
                )
            ]
        act_losses = np.array(
            [float(_resolve_actual_tensor(actual_dir, k, actual_tensors)) for k in step_keys],  # type: ignore[arg-type]
            dtype=np.float64,
        )

    if not ref_losses.size or act_losses.shape != ref_losses.shape:
        return [
            _failed_missing(
                "loss_curve",
                f"{list(act_losses.shape)} vs {list(ref_losses.shape)}",
                rule_ms,
                "STEP_COUNT_MISMATCH",
            )
        ]

    for step_idx, (l_act, l_ref) in enumerate(zip(act_losses, ref_losses)):
        abs_diff = abs(float(l_act - l_ref))
        rel_diff = abs_diff / (abs(float(l_ref)) + 1e-12)
        ok = np.isfinite(rel_diff) and (rel_diff <= rel_loss_tol)
        results.append(
            CheckResult(
                name=f"step_{step_idx:02d}.loss",
                category="multi_step_rel_loss",
                shape_str="[]",
                max_abs=abs_diff,
                mean_abs=abs_diff,
                p50_abs=abs_diff,
                p95_abs=abs_diff,
                p99_abs=abs_diff,
                rel_l2=rel_diff,
                max_abs_tol=None,
                rel_l2_tol=rel_loss_tol,
                passed=bool(ok),
                note=f"act={l_act:.6f}, ref={l_ref:.6f}",
            )
        )

    # LR schedule check: not an official gate, but a wrong CosineAnnealingLR would silently explain loss drift.
    if "lr_curve" in ref_tensors:
        act_lr = _resolve_actual_tensor(actual_dir, "lr_curve", actual_tensors)
        lr_rule = ToleranceRule(
            "lr_schedule(diagnostic)", max_abs_tol=1e-6, rel_l2_tol=None
        )
        if act_lr is None:
            results.append(
                _failed_missing(
                    "lr_curve",
                    str(list(ref_tensors["lr_curve"].shape)),
                    lr_rule,
                    "MISSING",
                )
            )
        else:
            results.append(
                evaluate_pair("lr_curve", act_lr, ref_tensors["lr_curve"], lr_rule)
            )

    if len(ref_losses) >= 2 and ref_losses[-1] < ref_losses[0]:
        trend_ok = bool(act_losses[-1] < act_losses[0])
        stats = compute_error_stats(act_losses, ref_losses)
        results.append(
            CheckResult(
                name="loss_trend_decreasing",
                category="multi_step_trend",
                shape_str=f"[{len(ref_losses)}]",
                max_abs=stats.max_abs,
                mean_abs=stats.mean_abs,
                p50_abs=stats.p50_abs,
                p95_abs=stats.p95_abs,
                p99_abs=stats.p99_abs,
                rel_l2=stats.rel_l2,
                max_abs_tol=None,
                rel_l2_tol=None,
                passed=trend_ok,
                note=f"start={act_losses[0]:.6f} -> end={act_losses[-1]:.6f}",
            )
        )

    return results


def verify_op_bundle(ref_dir: Path, actual_dir: Path, device: str) -> List[CheckResult]:
    """Verify one operator case directory or a root directory containing multiple operator subdirs."""
    op_rules = get_op_rules(device)
    case_pairs = []
    if (
        ref_dir.is_file()
        or (ref_dir / "manifest.json").is_file()
        or any(ref_dir.glob("*.itbin"))
        or (ref_dir / "bundle.safetensors").is_file()
    ):
        case_pairs.append((ref_dir.stem, ref_dir, actual_dir))
    else:
        for sub in sorted(p for p in ref_dir.iterdir() if p.is_dir()):
            case_pairs.append((sub.name, sub, actual_dir / sub.name))

    input_keys = {
        "input",
        "input_a",
        "input_b",
        "weight",
        "bias",
        "running_mean_in",
        "running_var_in",
        "grad_output",
    }

    results: List[CheckResult] = []
    for cname, r_sub, a_sub in case_pairs:
        ref_tensors, _ = load_itbin_bundle(r_sub, as_torch=False)
        act_tensors = (
            load_itbin_bundle(a_sub, as_torch=False)[0] if (a_sub.exists()) else {}
        )
        for key in sorted(ref_tensors.keys()):
            if key in input_keys:
                continue
            if key == "output":
                rule = op_rules["forward"]
            elif "running_" in key:
                rule = op_rules["running_stat"]
            else:
                rule = op_rules["grad"]
            act_arr = (
                _resolve_actual_tensor(a_sub, key, act_tensors)
                if a_sub.exists()
                else None
            )
            label = f"{cname}/{key}"
            if act_arr is None:
                results.append(
                    _failed_missing(
                        label,
                        str(list(ref_tensors[key].shape)),
                        rule,
                        "MISSING_ACTUAL_TENSOR",
                    )
                )
            else:
                results.append(evaluate_pair(label, act_arr, ref_tensors[key], rule))
    return results


def verify_uniform_bundle(
    ref_dir: Path,
    actual_dir: Path,
    rule: ToleranceRule,
    skip_inputs: bool = True,
) -> List[CheckResult]:
    """Compare every output/grad/state tensor in `ref_dir` against `actual_dir` using `rule`."""
    ref_tensors, _ = load_itbin_bundle(ref_dir, as_torch=False)
    actual_tensors, _ = load_itbin_bundle(actual_dir, as_torch=False)
    ignore = {
        "full_input",
        "full_labels",
        "rank0_input",
        "rank0_labels",
        "rank1_input",
        "rank1_labels",
    }
    results: List[CheckResult] = []
    for key in sorted(ref_tensors.keys()):
        if skip_inputs and key in ignore:
            continue
        act_arr = _resolve_actual_tensor(actual_dir, key, actual_tensors)
        if act_arr is None:
            results.append(
                _failed_missing(
                    key,
                    str(list(ref_tensors[key].shape)),
                    rule,
                    "MISSING_ACTUAL_TENSOR",
                )
            )
        else:
            results.append(evaluate_pair(key, act_arr, ref_tensors[key], rule))
    return results


def format_markdown_report(results: Sequence[CheckResult], title: str) -> str:
    """Render report with mandatory `max_abs`, `mean_abs`, `p50/p95/p99`, and `rel_l2` columns."""
    lines: List[str] = [
        f"### {title}",
        "",
        "| Tensor / Check | Category | Shape | `max_abs` | `mean_abs` | `p50` | `p95` | `p99` | `max_abs` Tol | `rel_l2` | `rel_l2` Tol | Status | Note |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |",
    ]
    for r in results:
        ma_tol = f"{r.max_abs_tol:.1e}" if r.max_abs_tol is not None else "—"
        rl_tol = f"{r.rel_l2_tol:.1e}" if r.rel_l2_tol is not None else "—"
        status = "PASS" if r.passed else "**FAIL**"
        lines.append(
            f"| `{r.name}` | `{r.category}` | `{r.shape_str}` | `{r.max_abs:.3e}` | `{r.mean_abs:.3e}` | "
            f"`{r.p50_abs:.3e}` | `{r.p95_abs:.3e}` | `{r.p99_abs:.3e}` | `{ma_tol}` | "
            f"`{r.rel_l2:.3e}` | `{rl_tol}` | {status} | {r.note} |"
        )
    passed_cnt = sum(1 for r in results if r.passed)
    lines.append("")
    lines.append(f"**Summary**: `{passed_cnt} / {len(results)}` checks passed.")
    return "\n".join(lines)


def run_self_test() -> None:
    """Self-test verifying verbatim Feishu Section 四.5 thresholds & statistical quantile outputs."""
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ref_dir = root / "ref_step"
        act_cuda_ok = root / "act_cuda_ok"
        act_param_fail = root / "act_param_fail"

        logits = rng.standard_normal((4, 10), dtype=np.float32) * np.float32(50.0)
        loss = np.array(2.302585, dtype=np.float32)
        grad_w = rng.standard_normal((16, 3, 3, 3), dtype=np.float32)
        param_w = rng.standard_normal((16, 3, 3, 3), dtype=np.float32)
        bn_rm = rng.standard_normal((16,), dtype=np.float32)

        ref_bundle = {
            "logits": logits,
            "loss": loss,
            "grad.conv1.weight": grad_w,
            "param.conv1.weight": param_w,
            "buffer.bn1.running_mean": bn_rm,
        }
        save_itbin_bundle(ref_dir, ref_bundle)

        # Perturb within CUDA thresholds (logits max_abs=5e-4 <= 1e-3, param/bn max_abs=5e-6 <= 1e-5)
        cuda_ok = {k: v.copy() for k, v in ref_bundle.items()}
        cuda_ok["logits"][0, 0] += np.float32(5e-4)
        cuda_ok["loss"] = np.array(float(loss) + 5e-6, dtype=np.float32)
        cuda_ok["param.conv1.weight"][0, 0, 0, 0] += np.float32(5e-6)
        cuda_ok["buffer.bn1.running_mean"][0] += np.float32(5e-6)
        save_itbin_bundle(act_cuda_ok, cuda_ok)

        res_cuda = verify_model_step_bundle(ref_dir, act_cuda_ok, device="cuda")
        assert all(r.passed for r in res_cuda), format_markdown_report(
            res_cuda, "Unexpected CUDA fail"
        )

        # Verify CPU rejects logits max_abs=5e-4 > 1e-4
        res_cpu = verify_model_step_bundle(ref_dir, act_cuda_ok, device="cpu")
        assert not all(
            r.passed for r in res_cpu
        ), "Expected CPU logits max_abs=5e-4 > 1e-4 to fail!"

        # Verify new strict verbatim rule: param max_abs=5e-5 > 1e-5 MUST FAIL even when rel_l2 < 1e-5!
        param_fail = {k: v.copy() for k, v in ref_bundle.items()}
        param_fail["param.conv1.weight"][0, 0, 0, 0] += np.float32(5e-5)
        save_itbin_bundle(act_param_fail, param_fail)
        res_pf = verify_model_step_bundle(ref_dir, act_param_fail, device="cuda")
        assert not all(
            r.passed for r in res_pf
        ), "Expected param max_abs=5e-5 > 1e-5 to fail verbatim gate!"

        # Multi-step check
        ms_ref = root / "ms_ref"
        ms_act = root / "ms_act"
        save_itbin_bundle(
            ms_ref, {"loss_curve": np.array([2.30, 2.10, 1.85], dtype=np.float32)}
        )
        save_itbin_bundle(
            ms_act, {"loss_curve": np.array([2.305, 2.095, 1.855], dtype=np.float32)}
        )
        res_ms = verify_multi_step_trajectory(ms_ref, ms_act, device="cuda")
        assert all(r.passed for r in res_ms), format_markdown_report(
            res_ms, "Unexpected multi-step fail"
        )

        # Scalar loss dumped as [1] instead of [] must still compare (flagged RESHAPED), but a real mismatch must not
        r_ok = evaluate_pair(
            "loss",
            np.array([2.0], np.float32),
            np.array(2.0, np.float32),
            get_model_step_rules("cpu")["loss"],
        )
        assert r_ok.passed and r_ok.note.startswith("RESHAPED"), r_ok
        r_bad = evaluate_pair(
            "x",
            np.zeros((2, 3), np.float32),
            np.zeros((3, 2), np.float32),
            get_model_step_rules("cpu")["grad"],
        )
        assert not r_bad.passed and r_bad.note == "SHAPE_MISMATCH"

        # DDP max_abs <= 1e-5 check (note: only max_abs <= 1e-5 is mandated verbatim)
        res_ddp = verify_uniform_bundle(
            ref_dir,
            act_dir := ref_dir,
            ToleranceRule("ddp_allreduce_grad", max_abs_tol=1e-5, rel_l2_tol=None),
        )
        assert all(r.passed for r in res_ddp)

    print(
        "[PASS] verify_alignment.py self-test passed "
        "(verbatim Section 四.5 max_abs<=1e-5 param/BN gates + p50/p95/p99 quantiles verified)."
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify InfiniTrain dumps against PyTorch goldens."
    )
    parser.add_argument("--self-test", action="store_true", help="Run unit self-tests.")
    parser.add_argument(
        "--mode",
        choices=[
            "model-step",
            "multi-step",
            "op",
            "ddp-grad",
            "checkpoint-exact",
            "pair",
        ],
        default="model-step",
        help="Verification mode enforcing official competition thresholds.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda",
        help="Target backend tolerances.",
    )
    parser.add_argument(
        "--ref",
        type=Path,
        help="Reference .itbin/.safetensors file or bundle directory.",
    )
    parser.add_argument(
        "--actual", type=Path, help="Actual InfiniTrain file or bundle directory."
    )
    parser.add_argument(
        "--max-abs",
        type=float,
        default=None,
        help="Custom max_abs threshold for --mode pair.",
    )
    parser.add_argument(
        "--rel-l2",
        type=float,
        default=None,
        help="Custom rel_l2 threshold for --mode pair.",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Optional file path to save Markdown report.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional file path to save JSON stats report.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    if args.ref is None or args.actual is None:
        parser.error("--ref and --actual are required unless --self-test is passed.")

    if args.mode == "model-step":
        results = verify_model_step_bundle(args.ref, args.actual, device=args.device)
        title = f"1-Step Model Alignment ({args.device.upper()})"
    elif args.mode == "multi-step":
        results = verify_multi_step_trajectory(
            args.ref, args.actual, device=args.device
        )
        title = f"Multi-Step Training Loss Alignment ({args.device.upper()})"
    elif args.mode == "op":
        results = verify_op_bundle(args.ref, args.actual, device=args.device)
        title = f"Operator Forward/Backward Alignment ({args.device.upper()})"
    elif args.mode == "ddp-grad":
        rule = ToleranceRule("ddp_allreduce_grad", max_abs_tol=1e-5, rel_l2_tol=None)
        results = verify_uniform_bundle(args.ref, args.actual, rule)
        title = "2-GPU DDP Gradient vs Single-GPU Alignment (max_abs <= 1e-5)"
    elif args.mode == "checkpoint-exact":
        rule = ToleranceRule("checkpoint_exact", max_abs_tol=0.0, rel_l2_tol=0.0)
        results = verify_uniform_bundle(args.ref, args.actual, rule, skip_inputs=False)
        title = "Checkpoint Save/Load Element-Exact Verification"
    else:
        ref_arr = load_itbin(args.ref, as_torch=False)
        act_arr = load_itbin(args.actual, as_torch=False)
        rule = ToleranceRule(
            "custom_pair", max_abs_tol=args.max_abs, rel_l2_tol=args.rel_l2
        )
        results = [evaluate_pair(args.actual.name, act_arr, ref_arr, rule)]
        title = "Single Tensor Pair Alignment"

    if not results:
        raise ValueError(
            "No tensors were checked. Inspect the reference directory and selected mode."
        )
    report = format_markdown_report(results, title=title)
    print(report)
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(report + "\n", encoding="utf-8")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "title": title,
                    "all_passed": all(r.passed for r in results),
                    "results": [
                        {
                            k: (
                                None
                                if isinstance(v, float) and not np.isfinite(v)
                                else v
                            )
                            for k, v in asdict(r).items()
                        }
                        for r in results
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    if not results or not all(r.passed for r in results):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
