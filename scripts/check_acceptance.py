#!/usr/bin/env python3
"""Strict, fail-closed Acceptance Matrix Checker (Gates G1-G12).

Keeps official scripts/run_models_and_profile.bash and scripts/test_config.json
100% unmodified while independently verifying each acceptance gate G1-G12 with
non-zero exit propagation on any failure, missing file, truncated or malformed
log, unfinished test suite, non-finite loss, sanitizer violation, invalid
benchmark timing, or unverified repository identity.
"""

import argparse
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

# Captures any non-whitespace token for loss/ms so literal nan/inf/-nan are
# parsed and rejected instead of silently ignored.
STEP_RE = re.compile(
    r"\bstep\s+(\d+)/(\d+)\s+\|\s+train loss\s+(\S+)\s+\|.*?"
    r"\(\s*(\S+)\s+ms\s+\|\s+(\S+)\s+tok/s\s+\|\s+peak used:\s+(\d+)\s+MB"
    r"\s+\|\s+peak reserved:\s+(\d+)\s+MB"
)
STEP_PREFIX_RE = re.compile(r"\bstep\s+\d+/\d+|\btrain loss\b")

FATAL_LOG_MARKERS = (
    "Segmentation fault",
    "Check failed:",
    "FATAL",
    "ABORTED",
    "SIGABRT",
    "SIGSEGV",
)

SANITIZER_ERROR_MARKERS = (
    "ERROR: AddressSanitizer",
    "ERROR: LeakSanitizer",
    "SUMMARY: AddressSanitizer",
    "SUMMARY: UndefinedBehaviorSanitizer",
    "SUMMARY: LeakSanitizer",
    "runtime error:",
    "Check failed:",
    "Segmentation fault",
)

CTEST_SUMMARY_RE = re.compile(r"(\d+)% tests passed,\s+(\d+) tests failed out of (\d+)")
GTEST_RUN_RE = re.compile(r"^\[\s*RUN\s*\]\s+(\S+)", re.M)
GTEST_OK_RE = re.compile(r"^\[\s+OK\s+\]\s+(\S+)\s+\(", re.M)
GTEST_SKIP_RE = re.compile(r"^\[\s+SKIPPED\s\]\s+(\S+)\s+\(", re.M)
GTEST_FAIL_RE = re.compile(r"^\[\s+FAILED\s+\]\s+(\S+)\s+\(", re.M)
GTEST_RAN_FOOTER_RE = re.compile(
    r"^\[==========\]\s+(\d+)\s+tests?\s+from\s+\d+\s+test\s+(?:suites?|cases?)\s+ran\.",
    re.M,
)
GTEST_PASSED_FOOTER_RE = re.compile(r"^\[\s+PASSED\s+\]\s+(\d+)\s+tests?\.", re.M)


def parse_train_log(
    path: Path, expected_start_step: int = 1
) -> tuple[list[dict], list[str]]:
    """Parse training step metrics and reject truncated or malformed records."""
    rows: list[dict] = []
    errors: list[str] = []
    if not path.exists():
        return rows, [f"missing:{path}"]
    text = path.read_text(encoding="utf-8", errors="replace")
    for marker in FATAL_LOG_MARKERS:
        if marker in text:
            errors.append(f"fatal_marker:{marker}")
    for lineno, line in enumerate(text.splitlines(), start=1):
        m = STEP_RE.search(line)
        if not m:
            if STEP_PREFIX_RE.search(line):
                errors.append(f"malformed_step_line:{lineno}")
            continue
        loss_token = m.group(3)
        ms_token = m.group(4)
        tps_token = m.group(5)
        try:
            loss_val = float(loss_token)
        except ValueError:
            loss_val = float("nan")
        try:
            ms_val = float(ms_token)
        except ValueError:
            ms_val = float("nan")
        try:
            tps_val = int(tps_token)
        except ValueError:
            tps_val = -1
        rows.append(
            {
                "step": int(m.group(1)),
                "total": int(m.group(2)),
                "loss": loss_val,
                "loss_raw": loss_token,
                "ms": ms_val,
                "tps": tps_val,
                "used_mb": int(m.group(6)),
                "reserved_mb": int(m.group(7)),
            }
        )
    if not rows:
        errors.append("no_step_rows")
    else:
        nonfinite = [
            f"step{r['step']}={r['loss_raw']}"
            for r in rows
            if not math.isfinite(r["loss"])
        ]
        if nonfinite:
            errors.append("nonfinite_loss:" + ",".join(nonfinite))
        bad_timing = [
            f"step{r['step']}"
            for r in rows
            if not math.isfinite(r["ms"]) or r["ms"] <= 0.0 or r["tps"] < 0
        ]
        if bad_timing:
            errors.append("invalid_timing:" + ",".join(bad_timing))
        totals = {r["total"] for r in rows}
        if len(totals) != 1:
            errors.append("inconsistent_step_totals")
        else:
            total = next(iter(totals))
            steps = [r["step"] for r in rows]
            expected_steps = list(range(expected_start_step, total + 1))
            if total < expected_start_step or steps != expected_steps:
                errors.append(
                    f"incomplete_steps:{steps[0]}..{steps[-1]}/{total}"
                    f"(n={len(steps)},expected={expected_start_step}..{total})"
                )
    return rows, errors


def steady_stats(rows: list[dict], warmup: int = 3) -> dict | None:
    if not rows:
        return None
    steady = [r for r in rows if r["step"] > warmup]
    if not steady:
        steady = rows[1:] if len(rows) > 1 else rows
    ms_vals = [r["ms"] for r in steady]
    tps_vals = [r["tps"] for r in steady]
    return {
        "n_steps": len(rows),
        "n_steady": len(steady),
        "median_ms": statistics.median(ms_vals),
        "mean_ms": statistics.mean(ms_vals),
        "median_tps": statistics.median(tps_vals),
        "steady_peak_used_mb": max(r["used_mb"] for r in steady),
        "steady_peak_reserved_mb": max(r["reserved_mb"] for r in steady),
        "full_peak_used_mb": max(r["used_mb"] for r in rows),
        "full_peak_reserved_mb": max(r["reserved_mb"] for r in rows),
        "all_finite": all(math.isfinite(r["loss"]) for r in rows),
    }


def check_ctest_log(path: Path, min_passed: int = 1) -> dict:
    """Parse CTest output, tracking passed, skipped, and failed separately."""
    if not path.exists():
        return {
            "pass": False,
            "passed": 0,
            "skipped": 0,
            "failed": 0,
            "total": 0,
            "detail": f"missing {path}",
        }
    txt = path.read_text(encoding="utf-8", errors="replace")
    m = CTEST_SUMMARY_RE.search(txt)
    if not m:
        return {
            "pass": False,
            "passed": 0,
            "skipped": 0,
            "failed": 0,
            "total": 0,
            "detail": f"no CTest summary line in {path.name}",
        }
    pct, failed, total = int(m.group(1)), int(m.group(2)), int(m.group(3))
    skipped = len(re.findall(r"\*\*\*Skipped", txt))
    passed_lines = len(re.findall(r"\bPassed\s+[0-9.]+\s+sec\b", txt))
    if passed_lines > 0 or skipped > 0:
        passed = passed_lines
        reconciled = (passed + skipped + failed) == total
    else:
        passed = total - failed - skipped
        reconciled = True
    ok = (
        failed == 0 and total > 0 and passed >= min_passed and reconciled and pct == 100
    )
    return {
        "pass": ok,
        "passed": passed,
        "skipped": skipped,
        "failed": failed,
        "total": total,
        "detail": (
            f"{passed} passed, {skipped} skipped, {failed} failed / {total} total"
        ),
    }


def check_gtest_log(
    path: Path,
    required_suites: list[str] | None = None,
    required_cases: list[str] | None = None,
    min_passed: int = 1,
    check_sanitizer: bool = False,
) -> dict:
    """Parse GoogleTest log strictly, reconciling every started case and footer."""
    if not path.exists():
        return {
            "pass": False,
            "passed": 0,
            "skipped": 0,
            "failed": 0,
            "detail": f"missing {path}",
        }
    txt = path.read_text(encoding="utf-8", errors="replace")
    run_cases = GTEST_RUN_RE.findall(txt)
    ok_cases = GTEST_OK_RE.findall(txt)
    skip_cases = GTEST_SKIP_RE.findall(txt)
    fail_cases = GTEST_FAIL_RE.findall(txt)
    ran_footers = [int(n) for n in GTEST_RAN_FOOTER_RE.findall(txt)]
    passed_footers = [int(n) for n in GTEST_PASSED_FOOTER_RE.findall(txt)]

    issues: list[str] = []
    if fail_cases or "[  FAILED  ]" in txt:
        issues.append(f"failed_cases={len(fail_cases)}")
    if not run_cases:
        issues.append("no_started_cases")
    completed_cases = ok_cases + skip_cases + fail_cases
    if len(run_cases) != len(completed_cases):
        issues.append(f"unfinished_cases={len(run_cases) - len(completed_cases)}")
    else:
        remaining = list(completed_cases)
        unmatched = []
        for started in run_cases:
            try:
                remaining.remove(started)
            except ValueError:
                unmatched.append(started)
        if unmatched:
            issues.append(f"unmatched_started={len(unmatched)}")

    if not ran_footers:
        issues.append("missing_gtest_footer")
    else:
        if sum(ran_footers) != len(completed_cases):
            issues.append(
                f"footer_ran_mismatch={sum(ran_footers)}!={len(completed_cases)}"
            )
        if not passed_footers or sum(passed_footers) != len(ok_cases):
            issues.append(
                f"footer_passed_mismatch={sum(passed_footers)}!={len(ok_cases)}"
            )

    if len(ok_cases) < min_passed:
        issues.append(f"passed={len(ok_cases)}<{min_passed}")
    if check_sanitizer:
        for marker in SANITIZER_ERROR_MARKERS:
            if marker in txt:
                issues.append(f"sanitizer:{marker}")
    else:
        for marker in FATAL_LOG_MARKERS:
            if marker in txt:
                issues.append(f"fatal:{marker}")

    if required_suites:
        for suite in required_suites:
            if not any(suite in case for case in ok_cases):
                issues.append(f"missing_suite:{suite}")
    if required_cases:
        for req in required_cases:
            if not any(req in case for case in ok_cases):
                if any(req in case for case in skip_cases):
                    issues.append(f"required_case_skipped:{req}")
                else:
                    issues.append(f"missing_required_case:{req}")

    passed_ok = len(issues) == 0
    detail = (
        f"{len(ok_cases)} passed, {len(skip_cases)} skipped, "
        f"{len(fail_cases)} failed"
    )
    if issues:
        detail += " [" + "; ".join(issues) + "]"
    return {
        "pass": passed_ok,
        "passed": len(ok_cases),
        "skipped": len(skip_cases),
        "failed": len(fail_cases),
        "detail": detail,
    }


def _check_log_dir_parity(
    compare_loss_py: Path,
    baseline_dir: Path,
    target_dir: Path,
    expected_cases: list[str],
    threshold_fp32: str = "1e-5",
    threshold_bf16: str = "1e-2",
    compare_tps_py: Path | None = None,
) -> tuple[bool, str]:
    """Run official comparator(s) AND enforce complete baseline case coverage."""
    if not compare_loss_py.exists():
        return False, f"missing comparator {compare_loss_py}"
    if not baseline_dir.is_dir() or not target_dir.is_dir():
        return False, f"missing log dir ({baseline_dir} / {target_dir})"

    base_logs = sorted(p.name for p in baseline_dir.glob("*.log"))
    targ_logs = sorted(p.name for p in target_dir.glob("*.log"))
    if not base_logs:
        return False, "no baseline log files to compare"
    required = sorted(set(expected_cases) | set(base_logs))

    missing_base = [c for c in required if c not in base_logs]
    missing_targ = [c for c in required if c not in targ_logs]
    if missing_base or missing_targ:
        return (
            False,
            f"case mismatch missing_base={missing_base} missing_target={missing_targ}",
        )
    if expected_cases and sorted(expected_cases) != base_logs:
        extra_base = sorted(set(base_logs) - set(expected_cases))
        if extra_base:
            return False, f"unlisted_baseline_cases={extra_base}"

    for fname in required:
        b_rows, b_err = parse_train_log(baseline_dir / fname)
        t_rows, t_err = parse_train_log(target_dir / fname)
        if b_err or t_err:
            return False, f"{fname} parse error base={b_err} target={t_err}"
        if len(b_rows) != len(t_rows):
            return (
                False,
                f"{fname} step count mismatch {len(b_rows)} vs {len(t_rows)}",
            )

    loss_res = subprocess.run(
        [
            sys.executable,
            str(compare_loss_py),
            str(baseline_dir),
            str(target_dir),
            "--threshold-fp32",
            threshold_fp32,
            "--threshold-bf16",
            threshold_bf16,
        ],
        capture_output=True,
        text=True,
    )
    if loss_res.returncode != 0:
        return False, f"compare_loss rc={loss_res.returncode}"

    tps_msg = ""
    if compare_tps_py is not None:
        if not compare_tps_py.exists():
            return False, f"missing {compare_tps_py}"
        tps_res = subprocess.run(
            [
                sys.executable,
                str(compare_tps_py),
                str(baseline_dir),
                str(target_dir),
            ],
            capture_output=True,
            text=True,
        )
        if tps_res.returncode != 0:
            return False, f"compare_tps rc={tps_res.returncode}"
        tps_msg = ", compare_tps rc=0"

    return True, f"{len(required)}/{len(required)} cases compare_loss rc=0{tps_msg}"


def check_g1(cfg: dict) -> dict:
    """G1: Official runner & multi-config finite, complete training logs."""
    g1_logs = cfg.get("g1_model_logs", [])
    if not g1_logs:
        return {"pass": False, "detail": "no g1_model_logs configured"}
    min_steps = int(cfg.get("g1_min_steps", 2))
    ok = True
    details: list[str] = []
    for entry in g1_logs:
        if isinstance(entry, dict):
            p = Path(entry["path"])
            start_step = int(entry.get("start_step", 1))
        else:
            p = Path(entry)
            start_step = 1
        rows, errs = parse_train_log(p, expected_start_step=start_step)
        st = steady_stats(rows)
        if errs or not st or not st["all_finite"] or st["n_steps"] < min_steps:
            ok = False
            details.append(f"FAIL:{p.name}({','.join(errs) or 'short'})")
        else:
            details.append(f"{p.name}({st['n_steps']}s,med={st['median_ms']:.2f}ms)")
    runner_log = cfg.get("g1_official_runner_log")
    if runner_log:
        rp = Path(runner_log)
        if not rp.exists():
            ok = False
            details.append(f"MISSING_RUNNER:{rp.name}")
        else:
            txt = rp.read_text(encoding="utf-8", errors="replace")
            m = re.search(
                r"\[SUMMARY\]\s+Failed / Total test cases:\s+(\d+)\s*/\s*(\d+)",
                txt,
            )
            if not m or int(m.group(1)) != 0 or int(m.group(2)) <= 0:
                ok = False
                details.append("RUNNER_SUMMARY_FAIL")
            else:
                details.append(f"runner={m.group(2)}/{m.group(2)}")
            if cfg.get("g1_require_runner_loss_pass", False):
                lm = re.search(r"Total:\s+(\d+)/(\d+)\s+test cases passed", txt)
                if (
                    not lm
                    or int(lm.group(1)) != int(lm.group(2))
                    or int(lm.group(2)) <= 0
                ):
                    ok = False
                    details.append("RUNNER_LOSS_COMPARE_FAIL")
                else:
                    details.append(f"runner_loss={lm.group(1)}/{lm.group(2)}")
    return {"pass": ok, "detail": "; ".join(details)}


def check_g2(cfg: dict) -> dict:
    """G2: Storage/Stride metadata, is_contiguous, and View API suites."""
    cpu = check_ctest_log(Path(cfg["cpu_ctest_log"]), min_passed=1)
    maca = check_ctest_log(Path(cfg["maca_ctest_log"]), min_passed=1)
    asan = check_gtest_log(
        Path(cfg["asan_log"]),
        required_suites=["TensorLayoutTest", "TensorViewsTest"],
        check_sanitizer=True,
    )
    nb = check_gtest_log(
        Path(cfg["nonblocking_log"]),
        required_suites=["TensorLayoutTest", "TensorViewsTest"],
    )
    ok = cpu["pass"] and maca["pass"] and asan["pass"] and nb["pass"]
    return {
        "pass": ok,
        "detail": (
            f"CPU=({cpu['detail']}); MACA=({maca['detail']}); "
            f"ASan=({asan['detail']}); NonBlock=({nb['detail']})"
        ),
    }


def check_g3(cfg: dict) -> dict:
    """G3: View/Copy boundaries, aliasing, and version-counter protection."""
    asan = check_gtest_log(
        Path(cfg["asan_log"]),
        required_suites=["ViewAliasTest"],
        check_sanitizer=True,
    )
    nb = check_gtest_log(
        Path(cfg["nonblocking_log"]),
        required_suites=["ViewAliasTest"],
    )
    ok = asan["pass"] and nb["pass"]
    return {
        "pass": ok,
        "detail": f"ASan=({asan['detail']}); NonBlock=({nb['detail']})",
    }


def _iter_pytorch_results(pt: dict) -> list[dict]:
    """Normalize either flat {'results': [...]} or nested {'devices': ...}."""
    if isinstance(pt.get("results"), list):
        return pt["results"]
    out: list[dict] = []
    devices = pt.get("devices", {})
    if isinstance(devices, dict):
        for dev_name, cases in devices.items():
            if not isinstance(cases, dict):
                continue
            for case_name, info in cases.items():
                if isinstance(info, dict):
                    row = dict(info)
                    row.setdefault("device", dev_name)
                    row.setdefault("case", case_name)
                    out.append(row)
    return out


def _iter_bench_entries(mb: dict, keys: tuple[str, ...]) -> list[dict]:
    """Read a microbenchmark section stored as either a list or name->dict map."""
    for key in keys:
        sec = mb.get(key)
        if isinstance(sec, list):
            return sec
        if isinstance(sec, dict):
            return [
                {"op": name, **val}
                for name, val in sec.items()
                if isinstance(val, dict)
            ]
    return []


def _is_positive_finite(val: object) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(val)
        and val > 0.0
    )


def check_g4(cfg: dict) -> dict:
    """G4: Core non-contiguous ops + PyTorch numerical cross-check."""
    asan = check_gtest_log(
        Path(cfg["asan_log"]),
        required_suites=["StridedOpsTest"],
        check_sanitizer=True,
    )
    nb = check_gtest_log(
        Path(cfg["nonblocking_log"]),
        required_suites=["StridedOpsTest"],
    )
    pt_path = Path(cfg.get("pytorch_crosscheck_json", ""))
    if not pt_path.exists():
        return {"pass": False, "detail": f"missing pytorch_crosscheck_json: {pt_path}"}
    pt = json.loads(pt_path.read_text(encoding="utf-8"))
    results = _iter_pytorch_results(pt)
    min_cases = int(cfg.get("g4_min_pytorch_cases", 36))
    pt_failed = [r.get("case", "?") for r in results if not r.get("pass", False)]
    reported_failed = pt.get("failed", pt.get("summary", {}).get("failed", 0))
    pt_ok = len(results) >= min_cases and len(pt_failed) == 0 and reported_failed == 0
    ok = asan["pass"] and nb["pass"] and pt_ok
    return {
        "pass": ok,
        "detail": (
            f"PyTorch={len(results) - len(pt_failed)}/{len(results)} pass; "
            f"ASan=({asan['detail']}); NonBlock=({nb['detail']})"
        ),
    }


def check_g5(cfg: dict) -> dict:
    """G5: Autograd backward, Expand grad accumulation, shared storage, comms."""
    asan = check_gtest_log(
        Path(cfg["asan_log"]),
        required_suites=["ViewBackwardTest"],
        check_sanitizer=True,
    )
    nb = check_gtest_log(
        Path(cfg["nonblocking_log"]),
        required_suites=["ViewBackwardTest"],
    )
    require_two_gpu = bool(cfg.get("g5_require_two_gpu", False))
    two_gpu_cases = cfg.get(
        "g5_two_gpu_required_cases", ["TwoDeviceCollectivesUseLogicalTensorOrder"]
    )
    extra_ok = True
    extra_msg = ""
    if cfg.get("two_gpu_backward_log"):
        two = check_gtest_log(
            Path(cfg["two_gpu_backward_log"]),
            required_suites=["ViewBackwardTest"],
            required_cases=two_gpu_cases,
        )
        extra_ok = two["pass"]
        extra_msg = f"; 2GPU=({two['detail']})"
    elif require_two_gpu:
        extra_ok = False
        extra_msg = "; 2GPU=(missing two_gpu_backward_log)"
    ok = asan["pass"] and nb["pass"] and extra_ok
    return {
        "pass": ok,
        "detail": f"ASan=({asan['detail']}); NonBlock=({nb['detail']}){extra_msg}",
    }


def check_g6(cfg: dict) -> dict:
    """G6: Legacy rollback parity & LayoutFeedback diagnostics."""
    expected = cfg.get("g6_expected_cases", [])
    ok, msg = _check_log_dir_parity(
        Path(cfg["compare_loss_py"]),
        Path(cfg["baseline_log_dir"]),
        Path(cfg["legacy_log_dir"]),
        expected_cases=expected,
    )
    return {"pass": ok, "detail": f"legacy: {msg}"}


def check_g7(cfg: dict) -> dict:
    """G7: Candidate strided loss parity & TPS non-regression."""
    expected = cfg.get("g7_expected_cases", [])
    tps_py = Path(cfg["compare_tps_py"]) if cfg.get("compare_tps_py") else None
    ok, msg = _check_log_dir_parity(
        Path(cfg["compare_loss_py"]),
        Path(cfg["baseline_log_dir"]),
        Path(cfg["candidate_log_dir"]),
        expected_cases=expected,
        compare_tps_py=tps_py,
    )
    return {"pass": ok, "detail": f"candidate: {msg}"}


def check_g8(cfg: dict) -> dict:
    """G8: Movement kernel reduction >= 90% across all 3 calibres."""
    cmp_k = Path(cfg["compare_kernel_counts_py"])
    if not cmp_k.exists():
        return {"pass": False, "detail": f"missing {cmp_k}"}
    cmd = [
        sys.executable,
        str(cmp_k),
        "--baseline-report",
        cfg["llama_baseline_report"],
        "--candidate-report",
        cfg["llama_candidate_report"],
        "--candidate-stderr",
        cfg["llama_candidate_prof_stderr"],
        "--require-feedback-log",
        "--min-reduction",
        str(cfg.get("g8_min_reduction", 0.90)),
    ]
    require_trace = bool(cfg.get("g8_require_trace", True))
    if require_trace:
        cmd.append("--require-trace")
    if cfg.get("llama_baseline_trace") and cfg.get("llama_candidate_trace"):
        cmd += [
            "--baseline-trace",
            cfg["llama_baseline_trace"],
            "--candidate-trace",
            cfg["llama_candidate_trace"],
            "--trace-steps",
            str(cfg.get("trace_steps", 2)),
        ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    msg = " | ".join(
        line.strip()
        for line in (res.stdout + "\n" + res.stderr).splitlines()
        if line.strip()
    )
    return {"pass": res.returncode == 0, "detail": msg}


def check_g9(cfg: dict) -> dict:
    """G9: Zero-copy View & AttentionLayout suite + zero GEMM feedback proof."""
    attn = check_gtest_log(
        Path(cfg["attention_test_log"]),
        required_suites=["AttentionLayoutTest"],
    )
    pt_path = Path(cfg.get("pytorch_crosscheck_json", ""))
    pt_zero_fb = False
    if pt_path.exists():
        pt = json.loads(pt_path.read_text(encoding="utf-8"))
        gemm_names = {
            "linear_nobias",
            "linear_bias",
            "matmul_2d",
            "bmm_3d",
            "op_linear_strided_nobias",
            "op_linear_strided_bias",
            "op_matmul_strided_2d",
            "op_bmm_strided_3d",
        }
        maca_gemms = [
            r
            for r in _iter_pytorch_results(pt)
            if r.get("device") == "maca" and r.get("case") in gemm_names
        ]
        pt_zero_fb = len(maca_gemms) == 4 and all(
            r.get("feedback", -1) == 0 for r in maca_gemms
        )
    mb_path = Path(cfg.get("g10_microbench_json", ""))
    mb_zero_fb = False
    if mb_path.exists():
        mb = json.loads(mb_path.read_text(encoding="utf-8"))
        gemms = _iter_bench_entries(
            mb, ("strided_gemm_vs_copy", "strided_zero_copy_gemm")
        )
        views = _iter_bench_entries(
            mb, ("view_creation_20mb", "view_creation_20mb_bf16")
        )
        mb_zero_fb = (
            len(gemms) >= 3
            and all(
                g.get("feedback", g.get("feedback_events", -1)) == 0
                and _is_positive_finite(g.get("speedup"))
                for g in gemms
            )
            and len(views) >= 3
            and all(
                _is_positive_finite(v.get("speedup")) and v["speedup"] > 10.0
                for v in views
            )
        )
    ok = attn["pass"] and pt_zero_fb and mb_zero_fb
    return {
        "pass": ok,
        "detail": (
            f"Attn=({attn['detail']}); PyTorchMacaGemmFb0={pt_zero_fb}; "
            f"MicrobenchZeroCopy={mb_zero_fb}"
        ),
    }


def check_g10(cfg: dict) -> dict:
    """G10: Operator contiguous non-regression (<=+2%) + E2E speedup."""
    mb_path = Path(cfg.get("g10_microbench_json", ""))
    if not mb_path.exists():
        return {"pass": False, "detail": f"missing g10_microbench_json: {mb_path}"}
    mb = json.loads(mb_path.read_text(encoding="utf-8"))
    contig = _iter_bench_entries(mb, ("contiguous_non_regression",))
    max_reg_pct = float(cfg.get("g10_max_op_regression_pct", 2.0))
    min_ops = int(cfg.get("g10_min_ops", 5))
    if len(contig) < min_ops:
        return {
            "pass": False,
            "detail": f"insufficient contiguous_non_regression entries ({len(contig)}<{min_ops})",
        }
    seen_ops: set[str] = set()
    reg_pcts: list[float] = []
    for idx, entry in enumerate(contig):
        op_name = str(entry.get("op", "")).strip()
        if not op_name or op_name in seen_ops:
            return {"pass": False, "detail": f"invalid_or_duplicate_op at index {idx}"}
        seen_ops.add(op_name)
        leg_us = entry.get("legacy_us")
        str_us = entry.get("strided_us")
        if not (_is_positive_finite(leg_us) and _is_positive_finite(str_us)):
            return {
                "pass": False,
                "detail": f"invalid_duration for {op_name}: legacy={leg_us}, strided={str_us}",
            }
        samples = entry.get("samples")
        if samples is not None and (not isinstance(samples, int) or samples <= 0):
            return {"pass": False, "detail": f"invalid_samples for {op_name}"}
        reg_pcts.append((str_us - leg_us) / leg_us * 100.0)
    required_ops = cfg.get("g10_required_ops", [])
    missing_ops = [op for op in required_ops if op not in seen_ops]
    if missing_ops:
        return {"pass": False, "detail": f"missing_required_ops={missing_ops}"}
    worst_op_pct = max(reg_pcts)
    op_ok = worst_op_pct <= max_reg_pct

    base_llama_rows, err1 = parse_train_log(
        Path(cfg["baseline_log_dir"]) / "llama3_2_bfloat16.log"
    )
    cand_llama_rows, err2 = parse_train_log(
        Path(cfg["candidate_log_dir"]) / "llama3_2_bfloat16.log"
    )
    base_gpt2_rows, err3 = parse_train_log(
        Path(cfg["baseline_log_dir"]) / "gpt2_2_bfloat16.log"
    )
    cand_gpt2_rows, err4 = parse_train_log(
        Path(cfg["candidate_log_dir"]) / "gpt2_2_bfloat16.log"
    )
    if err1 or err2 or err3 or err4:
        return {
            "pass": False,
            "detail": f"log parse errors: {err1} {err2} {err3} {err4}",
        }
    base_llama = steady_stats(base_llama_rows)
    cand_llama = steady_stats(cand_llama_rows)
    base_gpt2 = steady_stats(base_gpt2_rows)
    cand_gpt2 = steady_stats(cand_gpt2_rows)
    assert base_llama and cand_llama and base_gpt2 and cand_gpt2
    llama_delta = (cand_llama["median_ms"] - base_llama["median_ms"]) / base_llama[
        "median_ms"
    ]
    gpt2_delta = (cand_gpt2["median_ms"] - base_gpt2["median_ms"]) / base_gpt2[
        "median_ms"
    ]
    e2e_ok = llama_delta <= 0.02 and gpt2_delta <= 0.02
    ok = op_ok and e2e_ok
    return {
        "pass": ok,
        "detail": (
            f"WorstContigOp={worst_op_pct:+.2f}% (limit +{max_reg_pct:.1f}%); "
            f"Llama3={base_llama['median_ms']:.2f}->{cand_llama['median_ms']:.2f}ms "
            f"({llama_delta*100:+.2f}%); "
            f"GPT2={base_gpt2['median_ms']:.2f}->{cand_gpt2['median_ms']:.2f}ms "
            f"({gpt2_delta*100:+.2f}%)"
        ),
    }


def check_g11(cfg: dict) -> dict:
    """G11: Peak VRAM <= baseline using a uniform metric across all models."""
    models = cfg.get("g11_models", ["llama3_2_bfloat16.log", "gpt2_2_bfloat16.log"])
    metric = cfg.get("g11_metric", "full_peak_used_mb")
    require_reserved = bool(cfg.get("g11_require_reserved", False))
    ok = True
    parts: list[str] = []
    for fname in models:
        b_rows, b_err = parse_train_log(Path(cfg["baseline_log_dir"]) / fname)
        c_rows, c_err = parse_train_log(Path(cfg["candidate_log_dir"]) / fname)
        if b_err or c_err:
            return {"pass": False, "detail": f"{fname}: parse err {b_err} {c_err}"}
        bs = steady_stats(b_rows)
        cs = steady_stats(c_rows)
        assert bs and cs
        used_ok = cs[metric] <= bs[metric]
        res_key = metric.replace("used", "reserved")
        res_ok = cs[res_key] <= bs[res_key]
        if not used_ok or (require_reserved and not res_ok):
            ok = False
        parts.append(
            f"{fname} used:{bs[metric]}->{cs[metric]} MiB "
            f"res:{bs[res_key]}->{cs[res_key]} MiB"
        )
    return {"pass": ok, "detail": "; ".join(parts)}


def _sha256_file(path: Path, normalize_lf: bool = False) -> str:
    data = path.read_bytes()
    if normalize_lf:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def check_g12(cfg: dict) -> dict:
    """G12: Deliverables inventory, pinned clean backend, protected scripts."""
    issues: list[str] = []
    required_files = [Path(p) for p in cfg.get("g12_required_files", [])]
    if not required_files:
        issues.append("no_required_files_configured")
    for p in required_files:
        if not p.exists() or p.stat().st_size == 0:
            issues.append(f"missing_or_empty:{p.name}")

    expected_head = str(cfg.get("expected_backends_head", "")).strip()
    if not expected_head:
        issues.append("no_expected_backends_head_configured")

    backends_repo = cfg.get("backends_repo_dir")
    backends_status_file = cfg.get("backends_status_file")
    if backends_repo:
        head_res = subprocess.run(
            ["git", "-C", backends_repo, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        )
        if head_res.returncode != 0:
            issues.append("backends_rev_parse_failed")
        elif expected_head and head_res.stdout.strip() != expected_head:
            issues.append(
                f"backends_head_mismatch:{head_res.stdout.strip()}!={expected_head}"
            )
        for git_cmd, tag in (
            (["status", "--porcelain=v1"], "backends_dirty"),
            (["diff", "--stat"], "backends_unstaged_diff"),
            (["diff", "--cached", "--stat"], "backends_staged_diff"),
        ):
            res = subprocess.run(
                ["git", "-C", backends_repo, *git_cmd],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0 or res.stdout.strip() != "":
                issues.append(f"{tag}:{res.stdout.strip()}")
    elif backends_status_file:
        sp = Path(backends_status_file)
        if not sp.exists() or sp.read_text(encoding="utf-8").strip() != "":
            issues.append("backends_status_nonempty_or_missing")
        actual_head = str(cfg.get("observed_backends_head", "")).strip()
        if expected_head and actual_head != expected_head:
            issues.append(f"backends_head_mismatch:{actual_head}!={expected_head}")
    else:
        issues.append("no_backends_verification_source")

    protected_items = cfg.get("protected_file_sha256", [])
    if not protected_items:
        issues.append("no_protected_file_sha256_configured")
    normalize_lf = bool(cfg.get("protected_normalize_lf", True))
    repo_dir = cfg.get("infinitrain_repo_dir")
    for item in protected_items:
        p = Path(item["path"])
        if not p.exists():
            issues.append(f"missing_protected:{p.name}")
            continue
        actual_sha = _sha256_file(p, normalize_lf=normalize_lf)
        if actual_sha != item["sha256"]:
            issues.append(f"modified_protected:{p.name}")
        if repo_dir and item.get("git_blob") and item.get("relpath"):
            blob_res = subprocess.run(
                ["git", "-C", repo_dir, "rev-parse", f"HEAD:{item['relpath']}"],
                capture_output=True,
                text=True,
            )
            if blob_res.returncode != 0 or blob_res.stdout.strip() != item["git_blob"]:
                issues.append(f"git_blob_mismatch:{item['relpath']}")

    return {
        "pass": len(issues) == 0,
        "detail": "clean" if not issues else "; ".join(issues),
    }


GATE_CHECKERS = (
    ("G1", check_g1),
    ("G2", check_g2),
    ("G3", check_g3),
    ("G4", check_g4),
    ("G5", check_g5),
    ("G6", check_g6),
    ("G7", check_g7),
    ("G8", check_g8),
    ("G9", check_g9),
    ("G10", check_g10),
    ("G11", check_g11),
    ("G12", check_g12),
)


def evaluate_all_gates(cfg: dict) -> dict:
    gates = {}
    for name, fn in GATE_CHECKERS:
        try:
            gates[name] = fn(cfg)
        except Exception as exc:
            gates[name] = {"pass": False, "detail": f"exception: {exc}"}
    all_pass = all(v["pass"] for v in gates.values())
    return {"all_pass": all_pass, "gates": gates}


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Verify InfiniTrain Track 1 Acceptance Gates G1-G12"
    )
    ap.add_argument(
        "--config",
        type=Path,
        required=True,
        help="JSON manifest of evidence paths",
    )
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    summary = evaluate_all_gates(cfg)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    gates = summary["gates"]
    print("=== Track 1 Acceptance Matrix (G1-G12) ===")
    for name, _ in GATE_CHECKERS:
        v = gates[name]
        print(f"  {name:3s}: {'PASS' if v['pass'] else 'FAIL'} -- {v['detail']}")
    print("OVERALL:", "PASS (12/12)" if summary["all_pass"] else "FAIL")
    sys.exit(0 if summary["all_pass"] else 1)


if __name__ == "__main__":
    main()
