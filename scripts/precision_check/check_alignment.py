#!/usr/bin/env python3
"""Compare C++ outputs against PyTorch references and emit a threshold table.

误差判据与 example/conv2d_test/main.cc:76、bn_test.cc:44、pool_test.cc:56
完全一致：
    rel_l2 = ||a - b||_2 / (||b||_2 + 1e-12)
其中 b 为 PyTorch 参考值、a 为 C++ 侧值；另外 main.cc:77 / bn_test.cc:45
还要求 max_abs <= 阈值，本脚本一并用 --max-abs 检查。默认阈值 1e-4
（与 main.cc:123、bn_test.cc:37、pool_test.cc:57 的 1e-4 对齐）。

输出表含 **CPU 与 CUDA 两列**；只有两者同时达标（且无 MISSING 项）才判定
整体通过，退出码 0；否则退出码 1。

【需与 C++ 端核对】C++ 侧目前没有已存在的「把数值结果导出为 .bin/.npy」
的接口或文件名约定（验收矩阵 §9a：无 CPU/CUDA 两列阈值表）。本脚本的
约定是：--cpu-dir / --cuda-dir 下按与 --ref-dir 相同的**相对路径**摆放同名
张量；允许 .bin 与 .npy 互换后缀。若 C++ 端采用扁平目录或不同文件名，
需先做重命名映射，或在 C++ 端补齐导出，不能静默跳过。

参考数据布局见 FORMAT.md。CPU 即可运行，不依赖 CUDA / torch。
"""

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

import numpy as np

REL_L2_EPS = 1e-12
EXTS = (".bin", ".npy")
DEFAULT_REF_DIR = (
    Path(__file__).resolve().parents[2] / "example" / "cifar10" / "weights"
)


def load_tensor(path: Path, shape_hint=None) -> np.ndarray:
    """Load a .bin (raw little-endian float32) or .npy into float64."""
    if path.suffix == ".npy":
        arr = np.asarray(np.load(path))
    elif path.suffix == ".bin":
        arr = np.fromfile(path, dtype="<f4")
    else:
        raise ValueError(f"unsupported extension: {path}")
    arr = np.ascontiguousarray(arr, dtype=np.float64)
    if shape_hint is not None:
        expected = int(np.prod(shape_hint)) if len(shape_hint) else 1
        if arr.size != expected:
            raise ValueError(f"{path}: numel {arr.size} != manifest {expected}")
        arr = arr.reshape(shape_hint)
    return arr


def discover(ref_dir: Path) -> dict:
    """Map relative path -> absolute path for every reference tensor."""
    items = {}
    for path in sorted(ref_dir.rglob("*")):
        if path.is_file() and path.suffix in EXTS:
            items[path.relative_to(ref_dir).as_posix()] = path
    return items


def load_shape_hints(ref_dir: Path) -> dict:
    """Read shape hints from dump_e2e_ref.py's manifest.json, if present."""
    path = ref_dir / "manifest.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        entry["file"]: tuple(entry["shape"])
        for entry in data.get("items", [])
        if "shape" in entry
    }


def counterpart(rel: str, cpp_dir: Path):
    """Find the C++ tensor for a reference relative path."""
    if cpp_dir is None:
        return None
    direct = cpp_dir / rel
    if direct.is_file():
        return direct
    stem = Path(rel).with_suffix("").as_posix()
    for ext in EXTS:
        candidate = cpp_dir / (stem + ext)
        if candidate.is_file():
            return candidate
    return None


def measure(ref: np.ndarray, got: np.ndarray, atol: float, max_abs: float):
    """Return (rel_l2, max_abs, pass_flag)."""
    a = np.ascontiguousarray(got, dtype=np.float64).ravel()
    b = np.ascontiguousarray(ref, dtype=np.float64).ravel()
    if a.size != b.size:
        raise ValueError(f"numel mismatch: C++ {a.size} vs ref {b.size}")
    diff = a - b
    rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(b) + REL_L2_EPS))
    mx = float(np.max(np.abs(diff))) if diff.size else 0.0
    return rel_l2, mx, (rel_l2 <= atol and mx <= max_abs)


def check_side_by_rel(
    rel: str, ref_path: Path, cpp_dir: Path, shape_hint, atol: float, max_abs: float
) -> dict:
    """One side (CPU or CUDA) of one item, addressed by relative path."""
    path = counterpart(rel, cpp_dir)
    if path is None:
        return {
            "status": "MISSING",
            "rel_l2": None,
            "max_abs": None,
            "path": None,
            "ok": False,
        }
    try:
        ref = load_tensor(ref_path, shape_hint)
        got = load_tensor(path, shape_hint)
        rel_l2, mx, ok = measure(ref, got, atol, max_abs)
    except (ValueError, OSError) as exc:
        return {
            "status": "ERROR",
            "rel_l2": None,
            "max_abs": None,
            "path": str(path),
            "ok": False,
            "error": str(exc),
        }
    return {
        "status": "PASS" if ok else "FAIL",
        "rel_l2": rel_l2,
        "max_abs": mx,
        "path": str(path),
        "ok": ok,
    }


def fmt(value) -> str:
    return "N/A" if value is None else f"{value:.3e}"


LOG_CASE_RE = re.compile(r"^===\s+(?:case:\s+)?([A-Za-z0-9_]+)\b")
LOG_CHECK_RE = re.compile(
    r"^\s{2}(.+?)\s+max_abs=([0-9.eE+-]+)(?:\s+\(thr [^)]*\))?"
    r"\s+rel_l2=([0-9.eE+-]+)(?:\s+\(thr [^)]*\))?\s+(PASS|FAIL)\s*$"
)


def parse_compare_logs(paths, atol: float, max_abs: float) -> dict:
    """Collect rel_l2/max_abs measured by the C++ compare programs.

    The three programs (conv2d_test / bn_test / pool_test) already compute
    rel_l2 against the PyTorch .bin references with the very same formula as
    this script; their stdout logs are therefore a faithful data source for
    the threshold table, without requiring a C++ tensor-dump interface.
    """
    results = {}
    for path in paths:
        case = None
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("==="):
                match = LOG_CASE_RE.match(line)
                case = match.group(1) if match else None
                continue
            match = LOG_CHECK_RE.match(line)
            if match is None or case is None:
                continue
            tag = "_".join(match.group(1).split())
            max_err = float(match.group(2))
            rel_l2 = float(match.group(3))
            verdict = match.group(4)
            ok = verdict == "PASS" and rel_l2 <= atol and max_err <= max_abs
            results[f"{case}/{tag}"] = {
                "status": "PASS" if ok else "FAIL",
                "rel_l2": rel_l2,
                "max_abs": max_err,
                "path": str(path),
                "ok": ok,
            }
    return results


def missing_result() -> dict:
    return {
        "status": "MISSING",
        "rel_l2": None,
        "max_abs": None,
        "path": None,
        "ok": False,
    }


def render_markdown(rows: list, atol: float, max_abs: float, overall: bool) -> str:
    lines = [
        "# InfiniTrain / PyTorch 数值对齐阈值表",
        "",
        f"- 判据：相对 L2 = ||a-b||₂/(||b||₂+1e-12)，阈值 `--atol={atol:g}`；"
        f"另要求 max_abs <= {max_abs:g}",
        "- 参考值 b = PyTorch，被测值 a = InfiniTrain；"
        "**CPU 与 CUDA 两列必须同时达标**才判通过",
        f"- 整体结论：**{'PASS' if overall else 'FAIL'}**"
        "（同时达标 / 无 MISSING / 无 ERROR）",
        "",
        "| 项目 | shape | CPU rel_l2 | CPU 判定 | CUDA rel_l2 | CUDA 判定 "
        "| 同时达标 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['rel']}` | {r['shape']} | {fmt(r['cpu']['rel_l2'])} "
            f"| {r['cpu']['status']} | {fmt(r['cuda']['rel_l2'])} "
            f"| {r['cuda']['status']} | {'PASS' if r['both'] else 'FAIL'} |"
        )
    lines.append("")
    n_both = sum(1 for r in rows if r["both"])
    lines.append(f"共 {len(rows)} 项，同时达标 {n_both} 项。")
    return "\n".join(lines) + "\n"


def render_csv(rows: list, atol: float, max_abs: float, overall: bool) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "item",
            "shape",
            "threshold_rel_l2",
            "threshold_max_abs",
            "cpu_rel_l2",
            "cpu_status",
            "cuda_rel_l2",
            "cuda_status",
            "both_pass",
            "overall",
        ]
    )
    for r in rows:
        writer.writerow(
            [
                r["rel"],
                r["shape"],
                atol,
                max_abs,
                "" if r["cpu"]["rel_l2"] is None else f"{r['cpu']['rel_l2']:.6e}",
                r["cpu"]["status"],
                "" if r["cuda"]["rel_l2"] is None else f"{r['cuda']['rel_l2']:.6e}",
                r["cuda"]["status"],
                int(r["both"]),
                "PASS" if overall else "FAIL",
            ]
        )
    return out.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the CPU/CUDA relative-L2 threshold table"
    )
    parser.add_argument(
        "--ref-dir",
        type=Path,
        default=DEFAULT_REF_DIR,
        help="PyTorch reference directory",
    )
    parser.add_argument(
        "--cpu-dir", type=Path, default=None, help="C++ CPU output directory"
    )
    parser.add_argument(
        "--cuda-dir", type=Path, default=None, help="C++ CUDA output directory"
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-4,
        help="Relative L2 threshold (default 1e-4, main.cc:76)",
    )
    parser.add_argument(
        "--max-abs",
        type=float,
        default=None,
        help="max_abs threshold (default: same as --atol)",
    )
    parser.add_argument("--format", choices=("md", "csv"), default="md")
    parser.add_argument(
        "--out", type=Path, default=None, help="Write the table here instead of stdout"
    )
    parser.add_argument(
        "--only",
        default="",
        help="Only compare items whose relative path contains this",
    )
    parser.add_argument(
        "--cpu-logs",
        type=Path,
        nargs="+",
        default=None,
        help="CPU-side stdout logs of the C++ compare programs",
    )
    parser.add_argument(
        "--cuda-logs",
        type=Path,
        nargs="+",
        default=None,
        help="CUDA-side stdout logs of the C++ compare programs",
    )
    args = parser.parse_args()

    max_abs = args.atol if args.max_abs is None else args.max_abs

    if args.cpu_logs or args.cuda_logs:
        cpu = parse_compare_logs(args.cpu_logs or [], args.atol, max_abs)
        cuda = parse_compare_logs(args.cuda_logs or [], args.atol, max_abs)
        keys = sorted(set(cpu) | set(cuda))
        print(
            f"log mode: cpu items={len(cpu)} cuda items={len(cuda)} "
            f"union={len(keys)} atol={args.atol:g} max_abs={max_abs:g}",
            file=sys.stderr,
        )
        if not keys:
            print("Error: no rel_l2 checks found in the supplied logs", file=sys.stderr)
            sys.exit(1)
        rows = [
            {
                "rel": key,
                "shape": "(C++ compare log)",
                "cpu": cpu.get(key, missing_result()),
                "cuda": cuda.get(key, missing_result()),
            }
            for key in keys
        ]
        for row in rows:
            row["both"] = row["cpu"]["ok"] and row["cuda"]["ok"]
        overall = all(row["both"] for row in rows)
        text = (
            render_csv(rows, args.atol, max_abs, overall)
            if args.format == "csv"
            else render_markdown(rows, args.atol, max_abs, overall)
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8")
            print(f"Table written to {args.out}", file=sys.stderr)
        else:
            sys.stdout.write(text)
        print(
            f"Overall: {'PASS' if overall else 'FAIL'} "
            f"({sum(1 for r in rows if r['both'])}/{len(rows)} both-pass)",
            file=sys.stderr,
        )
        sys.exit(0 if overall else 1)

    if not args.ref_dir.is_dir():
        print(f"Error: not a directory: {args.ref_dir}", file=sys.stderr)
        sys.exit(1)
    for label, directory in (("cpu", args.cpu_dir), ("cuda", args.cuda_dir)):
        if directory is not None and not directory.is_dir():
            print(f"Error: not a directory: --{label}-dir {directory}", file=sys.stderr)
            sys.exit(1)

    hints = load_shape_hints(args.ref_dir)
    items = discover(args.ref_dir)
    if args.only:
        items = {k: v for k, v in items.items() if args.only in k}
    if not items:
        print("Error: no reference .bin/.npy tensors found", file=sys.stderr)
        sys.exit(1)

    print(
        f"ref={args.ref_dir} cpu={args.cpu_dir} cuda={args.cuda_dir} "
        f"atol={args.atol:g} max_abs={max_abs:g} items={len(items)}",
        file=sys.stderr,
    )

    rows = []
    for rel, ref_path in items.items():
        shape = hints.get(rel)
        shape_str = str(list(shape)) if shape else "(from numel)"
        cpu = check_side_by_rel(rel, ref_path, args.cpu_dir, shape, args.atol, max_abs)
        cuda = check_side_by_rel(
            rel, ref_path, args.cuda_dir, shape, args.atol, max_abs
        )
        rows.append(
            {
                "rel": rel,
                "shape": shape_str,
                "cpu": cpu,
                "cuda": cuda,
                "both": cpu["ok"] and cuda["ok"],
            }
        )
        for side, res in (("cpu", cpu), ("cuda", cuda)):
            if "error" in res:
                print(f"ERROR [{side}] {rel}: {res['error']}", file=sys.stderr)

    overall = bool(rows) and all(r["both"] for r in rows)
    if args.format == "csv":
        text = render_csv(rows, args.atol, max_abs, overall)
    else:
        text = render_markdown(rows, args.atol, max_abs, overall)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"Table written to {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    print(
        f"Overall: {'PASS' if overall else 'FAIL'} "
        f"({sum(1 for r in rows if r['both'])}/{len(rows)} both-pass)",
        file=sys.stderr,
    )
    sys.exit(0 if overall else 1)


if __name__ == "__main__":
    main()
