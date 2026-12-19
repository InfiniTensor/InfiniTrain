"""Compare one single-operator alignment case against PyTorch.

Uses the same FP32 thresholds as the whole-network alignment matrix:
  output: CPU max_abs <= 1e-4; CUDA max_abs <= 1e-3 and rel_L2 <= 1e-4
  loss (cross-entropy): max_abs <= 1e-5
  input/parameter gradients: CPU rel_L2 <= 1e-4; CUDA rel_L2 <= 1e-3
  batch-norm running statistics: max_abs <= 1e-5
"""

import argparse
import json
from pathlib import Path

import numpy as np


def read_names(path):
    return Path(path).read_text(encoding="utf-8").splitlines()


def diff_stats(actual, expected):
    a = np.asarray(actual, dtype=np.float64).reshape(-1)
    b = np.asarray(expected, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        return None
    delta = np.abs(a - b)
    rel_l2 = float(np.linalg.norm(delta) / (np.linalg.norm(b) + 1e-12))
    return {
        "count": int(a.size),
        "max_abs": float(delta.max()) if a.size else 0.0,
        "mean_abs": float(delta.mean()) if a.size else 0.0,
        "p95_abs": float(np.quantile(delta, 0.95)) if a.size else 0.0,
        "rel_l2": rel_l2,
    }


def compare_case(torch_npz, infini_dir, device, op):
    ref = np.load(torch_npz)
    infini_dir = Path(infini_dir)
    failures = []
    metrics = {}

    def check(name, expected, actual_path, max_abs=None, rel_l2=None):
        actual = np.fromfile(actual_path, dtype=np.float32)
        expected = np.asarray(expected, dtype=np.float32).reshape(-1)
        stats = diff_stats(actual, expected)
        if stats is None:
            failures.append(f"{name}: size mismatch {actual.size} vs {expected.size}")
            metrics[name] = {"count": f"{actual.size}/{expected.size}", "pass": False}
            return
        problems = []
        if max_abs is not None and stats["max_abs"] > max_abs:
            problems.append(f"max_abs {stats['max_abs']:.3e} > {max_abs:.0e}")
        if rel_l2 is not None and stats["rel_l2"] > rel_l2:
            problems.append(f"rel_l2 {stats['rel_l2']:.3e} > {rel_l2:.0e}")
        if problems:
            failures.append(f"{name}: {'; '.join(problems)}")
        stats["pass"] = not problems
        metrics[name] = stats

    out_max = 1e-5 if op == "ce" else (1e-3 if device == "cuda" else 1e-4)
    out_rel = None if (device == "cpu" or op == "ce") else 1e-4
    grad_rel = 1e-3 if device == "cuda" else 1e-4

    check(
        "output",
        ref["output"],
        infini_dir / "output.bin",
        max_abs=out_max,
        rel_l2=out_rel,
    )
    check(
        "input_grad",
        ref["input_grad"],
        infini_dir / "input_grad.bin",
        rel_l2=grad_rel,
    )

    torch_param_names = [str(x) for x in ref["param_names"].tolist()]
    infini_param_names = (
        read_names(infini_dir / "param_names.txt")
        if (infini_dir / "param_names.txt").exists()
        else []
    )
    if torch_param_names != infini_param_names:
        failures.append("param_names mismatch")
        metrics["param_grads"] = {"count": 0, "pass": False}
    else:
        check(
            "param_grads",
            ref["param_grads"],
            infini_dir / "param_grads.bin",
            rel_l2=grad_rel,
        )

    torch_buffer_names = [str(x) for x in ref["buffer_names"].tolist()]
    infini_buffer_names = (
        read_names(infini_dir / "buffer_names.txt")
        if (infini_dir / "buffer_names.txt").exists()
        else []
    )
    if torch_buffer_names != infini_buffer_names:
        failures.append("buffer_names mismatch")
        metrics["buffers"] = {"count": 0, "pass": False}
    else:
        check(
            "buffers",
            ref["buffers"],
            infini_dir / "buffers.bin",
            max_abs=1e-5,
        )

    return {"pass": not failures, "failures": failures, "metrics": metrics}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--torch", type=Path, required=True)
    parser.add_argument("--infini", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--op", required=True)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    result = compare_case(args.torch, args.infini, args.device, args.op)
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.json_out:
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
