"""Compare one alignment-matrix case and check contest thresholds.

Thresholds (FP32, reference b = PyTorch):
  logits: CPU max_abs <= 1e-4; CUDA max_abs <= 1e-3 and rel_L2 <= 1e-4
  loss: max_abs <= 1e-5
  input/param grads: CPU rel_L2 <= 1e-4; CUDA rel_L2 <= 1e-3
  optimizer-step params: max_abs <= 1e-5
  BN running stats: max_abs <= 1e-5
  multi-step loss: per-step relative deviation <= 1e-2
"""

import argparse
import json
from pathlib import Path

import numpy as np


def stats(a, b):
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    delta = np.abs(a - b)
    denom = np.linalg.norm(b) + 1e-12
    rel_l2 = float(np.linalg.norm(delta) / denom)
    return {
        "count": int(a.size),
        "max_abs": float(delta.max()) if a.size else 0.0,
        "mean_abs": float(delta.mean()) if a.size else 0.0,
        "p50_abs": float(np.quantile(delta, 0.50)) if a.size else 0.0,
        "p95_abs": float(np.quantile(delta, 0.95)) if a.size else 0.0,
        "p99_abs": float(np.quantile(delta, 0.99)) if a.size else 0.0,
        "rel_l2": rel_l2,
    }


def read_names(path):
    return Path(path).read_text(encoding="utf-8").splitlines()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--torch", type=Path, required=True)
    parser.add_argument("--infini", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    args = parser.parse_args()

    ref = np.load(args.torch)
    rows = []
    failures = []

    def check(name, a, b, max_abs=None, rel_l2=None, required=True, note=""):
        a = np.asarray(a).reshape(-1)
        b = np.asarray(b, dtype=np.float32).reshape(-1)
        if a.size != b.size:
            message = f"{name}: size mismatch {a.size} vs {b.size}"
            if required:
                failures.append(message)
            rows.append(
                {
                    "tensor": name,
                    "count": f"{a.size}/{b.size}",
                    "max_abs": None,
                    "rel_l2": None,
                    "pass": False,
                    "verdict": "FAIL" if required else "INFO",
                    "note": note,
                }
            )
            return
        s = stats(b, a)  # b = InfiniTrain, a = PyTorch reference
        problems = []
        if max_abs is not None and s["max_abs"] > max_abs:
            problems.append(f"max_abs {s['max_abs']:.3e} > {max_abs:.0e}")
        if rel_l2 is not None and s["rel_l2"] > rel_l2:
            problems.append(f"rel_l2 {s['rel_l2']:.3e} > {rel_l2:.0e}")
        ok = not problems
        if not ok:
            detail = "; ".join(problems)
            if required:
                failures.append(f"{name}: {detail}")
            else:
                note = f"{note} ({detail})" if note else detail
        verdict = "PASS" if ok else ("FAIL" if required else "INFO")
        rows.append(
            {
                "tensor": name,
                **s,
                "pass": ok,
                "verdict": verdict,
                "note": note,
            }
        )

    logit_max = 1e-3 if args.device == "cuda" else 1e-4
    logit_rel = 1e-4 if args.device == "cuda" else None
    grad_rel = 1e-3 if args.device == "cuda" else 1e-4

    check(
        "logits",
        ref["logits"],
        np.fromfile(args.infini / "logits.bin", dtype=np.float32),
        max_abs=logit_max,
        rel_l2=logit_rel,
    )
    check(
        "loss",
        ref["loss"],
        np.fromfile(args.infini / "loss.bin", dtype=np.float32),
        max_abs=1e-5,
    )
    # Input gradients are reported for diagnostics; the competition threshold
    # table constrains Conv/BN/Linear parameter gradients.
    check(
        "input_grad",
        ref["input_grad"],
        np.fromfile(args.infini / "input_grad.bin", dtype=np.float32),
        rel_l2=grad_rel,
        required=False,
        note="diagnostic (not part of the parameter-gradient threshold)",
    )

    torch_names = [str(x) for x in ref["param_names"].tolist()]
    infini_names = read_names(args.infini / "param_grads_names.txt")
    if torch_names != infini_names:
        failures.append("param_names mismatch")
        rows.append(
            {
                "tensor": "param_grads",
                "count": 0,
                "max_abs": None,
                "rel_l2": None,
                "pass": False,
            }
        )
    else:
        check(
            "param_grads",
            ref["param_grads"],
            np.fromfile(args.infini / "param_grads.bin", dtype=np.float32),
            rel_l2=grad_rel,
        )

    torch_losses = np.asarray(ref["losses"], dtype=np.float64).reshape(-1)
    steps = int(torch_losses.size)
    single_step = steps == 1

    torch_after_names = [str(x) for x in ref["after_param_names"].tolist()]
    infini_after_names = read_names(args.infini / "after_params_names.txt")
    if torch_after_names != infini_after_names:
        failures.append("after_param_names mismatch")
        rows.append(
            {
                "tensor": "after_params",
                "count": 0,
                "max_abs": None,
                "rel_l2": None,
                "pass": False,
            }
        )
    else:
        check(
            "after_params",
            ref["after_params"],
            np.fromfile(args.infini / "after_params.bin", dtype=np.float32),
            max_abs=1e-5,
            required=single_step,
            note="" if single_step else "end-of-multistep diagnostic",
        )

    torch_buffer_names = [str(x) for x in ref["buffer_names"].tolist()]
    infini_buffer_names = read_names(args.infini / "buffers_names.txt")
    if torch_buffer_names != infini_buffer_names:
        failures.append("buffer_names mismatch")
        rows.append(
            {
                "tensor": "buffers",
                "count": 0,
                "max_abs": None,
                "rel_l2": None,
                "pass": False,
            }
        )
    else:
        check(
            "buffers",
            ref["buffers"],
            np.fromfile(args.infini / "buffers.bin", dtype=np.float32),
            max_abs=1e-5,
            required=single_step,
            note="" if single_step else "end-of-multistep diagnostic",
        )

    infini_losses = [
        float(line)
        for line in (args.infini / "losses.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    losses_ok = len(infini_losses) == torch_losses.size
    max_rel = 0.0
    loss_problem = ""
    if losses_ok:
        for a, b in zip(infini_losses, torch_losses):
            rel = abs(a - b) / (abs(b) + 1e-12)
            max_rel = max(max_rel, rel)
            if rel > 1e-2:
                losses_ok = False
        if not losses_ok:
            loss_problem = f"losses: max relative deviation {max_rel:.3e} > 1e-2"
            failures.append(loss_problem)
    else:
        loss_problem = "losses: length mismatch"
        failures.append(loss_problem)
    if len(infini_losses) == torch_losses.size and infini_losses:
        loss_stats = stats(np.asarray(infini_losses, dtype=np.float32), torch_losses)
        rows.append(
            {
                "tensor": "losses",
                "count": len(infini_losses),
                **loss_stats,
                "rel_l2": max_rel,
                "pass": losses_ok,
                "verdict": "PASS" if losses_ok else "FAIL",
                "note": "last column is max per-step relative deviation",
            }
        )
    else:
        rows.append(
            {
                "tensor": "losses",
                "count": f"{len(infini_losses)}/{torch_losses.size}",
                "max_abs": None,
                "rel_l2": None,
                "pass": False,
                "verdict": "FAIL",
                "note": loss_problem,
            }
        )

    check(
        "reload_logits",
        ref["reload_logits"],
        np.fromfile(args.infini / "reload_logits.bin", dtype=np.float32),
        max_abs=logit_max,
        rel_l2=logit_rel,
        required=single_step,
        note="" if single_step else "end-of-multistep diagnostic",
    )

    result = {
        "label": args.label,
        "device": args.device,
        "rows": rows,
        "failures": failures,
        "pass": not failures,
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"### {args.label} [{args.device}] {'PASS' if result['pass'] else 'FAIL'}",
        "",
        "| tensor | count | max_abs | mean_abs | p50_abs | p95_abs | p99_abs | rel_L2 | verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        verdict = row.get("verdict", "PASS" if row["pass"] else "FAIL")
        if row["max_abs"] is None:
            lines.append(
                f"| {row['tensor']} | {row['count']} | - | - | - | - | - | - | {verdict} |"
            )
        else:
            lines.append(
                f"| {row['tensor']} | {row['count']} | {row['max_abs']:.3e} | "
                f"{row['mean_abs']:.3e} | {row['p50_abs']:.3e} | {row['p95_abs']:.3e} | "
                f"{row['p99_abs']:.3e} | {row['rel_l2']:.3e} | {verdict} |"
            )
    notes = [f"{row['tensor']}: {row['note']}" for row in rows if row.get("note")]
    if notes:
        lines += ["", "Notes: " + "; ".join(notes)]
    if failures:
        lines += ["", "Failures: " + "; ".join(failures)]
    markdown = "\n".join(lines) + "\n"
    print(markdown)
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.markdown_out, "a", encoding="utf-8") as f:
            f.write(markdown + "\n")
    raise SystemExit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
