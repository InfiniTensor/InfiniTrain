"""Check all CIFAR-10 model bundles. Report real discrepancies without averaging away failures."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path
import numpy as np

if __package__:
    from .verify_alignment import (
        verify_model_step_bundle,
        verify_multi_step_trajectory,
        format_markdown_report,
    )
else:
    from verify_alignment import (
        verify_model_step_bundle,
        verify_multi_step_trajectory,
        format_markdown_report,
    )


def model_entries(model, initial):
    """The two fixed CIFAR architectures have known parameter and BN counts."""
    counts = {"resnet18": (62, 20), "mobilenetv2": (158, 52)}
    parameters, batch_norms = counts[model]
    params = {k for k in initial if k.startswith("param.")}
    means = {
        k for k in initial if k.startswith("buffer.") and k.endswith(".running_mean")
    }
    buffers = means | {k.removesuffix("mean") + "var" for k in means}
    if (len(params), len(means)) != (parameters, batch_norms) or set(
        initial
    ) != params | buffers:
        raise ValueError(f"Incomplete {model} initial parameters or BN statistics")
    gradients = {"grad." + k.removeprefix("param.") for k in params}
    return params | buffers | gradients | {"logits", "loss"}


def validate_bundle(path, expected):
    """Require declared outputs so old standalone files cannot fill a gap."""
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    tensors = manifest["tensors"]
    missing = expected - tensors.keys()
    if missing:
        raise ValueError(f"Undeclared tensor: {min(missing)}")
    root = path.resolve()
    files = set()
    for key in sorted(expected):
        file = (path / tensors[key]["file"]).resolve()
        if not file.is_relative_to(root) or not file.is_file():
            raise ValueError(f"Missing or misplaced tensor: {key}")
        if file in files:
            raise ValueError(f"Reused tensor file: {key}")
        files.add(file)
    return files


def check(ref, actual, device, dest):
    if ref.resolve() == actual.resolve():
        raise ValueError("Reference and actual directories must be distinct")
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    details = []
    metrics = ("max_abs", "mean_abs", "p50_abs", "p95_abs", "p99_abs", "rel_l2")
    stages = ["step1", "steps10"] + [
        f"matrix_bs{n}_res{r}_{m}"
        for n, r, m in product([1, 8, 128], [32, 64], ["train", "eval"])
    ]
    expected = {}
    for model, stage in product(["resnet18", "mobilenetv2"], stages):
        src, output = ref / model / stage, actual / model / stage
        row = {"model": model, "stage": stage, "passed": 0, "checks": 0, "ok": False}
        rows.append(row)
        if not all((p / "manifest.json").is_file() for p in (src, output)):
            row["error"] = "Missing manifest"
            continue
        if src.samefile(output):
            raise ValueError("Cannot compare a bundle to itself")
        try:
            if model not in expected:
                init = ref / model / "init" / "manifest.json"
                initial = json.loads(init.read_text(encoding="utf-8"))["tensors"]
                expected[model] = model_entries(model, initial)
            names = (
                {"loss_curve", "lr_curve"} if stage == "steps10" else expected[model]
            )
            reference_files = validate_bundle(src, names)
            actual_files = validate_bundle(output, names)
            if reference_files & actual_files:
                raise ValueError("Reference and actual tensors share a path")
        except (ValueError, OSError, KeyError, TypeError) as error:
            row["error"] = str(error)
            continue
        fn = (
            verify_multi_step_trajectory
            if stage == "steps10"
            else verify_model_step_bundle
        )
        results = fn(src, output, device)
        for result in results:
            details.append(
                [
                    model,
                    stage,
                    result.category,
                    result.name,
                    *(getattr(result, field) for field in metrics),
                    result.passed,
                ]
            )
        checks = {r.name for r in results}
        if stage == "steps10":
            required = {f"step_{i:02d}.loss" for i in range(10)} | {
                "lr_curve",
                "loss_trend_decreasing",
            }
        else:
            required = expected[model]
        if required != checks or len(results) != len(required):
            row["error"] = (
                f"Expected {len(required)} unique checks, got {len(results)}. "
                f"Missing {sorted(required-checks)}, extra {sorted(checks-required)}"
            )
        (dest / f"{model}_{stage}.md").write_text(
            format_markdown_report(results, f"{model} / {stage} / {device}") + "\n",
            encoding="utf-8",
        )
        row.update(
            passed=sum(r.passed for r in results),
            checks=len(results),
            ok=bool(results) and all(r.passed for r in results) and "error" not in row,
        )
        for key in sorted({r.category for r in results}):
            group = [r for r in results if r.category == key]
            values = {"failed": sum(not r.passed for r in group)}
            for metric in ("max_abs", "rel_l2"):
                worst = max(group, key=lambda r: getattr(r, metric))
                value = getattr(worst, metric)
                values[metric] = value if np.isfinite(value) else None
                values[metric + "_tensor"] = worst.name
            row[key] = values
        print(model, stage, row["passed"], "/", row["checks"], flush=True)
    with (dest / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["model", "stage", "category", "tensor", *metrics, "passed"])
        writer.writerows(details)
    (dest / "summary.json").write_text(
        json.dumps(
            {"device": device, "all_passed": all(r["ok"] for r in rows), "rows": rows},
            allow_nan=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return all(r["ok"] for r in rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--actual", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    raise SystemExit(0 if check(args.ref, args.actual, args.device, args.out) else 1)
