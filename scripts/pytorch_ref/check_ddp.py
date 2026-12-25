"""Run standalone 2-GPU InfiniTrain CIFAR-10 checks.

From the repository root: python -m scripts.pytorch_ref.check_ddp --out build/ddp-01
"""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from .check_matrix import validate_bundle
from .check_train_resume import run as resume
from .tensor_io import load_itbin
from .verify_alignment import ToleranceRule, evaluate_pair

COUNT = {"resnet18": 62, "mobilenetv2": 158}
RULE = ToleranceRule("ddp_allreduce_grad", max_abs_tol=1e-5, rel_l2_tol=None)


def shards(log):
    """Validate both rank records and the native per-index coverage check."""
    records = re.findall(
        r"\[DDP-SHARD\] epoch=0 rank=([01])/2 shard_samples=25000 dataset_size=50000\b",
        log,
    )
    verified = (
        "[DDP-SHARD-VERIFIED] epoch=0 ranks=2 total_assigned=50000 "
        "intersection_count=0 unique_union=50000 expected_usable=50000 disjoint=true"
    )
    if (
        sorted(records) != ["0", "1"]
        or log.count("[DDP-SHARD]") != 2
        or log.count(verified) != 1
        or log.count("[DDP-SHARD-VERIFIED]") != 1
    ):
        raise ValueError("Incomplete or conflicting two-rank CIFAR-10 shard log")
    return dict(ranks=2, per_rank=25000, union=50000, intersection=0)


def bundle(path, keys, seen):
    entries = json.loads((path / "manifest.json").read_text())["tensors"]
    names = set(entries)
    if keys is not None and keys != names:
        raise ValueError(f"Unexpected gradient keys in {path}")
    files = validate_bundle(path, names)
    if seen.intersection(files):
        raise ValueError(f"Bundle reuses files in {path}")
    seen.update(files)
    return {k: path / entries[k]["file"] for k in sorted(names)}


def read(path):
    t = load_itbin(path, as_torch=False)
    if t.dtype != np.float32 or not t.size or not np.isfinite(t).all():
        raise ValueError(f"Expected finite, nonempty FP32: {path}")
    return t


def gradients(root, model):
    """Recompute each rank's error from binary outputs, including frozen BN."""
    results = {}
    seen = set()
    gradients = None
    for phase, tag in [("eval", "_eval"), ("train", "")]:
        ref = bundle(root / ("ref" + tag), None, seen)
        if gradients is None:
            gradients = set(ref)
            if len(gradients) != COUNT[model] or not all(
                k.startswith("grad.") for k in gradients
            ):
                raise ValueError("Incomplete single-GPU gradient reference")
        elif set(ref) != gradients | {"avg_loss"}:
            raise ValueError("Training and evaluation parameters disagree")
        ranks = [
            bundle(root / ("actual" + tag + suffix), set(ref), seen)
            for suffix in ("", "_rank1")
        ]
        for name, file in ref.items():
            target = read(file)
            for rank, actual in enumerate(ranks):
                value = read(actual[name])
                if value.shape != target.shape:
                    raise ValueError(f"Layout mismatch: {actual[name]}")
                result = evaluate_pair(name, value, target, RULE)
                results.setdefault(f"{phase}_rank{rank}", []).append(asdict(result))
    return results


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    os.environ.update(NVIDIA_TF32_OVERRIDE="0", GLOG_logtostderr="1")
    base = [
        str(args.launcher.resolve()),
        "--nproc_per_node=2",
        str(args.exe.resolve()),
        "--device=cuda",
        "--seed=2026",
        "--conv_backend=cudnn",
    ]
    summary = {}

    def record():
        (out / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )

    def launch(name, *options):
        cmd = base + list(options)
        (out / f"{name}.command.json").write_text(json.dumps(cmd, indent=2) + "\n")
        with (out / f"{name}.log").open("w") as f:
            return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode

    rc = launch(
        "shards",
        "--mode=ddp_verify_shards",
        "--batch_size=128",
        f"--data_dir={args.data}",
    )
    if rc:
        raise RuntimeError(f"Shard check failed with {rc}, see {out}/shards.log")
    summary["shards"] = shards((out / "shards.log").read_text())
    record()
    ok = True
    for model in COUNT:
        root = out / model
        rc = launch(
            model, "--mode=ddp_verify_grad", f"--actual_dir={root}", f"--model={model}"
        )
        stats = gradients(root, model)
        (out / f"{model}.json").write_text(
            json.dumps(stats, indent=2, allow_nan=False) + "\n"
        )
        row = summary[model] = {"exit_code": rc}
        ok &= rc == 0
        for label, values in stats.items():
            passed = sum(v["passed"] for v in values)
            row[label] = dict(
                checks=len(values),
                passed=passed,
                max_abs=max(v["max_abs"] for v in values),
            )
            ok &= passed == len(values)
        record()
    for model in COUNT:
        valid = resume(
            args.exe.resolve(),
            "cuda",
            model,
            args.data,
            out / (model + "_resume"),
            launcher=args.launcher.resolve(),
        )
        summary[model]["checkpoint_exact"] = valid
        ok &= valid
        record()
    summary["all_passed"] = ok
    record()
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=Path("build/cifar10"))
    p.add_argument("--launcher", type=Path, default=Path("build/infini_run"))
    p.add_argument("--data", type=Path, default=Path("data/cifar10"))
    p.add_argument("--out", type=Path, required=True)
    raise SystemExit(0 if run(p.parse_args()) else 1)
