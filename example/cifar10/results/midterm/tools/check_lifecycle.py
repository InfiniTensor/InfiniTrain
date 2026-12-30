"""Verify the two-rank PyTorch CUDA Graph shutdown logs. No GPU is needed."""

import argparse
import json
import math
from pathlib import Path


def records(path, expected):
    lines = path.read_text(encoding="utf-8").splitlines()
    if [s for s in lines if s.startswith("exit=")] != [f"exit={expected}"]:
        raise ValueError(f"{path}: unexpected or missing exit status")
    if expected:
        errors = sorted(
            s for s in lines if s.startswith("[rank") and "]: RuntimeError:" in s
        )
        if errors != [
            f"[rank{i}]: RuntimeError: non-finite training loss" for i in (0, 1)
        ]:
            raise ValueError(f"{path}: expected one non-finite loss per rank")
    return [json.loads(s) for s in lines if s.startswith("{")]


def verify(root):
    (bench,) = records(root / "benchmark.log", 0)
    epochs = records(root / "normal.log", 0)
    records(root / "overflow.log", 1)
    for r in [bench, *epochs]:
        if (r["model"], r["world"], r["batch"], r["amp"], r["warmup"]) != (
            "resnet18",
            2,
            128,
            "fp32",
            12,
        ) or r["cuda_graph"] is not True:
            raise ValueError("Unexpected shutdown test configuration")
    if (bench["event"], bench["backend"], bench["device"], bench["steps"]) != (
        "benchmark",
        "pytorch",
        "cuda",
        100,
    ) or not math.isfinite(bench["last_loss"]):
        raise ValueError("Incomplete shutdown benchmark")
    if [v["epoch"] for v in epochs] != [1, 2] or not all(
        (v["event"], v["samples"], v["steps"]) == ("epoch", 336, 3)
        and math.isfinite(v["train_loss"])
        and math.isfinite(v["test_loss"])
        for v in epochs
    ):
        raise ValueError("Incomplete normal shutdown training log")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    verify(p.parse_args().root)
    print("CUDA Graph benchmark, normal shutdown and both rank errors verified.")
