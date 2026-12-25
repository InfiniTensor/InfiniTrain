"""Verify the published 20-epoch CIFAR-10 logs against independent evaluations."""

import argparse
import json
import math
from pathlib import Path


def summarize(rows, test):
    if len(rows) != 20:
        raise ValueError("Expected 20 epochs")
    errors = []
    for epoch, row in enumerate(rows, 1):
        if row["epoch"] != epoch or row["step"] != 391 * epoch:
            raise ValueError(f"Invalid epoch or step at epoch {epoch}")
        lr = 0.05 * (1 + math.cos(math.pi * (epoch - 1) / 20))
        errors.append(abs(lr - row["lr"]))
        if not math.isfinite(errors[-1]) or errors[-1] > 1e-8:
            raise ValueError(f"Unexpected cosine learning rate at epoch {epoch}")
        for key in (
            "train_loss",
            "test_loss",
            "epoch_time_s",
            "throughput",
            "peak_gpu_mem_mb",
        ):
            if not math.isfinite(row[key]) or row[key] <= 0:
                raise ValueError(f"Invalid {key} at epoch {epoch}")
        score = row["test_accuracy"]
        if not 0 <= score <= 1 or not math.isclose(
            row["accuracy"], 100 * score, abs_tol=1e-8
        ):
            raise ValueError(f"Invalid accuracy at epoch {epoch}")
        # Throughput and elapsed time are rounded to 0.1 img/s and 0.01 s.
        rate, seconds = row["throughput"], row["epoch_time_s"]
        if (
            not (rate - 0.05) * (seconds - 0.005)
            <= 50000
            <= (rate + 0.05) * (seconds + 0.005)
        ):
            raise ValueError(
                f"Throughput inconsistent with 50k images at epoch {epoch}"
            )
    final = rows[-1]
    if test["step"] != final["step"] or test["samples"] != 10000:
        raise ValueError("Unexpected evaluation checkpoint or sample count")
    for name in ("torch", "native", "original_native"):
        measurement = test[name]
        if measurement["test_accuracy"] != final["test_accuracy"] or not math.isclose(
            measurement["test_loss"], final["test_loss"], abs_tol=1e-6, rel_tol=0
        ):
            raise ValueError(f"Inconsistent evaluation: {name}")
    elapsed = sum(row["epoch_time_s"] for row in rows)
    return dict(
        max_cosine_error=max(errors),
        seconds=round(elapsed, 2),
        images_per_sec=round(1000000 / elapsed, 1),
        peak_gpu_mem_mb=max(r["peak_gpu_mem_mb"] for r in rows),
        accuracy=final["accuracy"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "docs/vision/results",
    )
    root = parser.parse_args().root
    training = json.loads((root / "training.json").read_text())
    evaluations = json.loads((root / "weight_exchange.json").read_text())
    if len(evaluations) != 2:
        raise ValueError("Expected exactly one independent evaluation per model")
    evaluations = {r["model"]: r for r in evaluations}
    print(
        json.dumps(
            {
                m: summarize(training[m], evaluations[m])
                for m in ("resnet18", "mobilenetv2")
            },
            indent=2,
            allow_nan=False,
        )
    )
