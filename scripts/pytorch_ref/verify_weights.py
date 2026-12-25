"""Check an FP32 training snapshot via PyTorch and the native eval CLI."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

import numpy as np
import torch

if __package__:
    from .convert_weights import convert, read_native
    from .models_ref import CIFAR10_MEAN, CIFAR10_STD, build_model
else:
    from convert_weights import convert, read_native
    from models_ref import CIFAR10_MEAN, CIFAR10_STD, build_model


@torch.inference_mode()
def evaluate(model, path, size):
    data = np.fromfile(path, dtype=np.uint8).reshape(10000, 3073)
    if data[:, 0].max() >= 10:
        raise ValueError("Invalid test labels")
    mean = torch.tensor(CIFAR10_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(1, 3, 1, 1)
    model.eval()
    loss = 0.0
    correct = 0
    for offset in range(0, len(data), size):
        batch = torch.from_numpy(data[offset : offset + size])
        labels = batch[:, 0].long()
        images = batch[:, 1:].reshape(-1, 3, 32, 32).float() / 255
        logits = model((images - mean) / std)
        loss += torch.nn.functional.cross_entropy(
            logits, labels, reduction="sum"
        ).item()
        correct += (logits.argmax(1) == labels).sum().item()
    return {"test_loss": loss / len(data), "test_accuracy": correct / len(data)}


def check(args):
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=False)
    source = args.snapshot / "rank_000000" / "model.ckpt"
    state = json.loads((args.snapshot / "trainer_state.json").read_text())
    if state["ddp_size"] != 1:
        raise ValueError("Use an unsharded single-rank snapshot")
    params = args.out / "weights.pt"
    restored = args.out / "model.bin"
    convert(args.model, source, params, "to-torch", state["global_step"])
    convert(args.model, params, restored, "to-native")
    reference = torch.load(params, map_location="cpu", weights_only=True)
    model = build_model(args.model)
    model.load_state_dict(reference, strict=True)
    with restored.open("rb") as file:
        actual = read_native(file, model.state_dict(), state["global_step"])
    for key in reference:
        if not torch.equal(reference[key], actual[key]):
            raise ValueError(f"Round trip changed {key}")
    test = args.data / "test_batch.bin"
    report = {
        "model": args.model,
        "step": state["global_step"],
        "samples": 10000,
        "batch_size": args.batch_size,
        "threads": args.threads,
        "torch_version": str(torch.__version__),
        "device": "cpu",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "test_sha256": hashlib.sha256(test.read_bytes()).hexdigest(),
        "converted_sha256": hashlib.sha256(restored.read_bytes()).hexdigest(),
        "fp32_tensors_exact": sum(x.dtype == torch.float32 for x in actual.values()),
        "reconstructed_bn_counters": sum(
            k.endswith(".num_batches_tracked") for k in actual
        ),
        "torch": evaluate(model, test, args.batch_size),
    }
    print(report, flush=True)
    log = args.out / "eval.log"
    with log.open("w") as file:
        subprocess.run(
            [
                str(args.exe.resolve()),
                "--mode=eval",
                "--device=cpu",
                f"--model={args.model}",
                f"--model_weights={restored}",
                f"--batch_size={args.batch_size}",
                f"--data_dir={args.data}",
            ],
            env={**os.environ, "OMP_NUM_THREADS": str(args.threads)},
            stdout=file,
            stderr=subprocess.STDOUT,
            check=True,
        )
    records = re.findall(
        r"\[EVAL\] model=(\w+) samples=(\d+) test_loss=(\S+) test_accuracy=(\S+)",
        log.read_text(),
    )
    if len(records) != 1 or records[0][:2] != (args.model, "10000"):
        raise ValueError("Missing or invalid eval record")
    _, _, loss, acc = records[0]
    report["native"] = {"test_loss": float(loss), "test_accuracy": float(acc)}
    report["abs_diff"] = {
        k: abs(v - report["native"][k]) for k, v in report["torch"].items()
    }
    if not all(math.isfinite(x) for x in report["abs_diff"].values()):
        raise ValueError("Nonfinite evaluation")
    (args.out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["abs_diff"])
    return (
        report["abs_diff"]["test_accuracy"] == 0
        and report["abs_diff"]["test_loss"] <= 1e-5
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["resnet18", "mobilenetv2"], required=True)
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/cifar10"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if args.batch_size <= 0 or args.threads <= 0:
        p.error("Batch size and threads must be positive")
    raise SystemExit(0 if check(args) else 1)
