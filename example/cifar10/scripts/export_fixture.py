"""Export both full model initializations and a small deterministic alignment case."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import torch
from torch.nn import functional as F
import state_dict
from torch_reference import MODELS, configure_cuda, load_model
from verify_cpu import metric, native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--full-weights", type=Path)
    parser.add_argument("--fixtures", type=Path)
    args = parser.parse_args()
    if args.binary is None:
        args.binary = Path("build") / args.device / "cifar10"
    if args.full_weights is None:
        args.full_weights = Path("example/cifar10/weights/local") / args.device
    if args.fixtures is None:
        args.fixtures = Path(
            "example/cifar10/weights"
            if args.device == "cpu"
            else "example/cifar10/weights/local/cuda-fixtures"
        )
    os.environ["CIFAR_VERIFY_DEVICE"] = args.device
    if args.device == "cuda":
        os.environ["TORCH_CUDNN_V8_API_DISABLED"] = "1"
        os.environ["DISABLE_ADDMM_CUDA_LT"] = "1"
        configure_cuda(deterministic=True)
    args.fixtures.mkdir(parents=True, exist_ok=True)
    args.full_weights.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    torch.backends.mkldnn.enabled = False
    rng = np.random.default_rng(2026)
    x = rng.standard_normal((1, 3, 32, 32), dtype=np.float32)
    y = np.array([7], dtype=np.int64)
    state_dict.write(args.fixtures / "batch.bin", dict(x=x, y=y))
    manifest = {}
    for name in MODELS:
        weights = args.full_weights / (name + ".bin")
        native(args.binary.resolve(), mode="init", model=name, seed=42, output=weights)
        model = load_model(name, weights).to(args.device)
        logits = model(torch.from_numpy(x).to(args.device))
        loss = F.cross_entropy(logits, torch.from_numpy(y).to(args.device))
        loss.backward()
        stem = model.features[0].weight
        state_dict.write(
            args.fixtures / (name + ".bin"),
            {
                "stem.weight": stem,
                "stem.grad": stem.grad,
                "logits": logits,
                "loss": loss,
            },
        )
        # Hash named tensor content, independent of native hash-map file ordering.
        digest = hashlib.sha256()
        for k, v in sorted(state_dict.read(weights).items()):
            digest.update(k.encode() + b"\0")
            digest.update(v.tobytes())
        manifest[name] = dict(
            seed=42,
            tensor_sha256=digest.hexdigest(),
            shapes={
                k: list(v.shape)
                for k, v in model.named_parameters()
                if k in ("features.0.weight", "fc.weight")
            },
        )
        with tempfile.TemporaryDirectory(dir=args.full_weights) as work:
            tmp = Path(work)
            native(
                args.binary.resolve(),
                mode="probe",
                model=name,
                weights=weights,
                batch=1,
                steps=1,
                input=args.fixtures / "batch.bin",
                output=tmp / "probe",
                trace=tmp / "layers",
            )
            actual = state_dict.read(tmp / "probe")
            checks = [
                metric(name, key, actual[probe], expected, kind, limit)
                for key, probe, expected, kind, limit in [
                    ("logits", "probe.logits", logits, "max_abs", 1e-4),
                    ("loss", "probe.loss", loss, "max_abs", 1e-5),
                    (
                        "stem.grad",
                        "grad.features.0.weight",
                        stem.grad,
                        "relative_l2",
                        1e-4,
                    ),
                ]
            ]
            if not all(row["passed"] for row in checks):
                raise ValueError(
                    f"Native output differs from compact fixture: {checks}"
                )
            manifest[name]["fixture_checks"] = checks
            manifest[name]["activation_shapes"] = {
                key: list(value.shape)
                for key, value in sorted(state_dict.read(tmp / "layers").items())
            }
    (args.fixtures / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
