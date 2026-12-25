"""Inspect the generated PyTorch references independently of InfiniTrain results."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .tensor_io import load_itbin_bundle
else:
    from tensor_io import load_itbin_bundle


def inspect_bundle(path):
    arrays, metadata = load_itbin_bundle(path)
    if not arrays:
        raise ValueError(f"No tensors in {path}")
    digest = hashlib.sha256()
    for key, a in sorted(arrays.items()):
        if not a.size or not np.isfinite(a).all():
            raise ValueError(f"{path}/{key} is empty or non-finite")
        digest.update(json.dumps([key, str(a.dtype), a.shape]).encode())
        digest.update(memoryview(np.ascontiguousarray(a)).cast("B"))
    return arrays, metadata, {"tensors": len(arrays), "sha256": digest.hexdigest()}


def audit(root):
    ops = root / "goldens_ops"
    cases = {}
    for path in sorted(ops.iterdir()):
        if path.is_dir():
            arrays, _, info = inspect_bundle(path)
            if "output" not in arrays or not any(
                k.startswith("grad_input") for k in arrays
            ):
                raise ValueError(f"Incomplete op case {path}")
            cases[path.name] = info
    if not cases:
        raise ValueError("No op references")
    models = {}
    for model in ["resnet18", "mobilenetv2"]:
        directory = root / "goldens_models" / model
        rows = {}
        for tag in ["init", "step1", "steps10", "ddp_ref"]:
            a, metadata, info = inspect_bundle(directory / tag)
            if tag == "steps10":
                for key in ("loss_curve", "lr_curve"):
                    if a[key].shape != (10,):
                        raise ValueError(f"Expected ten values in {model}/{key}")
                    info[key] = a[key].tolist()
            if tag == "init":
                info["parameters"] = sum(
                    x.size for k, x in a.items() if k.startswith("param.")
                )
                info["seed"] = metadata["seed"]
            rows[tag] = info
        for bs in [1, 8, 128]:
            for res in [32, 64]:
                for mode in ["train", "eval"]:
                    tag = f"matrix_bs{bs}_res{res}_{mode}"
                    a, meta, info = inspect_bundle(directory / tag)
                    if (
                        a["input"].shape != (bs, 3, res, res)
                        or a["logits"].shape != (bs, 10)
                        or meta["train_mode"] != (mode == "train")
                        or not any(k.startswith("grad.") for k in a)
                    ):
                        raise ValueError(f"Bad model case {model}/{tag}")
                    info["loss"] = a["loss"].item()
                    rows[tag] = info
        models[model] = rows
    return {
        "kind": "PyTorch reference only",
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "threads": torch.get_num_threads(),
        "operators": cases,
        "models": models,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("example/cifar10/weights"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(len(result["operators"]), "operator cases")
    for model, rows in result["models"].items():
        print(
            model, len(rows), rows["init"]["parameters"], rows["steps10"]["loss_curve"]
        )
