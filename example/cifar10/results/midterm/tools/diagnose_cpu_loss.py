"""Isolate the CPU loss derivative for the two MobileNetV2 batch-one probes.

Run from the InfiniTrain root. Ordinary PyTorch gradients are saved separately.
The substituted derivatives are only a diagnostic and never a reference pass.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

sys.path.insert(0, str(Path("example/cifar10/scripts").resolve()))
from verify_cpu import load_model, metric, native, state_dict

MODEL = "mobilenetv2"
SEED = 83


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, what):
    if not ok:
        raise ValueError(what)


def compare(tmp, binaries, side):
    torch.manual_seed(SEED)
    weights = tmp / "weights.bin"
    native(binaries["scalar"], device="cpu", mode="init", model=MODEL, output=weights)
    model = load_model(MODEL, weights).cpu().train()
    x = torch.randn(1, 3, side, side)
    y = torch.randint(0, 10, (1,))
    batch = tmp / "batch.bin"
    state_dict.write(batch, {"x": x, "y": y})
    params = dict(model.named_parameters())
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits, y)
    grads = torch.autograd.grad(loss, [logits, *params.values()], retain_graph=True)
    dy = grads[0].detach().numpy().reshape(-1)
    expected = dict(zip(params, grads[1:]))
    require(np.array_equal(dy, expected["fc.bias"].numpy()), "batch-one chain rule")
    result = dict(
        case=f"{MODEL}/b1/{side}",
        initial_sha256=sha(weights),
        input_sha256=sha(batch),
        label=int(y.item()),
        torch_loss=loss.item(),
        torch_logits=logits.detach().numpy().ravel().tolist(),
        torch_loss_grad=dy.tolist(),
        probes={},
    )
    for name, binary in binaries.items():
        output = tmp / (name + ".bin")
        native(
            binary,
            device="cpu",
            mode="probe",
            model=MODEL,
            weights=weights,
            input=batch,
            output=output,
            batch=1,
            side=side,
            steps=1,
        )
        actual = state_dict.read(output)
        native_logits = actual["probe.logits"]
        require(
            np.array_equal(native_logits, logits.detach().numpy()),
            f"{name}: logit mismatch",
        )
        actual_dy = actual["grad.fc.bias"]
        require(actual_dy.shape == dy.shape, "expected one ten-class sample")
        # For z = Wx+b, dL/db = dL/dz when batch size is one. Feed the native
        # derivative to the *unchanged* PyTorch model for a diagnostic VJP.
        manual = torch.autograd.grad(
            logits,
            list(params.values()),
            grad_outputs=torch.from_numpy(actual_dy).view_as(logits),
            retain_graph=True,
        )
        rows = []
        for (field, reference), propagated in zip(expected.items(), manual):
            tensor = "grad." + field
            value = actual[tensor]
            row = metric(result["case"], tensor, value, reference, "relative_l2", 1e-4)
            secondary = metric(
                result["case"], tensor, value, propagated, "relative_l2", 1e-4
            )
            row.update(
                reference_norm=float(
                    np.linalg.norm(reference.detach().numpy().astype("f8").ravel())
                ),
                diagnostic_max_abs=secondary["max_abs"],
                diagnostic_relative_l2=secondary["relative_l2"],
            )
            rows.append(row)
        result["probes"][name] = dict(
            loss=float(actual["probe.loss"].item()),
            logits=native_logits.ravel().tolist(),
            loss_grad=actual_dy.tolist(),
            gradients=rows,
        )
    return result


def compare_objects(binaries, path):
    """Compare Ninja's three project targets. No external library objects."""
    rows = []
    for target in ("infini_train_cpu_kernels", "infini_train", "cifar10"):
        roots = {
            k: p.parent / "CMakeFiles" / (target + ".dir") for k, p in binaries.items()
        }
        files = {
            k: {f.relative_to(root) for f in root.rglob("*.o")}
            for k, root in roots.items()
        }
        require(
            files["scalar"] and files["scalar"] == files["sleef"],
            (target, "different sets of objects"),
        )
        for rel in sorted(files["scalar"]):
            rows.append(
                dict(
                    target=target,
                    object=rel.as_posix(),
                    scalar_sha256=sha(roots["scalar"] / rel),
                    sleef_sha256=sha(roots["sleef"] / rel),
                )
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scalar", type=Path, required=True)
    ap.add_argument("--sleef", type=Path, required=True)
    ap.add_argument(
        "--objects", type=Path, help="optional output CSV for two Ninja builds"
    )
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    binaries = {k: getattr(args, k).resolve(strict=True) for k in ("scalar", "sleef")}
    hashes = {k: sha(p) for k, p in binaries.items()}
    require(hashes["sleef"] != hashes["scalar"], "supply the two different builds")
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[k] = "1"
    if args.objects:
        compare_objects(binaries, args.objects)
    torch.set_default_device("cpu")
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    torch.backends.mkldnn.enabled = False
    local = Path("example/cifar10/weights/local")
    local.mkdir(parents=True, exist_ok=True)
    results = []
    for side in (32, 64):
        with TemporaryDirectory(dir=local) as temp:
            out = compare(Path(temp), binaries, side)
        results.append(out)
        for name, r in out["probes"].items():
            rows = r["gradients"]
            delta = np.max(np.abs(np.subtract(out["torch_loss_grad"], r["loss_grad"])))
            print(
                out["case"],
                name,
                "loss derivative max",
                delta,
                "ordinary failures",
                sum(not v["passed"] for v in rows),
                "diagnostic max abs",
                max(v["diagnostic_max_abs"] for v in rows),
            )
    record = dict(torch=torch.__version__, seed=SEED, binaries=hashes, results=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=1, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
