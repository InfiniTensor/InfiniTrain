"""Locate ReLU branch disagreements and measure their contribution to a failed backward pass."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from models import CifarModel
from state_bin import read_bin


def preactivations(model, layers):
    if model.resnet:
        previous = layers["activation.bn1"]
        yield "bn1", previous
        previous = np.maximum(previous, 0.0)
        for name in model.stage_names:
            for i, _block in enumerate(getattr(model, name)):
                prefix = f"activation.{name}.{i}."
                yield prefix + "bn1", layers[prefix + "bn1"]
                skip = layers.get(prefix + "downsample.1", previous)
                value = layers[prefix + "bn2"] + skip
                yield prefix + "before_final_relu", value
                previous = np.maximum(value, 0.0)
    else:
        for name, layer in model.named_modules():
            if isinstance(layer, nn.ReLU6):
                key = "activation." + name.rsplit(".", 1)[0] + ".1"
                yield key, layers[key]


class WithMask(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, derivative, clipped):
        ctx.save_for_backward(derivative)
        return torch.clamp(x, 0, 6) if clipped else torch.clamp_min(x, 0)

    @staticmethod
    def backward(ctx, dy):
        (derivative,) = ctx.saved_tensors
        return dy * derivative, None, None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["resnet18", "mobilenet_v2"])
    p.add_argument(
        "fixtures", type=Path, help="Full-model PyTorch export with --layers."
    )
    p.add_argument("actual", type=Path, help="Native actual.bin generated with layers.")
    p.add_argument("report", type=Path)
    p.add_argument(
        "--spec", type=Path, default=Path(__file__).resolve().parents[1] / "models.csv"
    )
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = CifarModel(args.model, args.spec)
    model.load_state_dict(
        {
            k: torch.from_numpy(v.copy())
            for k, v in read_bin(args.fixtures / "initial.bin").items()
        }
    )
    ref = read_bin(args.fixtures / "expected.bin")
    actual = read_bin(args.actual)
    clips = not model.resnet
    masks = []
    disagreements = []
    for (key, a), (other, b) in zip(
        preactivations(model, ref), preactivations(model, actual)
    ):
        assert key == other
        am = (a > 0) & (a < 6 if clips else True)
        bm = (b > 0) & (b < 6 if clips else True)
        masks.append(torch.from_numpy(bm.copy()))
        changed = np.argwhere(am != bm)
        if len(changed):
            idx = tuple(int(i) for i in changed[0])
            disagreements.append(
                dict(
                    layer=key,
                    count=len(changed),
                    first_index=idx,
                    reference=float(a[idx]),
                    native=float(b[idx]),
                )
            )
    mask_iterator = iter(masks)

    def masked_relu(x):
        return WithMask.apply(x, next(mask_iterator), clips)

    batch = read_bin(args.fixtures / "batch.bin")
    x = torch.from_numpy(batch["image"].copy()).requires_grad_()
    y = torch.from_numpy(batch["label"].copy()).long()
    # Preserve the PyTorch forward values. Vary only the derivative branch used in backward.
    context = (
        patch.object(torch.Tensor, "relu", masked_relu)
        if model.resnet
        else patch.object(nn.ReLU6, "forward", lambda _self, x: masked_relu(x))
    )
    with context:
        logits = model(x)
        nn.functional.cross_entropy(logits, y).backward()
    if next(mask_iterator, None) is not None:
        raise RuntimeError("Unconsumed ReLU masks")

    def rel(a, b):
        a, b = a.astype(np.float64), b.astype(np.float64)
        return float(np.sqrt(np.sum((a - b) ** 2)) / (np.sqrt(np.sum(b * b)) + 1e-12))

    rows = []
    for key, param in model.named_parameters():
        key = "grad." + key
        rows.append(
            dict(
                name=key,
                original=rel(actual[key], ref[key]),
                same_derivative_mask=rel(actual[key], param.grad.detach().numpy()),
            )
        )
    report = dict(
        diagnostic="Pure PyTorch forward; replace only its ReLU backward branches with recorded native branches.",
        model=args.model,
        disagreements=disagreements,
        weights_compared=len(rows),
        failed_original=sum(r["original"] > 1e-4 for r in rows),
        failed_same_mask=sum(r["same_derivative_mask"] > 1e-4 for r in rows),
        gradients=rows,
    )
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(
        args.model,
        "gradient tensors above 1e-4 before/after mask control:",
        report["failed_original"],
        report["failed_same_mask"],
    )


if __name__ == "__main__":
    main()
