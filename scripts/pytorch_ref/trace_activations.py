"""Diagnose gate disagreements offline. Never write reference or actual tensors."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

if __package__:
    from .gen_model_goldens import _configure_strict_fp32
    from .models_ref import build_model
    from .tensor_io import load_itbin, load_itbin_bundle
else:
    from gen_model_goldens import _configure_strict_fp32
    from models_ref import build_model
    from tensor_io import load_itbin, load_itbin_bundle


def inspect(model_name, ref, actual):
    init, meta = load_itbin_bundle(ref / "init", as_torch=True)
    sample, _ = load_itbin_bundle(ref / "step1", as_torch=True)
    model = build_model(model_name, **meta.get("model_kwargs", {}))
    device = meta.get("reference_device", "cpu")
    if device == "cuda":
        _configure_strict_fp32()
        model.to(device)
        for key in ("input", "labels", "logits"):
            sample[key] = sample[key].to(device)
    state = {k.split(".", 1)[1]: t for k, t in init.items()}
    missing, extra = model.load_state_dict(state, strict=False)
    if extra or any(not k.endswith(".num_batches_tracked") for k in missing):
        raise ValueError((missing, extra))
    rows = {}
    masks = {}

    def compare(name, activation, inputs):
        x = inputs[0].detach().cpu().numpy()
        y = load_itbin(actual / "step1" / "preactivation" / (name + ".bin"))
        if x.shape != y.shape or not np.isfinite(y).all() or not np.isfinite(x).all():
            raise ValueError(f"Malformed activation at {name}")
        open_x = x > 0
        open_y = y > 0
        if isinstance(activation, nn.ReLU6):
            open_x &= x < 6
            open_y &= y < 6
        if name in rows:
            raise ValueError(f"Repeated activation name {name}")
        masks[name] = torch.from_numpy(open_y).to(device)
        rows[name] = {
            "elements": int(x.size),
            "disagreements": int(np.count_nonzero(open_x != open_y)),
            "max_abs": float(np.max(np.abs(x - y))),
            "max_abs_at_disagreement": float(
                np.max(np.abs((x - y)[open_x != open_y]), initial=0)
            ),
        }

    handles = [
        m.register_forward_pre_hook(
            lambda layer, inputs, n=name: compare(n, layer, inputs)
        )
        for name, m in model.named_modules()
        if isinstance(m, (nn.ReLU, nn.ReLU6))
    ]
    model.train()
    with torch.no_grad():
        output = model(sample["input"])
    for h in handles:
        h.remove()
    if not rows or not torch.equal(output, sample["logits"]):
        raise ValueError(
            "PyTorch replay does not match stored logits. Check environment and thread count."
        )

    # Diagnostic only. Preserve the reference forward, changing only the local
    # derivative in a second PyTorch replay. This must never feed the verifier.
    def substitute_gate(name, inputs, output):
        x = inputs[0]
        return output.detach() + (x - x.detach()) * masks[name]

    model.load_state_dict(state, strict=False)
    handles = [
        m.register_forward_hook(
            lambda layer, inputs, out, n=name: substitute_gate(n, inputs, out)
        )
        for name, m in model.named_modules()
        if name in masks
    ]
    replay = model(sample["input"])
    if not torch.equal(output, replay):
        raise ValueError("Diagnostic changed forward logits")
    nn.functional.cross_entropy(replay, sample["labels"]).backward()
    for h in handles:
        h.remove()
    measured, _ = load_itbin_bundle(actual / "step1", as_torch=True)
    base_error = gate_error = reference_norm = 0.0
    for name, param in model.named_parameters():
        key = "grad." + name
        observed = measured[key].double()
        reference = sample[key].double()
        base_error += (observed - reference).square().sum().item()
        gate_error += (
            (observed - param.grad.detach().cpu().double()).square().sum().item()
        )
        reference_norm += reference.square().sum().item()
    diagnostic = {
        "original_global_l2": (base_error / reference_norm) ** 0.5,
        "substituted_gate_global_l2": (gate_error / reference_norm) ** 0.5,
    }
    print("Diagnostic only:", diagnostic)
    return {
        "elements": sum(r["elements"] for r in rows.values()),
        "disagreements": sum(r["disagreements"] for r in rows.values()),
        "layers": rows,
        "diagnostic_only": diagnostic,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--actual", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = {}
    for m in ("resnet18", "mobilenetv2"):
        item = inspect(m, args.ref / m, args.actual / m)
        print(
            m, item["disagreements"], "/", item["elements"], "activation gates differ"
        )
        print(
            [
                (k, r["disagreements"])
                for k, r in item["layers"].items()
                if r["disagreements"]
            ]
        )
        report[m] = item
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
