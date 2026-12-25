"""Probe the training-time invariance of MobileNetV2 projection BN biases."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .models_ref import build_model
from .tensor_io import load_itbin_bundle


def probe(root):
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    init, _ = load_itbin_bundle(root / "init", as_torch=True)
    step, _ = load_itbin_bundle(root / "step1", as_torch=True)
    state = {k.split(".", 1)[1]: v for k, v in init.items()}
    keys = [f"features.{i}.conv.{2 if i==1 else 3}.bias" for i in range(1, 18)]
    report = dict(
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        input_shape=list(step["input"].shape),
        bias_shift=0.125,
    )
    for dtype, train, label in [
        (torch.float32, True, "fp32_train"),
        (torch.float64, True, "fp64_train"),
        (torch.float64, False, "fp64_eval"),
    ]:
        model = build_model("mobilenetv2")
        model.load_state_dict(state, strict=True)
        model = model.to(dtype=dtype).train(train)
        x = step["input"].to(dtype)
        y = step["labels"].long().reshape(-1)
        params = dict(model.named_parameters())
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        grads = {key: params[key].grad.detach().abs().max().item() for key in keys}
        with torch.no_grad():
            for key in keys:
                params[key].add_(report["bias_shift"])
            diff = (model(x) - logits).abs().max().item()
        report[label] = dict(
            loss=loss.item(),
            max_abs_logit_change=diff,
            max_abs_bias_gradient=max(grads.values()),
            per_layer=grads,
        )
        print(label, loss.item(), diff, max(grads.values()))
        if label == "fp32_train":
            report["fp32_reference_logit_max_abs"] = (
                (logits.detach() - step["logits"]).abs().max().item()
            )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = probe(args.ref)
    args.out.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
