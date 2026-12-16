"""Check the BN scale derivative across MobileNetV2 depthwise convolutions."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from export_pytorch_ref import compute_state_dict_sha256, disable_tf32
from model_configs import build_model, load_infinitrain_state_dict


def scale_residual(x, weight, conv, eps, before, after):
    """Evaluate the identity at unit BN scales and zero offsets in FP64."""
    if not (conv.in_channels == conv.groups == conv.out_channels):
        raise ValueError("Expected depthwise convolution with multiplier one")
    if conv.bias is not None or eps <= 0:
        raise ValueError("Expected bias-free convolution and positive epsilon")
    x = x.detach().cpu().double()
    if not torch.isfinite(x).all() or (x < 0).any() or (x > 6).any():
        raise ValueError("Expected finite ReLU6 output")
    valid = x.amax(dim=(0, 2, 3)) < 6
    if not valid.any():
        raise ValueError("All channels contain saturated activations")
    if before.shape != valid.shape or after.shape != valid.shape:
        raise ValueError("BN gradient shape mismatch")
    z = nn.functional.conv2d(
        x,
        weight.detach().cpu().double(),
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
    )
    var = z.var(dim=(0, 2, 3), unbiased=False)
    predicted = (after.cpu().double() * eps / (var + eps))[valid]
    diff = before.cpu().double()[valid] - predicted
    return {
        "checked": int(valid.sum()),
        "saturated": int((~valid).sum()),
        "max_abs": diff.abs().max().item(),
        "rel_l2": diff.norm().item() / (predicted.norm().item() + 1e-12),
    }


def depthwise_pairs(model):
    for index, block in enumerate(model.features):
        if not hasattr(block, "conv"):
            continue
        prefix = f"features.{index}.conv"
        if len(block.conv) == 3:
            if index != 1:
                raise ValueError("Expected only the first block to omit expansion")
            yield "features.0.1", f"{prefix}.0"
        else:
            yield f"{prefix}.0.1", f"{prefix}.1"


def check(ref_dir: Path, actual_dir: Path):
    disable_tf32()
    meta = json.loads((ref_dir / "ref_meta.json").read_text())
    actual_meta = json.loads((actual_dir / "actual_meta.json").read_text())
    if meta["model"] != "mobilenetv2" or any(
        meta[k] != actual_meta[k] for k in ("model", "device")
    ):
        raise ValueError("Expected matching MobileNetV2 runs")
    state = load_infinitrain_state_dict(ref_dir / "init_weights.bin")
    inputs = load_infinitrain_state_dict(ref_dir / "inputs.bin")
    for key, data in (("init_weights", state), ("inputs", inputs)):
        if compute_state_dict_sha256(data) != meta[key + "_sha256"]:
            raise ValueError(f"{key} hash mismatch")
    actual = load_infinitrain_state_dict(actual_dir / "actual_step0.bin")
    device = meta["device"]
    model = build_model(meta["model"]).to(device).train()
    pairs = list(depthwise_pairs(model))
    if not pairs:
        raise ValueError("No depthwise blocks found")
    rows = {}
    for src, dst in pairs:
        for bn in (src, dst + ".1"):
            if not (state[bn + ".weight"] == 1).all() or state[bn + ".bias"].any():
                raise ValueError(f"Non-default BN scale or offset: {bn}")
        rows[src] = {
            "infinitrain": scale_residual(
                actual["trace." + src],
                state[dst + ".0.weight"],
                model.get_submodule(dst + ".0"),
                model.get_submodule(dst + ".1").eps,
                actual["grad." + src + ".weight"],
                actual["grad." + dst + ".1.weight"],
            )
        }
    for dtype in (torch.float32, torch.float64):
        model.to(dtype).load_state_dict(state)
        model.zero_grad(set_to_none=True)
        captured = {}
        handles = []
        try:
            for src, dst in pairs:
                conv = model.get_submodule(dst + ".0")

                def capture(module, args, key=src):
                    captured[key] = args[0].detach().cpu()

                handles.append(conv.register_forward_pre_hook(capture))
            logits = model(inputs["step_0.input"].to(device, dtype))
            nn.functional.cross_entropy(
                logits, inputs["step_0.target"].to(device)
            ).backward()
        finally:
            for handle in handles:
                handle.remove()
        for src, dst in pairs:
            rows[src][str(dtype)] = scale_residual(
                captured[src],
                state[dst + ".0.weight"],
                model.get_submodule(dst + ".0"),
                model.get_submodule(dst + ".1").eps,
                model.get_parameter(src + ".weight").grad,
                model.get_parameter(dst + ".1.weight").grad,
            )
    return {"diagnostic_only": True, "seed": meta["seed"], "layers": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-dir", type=Path, required=True)
    parser.add_argument("--actual-dir", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads((args.ref_dir / "ref_meta.json").read_text())
    if metadata.get("deterministic_algorithms"):
        torch.use_deterministic_algorithms(True)
    print(json.dumps(check(args.ref_dir, args.actual_dir), indent=2, allow_nan=False))
