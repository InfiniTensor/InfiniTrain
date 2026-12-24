"""Attribute gradient divergence to activation boundaries, never score parity."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from torch_parity import MobileNetV2, ResNet18, compare, read_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump", type=Path)
    root = parser.parse_args().dump
    report = json.loads((root / "parity-report.json").read_text())
    device = report["reference_device"]
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = ResNet18() if report["model"] == "resnet18" else MobileNetV2()
    model.load_state_dict(read_checkpoint(root / "before.bin"), strict=False)
    model.to(device).train()
    trace = read_checkpoint(root / "relu_inputs.bin")
    batch = read_checkpoint(root / "batch.bin")
    used = set()

    def hook(name):
        calls = 0

        def attach(module, inputs, output):
            nonlocal calls
            key = f"{name}.{calls}"
            calls += 1
            used.add(key)
            x = trace[key]
            mask = x > 0
            if isinstance(module, nn.ReLU6):
                mask &= x < 6
            mask = mask.to(device)
            # Keep the original forward values. Replace only this local
            # derivative, to isolate the effect of crossing a ReLU boundary.
            proxy = inputs[0] * mask
            return output.detach() + (proxy - proxy.detach())

        return attach

    for name, layer in model.named_modules():
        if isinstance(layer, (nn.ReLU, nn.ReLU6)):
            layer.register_forward_hook(hook(name))
    logits = model(batch["images"].to(device))
    if used != trace.keys():
        raise ValueError("Incomplete activation trace")
    labels = batch["labels"].flatten().to(device, dtype=torch.long)
    nn.functional.cross_entropy(logits, labels).backward()
    grads = {name: p.grad for name, p in model.named_parameters()}
    diagnostic = {
        "original": report["groups"]["gradients"]["summary"]["relative_l2"],
        "diagnostic_only_replayed_masks": compare(
            read_checkpoint(root / "grads.bin"), grads
        )["summary"]["relative_l2"],
    }
    print(root, diagnostic)
    (root / "mask-diagnostic.json").write_text(json.dumps(diagnostic, indent=2) + "\n")


if __name__ == "__main__":
    main()
