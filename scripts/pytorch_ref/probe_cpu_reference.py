"""Compare CPU PyTorch execution settings on identical serialized step-1 inputs.

This is a reference sensitivity study, never a replacement acceptance test.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from .models_ref import build_model
from .tensor_io import load_itbin_bundle
from .verify_alignment import compute_error_stats


def isolate_gates(name, state, data, reference_masks, scores):
    """Offline derivative intervention only. Never used to score a model."""
    copy = build_model(name).train()
    copy.load_state_dict(state, strict=True)

    def substitute(inputs, output, mask):
        x = inputs[0]
        return output.detach() + (x - x.detach()) * mask

    for k, module in copy.named_modules():
        if k in reference_masks:
            module.register_forward_hook(
                lambda mod, args, y, key=k: substitute(args, y, reference_masks[key])
            )
    other = copy(data["input"])
    if not torch.equal(other, scores):
        raise ValueError("Diagnostic forward output changed")
    cross_entropy(other, data["labels"].long().reshape(-1)).backward()
    stats = {}
    for k, p in copy.named_parameters():
        key = "grad." + k
        stats[key] = asdict(
            compute_error_stats(p.grad.detach().numpy(), data[key].numpy())
        )
    return {
        "gradient_tensors_over_1e-4": sum(s["rel_l2"] > 1e-4 for s in stats.values()),
        "statistics": stats,
    }


def measure(name, ref):
    init, _ = load_itbin_bundle(ref / name / "init", as_torch=True)
    data, _ = load_itbin_bundle(ref / name / "step1", as_torch=True)
    state = {k.split(".", 1)[1]: v for k, v in init.items()}
    result = {}
    reference_masks = {}
    for threads, enabled in [(4, True), (1, True), (4, False), (1, False)]:
        torch.set_num_threads(threads)
        torch.backends.mkldnn.enabled = enabled
        torch.manual_seed(2026)
        model = build_model(name).train()
        model.load_state_dict(state, strict=True)
        masks = {}

        def capture(key, module, inputs):
            x = inputs[0].detach()
            opened = x > 0
            if isinstance(module, torch.nn.ReLU6):
                opened &= x < 6
            masks[key] = opened

        hooks = [
            module.register_forward_pre_hook(
                lambda mod, args, key=key: capture(key, mod, args)
            )
            for key, module in model.named_modules()
            if isinstance(module, (torch.nn.ReLU, torch.nn.ReLU6))
        ]
        scores = model(data["input"])
        for hook in hooks:
            hook.remove()
        if not reference_masks:
            reference_masks = masks
        if not masks or masks.keys() != reference_masks.keys():
            raise ValueError("Inconsistent activation coverage")
        changed = {k: int((v != reference_masks[k]).sum()) for k, v in masks.items()}
        loss = cross_entropy(scores, data["labels"].long().reshape(-1))
        loss.backward()
        values = {"logits": scores, "loss": loss}
        values.update({"grad." + n: p.grad for n, p in model.named_parameters()})
        stats = {}
        for key, v in values.items():
            actual = v.detach().numpy()
            target = data[key].numpy()
            if key == "loss" and actual.size == target.size == 1:
                target = target.reshape(actual.shape)
            stats[key] = asdict(compute_error_stats(actual, target))
        if {k for k in data if k.startswith("grad.")} != set(stats) - {
            "logits",
            "loss",
        }:
            raise ValueError("Incomplete gradient set")
        failures = sum(
            s["rel_l2"] > 1e-4 for k, s in stats.items() if k.startswith("grad.")
        )
        result[f"threads{threads}_mkldnn{int(enabled)}"] = {
            "failed_gradients": failures,
            "statistics": stats,
            "activation_elements": sum(x.numel() for x in masks.values()),
            "changed_gates": changed,
        }
        if any(changed.values()):
            offline = isolate_gates(name, state, data, reference_masks, scores)
            result[f"threads{threads}_mkldnn{int(enabled)}"]["offline_only"] = offline
            print("Diagnostic only:", offline["gradient_tensors_over_1e-4"])
        print(
            name,
            threads,
            enabled,
            failures,
            stats["logits"]["max_abs"],
            stats["loss"]["max_abs"],
            sum(changed.values()),
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not torch.backends.mkldnn.is_available():
        raise RuntimeError("Need a PyTorch build with oneDNN")
    report = {"torch": torch.__version__}
    for name in ("resnet18", "mobilenetv2"):
        report[name] = measure(name, args.ref)
    args.out.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
