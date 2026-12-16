"""Separate upstream drift from first-step CPU or CUDA BatchNorm roundoff."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from torch import nn

from diagnose_activation_replay import active
from export_pytorch_ref import compute_state_dict_sha256, disable_tf32
from model_configs import build_model, load_infinitrain_state_dict


def maximum(a, b):
    if a.shape != b.shape or not a.numel():
        raise ValueError("Empty or incompatible tensors")
    delta = (a.double() - b.double()).abs().max()
    if not torch.isfinite(delta):
        raise ValueError("Non-finite trace")
    return delta.item()


def compare_bn(module, initial_var, x, observed, variance):
    """Replay the actual BN input without updating the reference model."""
    same_var = initial_var.clone()
    same = nn.functional.batch_norm(
        observed,
        torch.zeros_like(same_var),
        same_var,
        module.weight,
        module.bias,
        True,
        module.momentum,
        module.eps,
    )
    axes = (0, 2, 3)
    count = observed.numel() // observed.shape[1]
    pop = observed.double().var(axes, correction=0)
    unbiased = pop * (count / (count - 1))
    reference_pop = x.double().var(axes, correction=0)
    mom = initial_var.new_tensor(module.momentum).double()
    expected = (1 - mom) * initial_var.double() + mom * unbiased
    return same, dict(
        input_max_abs=maximum(x, observed),
        population_var_max_abs=maximum(pop, reference_pop),
        unbiased_var_max_abs=maximum(unbiased, reference_pop * (count / (count - 1))),
        running_var_max_abs=maximum(variance, module.running_var),
        same_input_running_var_max_abs=maximum(variance, same_var),
        fp64_running_var_max_abs=maximum(variance, expected),
    )


def compare_gates(trace, output, same, capped):
    original = active(trace, capped) != active(output, capped)
    replayed = active(trace, capped) != active(same, capped)
    return dict(
        output_max_abs=maximum(trace, output),
        same_input_output_max_abs=maximum(trace, same),
        flips=int(original.sum()),
        same_input_flips=int(replayed.sum()),
        persistent_flips=int((original & replayed).sum()),
    )


@torch.no_grad()
def replay_convolutions(model, x, actual, rows):
    """Measure each Conv2d with drift from preceding BN outputs removed."""
    names = {m: n for n, m in model.named_modules()}
    previous = None
    index = 0

    def capture(module, args, output):
        nonlocal previous
        previous = module, output

    def replay(module, args, output):
        nonlocal index
        name = names[module]
        if previous is None or args[0] is not previous[1]:
            raise ValueError(f"Expected Conv2d immediately before {name}")
        if index >= len(rows) or rows[index]["name"] != name:
            raise ValueError(f"Unexpected BN order at {name}")
        conv, measured = previous
        observed = actual["bn_input." + name].to(x.device)
        trace = actual["trace." + name].to(x.device)
        if trace.shape != output.shape or not torch.isfinite(trace).all():
            raise ValueError(f"Invalid BN trace at {name}")
        rows[index].update(
            conv=names[conv],
            kernel_size=conv.kernel_size,
            groups=conv.groups,
            stride=conv.stride,
            replay_conv_max_abs=maximum(measured, observed),
        )
        index += 1
        # Fused traces already include ReLU/ReLU6. Both are idempotent.
        # Let the model itself reconstruct skip connections and residual adds.
        return trace

    with ExitStack() as hooks:
        for module in names:
            if isinstance(module, nn.Conv2d):
                hooks.enter_context(module.register_forward_hook(capture))
            elif isinstance(module, nn.BatchNorm2d):
                hooks.enter_context(module.register_forward_hook(replay))
        model(x)
    if index != len(rows):
        raise ValueError("Incomplete convolution replay")


@torch.no_grad()
def diagnose(ref_dir, actual_dir):
    meta = json.loads((ref_dir / "ref_meta.json").read_text())
    actual_meta = json.loads((actual_dir / "actual_meta.json").read_text())
    device = meta["device"]
    if device not in ("cpu", "cuda") or any(
        meta[k] != actual_meta[k] for k in ("device", "model")
    ):
        raise ValueError("Expected matching CPU or CUDA models")
    disable_tf32()
    state = load_infinitrain_state_dict(ref_dir / "init_weights.bin")
    inputs = load_infinitrain_state_dict(ref_dir / "inputs.bin")
    for key, tensors in (("inputs", inputs), ("init_weights", state)):
        if compute_state_dict_sha256(tensors) != meta[key + "_sha256"]:
            raise ValueError(f"{key} hash mismatch")
    actual = load_infinitrain_state_dict(actual_dir / "actual_step0.bin")
    ref = load_infinitrain_state_dict(ref_dir / "ref_step0.bin")
    model = build_model(meta["model"]).to(device).train()
    model.load_state_dict(state)
    names = {m: n for n, m in model.named_modules()}
    rows = []
    pending = None

    def on_bn(module, args, output):
        nonlocal pending
        name = names[module]
        key = name + ".running_var"
        if not torch.equal(module.running_var.cpu(), ref["step1_bn." + key]):
            raise ValueError(f"Reference BN state not reproduced at {name}")
        same, row = compare_bn(
            module,
            state[key].to(device),
            args[0],
            actual["bn_input." + name].to(device),
            actual["step1_bn." + key].to(device),
        )
        rows.append(dict(name=name, **row))
        pending = output, same

    def on_activation(module, args, output):
        if pending is None or args[0] is not pending[0]:
            return
        row = rows[-1]
        trace = actual["trace." + row["name"]].to(device)
        capped = isinstance(module, nn.ReLU6)
        same = module.forward(pending[1])
        row.update(compare_gates(trace, output, same, capped))

    x = inputs["step_0.input"].to(device)
    with ExitStack() as hooks:
        for module in names:
            if isinstance(module, nn.BatchNorm2d):
                hooks.enter_context(module.register_forward_hook(on_bn))
            elif isinstance(module, (nn.ReLU, nn.ReLU6)):
                hooks.enter_context(module.register_forward_hook(on_activation))
        logits = model(x)
    if not rows or not torch.equal(logits.cpu(), ref["train_logits"]):
        raise ValueError("Reference forward not reproduced")
    model.load_state_dict(state)
    replay_convolutions(model, x, actual, rows)
    return dict(
        device=device,
        model=meta["model"],
        batch_size=meta["batch_size"],
        image_size=meta["image_size"],
        layers=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-dir", type=Path, required=True)
    parser.add_argument("--actual-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(diagnose(args.ref_dir, args.actual_dir), indent=2, allow_nan=False)
    )
