"""Compare CPU training trajectories and replay local activation derivatives."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from diagnose_activation_replay import make_sgd, replay_forward, run_step
from export_pytorch_ref import compute_state_dict_sha256
from model_configs import build_model, load_infinitrain_state_dict


def check_losses(meta, actual):
    if meta["device"] != "cpu" or actual["device"] != "cpu":
        raise ValueError("Expected CPU training results")
    if meta["model"] != actual["model"]:
        raise ValueError("Model mismatch")
    for bundle in (meta, actual):
        values = bundle["step_losses"]
        if len(values) != meta["num_steps"] or not values:
            raise ValueError("Missing training steps")
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Non-finite loss")


def gradient_error(model, actual, norm):
    # The denominator is fixed to the native, same-state PyTorch gradient.
    squared = sum(
        (p.grad.double() - actual["grad." + name].double()).square().sum().item()
        for name, p in model.named_parameters()
    )
    return math.sqrt(squared) / (norm + 1e-12)


def local_control(model, state, x, y, actual, trace):
    model.load_state_dict(state)
    model.zero_grad(set_to_none=True)
    logits = model(x)
    loss = cross_entropy(logits, y)
    loss.backward()
    norm = math.sqrt(
        sum(p.grad.double().square().sum().item() for p in model.parameters())
    )
    native = gradient_error(model, actual, norm)
    model.load_state_dict(state)
    model.zero_grad(set_to_none=True)
    replay, layers = replay_forward(model, x, trace)
    if not torch.equal(logits, replay):
        raise ValueError("Replay changed forward logits")
    cross_entropy(replay, y).backward()
    return dict(
        matched_loss=loss.item(),
        matched_flips=sum(r["flips"] for r in layers),
        matched_grad_rel=native,
        replay_grad_rel=gradient_error(model, actual, norm),
    )


def first_step_control(model, state, inputs, meta, actual, trace):
    """Intervene once, then use native PyTorch for all remaining steps."""
    results = {}
    for mode in ("gate_only", "grad_only"):
        model.load_state_dict(state)
        optimizer = make_sgd(model, meta)
        losses = []
        for i in range(meta["num_steps"]):
            x = inputs[f"step_{i}.input"]
            optimizer.zero_grad(set_to_none=True)
            if i == 0 and mode == "gate_only":
                logits, _ = replay_forward(model, x, trace)
            else:
                logits = model(x)
            loss = cross_entropy(logits, inputs[f"step_{i}.target"])
            if i == 0 and loss.item() != meta["step_losses"][0]:
                raise ValueError("Intervention changed first forward loss")
            losses.append(loss.item())
            if i == 0 and mode == "grad_only":
                for name, param in model.named_parameters():
                    param.grad = actual["grad." + name]
            else:
                loss.backward()
            optimizer.step()
        results[mode] = losses
    return results


@torch.no_grad()
def update_cpu(state, buffers, actual, meta, fused):
    """Reconstruct only the optimizer state. Each gradient comes from C++."""
    for name, p in state.items():
        if "step1_bn." + name in actual:
            p.copy_(actual["step1_bn." + name])
            continue
        grad = actual["grad." + name]
        if grad.shape != p.shape or grad.dtype != p.dtype:
            raise ValueError(f"Invalid gradient: {name}")
        delta = grad.add(p, alpha=meta["weight_decay"])
        if meta["momentum"]:
            if name in buffers:
                if fused:
                    delta.add_(buffers[name], alpha=meta["momentum"])
                else:
                    delta.add_(buffers[name].mul_(meta["momentum"]))
            buffers[name] = delta
        p.add_(delta, alpha=-meta["lr"])


def diagnose(ref_dir, actual_dir, binary, fused=False):
    meta = json.loads((ref_dir / "ref_meta.json").read_text())
    rollout = json.loads((actual_dir / "actual_meta.json").read_text())
    check_losses(meta, rollout)
    state = load_infinitrain_state_dict(ref_dir / "init_weights.bin")
    inputs = load_infinitrain_state_dict(ref_dir / "inputs.bin")
    for name, bundle in (("init_weights", state), ("inputs", inputs)):
        if compute_state_dict_sha256(bundle) != meta[name + "_sha256"]:
            raise ValueError(f"{name} hash mismatch")
    reference = build_model(meta["model"]).train()
    reference.load_state_dict(state)
    optimizer = make_sgd(reference, meta)
    control = build_model(meta["model"]).train()
    buffers = {}
    rows = []
    with tempfile.TemporaryDirectory(dir=actual_dir.parent) as tmp:
        for i, expected in enumerate(meta["step_losses"]):
            x = inputs[f"step_{i}.input"]
            y = inputs[f"step_{i}.target"]
            with tempfile.TemporaryDirectory(dir=tmp) as work:
                run_step(binary, Path(work), meta, state, x, y, trace=True)
                actual = load_infinitrain_state_dict(Path(work) / "actual_step0.bin")
            loss = actual["loss"].item()
            # C++ serializes loss with nine significant digits.
            recorded = torch.tensor(rollout["step_losses"][i], dtype=torch.float32)
            if loss != recorded.item():
                raise ValueError(f"Native CPU loss not reproduced at step {i}")
            trace = {k[6:]: v for k, v in actual.items() if k.startswith("trace.")}
            local = local_control(control, state, x, y, actual, trace)
            if i:
                control.load_state_dict(reference.state_dict())
                with torch.no_grad():
                    _, layers = replay_forward(control, x, trace)
                flips = sum(r["flips"] for r in layers)
            else:
                flips = local["matched_flips"]
                interventions = first_step_control(
                    control, state, inputs, meta, actual, trace
                )
            optimizer.zero_grad(set_to_none=True)
            ref_loss = cross_entropy(reference(x), y)
            if ref_loss.item() != expected:
                raise ValueError(f"Reference loss not reproduced at step {i}")
            ref_loss.backward()
            optimizer.step()
            rows.append(
                dict(
                    step=i,
                    reference=expected,
                    rollout=loss,
                    rollout_flips=flips,
                    **local,
                )
            )
            update_cpu(state, buffers, actual, meta, fused)
    return dict(
        diagnostic_only=True,
        fused_momentum=fused,
        case={k: meta[k] for k in ("model", "seed", "batch_size", "image_size")},
        first_step_control=interventions,
        steps=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-dir", type=Path, required=True)
    parser.add_argument("--actual-dir", type=Path, required=True)
    parser.add_argument("--cifar10", type=Path, required=True)
    parser.add_argument("--fused-momentum", action="store_true", help="Legacy CPU FMA")
    args = parser.parse_args()
    result = diagnose(args.ref_dir, args.actual_dir, args.cifar10, args.fused_momentum)
    print(json.dumps(result, indent=2, allow_nan=False))
