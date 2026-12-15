"""Counterfactual first-step gradient analysis. Never used for acceptance."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from torch import nn

from export_pytorch_ref import compute_state_dict_sha256, disable_tf32
from model_configs import (
    build_model,
    load_infinitrain_state_dict,
    load_model_config,
    save_infinitrain_state_dict,
)


def active(output: torch.Tensor, capped: bool) -> torch.Tensor:
    mask = output > 0
    return mask & (output < 6) if capped else mask


def replay_activation(x, output, actual, capped):
    """Keep the original forward value, replacing only its local derivative."""
    if actual.shape != output.shape or actual.dtype != output.dtype:
        raise ValueError("Activation shape or dtype mismatch")
    if not torch.isfinite(actual).all() or not torch.isfinite(output).all():
        raise ValueError("Non-finite activation")
    if (actual < 0).any() or (capped and (actual > 6).any()):
        raise ValueError("Expected post-activation values")
    mask = active(actual, capped)
    flips = mask != active(output.detach().cpu(), capped)
    value = output.detach() + (x - x.detach()) * mask.to(x.device)
    return value, int(flips.sum())


def replay_forward(model, x, trace):
    """Match fused activations by their BN producer, residual ReLUs by name."""
    rows = []
    handles = []
    names = {m: name for name, m in model.named_modules()}
    last_bn = None
    seen = set()

    def capture_bn(module, inputs, output):
        nonlocal last_bn
        last_bn = (output, names[module])

    def intervene(module, inputs, output):
        name = names[module]
        if last_bn is not None and inputs[0] is last_bn[0]:
            name = last_bn[1]
        if name in seen or name not in trace:
            raise ValueError(f"Missing or repeated activation: {name}")
        seen.add(name)
        value, flips = replay_activation(
            inputs[0], output, trace[name], isinstance(module, nn.ReLU6)
        )
        rows.append(dict(name=name, elements=output.numel(), flips=flips))
        return value

    try:
        for module in names:
            if isinstance(module, nn.BatchNorm2d):
                handles.append(module.register_forward_hook(capture_bn))
            elif isinstance(module, (nn.ReLU, nn.ReLU6)):
                handles.append(module.register_forward_hook(intervene))
        logits = model(x)
        if not rows:
            raise ValueError("No activations observed")
        return logits, rows
    finally:
        for handle in handles:
            handle.remove()


def make_sgd(model, meta):
    return torch.optim.SGD(
        model.parameters(),
        lr=meta["lr"],
        momentum=meta["momentum"],
        weight_decay=meta["weight_decay"],
    )


def loss_comparison(step, expected, rollout, repeated, matched):
    return dict(
        step=step,
        reference=expected,
        rollout=rollout,
        repeated_reference=repeated,
        matched=matched,
        rollout_rel=abs(rollout - expected) / (abs(expected) + 1e-12),
        repeat_rel=abs(repeated - expected) / (abs(expected) + 1e-12),
        matched_rel=abs(matched - repeated) / (abs(repeated) + 1e-12),
    )


def run_step(binary, work, meta, state, x, y, *, trace=False):
    save_infinitrain_state_dict(work / "init_weights.bin", state)
    save_infinitrain_state_dict(
        work / "inputs.bin", {"step_0.input": x, "step_0.target": y}
    )
    command = [
        str(binary.resolve()),
        "--mode=align",
        f"--model={meta['model']}",
        f"--device={meta['device']}",
        f"--align_ref_dir={work}",
        f"--align_out_dir={work}",
        "--align_steps=1",
    ]
    if trace:
        command.append("--trace_activations")
    subprocess.run(command, check=True, stdout=sys.stderr)
    (loss,) = json.loads((work / "actual_meta.json").read_text())["step_losses"]
    return loss


def isolate_losses(binary, directory, meta, actual_meta, state, inputs, record_drift):
    """Compare independent rollouts with per-step matched training states."""
    device = meta["device"]
    model = build_model(meta["model"]).to(device).train()
    model.load_state_dict(state)
    optimizer = make_sgd(model, meta)
    rows = []
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        for i, (expected, rollout) in enumerate(
            zip(meta["step_losses"], actual_meta["step_losses"], strict=True)
        ):
            work = Path(tmp) / str(i)
            x = inputs[f"step_{i}.input"]
            y = inputs[f"step_{i}.target"]
            matched = run_step(binary, work, meta, model.state_dict(), x, y)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x.to(device)), y.to(device))
            repeated = loss.item()
            if repeated != expected and (not record_drift or i == 0):
                raise ValueError(f"Reference loss not reproduced at step {i}")
            loss.backward()
            optimizer.step()
            rows.append(loss_comparison(i, expected, rollout, repeated, matched))
    return rows


def diagnose(
    ref_dir: Path,
    actual_dir: Path,
    *,
    fp64: bool = False,
    cifar10: Path | None = None,
    record_drift: bool = False,
) -> dict:
    disable_tf32()
    meta = json.loads((ref_dir / "ref_meta.json").read_text())
    actual_meta = json.loads((actual_dir / "actual_meta.json").read_text())
    if any(meta[k] != actual_meta[k] for k in ("model", "device")):
        raise ValueError("Model or device mismatch")
    device = meta["device"]
    cfg = load_model_config()
    threshold = cfg["alignment_thresholds"]["param_grad"][device]["rel_l2"]
    inputs = load_infinitrain_state_dict(ref_dir / "inputs.bin")
    state = load_infinitrain_state_dict(ref_dir / "init_weights.bin")
    for key, tensors in (("inputs", inputs), ("init_weights", state)):
        if compute_state_dict_sha256(tensors) != meta[key + "_sha256"]:
            raise ValueError(f"{key} hash mismatch")
    ref = load_infinitrain_state_dict(ref_dir / "ref_step0.bin")
    actual = load_infinitrain_state_dict(actual_dir / "actual_step0.bin")
    trace = {k[6:]: v for k, v in actual.items() if k.startswith("trace.")}
    if not trace:
        raise ValueError("Rerun align with --trace_activations")

    model = build_model(meta["model"], cfg).to(device).train()
    x = inputs["step_0.input"].to(device)
    y = inputs["step_0.target"].to(device)
    # Recompute the native gradient to measure backend repeatability too.
    for replay in (False, True):
        model.load_state_dict(state)
        model.zero_grad(set_to_none=True)
        if replay:
            logits, layers = replay_forward(model, x, trace)
        else:
            logits = model(x)
        if not torch.equal(logits.detach().cpu(), ref["train_logits"]):
            raise ValueError("Reference forward not reproduced exactly")
        nn.functional.cross_entropy(logits, y).backward()
        if not replay:
            native = {n: p.grad.detach().cpu() for n, p in model.named_parameters()}

    gradients = []
    replay_grads = {}
    for name, param in model.named_parameters():
        key = "grad." + name
        base = ref[key].double()
        measured = actual[key].double()
        if base.shape != param.shape or measured.shape != param.shape:
            raise ValueError(f"Gradient shape mismatch: {name}")
        denom = base.norm().item() + 1e-12
        predicted = param.grad.detach().cpu()
        if fp64:
            replay_grads[name] = predicted
        gradients.append(
            dict(
                name=name,
                ref_norm=base.norm().item(),
                actual_norm=measured.norm().item(),
                native_repeat=(native[name].double() - base).norm().item() / denom,
                original=(measured - base).norm().item() / denom,
                residual=(measured - predicted.double()).norm().item() / denom,
            )
        )
    # Test SGD separately using the measured gradients, without taking
    # gradients or updated weights from the reference as optimizer inputs.
    model.load_state_dict(state)
    for name, param in model.named_parameters():
        param.grad = actual["grad." + name].to(device)
    make_sgd(model, meta).step()
    for row in gradients:
        name = row["name"]
        updated = actual["step1_param." + name]
        control = model.get_parameter(name).detach().cpu()
        if control.shape != updated.shape:
            raise ValueError(f"Parameter shape mismatch: {name}")
        row["matched_sgd_max_abs"] = (control - updated).abs().max().item()
    if fp64:
        model.zero_grad(set_to_none=True)
        model.double().load_state_dict(state)
        nn.functional.cross_entropy(model(x.double()), y).backward()
        for row in gradients:
            row["fp64_norm"] = model.get_parameter(row["name"]).grad.norm().item()
        model.zero_grad(set_to_none=True)
        model.load_state_dict(state)
        logits64, _ = replay_forward(
            model, x.double(), {k: v.double() for k, v in trace.items()}
        )
        nn.functional.cross_entropy(logits64, y).backward()
        for row in gradients:
            name = row["name"]
            control = model.get_parameter(name).grad.detach().cpu()
            denom = row["ref_norm"] + 1e-12
            row["replay_fp32_vs_fp64"] = (
                replay_grads[name].double() - control
            ).norm().item() / denom
            row["actual_vs_replay_fp64"] = (
                actual["grad." + name].double() - control
            ).norm().item() / denom
    result = {
        "diagnostic_only": True,
        "case": {
            k: meta[k]
            for k in (
                "model",
                "device",
                "batch_size",
                "image_size",
                "seed",
                "inputs_sha256",
                "init_weights_sha256",
            )
        },
        "torch_version": torch.__version__,
        "threshold": threshold,
        "elements": sum(row["elements"] for row in layers),
        "flips": sum(row["flips"] for row in layers),
        "gradient_count": len(gradients),
        "within_threshold": {
            key: sum(g[key] <= threshold for g in gradients)
            for key in ("native_repeat", "original", "residual")
        },
        "layers": layers,
        "gradients": gradients,
    }
    if cifar10 is not None:
        result["loss_control"] = isolate_losses(
            cifar10, actual_dir.parent, meta, actual_meta, state, inputs, record_drift
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-dir", type=Path, required=True)
    parser.add_argument("--actual-dir", type=Path, required=True)
    parser.add_argument("--fp64", action="store_true", help="Add FP64 gradient norms")
    parser.add_argument("--cifar10", type=Path, help="Also isolate loss at each step")
    parser.add_argument(
        "--record-reference-drift",
        action="store_true",
        help="Report PyTorch repeat drift after step zero in the loss control",
    )
    args = parser.parse_args()
    if args.record_reference_drift and not args.cifar10:
        parser.error("--record-reference-drift requires --cifar10")
    metadata = json.loads((args.ref_dir / "ref_meta.json").read_text())
    if metadata.get("deterministic_algorithms"):
        torch.use_deterministic_algorithms(True)
    result = diagnose(
        args.ref_dir,
        args.actual_dir,
        fp64=args.fp64,
        cifar10=args.cifar10,
        record_drift=args.record_reference_drift,
    )
    print(json.dumps(result, indent=2, allow_nan=False))
