"""Export PyTorch reference weights, inputs, gradients, and step traces for alignment.

All binary tensor bundles are written in InfiniTrain's native CKPT state_dict format
(`Checkpoint::SaveStateDictFile` / `Checkpoint::LoadStateDictFile`) so C++ alignment
runners can load them directly with zero custom parser duplication.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from model_configs import (
    build_model,
    describe_state_dict,
    load_model_config,
    save_infinitrain_state_dict,
)


def disable_tf32() -> None:
    """Force strict FP32 math on NVIDIA Ampere/Hopper/Blackwell GPUs."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def export_model_alignment(
    model_name: str,
    device_str: str,
    batch_size: int,
    image_size: int,
    num_steps: int,
    lr: float,
    momentum: float,
    weight_decay: float,
    seed: int,
    output_dir: Path,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic PyTorch reference steps and export CKPT artifacts."""
    disable_tf32()
    torch.manual_seed(seed)
    if device_str == "cuda":
        torch.cuda.manual_seed_all(seed)
    device = torch.device(device_str)

    cfg = load_model_config(config_path)
    num_classes = int(cfg["dataset"]["num_classes"])
    in_channels = int(cfg["dataset"]["in_channels"])

    model = build_model(model_name, cfg).to(device)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export initial weights + buffers (including BN running stats)
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    save_infinitrain_state_dict(output_dir / "init_weights.bin", init_sd)

    # 2. Generate deterministic synthetic inputs for all steps
    gen = torch.Generator(device="cpu").manual_seed(seed + 1000)
    inputs_list = [
        torch.randn(
            batch_size,
            in_channels,
            image_size,
            image_size,
            generator=gen,
            dtype=torch.float32,
        )
        for _ in range(num_steps)
    ]
    targets_list = [
        torch.randint(0, num_classes, (batch_size,), generator=gen, dtype=torch.int64)
        for _ in range(num_steps)
    ]
    input_bundle: dict[str, torch.Tensor] = {}
    for step_idx in range(num_steps):
        input_bundle[f"step_{step_idx}.input"] = inputs_list[step_idx]
        input_bundle[f"step_{step_idx}.target"] = targets_list[step_idx]
    save_infinitrain_state_dict(output_dir / "inputs.bin", input_bundle)

    # 3. Eval-mode forward reference on step 0 input (with initial BN stats)
    model.eval()
    with torch.no_grad():
        eval_logits = model(inputs_list[0].to(device)).detach().cpu()

    # 4. Train-mode multi-step reference with SGD(momentum, weight_decay)
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )

    step_losses: list[float] = []
    ref_step0: dict[str, torch.Tensor] = {"eval_logits": eval_logits}

    for step_idx in range(num_steps):
        x = inputs_list[step_idx].to(device)
        y = targets_list[step_idx].to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()

        step_losses.append(float(loss.detach().cpu().item()))

        if step_idx == 0:
            ref_step0["train_logits"] = logits.detach().cpu()
            ref_step0["loss"] = loss.detach().cpu().reshape(())
            for name, param in model.named_parameters():
                if param.grad is not None:
                    ref_step0[f"grad.{name}"] = param.grad.detach().cpu().clone()

        optimizer.step()

        if step_idx == 0:
            param_names = {name for name, _ in model.named_parameters()}
            for name, tensor in model.state_dict().items():
                if name in param_names:
                    ref_step0[f"step1_param.{name}"] = tensor.detach().cpu().clone()
                elif (
                    name.endswith("running_mean")
                    or name.endswith("running_var")
                    or name.endswith("num_batches_tracked")
                ):
                    ref_step0[f"step1_bn.{name}"] = tensor.detach().cpu().clone()

    save_infinitrain_state_dict(output_dir / "ref_step0.bin", ref_step0)

    metadata: dict[str, Any] = {
        "model": model_name,
        "device": device_str,
        "batch_size": batch_size,
        "image_size": image_size,
        "num_steps": num_steps,
        "lr": lr,
        "momentum": momentum,
        "weight_decay": weight_decay,
        "seed": seed,
        "step_losses": step_losses,
        "state_dict_schema": describe_state_dict(model),
    }
    with (output_dir / "ref_meta.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return metadata


def export_operator_suite(
    device_str: str, seed: int, output_dir: Path
) -> dict[str, Any]:
    """Export standalone operator forward/backward reference cases for unit alignment."""
    disable_tf32()
    torch.manual_seed(seed)
    device = torch.device(device_str)
    output_dir.mkdir(parents=True, exist_ok=True)

    cases: list[dict[str, Any]] = [
        {
            "name": "conv2d_std_s1_p1_bias",
            "op": "conv2d",
            "x_shape": [2, 3, 16, 16],
            "out_channels": 8,
            "kernel_size": 3,
            "stride": 1,
            "padding": 1,
            "groups": 1,
            "bias": True,
        },
        {
            "name": "conv2d_s2_p1_nobias",
            "op": "conv2d",
            "x_shape": [2, 8, 16, 16],
            "out_channels": 16,
            "kernel_size": 3,
            "stride": 2,
            "padding": 1,
            "groups": 1,
            "bias": False,
        },
        {
            "name": "conv2d_pointwise_1x1",
            "op": "conv2d",
            "x_shape": [4, 16, 8, 8],
            "out_channels": 32,
            "kernel_size": 1,
            "stride": 1,
            "padding": 0,
            "groups": 1,
            "bias": True,
        },
        {
            "name": "conv2d_depthwise_3x3_s2",
            "op": "conv2d",
            "x_shape": [4, 16, 16, 16],
            "out_channels": 16,
            "kernel_size": 3,
            "stride": 2,
            "padding": 1,
            "groups": 16,
            "bias": False,
        },
        {
            "name": "conv2d_grouped_g4",
            "op": "conv2d",
            "x_shape": [2, 8, 10, 10],
            "out_channels": 12,
            "kernel_size": 3,
            "stride": 1,
            "padding": 1,
            "groups": 4,
            "bias": True,
        },
        {
            "name": "conv2d_winograd_3x3_s1_p1",
            "op": "conv2d",
            "x_shape": [4, 16, 16, 16],
            "out_channels": 16,
            "kernel_size": 3,
            "stride": 1,
            "padding": 1,
            "groups": 1,
            "bias": True,
        },
        {
            "name": "conv2d_depthwise_3x3_s1",
            "op": "conv2d",
            "x_shape": [4, 24, 16, 16],
            "out_channels": 24,
            "kernel_size": 3,
            "stride": 1,
            "padding": 1,
            "groups": 24,
            "bias": False,
        },
        {
            "name": "conv2d_vit_patch_embed_k4_s4",
            "op": "conv2d",
            "x_shape": [4, 3, 32, 32],
            "out_channels": 64,
            "kernel_size": 4,
            "stride": 4,
            "padding": 0,
            "groups": 1,
            "bias": True,
        },
        {
            "name": "batchnorm2d_train",
            "op": "batchnorm2d",
            "x_shape": [4, 8, 6, 6],
            "training": True,
            "eps": 1e-5,
            "momentum": 0.1,
        },
        {
            "name": "batchnorm2d_eval",
            "op": "batchnorm2d",
            "x_shape": [4, 8, 6, 6],
            "training": False,
            "eps": 1e-5,
            "momentum": 0.1,
        },
        {
            "name": "maxpool2d_k3_s2_p1",
            "op": "maxpool2d",
            "x_shape": [2, 4, 9, 9],
            "kernel_size": 3,
            "stride": 2,
            "padding": 1,
        },
        {
            "name": "adaptive_avg_pool2d_gap",
            "op": "adaptive_avg_pool2d",
            "x_shape": [2, 8, 7, 7],
            "output_size": [1, 1],
        },
        {"name": "relu", "op": "relu", "x_shape": [2, 4, 8, 8]},
        {"name": "relu6", "op": "relu6", "x_shape": [2, 4, 8, 8]},
    ]

    manifest: list[dict[str, Any]] = []
    for idx, spec in enumerate(cases):
        gen = torch.Generator(device="cpu").manual_seed(seed + 100 + idx)
        x = torch.randn(*spec["x_shape"], generator=gen, dtype=torch.float32) * 4.0
        x_dev = x.to(device).requires_grad_(True)
        tensors: dict[str, torch.Tensor] = {"input": x}

        op = spec["op"]
        if op == "conv2d":
            mod = nn.Conv2d(
                spec["x_shape"][1],
                spec["out_channels"],
                kernel_size=spec["kernel_size"],
                stride=spec["stride"],
                padding=spec["padding"],
                groups=spec["groups"],
                bias=spec["bias"],
            ).to(device)
            tensors["weight"] = mod.weight.detach().cpu().clone()
            if mod.bias is not None:
                tensors["bias"] = mod.bias.detach().cpu().clone()
            out = mod(x_dev)
            grad_out = torch.randn(*out.shape, generator=gen, dtype=torch.float32)
            out.backward(grad_out.to(device))
            tensors["output"] = out.detach().cpu()
            tensors["grad_output"] = grad_out
            tensors["grad_input"] = x_dev.grad.detach().cpu()
            tensors["grad_weight"] = mod.weight.grad.detach().cpu()
            if mod.bias is not None:
                tensors["grad_bias"] = mod.bias.grad.detach().cpu()
        elif op == "batchnorm2d":
            c = spec["x_shape"][1]
            mod = nn.BatchNorm2d(c, eps=spec["eps"], momentum=spec["momentum"]).to(
                device
            )
            with torch.no_grad():
                mod.weight.copy_(torch.randn(c, generator=gen))
                mod.bias.copy_(torch.randn(c, generator=gen))
                mod.running_mean.copy_(torch.randn(c, generator=gen))
                mod.running_var.copy_(torch.rand(c, generator=gen) + 0.5)
            tensors["weight"] = mod.weight.detach().cpu().clone()
            tensors["bias"] = mod.bias.detach().cpu().clone()
            tensors["running_mean_in"] = mod.running_mean.detach().cpu().clone()
            tensors["running_var_in"] = mod.running_var.detach().cpu().clone()
            mod.train(bool(spec["training"]))
            out = mod(x_dev)
            grad_out = torch.randn(*out.shape, generator=gen, dtype=torch.float32)
            out.backward(grad_out.to(device))
            tensors["output"] = out.detach().cpu()
            tensors["grad_output"] = grad_out
            tensors["grad_input"] = x_dev.grad.detach().cpu()
            tensors["grad_weight"] = mod.weight.grad.detach().cpu()
            tensors["grad_bias"] = mod.bias.grad.detach().cpu()
            tensors["running_mean_out"] = mod.running_mean.detach().cpu().clone()
            tensors["running_var_out"] = mod.running_var.detach().cpu().clone()
        elif op == "maxpool2d":
            mod = nn.MaxPool2d(
                kernel_size=spec["kernel_size"],
                stride=spec["stride"],
                padding=spec["padding"],
            )
            out = mod(x_dev)
            grad_out = torch.randn(*out.shape, generator=gen, dtype=torch.float32)
            out.backward(grad_out.to(device))
            tensors["output"] = out.detach().cpu()
            tensors["grad_output"] = grad_out
            tensors["grad_input"] = x_dev.grad.detach().cpu()
        elif op == "adaptive_avg_pool2d":
            mod = nn.AdaptiveAvgPool2d(tuple(spec["output_size"]))
            out = mod(x_dev)
            grad_out = torch.randn(*out.shape, generator=gen, dtype=torch.float32)
            out.backward(grad_out.to(device))
            tensors["output"] = out.detach().cpu()
            tensors["grad_output"] = grad_out
            tensors["grad_input"] = x_dev.grad.detach().cpu()
        elif op in ("relu", "relu6"):
            mod = nn.ReLU() if op == "relu" else nn.ReLU6()
            out = mod(x_dev)
            grad_out = torch.randn(*out.shape, generator=gen, dtype=torch.float32)
            out.backward(grad_out.to(device))
            tensors["output"] = out.detach().cpu()
            tensors["grad_output"] = grad_out
            tensors["grad_input"] = x_dev.grad.detach().cpu()
        else:
            raise ValueError(f"Unsupported op spec: {op}")

        out_file = f"op_{spec['name']}.bin"
        save_infinitrain_state_dict(output_dir / out_file, tensors)
        manifest.append({**spec, "file": out_file})

    summary = {"device": device_str, "seed": seed, "cases": manifest}
    with (output_dir / "op_suite_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export PyTorch reference weights and traces for InfiniTrain."
    )
    parser.add_argument(
        "--mode",
        choices=("model", "ops"),
        default="model",
        help="Export full model alignment bundle or standalone operator suite.",
    )
    parser.add_argument(
        "--model",
        choices=("resnet18", "mobilenetv2"),
        default="resnet18",
        help="Vision model architecture to export.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--num-steps", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("example/cifar10/weights/ref_resnet18_cpu_bs8"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "model":
        meta = export_model_alignment(
            model_name=args.model,
            device_str=args.device,
            batch_size=args.batch_size,
            image_size=args.image_size,
            num_steps=args.num_steps,
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            seed=args.seed,
            output_dir=args.output_dir,
            config_path=args.config,
        )
        print(
            f"Exported {meta['model']} ({meta['device']}, bs={meta['batch_size']}, "
            f"img={meta['image_size']}) to {args.output_dir}; "
            f"step0_loss={meta['step_losses'][0]:.6f}"
        )
    else:
        summary = export_operator_suite(args.device, args.seed, args.output_dir)
        print(
            f"Exported {len(summary['cases'])} operator reference cases "
            f"({summary['device']}) to {args.output_dir}"
        )


if __name__ == "__main__":
    main()
