#!/usr/bin/env python3
"""Deterministic FP32 forward + backward golden `.itbin` generator for vision operators.

Generates golden bundles for:
  1. Conv2d (groups=1, stride=1/2, padding, bias/no-bias, groups>1, depthwise groups=C_in)
  2. BatchNorm2d (train & eval modes, custom eps & momentum, running_mean/running_var updates)
  3. ReLU & ReLU6 (avoiding non-differentiable boundary kinks at 0 and 6)
  4. MaxPool2d (k2s2p0 & k3s2p1 with unique window maxima for deterministic argmax)
  5. AdaptiveAvgPool2d (1x1 global average pool & general non-divisible output sizes)
  6. Flatten (start_dim=1, end_dim=-1 on 1x1 and HxW feature maps)
  7. Residual Add (elementwise tensor addition forward + dual-input backward)

Usage (on environment with PyTorch installed, e.g., Colab / Kaggle / Linux GPU):
  python gen_op_goldens.py --out-dir ./goldens/ops --seed 2026
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Sequence, Tuple

try:
    from .tensor_io import save_itbin_bundle as _raw_save_bundle
except ImportError:
    from tensor_io import save_itbin_bundle as _raw_save_bundle  # type: ignore

# Set from --safetensors in main(); off by default so we don't write every tensor twice.
_SAVE_SAFETENSORS = False


def save_itbin_bundle(
    directory: Any, tensors: Any, *, extra_metadata: Any = None
) -> Any:
    return _raw_save_bundle(
        directory,
        tensors,
        extra_metadata=extra_metadata,
        also_save_safetensors=_SAVE_SAFETENSORS,
    )


try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore


def _configure_strict_fp32() -> None:
    """Disable TF32 so CUDA/CPU golden references adhere strictly to IEEE-754 FP32."""
    if torch is None:
        raise RuntimeError(
            "PyTorch is required to generate golden tensors. "
            "Run this script in an environment with `torch` installed (e.g., Colab/Linux)."
        )
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def _seeded_randn(
    shape: Sequence[int], gen: "torch.Generator", scale: float = 1.0
) -> "torch.Tensor":
    return torch.randn(*shape, generator=gen, dtype=torch.float32) * scale


def _avoid_kinks(
    x: "torch.Tensor", kinks: Sequence[float], margin: float = 5e-3
) -> "torch.Tensor":
    """Shift elements away from non-differentiable kinks (e.g., 0.0 for ReLU, 0.0/6.0 for ReLU6)."""
    out = x.clone()
    for k in kinks:
        mask = (out - k).abs() < margin
        out = torch.where(mask, torch.full_like(out, k + 2.0 * margin), out)
    return out


def gen_conv2d_cases(out_root: Path, base_seed: int) -> List[str]:
    configs: List[Dict[str, Any]] = [
        {
            "name": "conv2d_std_k3s1p1_nobias",
            "input_shape": [2, 3, 16, 16],
            "in_channels": 3,
            "out_channels": 8,
            "kernel_size": [3, 3],
            "stride": [1, 1],
            "padding": [1, 1],
            "dilation": [1, 1],
            "groups": 1,
            "bias": False,
        },
        {
            "name": "conv2d_std_k3s2p1_bias",
            "input_shape": [2, 8, 16, 16],
            "in_channels": 8,
            "out_channels": 16,
            "kernel_size": [3, 3],
            "stride": [2, 2],
            "padding": [1, 1],
            "dilation": [1, 1],
            "groups": 1,
            "bias": True,
        },
        {
            "name": "conv2d_pointwise_k1s1p0_nobias",
            "input_shape": [2, 16, 8, 8],
            "in_channels": 16,
            "out_channels": 32,
            "kernel_size": [1, 1],
            "stride": [1, 1],
            "padding": [0, 0],
            "dilation": [1, 1],
            "groups": 1,
            "bias": False,
        },
        {
            "name": "conv2d_grouped_g2_k3s1p1_bias",
            "input_shape": [2, 8, 8, 8],
            "in_channels": 8,
            "out_channels": 12,
            "kernel_size": [3, 3],
            "stride": [1, 1],
            "padding": [1, 1],
            "dilation": [1, 1],
            "groups": 2,
            "bias": True,
        },
        {
            "name": "conv2d_depthwise_s1p1_nobias",
            "input_shape": [2, 16, 16, 16],
            "in_channels": 16,
            "out_channels": 16,
            "kernel_size": [3, 3],
            "stride": [1, 1],
            "padding": [1, 1],
            "dilation": [1, 1],
            "groups": 16,
            "bias": False,
        },
        {
            "name": "conv2d_depthwise_s2p1_bias",
            "input_shape": [2, 16, 16, 16],
            "in_channels": 16,
            "out_channels": 16,
            "kernel_size": [3, 3],
            "stride": [2, 2],
            "padding": [1, 1],
            "dilation": [1, 1],
            "groups": 16,
            "bias": True,
        },
    ]

    names: List[str] = []
    for idx, cfg in enumerate(configs):
        gen = torch.Generator(device="cpu").manual_seed(base_seed + 100 + idx)
        x = _seeded_randn(cfg["input_shape"], gen).requires_grad_(True)
        w_shape = [
            cfg["out_channels"],
            cfg["in_channels"] // cfg["groups"],
            cfg["kernel_size"][0],
            cfg["kernel_size"][1],
        ]
        w = _seeded_randn(w_shape, gen, scale=0.25).requires_grad_(True)
        b = (
            _seeded_randn([cfg["out_channels"]], gen, scale=0.1).requires_grad_(True)
            if cfg["bias"]
            else None
        )

        y = F.conv2d(
            x,
            w,
            bias=b,
            stride=tuple(cfg["stride"]),
            padding=tuple(cfg["padding"]),
            dilation=tuple(cfg["dilation"]),
            groups=cfg["groups"],
        )
        grad_out = _seeded_randn(list(y.shape), gen, scale=0.5)
        y.backward(grad_out)

        tensors: Dict[str, Any] = {
            "input": x.detach(),
            "weight": w.detach(),
            "grad_output": grad_out.detach(),
            "output": y.detach(),
            "grad_input": x.grad.detach(),
            "grad_weight": w.grad.detach(),
        }
        if b is not None and b.grad is not None:
            tensors["bias"] = b.detach()
            tensors["grad_bias"] = b.grad.detach()

        meta = {"op": "Conv2d", **cfg, "output_shape": list(y.shape)}
        save_itbin_bundle(out_root / cfg["name"], tensors, extra_metadata=meta)
        names.append(cfg["name"])
    return names


def gen_batchnorm2d_cases(out_root: Path, base_seed: int) -> List[str]:
    """Generate BatchNorm2d train & eval goldens.

    Note on PyTorch BatchNorm2d running_var semantics:
      - Forward normalization uses biased variance: var_biased = mean((x - mean)^2)
      - Running stats update uses UNBIASED variance:
          running_mean_out = (1 - momentum) * running_mean_in + momentum * batch_mean
          running_var_out  = (1 - momentum) * running_var_in  + momentum * var_unbiased
        where var_unbiased = var_biased * (M / (M - 1)), M = N * H * W.
    """
    configs: List[Dict[str, Any]] = [
        {
            "name": "bn2d_train_default",
            "input_shape": [4, 8, 8, 8],
            "num_features": 8,
            "eps": 1e-5,
            "momentum": 0.1,
            "training": True,
        },
        {
            "name": "bn2d_train_small_spatial_custom_eps_mom",
            "input_shape": [
                2,
                16,
                4,
                4,
            ],  # M = 32 exposes biased vs unbiased running_var (~3.2% diff)
            "num_features": 16,
            "eps": 1e-3,
            "momentum": 0.2,
            "training": True,
        },
        {
            "name": "bn2d_eval_mode",
            "input_shape": [2, 8, 8, 8],
            "num_features": 8,
            "eps": 1e-5,
            "momentum": 0.1,
            "training": False,
        },
    ]

    names: List[str] = []
    for idx, cfg in enumerate(configs):
        gen = torch.Generator(device="cpu").manual_seed(base_seed + 200 + idx)
        c = cfg["num_features"]
        x = (_seeded_randn(cfg["input_shape"], gen, scale=1.5) + 0.4).requires_grad_(
            True
        )
        weight = (_seeded_randn([c], gen, scale=0.3) + 1.0).requires_grad_(True)
        bias = _seeded_randn([c], gen, scale=0.2).requires_grad_(True)
        running_mean_in = _seeded_randn([c], gen, scale=0.5)
        running_var_in = torch.abs(_seeded_randn([c], gen, scale=0.4)) + 0.5

        rm_work = running_mean_in.clone()
        rv_work = running_var_in.clone()

        y = F.batch_norm(
            x,
            rm_work,
            rv_work,
            weight=weight,
            bias=bias,
            training=cfg["training"],
            momentum=cfg["momentum"],
            eps=cfg["eps"],
        )
        grad_out = _seeded_randn(list(y.shape), gen, scale=0.5)
        y.backward(grad_out)

        tensors = {
            "input": x.detach(),
            "weight": weight.detach(),
            "bias": bias.detach(),
            "running_mean_in": running_mean_in,
            "running_var_in": running_var_in,
            "grad_output": grad_out.detach(),
            "output": y.detach(),
            "running_mean_out": rm_work.detach(),
            "running_var_out": rv_work.detach(),
            "grad_input": x.grad.detach(),
            "grad_weight": weight.grad.detach(),
            "grad_bias": bias.grad.detach(),
        }
        meta = {"op": "BatchNorm2d", **cfg, "output_shape": list(y.shape)}
        save_itbin_bundle(out_root / cfg["name"], tensors, extra_metadata=meta)
        names.append(cfg["name"])
    return names


def gen_activation_pool_flatten_add_cases(out_root: Path, base_seed: int) -> List[str]:
    names: List[str] = []

    # 1. ReLU
    gen = torch.Generator(device="cpu").manual_seed(base_seed + 300)
    x_relu = _avoid_kinks(
        _seeded_randn([2, 4, 8, 8], gen, scale=3.0), [0.0]
    ).requires_grad_(True)
    y_relu = F.relu(x_relu)
    go_relu = _seeded_randn(list(y_relu.shape), gen)
    y_relu.backward(go_relu)
    save_itbin_bundle(
        out_root / "relu_nchw",
        {
            "input": x_relu.detach(),
            "grad_output": go_relu.detach(),
            "output": y_relu.detach(),
            "grad_input": x_relu.grad.detach(),
        },
        extra_metadata={
            "op": "ReLU",
            "input_shape": [2, 4, 8, 8],
            "output_shape": [2, 4, 8, 8],
        },
    )
    names.append("relu_nchw")

    # 2. ReLU6
    gen = torch.Generator(device="cpu").manual_seed(base_seed + 301)
    raw_r6 = (
        _seeded_randn([2, 4, 8, 8], gen, scale=4.5) + 3.0
    )  # spans roughly [-6, +12]
    x_r6 = _avoid_kinks(raw_r6, [0.0, 6.0]).requires_grad_(True)
    y_r6 = F.relu6(x_r6)
    go_r6 = _seeded_randn(list(y_r6.shape), gen)
    y_r6.backward(go_r6)
    save_itbin_bundle(
        out_root / "relu6_nchw",
        {
            "input": x_r6.detach(),
            "grad_output": go_r6.detach(),
            "output": y_r6.detach(),
            "grad_input": x_r6.grad.detach(),
        },
        extra_metadata={
            "op": "ReLU6",
            "input_shape": [2, 4, 8, 8],
            "output_shape": [2, 4, 8, 8],
        },
    )
    names.append("relu6_nchw")

    # 3. MaxPool2d (unique permuted values + small jitter guarantee deterministic argmax)
    pool_cfgs = [
        ("maxpool2d_k2s2p0", [2, 4, 8, 8], 2, 2, 0),
        ("maxpool2d_k3s2p1", [2, 4, 8, 8], 3, 2, 1),
    ]
    for idx, (cname, shape, k, s, p) in enumerate(pool_cfgs):
        gen = torch.Generator(device="cpu").manual_seed(base_seed + 310 + idx)
        numel = shape[0] * shape[1] * shape[2] * shape[3]
        perm = torch.randperm(numel, generator=gen, dtype=torch.int64).to(torch.float32)
        x_mp = (
            ((perm - numel * 0.5) / float(numel) * 4.0)
            .reshape(*shape)
            .requires_grad_(True)
        )
        y_mp = F.max_pool2d(x_mp, kernel_size=k, stride=s, padding=p)
        go_mp = _seeded_randn(list(y_mp.shape), gen)
        y_mp.backward(go_mp)
        save_itbin_bundle(
            out_root / cname,
            {
                "input": x_mp.detach(),
                "grad_output": go_mp.detach(),
                "output": y_mp.detach(),
                "grad_input": x_mp.grad.detach(),
            },
            extra_metadata={
                "op": "MaxPool2d",
                "input_shape": shape,
                "kernel_size": [k, k],
                "stride": [s, s],
                "padding": [p, p],
                "output_shape": list(y_mp.shape),
            },
        )
        names.append(cname)

    # 4. AdaptiveAvgPool2d (1x1 global average pool + general non-divisible sizes)
    aap_cfgs: List[Tuple[str, List[int], Tuple[int, int]]] = [
        ("adaptive_avgpool2d_1x1", [2, 8, 4, 4], (1, 1)),
        ("adaptive_avgpool2d_general_2x2", [2, 4, 7, 7], (2, 2)),
        ("adaptive_avgpool2d_general_3x4", [2, 4, 8, 10], (3, 4)),
    ]
    for idx, (cname, shape, out_sz) in enumerate(aap_cfgs):
        gen = torch.Generator(device="cpu").manual_seed(base_seed + 320 + idx)
        x_ap = _seeded_randn(shape, gen).requires_grad_(True)
        y_ap = F.adaptive_avg_pool2d(x_ap, output_size=out_sz)
        go_ap = _seeded_randn(list(y_ap.shape), gen)
        y_ap.backward(go_ap)
        save_itbin_bundle(
            out_root / cname,
            {
                "input": x_ap.detach(),
                "grad_output": go_ap.detach(),
                "output": y_ap.detach(),
                "grad_input": x_ap.grad.detach(),
            },
            extra_metadata={
                "op": "AdaptiveAvgPool2d",
                "input_shape": shape,
                "output_size": list(out_sz),
                "output_shape": list(y_ap.shape),
            },
        )
        names.append(cname)

    # 5. Flatten (start_dim=1, end_dim=-1)
    flat_cfgs = [
        ("flatten_1x1", [4, 16, 1, 1], 1, -1),
        ("flatten_nchw", [2, 4, 3, 3], 1, -1),
    ]
    for idx, (cname, shape, start_dim, end_dim) in enumerate(flat_cfgs):
        gen = torch.Generator(device="cpu").manual_seed(base_seed + 330 + idx)
        x_fl = _seeded_randn(shape, gen).requires_grad_(True)
        y_fl = torch.flatten(x_fl, start_dim=start_dim, end_dim=end_dim)
        go_fl = _seeded_randn(list(y_fl.shape), gen)
        y_fl.backward(go_fl)
        save_itbin_bundle(
            out_root / cname,
            {
                "input": x_fl.detach(),
                "grad_output": go_fl.detach(),
                "output": y_fl.detach(),
                "grad_input": x_fl.grad.detach(),
            },
            extra_metadata={
                "op": "Flatten",
                "input_shape": shape,
                "start_dim": start_dim,
                "end_dim": end_dim,
                "output_shape": list(y_fl.shape),
            },
        )
        names.append(cname)

    # 6. Residual Add (two distinct inputs + shared residual branch test)
    gen = torch.Generator(device="cpu").manual_seed(base_seed + 340)
    a = _seeded_randn([2, 8, 8, 8], gen).requires_grad_(True)
    b = _seeded_randn([2, 8, 8, 8], gen).requires_grad_(True)
    y_add = a + b
    go_add = _seeded_randn(list(y_add.shape), gen)
    y_add.backward(go_add)
    save_itbin_bundle(
        out_root / "add_residual_nchw",
        {
            "input_a": a.detach(),
            "input_b": b.detach(),
            "grad_output": go_add.detach(),
            "output": y_add.detach(),
            "grad_input_a": a.grad.detach(),
            "grad_input_b": b.grad.detach(),
        },
        extra_metadata={
            "op": "Add",
            "input_shape": [2, 8, 8, 8],
            "output_shape": [2, 8, 8, 8],
        },
    )
    names.append("add_residual_nchw")

    return names


def generate_all_op_goldens(out_dir: Path, seed: int = 2026) -> List[str]:
    _configure_strict_fp32()
    out_dir.mkdir(parents=True, exist_ok=True)
    all_cases: List[str] = []
    all_cases.extend(gen_conv2d_cases(out_dir, seed))
    all_cases.extend(gen_batchnorm2d_cases(out_dir, seed))
    all_cases.extend(gen_activation_pool_flatten_add_cases(out_dir, seed))

    index_path = out_dir / "cases_index.json"
    index_path.write_text(
        json.dumps(
            {"seed": seed, "num_cases": len(all_cases), "cases": all_cases}, indent=2
        ),
        encoding="utf-8",
    )
    return all_cases


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate FP32 operator forward+backward golden .itbin files."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "example/cifar10/weights/goldens_ops",
        help="Output root (default: example/cifar10/weights/goldens_ops, "
        "one of the paths cifar10 --mode=align auto-detects).",
    )
    parser.add_argument(
        "--seed", type=int, default=2026, help="Deterministic RNG seed."
    )
    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="Print operator test case names without running.",
    )
    parser.add_argument(
        "--safetensors",
        action="store_true",
        help="Also write bundle.safetensors per case (doubles disk use).",
    )
    args = parser.parse_args(argv)
    global _SAVE_SAFETENSORS
    _SAVE_SAFETENSORS = bool(args.safetensors)

    if args.list_cases:
        expected = [
            "conv2d_std_k3s1p1_nobias",
            "conv2d_std_k3s2p1_bias",
            "conv2d_pointwise_k1s1p0_nobias",
            "conv2d_grouped_g2_k3s1p1_bias",
            "conv2d_depthwise_s1p1_nobias",
            "conv2d_depthwise_s2p1_bias",
            "bn2d_train_default",
            "bn2d_train_small_spatial_custom_eps_mom",
            "bn2d_eval_mode",
            "relu_nchw",
            "relu6_nchw",
            "maxpool2d_k2s2p0",
            "maxpool2d_k3s2p1",
            "adaptive_avgpool2d_1x1",
            "adaptive_avgpool2d_general_2x2",
            "adaptive_avgpool2d_general_3x4",
            "flatten_1x1",
            "flatten_nchw",
            "add_residual_nchw",
        ]
        for name in expected:
            print(name)
        return 0

    if torch is None:
        print(
            "[SKIP] PyTorch is not installed in the current Python environment; "
            "run `gen_op_goldens.py` on Colab/Linux GPU to materialize .itbin files.",
            file=sys.stderr,
        )
        return 2

    cases = generate_all_op_goldens(args.out_dir, seed=args.seed)
    print(
        f"[OK] Generated {len(cases)} deterministic FP32 operator golden bundles in {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
