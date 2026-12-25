#!/usr/bin/env python3
"""Deterministic 1-step, 10-step & coverage-matrix golden generator (`ResNet18CIFAR` & `MobileNetV2CIFAR`).

Generates `.itbin` + `.safetensors` golden bundles compatible with `verify_alignment.py`
(per Feishu Wiki Section 四.5 & 六, store generated files under `example/cifar10/weights/` and gitignore):
  - `<out_dir>/<model>/init/`    : initial `param.<name>` and `buffer.<name>` (`running_mean`/`running_var`)
  - `<out_dir>/<model>/step1/`   : `input`, `labels`, `logits`, `loss`, `grad.<name>`, updated `param.<name>`,
                                   updated `buffer.<name>` after 1 step of `SGD(lr=0.1, momentum=0.9, weight_decay=5e-4)`
  - `<out_dir>/<model>/steps10/` : 10-step inputs/labels, `loss_curve`, `lr_curve`, `step_XX.loss`,
                                   plus final `logits`, `loss`, `grad.<name>`, `param.<name>`, `buffer.<name>`
                                   under `SGD(lr=0.05, momentum=0.9, weight_decay=5e-4)` + `CosineAnnealingLR`
  - `<out_dir>/<model>/ddp_ref/` : 2-shard local-BN AllReduce gradient reference (`max_abs <= 1e-5` check)
  - `<out_dir>/<model>/matrix_*` : (when `--coverage-matrix` is set) covers batch sizes `{1, 8, 128}`,
                                   input resolutions `{32, 64}`, and BatchNorm modes `{train, eval}`!

Exact PyTorch Optimizer & Scheduler Equations
=============================================
1. `torch.optim.SGD(params, lr=0.1, momentum=0.9, dampening=0.0, weight_decay=5e-4, nesterov=False)`:
     g_tilde_t   = grad_t + weight_decay * param_t
     buf_t       = g_tilde_0                         (for t == 0)
     buf_t       = momentum * buf_{t-1} + g_tilde_t  (for t >= 1, dampening == 0)
     param_{t+1} = param_t - lr_t * buf_t
   NOTE: `BatchNorm2d` `running_mean` and `running_var` are registered buffers (NOT parameters),
         so Optimizer NEVER decays or updates them; they update ONLY during `BatchNorm2d` forward in `train()` mode.

2. `torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max, eta_min=0.0)`:
     lr_t = eta_min + 0.5 * (base_lr - eta_min) * (1 + cos(pi * t / T_max))
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

try:
    from .models_ref import build_model
    from .tensor_io import save_itbin_bundle as _raw_save_bundle
except ImportError:
    from models_ref import build_model  # type: ignore
    from tensor_io import save_itbin_bundle as _raw_save_bundle  # type: ignore

# Set from --safetensors in main(); off by default (ResNet-18 bundles are ~90 MB each).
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
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore


def _configure_strict_fp32() -> None:
    if torch is None:
        raise RuntimeError(
            "PyTorch is required to generate model golden trajectories. "
            "Run `gen_model_goldens.py` on Colab/Linux where `torch` is installed."
        )
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def _extract_params_and_bn_buffers(
    model: "nn.Module", prefix_param: str = "param.", prefix_buf: str = "buffer."
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, p in model.named_parameters():
        out[f"{prefix_param}{name}"] = p.detach().cpu().clone()
    for name, b in model.named_buffers():
        if name.endswith("num_batches_tracked"):
            continue
        out[f"{prefix_buf}{name}"] = b.detach().cpu().clone()
    return out


def _run_single_step_bundle(
    base_model: "nn.Module",
    bx: "torch.Tensor",
    by: "torch.Tensor",
    *,
    train_mode: bool,
    lr: float,
    momentum: float,
    weight_decay: float,
) -> Dict[str, Any]:
    criterion = nn.CrossEntropyLoss(reduction="mean")
    m = copy.deepcopy(base_model)
    m.train(train_mode)
    opt = torch.optim.SGD(
        m.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )
    opt.zero_grad(set_to_none=True)
    logits = m(bx)
    loss = criterion(logits, by)
    loss.backward()

    bundle: Dict[str, Any] = {
        "input": bx,
        "labels": by,
        "logits": logits.detach().clone(),
        "loss": loss.detach().clone(),
    }
    for name, p in m.named_parameters():
        if p.grad is not None:
            bundle[f"grad.{name}"] = p.grad.detach().clone()

    opt.step()
    bundle.update(_extract_params_and_bn_buffers(m))
    return bundle


def generate_for_model(
    model_name: str,
    out_root: Path,
    *,
    seed: int = 2026,
    batch_size: int = 8,
    resolution: int = 32,
    num_steps: int = 10,
    lr: float = 0.1,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    t_max: int = 20,
    eta_min: float = 0.0,
    scheduler_step_every_batch: bool = True,
    coverage_matrix: bool = False,
    model_kwargs: Dict[str, Any] | None = None,
    multi_step_lr: float | None = 0.05,
    multi_step_batch_size: int | None = 32,
    multi_step_data: str = "fixed",
    device: str = "cpu",
) -> None:
    """Generate `init/`, `step1/`, `steps10/`, `ddp_ref/`, and optional coverage-matrix bundles."""
    _configure_strict_fp32()
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed + 17)

    base_model = build_model(model_name, num_classes=10, **(model_kwargs or {}))
    # Keep CPU initialization and RNG streams identical across reference devices.
    base_model.to(device)
    base_model.train()
    model_dir = out_root / model_name

    # 1. Save deterministic initial parameters & BN buffers
    init_tensors = _extract_params_and_bn_buffers(base_model)
    common_meta = {
        "model": model_name,
        "reference_device": device,
        "torch_version": str(torch.__version__),
        "seed": seed,
        "batch_size": batch_size,
        "resolution": resolution,
        "lr": lr,
        "momentum": momentum,
        "weight_decay": weight_decay,
        "cosine_t_max": t_max,
        "cosine_eta_min": eta_min,
        "scheduler_step_every_batch": scheduler_step_every_batch,
        "model_kwargs": dict(model_kwargs or {}),
    }
    save_itbin_bundle(
        model_dir / "init",
        init_tensors,
        extra_metadata={**common_meta, "stage": "init"},
    )

    # Pre-generate `num_steps` deterministic CIFAR-10 normalized input batches & class labels
    batches_x: List["torch.Tensor"] = []
    batches_y: List["torch.Tensor"] = []
    for _ in range(num_steps):
        bx = torch.randn(
            batch_size, 3, resolution, resolution, generator=gen, dtype=torch.float32
        )
        by = torch.randint(0, 10, (batch_size,), generator=gen, dtype=torch.int64)
        batches_x.append(bx.to(device))
        batches_y.append(by.to(device))

    criterion = nn.CrossEntropyLoss(reduction="mean")

    # 2. 1-Step Golden Bundle (`step1/`)
    step1_tensors = _run_single_step_bundle(
        base_model,
        batches_x[0],
        batches_y[0],
        train_mode=True,
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    save_itbin_bundle(
        model_dir / "step1",
        step1_tensors,
        extra_metadata={**common_meta, "stage": "step1"},
    )

    # 3. Multi-Step (`steps10/`) Golden Trajectory with SGD + CosineAnnealingLR.
    # The default overfits ONE fixed batch of 32 at lr=0.05, so the loss curve is smooth and goes down
    # (ResNet-18 2.45 -> 0.013, monotone). The old setup, 10 different random-label batches of 8 at
    # lr=0.1, was chaotic (ResNet-18 loss 2.5 -> 41 -> 14): it amplified legitimate FP32 kernel-order
    # noise past the 1e-2 per-step gate and made the "trend" check vacuous.
    # step1/, ddp_ref/ and matrix_* still use the official lr=0.1 and are unaffected.
    # Readers MUST take lr/batch from THIS bundle's metadata, not init/.
    ms_lr = lr if multi_step_lr is None else multi_step_lr
    ms_bs = batch_size if multi_step_batch_size is None else multi_step_batch_size
    ms_gen = torch.Generator(device="cpu").manual_seed(seed + 2043)
    ms_x: List["torch.Tensor"] = []
    ms_y: List["torch.Tensor"] = []
    for k in range(num_steps):
        if multi_step_data == "random" or k == 0:
            ms_x.append(
                torch.randn(
                    ms_bs,
                    3,
                    resolution,
                    resolution,
                    generator=ms_gen,
                    dtype=torch.float32,
                )
            )
            ms_y.append(
                torch.randint(0, 10, (ms_bs,), generator=ms_gen, dtype=torch.int64)
            )
        else:
            ms_x.append(ms_x[0])
            ms_y.append(ms_y[0])

    mn = copy.deepcopy(base_model)
    mn.train()
    opt_n = torch.optim.SGD(
        mn.parameters(), lr=ms_lr, momentum=momentum, weight_decay=weight_decay
    )
    sched_n = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_n, T_max=t_max, eta_min=eta_min
    )

    steps_tensors: Dict[str, Any] = {}
    loss_list: List[float] = []
    lr_list: List[float] = []
    last_logits = None
    last_loss = None

    for step_idx in range(num_steps):
        cur_lr = float(opt_n.param_groups[0]["lr"])
        lr_list.append(cur_lr)
        opt_n.zero_grad(set_to_none=True)
        bx = ms_x[step_idx].to(device)
        by = ms_y[step_idx].to(device)
        logits_k = mn(bx)
        loss_k = criterion(logits_k, by)
        loss_k.backward()

        steps_tensors[f"step_{step_idx:02d}.input"] = bx
        steps_tensors[f"step_{step_idx:02d}.labels"] = by
        steps_tensors[f"step_{step_idx:02d}.loss"] = loss_k.detach().clone()
        loss_list.append(float(loss_k.detach().item()))
        last_logits = logits_k.detach().clone()
        last_loss = loss_k.detach().clone()

        if step_idx == num_steps - 1:
            for name, p in mn.named_parameters():
                if p.grad is not None:
                    steps_tensors[f"grad.{name}"] = p.grad.detach().clone()

        opt_n.step()
        if scheduler_step_every_batch:
            sched_n.step()

    steps_tensors["loss_curve"] = torch.tensor(loss_list, dtype=torch.float32)
    steps_tensors["lr_curve"] = torch.tensor(lr_list, dtype=torch.float32)
    if last_logits is not None and last_loss is not None:
        steps_tensors["logits"] = last_logits
        steps_tensors["loss"] = last_loss
    steps_tensors.update(_extract_params_and_bn_buffers(mn))
    save_itbin_bundle(
        model_dir / f"steps{num_steps}",
        steps_tensors,
        extra_metadata={
            **common_meta,
            "stage": f"steps{num_steps}",
            "num_steps": num_steps,
            "lr": ms_lr,
            "batch_size": ms_bs,
            "multi_step_data": multi_step_data,
        },
    )

    # 4. 2-GPU DDP AllReduce Equivalence Reference (`ddp_ref/`)
    if batch_size >= 2 and batch_size % 2 == 0:
        half = batch_size // 2
        m_r0 = copy.deepcopy(base_model)
        m_r1 = copy.deepcopy(base_model)
        m_r0.train()
        m_r1.train()
        loss_r0 = criterion(m_r0(batches_x[0][:half]), batches_y[0][:half])
        loss_r1 = criterion(m_r1(batches_x[0][half:]), batches_y[0][half:])
        loss_r0.backward()
        loss_r1.backward()

        ddp_tensors: Dict[str, Any] = {
            "full_input": batches_x[0],
            "full_labels": batches_y[0],
            "rank0_input": batches_x[0][:half],
            "rank0_labels": batches_y[0][:half],
            "rank1_input": batches_x[0][half:],
            "rank1_labels": batches_y[0][half:],
            "avg_loss": ((loss_r0.detach() + loss_r1.detach()) * 0.5).clone(),
        }
        for (n0, p0), (_n1, p1) in zip(
            m_r0.named_parameters(), m_r1.named_parameters()
        ):
            if p0.grad is not None and p1.grad is not None:
                ddp_tensors[f"grad.{n0}"] = (
                    (p0.grad.detach() + p1.grad.detach()) * 0.5
                ).clone()
        save_itbin_bundle(
            model_dir / "ddp_ref",
            ddp_tensors,
            extra_metadata={
                **common_meta,
                "stage": "ddp_2gpu_local_bn_allreduce_ref",
                "per_rank_batch": half,
            },
        )

    # 5. Official Coverage Matrix (`Feishu Section 四.5`: bs={1,8,128}, res={32,64}, mode={train,eval})
    if coverage_matrix:
        # Use `mn` (which has non-trivial BN running_mean/running_var after 10 train steps) as base for eval test!
        matrix_cases = [
            (
                f"matrix_bs{bs}_res{res}_{mode}",
                base_model if mode == "train" else mn,
                bs,
                res,
                mode == "train",
            )
            for bs in (1, 8, 128)
            for res in (32, 64)
            for mode in ("train", "eval")
        ]
        for idx, (tag, ref_m, m_bs, m_res, m_train) in enumerate(matrix_cases):
            m_gen = torch.Generator(device="cpu").manual_seed(seed + 500 + idx)
            mx = torch.randn(
                m_bs, 3, m_res, m_res, generator=m_gen, dtype=torch.float32
            )
            my = torch.randint(0, 10, (m_bs,), generator=m_gen, dtype=torch.int64)
            mbundle = _run_single_step_bundle(
                ref_m,
                mx.to(device),
                my.to(device),
                train_mode=m_train,
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
            )
            save_itbin_bundle(
                model_dir / tag,
                mbundle,
                extra_metadata={
                    **common_meta,
                    "stage": tag,
                    "batch_size": m_bs,
                    "resolution": m_res,
                    "train_mode": m_train,
                },
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate 1-step, 10-step & coverage-matrix golden bundles for ResNet-18 & MobileNetV2."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "example/cifar10/weights/goldens_models",
        help="Output root (default: example/cifar10/weights/goldens_models, "
        "one of the paths cifar10 --mode=align auto-detects).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["resnet18", "mobilenetv2"],
        choices=["resnet18", "mobilenetv2"],
        help="Models to generate goldens for.",
    )
    parser.add_argument(
        "--seed", type=int, default=2026, help="Deterministic RNG seed."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Mini-batch size for default golden step tests.",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=32,
        help="Spatial input resolution (32 or 64).",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=10,
        help="Number of steps in multi-step trajectory.",
    )
    parser.add_argument(
        "--lr", type=float, default=0.1, help="Initial SGD learning rate."
    )
    parser.add_argument("--momentum", type=float, default=0.9, help="SGD momentum.")
    parser.add_argument(
        "--weight-decay", type=float, default=5e-4, help="SGD L2 weight decay."
    )
    parser.add_argument(
        "--t-max", type=int, default=20, help="CosineAnnealingLR T_max."
    )
    parser.add_argument(
        "--eta-min", type=float, default=0.0, help="CosineAnnealingLR eta_min."
    )
    parser.add_argument(
        "--coverage-matrix",
        action="store_true",
        help="Also generate bs={1,8,128} x res={32,64} x mode={train,eval} golden bundles.",
    )
    parser.add_argument(
        "--mobilenet-stem-stride",
        type=int,
        default=1,
        help="MobileNetV2 initial conv stride.",
    )
    parser.add_argument(
        "--mobilenet-stage2-stride",
        type=int,
        default=1,
        help="MobileNetV2 stage-2 stride.",
    )
    parser.add_argument(
        "--safetensors",
        action="store_true",
        help="Also write bundle.safetensors per bundle (doubles disk use).",
    )
    parser.add_argument(
        "--multi-step-lr",
        type=float,
        default=0.05,
        help="Initial lr for steps<N>/ only.",
    )
    parser.add_argument(
        "--multi-step-batch-size",
        type=int,
        default=32,
        help="Batch size for steps<N>/ only.",
    )
    parser.add_argument(
        "--multi-step-data",
        choices=["fixed", "random"],
        default="fixed",
        help="steps<N>/ data: 'fixed' repeats one batch (smooth, decreasing loss); 'random' = new batch per step.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Run the FP32 PyTorch reference on this device. Weights and inputs are sampled on CPU.",
    )
    args = parser.parse_args(argv)
    global _SAVE_SAFETENSORS
    _SAVE_SAFETENSORS = bool(args.safetensors)

    if torch is None:
        print(
            "[SKIP] PyTorch is not installed in the current Python environment; "
            "run `gen_model_goldens.py` on Colab/Linux GPU to materialize .itbin/.safetensors files.",
            file=sys.stderr,
        )
        return 2

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA reference requires an available GPU")
    for mname in args.models:
        mkwargs: Dict[str, Any] = {}
        if mname == "mobilenetv2":
            mkwargs = {
                "stem_stride": args.mobilenet_stem_stride,
                "stage2_stride": args.mobilenet_stage2_stride,
            }
        generate_for_model(
            mname,
            args.out_dir,
            seed=args.seed,
            batch_size=args.batch_size,
            resolution=args.resolution,
            num_steps=args.num_steps,
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            t_max=args.t_max,
            eta_min=args.eta_min,
            coverage_matrix=args.coverage_matrix,
            model_kwargs=mkwargs,
            multi_step_lr=args.multi_step_lr,
            multi_step_batch_size=args.multi_step_batch_size,
            multi_step_data=args.multi_step_data,
            device=args.device,
        )
        print(f"[OK] Generated goldens for {mname} in {args.out_dir / mname}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
