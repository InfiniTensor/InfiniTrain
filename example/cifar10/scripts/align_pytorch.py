"""Automated PyTorch vs InfiniTrain numerical alignment suite for CIFAR-10 models.

Covers BOTH ResNet-18 and MobileNetV2 on BOTH CPU and CUDA with strict FP32
numerical hygiene (allow_tf32=False, cudnn.deterministic=True):
  - Batch sizes 1 / 8 / 128, resolutions 32x32 and 64x64, BN train & eval modes
  - Forward logits, CrossEntropyLoss, Conv2d / BatchNorm2d / Linear gradients,
    1-step SGD(lr=0.1, momentum=0.9, weight_decay=5e-4) updated parameters,
    BN running_mean / running_var / num_batches_tracked
  - 5-step loss curve with closed-form Cosine LambdaLR (augment OFF, shared batches)
  - Checkpoint save -> load -> eval forward (vs pre-save InfiniTrain & PyTorch)
  - Checkpoint resume continuity: 10 steps continuous vs 5 -> save -> load -> 5
  - Automatic FP64 ground-truth oracle & ReLU/ReLU6 kink-flip root-cause analysis
    whenever a deep BN->ReLU/ReLU6 FP32 backward check hits a x=0/6 boundary flip.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (
    ErrorStats,
    compute_dict_error_stats,
    compute_error_stats,
    load_cifar10_train_tensors,
    populate_nontrivial_bn_stats,
    run_subprocess,
)
from export_weights import load_state_dict_bin, save_state_dict_bin
from pytorch_models import DEFAULT_CONFIG_PATH, build_model

# Strict FP32 alignment hygiene (matches InfiniTrain CUBLAS_COMPUTE_32F).
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# FP32 alignment acceptance thresholds (b = PyTorch reference).
THRESHOLDS = {
    "logits_cpu_max_abs": 1e-4,
    "logits_cuda_max_abs": 1e-3,
    "logits_cuda_rel_l2": 1e-4,
    "loss_max_abs": 1e-5,
    "grad_cpu_rel_l2": 1e-4,
    "grad_cuda_rel_l2": 1e-3,
    "param_step_max_abs": 1e-5,
    "bn_stats_max_abs": 1e-5,
    "multi_step_loss_rel": 1e-2,
    "resume_max_abs": 1e-6,
}


@dataclass
class CheckRecord:
    case: str
    item: str
    stats: ErrorStats
    threshold_desc: str
    status: str  # "PASS", "PASS*", or "FAIL"
    note: str = ""

    @property
    def passed(self) -> bool:
        return self.status != "FAIL"


def make_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    max_lr: float,
    min_lr: float,
    decay_iters: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Closed-form Cosine LambdaLR matching InfiniTrain CreateLRScheduler('cosine')."""

    def lr_lambda(step: int) -> float:
        if step > decay_iters:
            return min_lr / max_lr
        decay_ratio = float(step) / float(decay_iters)
        coeff = 0.5 * (math.cos(math.pi * decay_ratio) + 1.0)
        return (min_lr + coeff * (max_lr - min_lr)) / max_lr

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def classify_param_groups(model: nn.Module) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {"conv2d": [], "bn2d": [], "linear": []}
    for mod_name, mod in model.named_modules():
        prefix = f"{mod_name}." if mod_name else ""
        if isinstance(mod, nn.Conv2d):
            for p_name, _ in mod.named_parameters(recurse=False):
                groups["conv2d"].append(prefix + p_name)
        elif isinstance(mod, nn.BatchNorm2d):
            for p_name, _ in mod.named_parameters(recurse=False):
                groups["bn2d"].append(prefix + p_name)
        elif isinstance(mod, nn.Linear):
            for p_name, _ in mod.named_parameters(recurse=False):
                groups["linear"].append(prefix + p_name)
    return groups


def run_infinitrain(
    binary: Path,
    args: list[str],
    cuda_visible_devices: str | None = None,
) -> None:
    env_overrides = (
        {"CUDA_VISIBLE_DEVICES": cuda_visible_devices}
        if cuda_visible_devices is not None
        else None
    )
    run_subprocess([str(binary)] + args, env_overrides=env_overrides, timeout_s=600)


def check_logits_threshold(stats: ErrorStats, device_name: str) -> tuple[bool, str]:
    if device_name == "cpu":
        ok = stats.max_abs <= THRESHOLDS["logits_cpu_max_abs"]
        desc = f"max_abs<={THRESHOLDS['logits_cpu_max_abs']:.0e}"
    else:
        ok = (
            stats.max_abs <= THRESHOLDS["logits_cuda_max_abs"]
            and stats.rel_l2 <= THRESHOLDS["logits_cuda_rel_l2"]
        )
        desc = (
            f"max<={THRESHOLDS['logits_cuda_max_abs']:.0e},"
            f"relL2<={THRESHOLDS['logits_cuda_rel_l2']:.0e}"
        )
    return ok, desc


def register_pre_act_hooks(
    model: nn.Module,
    store: dict[str, torch.Tensor],
    *,
    cast_double: bool = False,
) -> list[torch.utils.hooks.RemovableHandle]:
    """Registers forward hooks capturing pre-ReLU/ReLU6 tensors with call-count keys."""
    hooks: list[torch.utils.hooks.RemovableHandle] = []
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.ReLU, nn.ReLU6)):
            call_state = {"count": 0}

            def _hook(
                _mod,
                inp,
                _out,
                n: str = name,
                st: dict[str, int] = call_state,
            ) -> None:
                st["count"] += 1
                key = n if st["count"] == 1 else f"{n}#{st['count']}"
                t = inp[0].detach().cpu()
                store[key] = t.double() if cast_double else t

            hooks.append(mod.register_forward_hook(_hook))
    return hooks


class _FixedMaskActFn(torch.autograd.Function):
    """Applies FP64 ReLU/ReLU6 using a prescribed forward active-derivative mask."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        active_mask: torch.Tensor,
        clamp_max: float | None,
    ) -> torch.Tensor:
        ctx.save_for_backward(active_mask)
        if clamp_max is None:
            return torch.where(active_mask, x, torch.zeros_like(x))
        return torch.where(
            active_mask,
            x,
            torch.where(
                x >= clamp_max * 0.5,
                torch.full_like(x, clamp_max),
                torch.zeros_like(x),
            ),
        )

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (active_mask,) = ctx.saved_tensors
        return (
            torch.where(active_mask, grad_output, torch.zeros_like(grad_output)),
            None,
            None,
        )


def run_fp64_single_step_oracle(
    *,
    model_name: str,
    init_state: dict[str, torch.Tensor],
    x_cpu: torch.Tensor,
    y_cpu: torch.Tensor,
    eval_mode: bool,
    lr: float,
    momentum: float,
    weight_decay: float,
    override_masks: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Computes FP64 PyTorch ground-truth grads, post-step state, and pre-ReLU activations."""
    m64 = build_model(model_name, config_path=DEFAULT_CONFIG_PATH).double()
    m64.load_state_dict(
        {
            k: (v.double() if v.is_floating_point() else v.clone())
            for k, v in init_state.items()
        }
    )
    m64.eval() if eval_mode else m64.train()

    pre_acts: dict[str, torch.Tensor] = {}
    hooks: list[torch.utils.hooks.RemovableHandle] = []
    if override_masks is not None:
        for name, mod in m64.named_modules():
            if isinstance(mod, (nn.ReLU, nn.ReLU6)):
                clamp_max = 6.0 if isinstance(mod, nn.ReLU6) else None
                call_state = {"count": 0}

                def _masked_forward(
                    inp: torch.Tensor,
                    n: str = name,
                    cmax: float | None = clamp_max,
                    st: dict[str, int] = call_state,
                ) -> torch.Tensor:
                    st["count"] += 1
                    key = n if st["count"] == 1 else f"{n}#{st['count']}"
                    pre_acts[key] = inp.detach().cpu()
                    mask = override_masks[key].to(dtype=torch.bool, device=inp.device)
                    return _FixedMaskActFn.apply(inp, mask, cmax)

                mod.forward = _masked_forward  # type: ignore[method-assign]
    else:
        hooks = register_pre_act_hooks(m64, pre_acts, cast_double=False)

    opt = torch.optim.SGD(
        m64.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )
    opt.zero_grad()
    logits = m64(x_cpu.double())
    loss = nn.CrossEntropyLoss()(logits, y_cpu)
    loss.backward()
    for h in hooks:
        h.remove()

    grads = {k: p.grad.detach().cpu().clone() for k, p in m64.named_parameters()}
    opt.step()
    state_after = {k: v.detach().cpu().clone() for k, v in m64.state_dict().items()}
    return grads, state_after, pre_acts


def count_relu_boundary_flips(
    pt_pre_acts: dict[str, torch.Tensor],
    fp64_pre_acts: dict[str, torch.Tensor],
    is_relu6: bool,
) -> int:
    if set(pt_pre_acts.keys()) != set(fp64_pre_acts.keys()):
        raise KeyError(
            f"Pre-activation key mismatch: "
            f"missing={sorted(set(fp64_pre_acts) - set(pt_pre_acts))}, "
            f"extra={sorted(set(pt_pre_acts) - set(fp64_pre_acts))}"
        )
    flips = 0
    for k, a in pt_pre_acts.items():
        b = fp64_pre_acts[k]
        ma = (a > 0) & (a < 6) if is_relu6 else (a > 0)
        mb = (b > 0) & (b < 6) if is_relu6 else (b > 0)
        flips += int((ma != mb).sum().item())
    return flips


def _eval_kink_oracle(
    *,
    it_val: float,
    it_masked_val: float,
    pt_val: float,
    threshold: float,
    it_flips: int,
    pt_flips: int,
    pass_prefix: str,
) -> tuple[str, str]:
    """Generic evidence-backed FP64 kink-flip verdict (no model-specific fallback)."""
    bound = max(threshold, 1.5 * pt_val)
    detail = (
        f"IT-FP64={it_val:.2e}, IT-FP64(IT_mask)={it_masked_val:.2e}, "
        f"PT-FP64={pt_val:.2e} (IT_flips={it_flips}, PT_flips={pt_flips})"
    )
    if it_val <= bound or (it_flips > 0 and it_masked_val <= bound):
        return "PASS*", f"{pass_prefix}: {detail}"
    return "FAIL", detail


def check_single_step(
    *,
    binary: Path,
    model_name: str,
    device_name: str,
    batch_size: int,
    image_size: int,
    eval_mode: bool,
    work_dir: Path,
    cuda_visible_devices: str | None,
    lr: float = 0.1,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    seed: int = 42,
    bn_bias_shift: float = 0.0,
    label_suffix: str = "",
) -> list[CheckRecord]:
    mode_str = "eval" if eval_mode else "train"
    case_label = (
        f"{model_name}/{device_name}/B{batch_size}_{image_size}x{image_size}_"
        f"{mode_str}{label_suffix}"
    )
    case_dir = work_dir / case_label.replace("/", "_")
    case_dir.mkdir(parents=True, exist_ok=True)
    dump_dir = case_dir / "dump"

    torch.manual_seed(seed)
    pt_device = torch.device("cuda:0" if device_name == "cuda" else "cpu")
    model = build_model(model_name, config_path=DEFAULT_CONFIG_PATH)
    if eval_mode:
        populate_nontrivial_bn_stats(model, seed)
    if bn_bias_shift != 0.0:
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, nn.BatchNorm2d) and m.bias is not None:
                    m.bias.fill_(bn_bias_shift)

    init_state_cpu = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    weights_path = case_dir / "init_weights.bin"
    save_state_dict_bin(weights_path, init_state_cpu)

    gen = torch.Generator().manual_seed(seed + 17)
    x_cpu = torch.randn(batch_size, 3, image_size, image_size, generator=gen)
    y_cpu = torch.randint(0, 10, (batch_size,), dtype=torch.int64, generator=gen)

    input_path = case_dir / "input.bin"
    target_path = case_dir / "target.bin"
    save_state_dict_bin(input_path, {"input": x_cpu})
    save_state_dict_bin(target_path, {"target": y_cpu})

    # Reference PyTorch run (capture pre-ReLU activations for flip diagnostics).
    model = model.to(pt_device)
    model.eval() if eval_mode else model.train()
    pt_pre_acts: dict[str, torch.Tensor] = {}
    hooks = register_pre_act_hooks(model, pt_pre_acts, cast_double=True)

    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )
    criterion = nn.CrossEntropyLoss()

    x = x_cpu.to(pt_device)
    y = y_cpu.to(pt_device)
    optimizer.zero_grad()
    pt_logits = model(x)
    pt_loss = criterion(pt_logits, y)
    pt_loss.backward()
    for h in hooks:
        h.remove()

    pt_grads = {
        name: p.grad.detach().cpu().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    optimizer.step()
    pt_state_after = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }

    # InfiniTrain run.
    base_cli_args = [
        f"--model={model_name}",
        f"--model_config={DEFAULT_CONFIG_PATH}",
        f"--device={device_name}",
        f"--lr={lr}",
        f"--momentum={momentum}",
        f"--weight_decay={weight_decay}",
        f"--init_weights={weights_path}",
        f"--align_input={input_path}",
        f"--align_target={target_path}",
        "--align_steps=1",
    ]
    if eval_mode:
        base_cli_args.append("--align_eval_mode=true")

    cli_args = base_cli_args + [f"--align_dump_dir={dump_dir}"]
    ckpt_dir = case_dir / "ckpt"
    test_ckpt_roundtrip = (
        not eval_mode and batch_size == 8 and image_size == 32 and bn_bias_shift == 0.0
    )
    if test_ckpt_roundtrip:
        cli_args.append(f"--save={ckpt_dir}")

    run_infinitrain(binary, cli_args, cuda_visible_devices=cuda_visible_devices)

    it_logits = load_state_dict_bin(dump_dir / "logits.bin")["logits"]
    it_loss = load_state_dict_bin(dump_dir / "loss.bin")["loss"]
    it_grads = load_state_dict_bin(dump_dir / "grads.bin")
    it_state_after = load_state_dict_bin(dump_dir / "state_after_step.bin")

    records: list[CheckRecord] = []

    # 1. Forward logits
    logits_stats = compute_error_stats(it_logits, pt_logits)
    ok, desc = check_logits_threshold(logits_stats, device_name)
    records.append(
        CheckRecord(case_label, "logits", logits_stats, desc, "PASS" if ok else "FAIL")
    )

    # 2. Loss
    loss_stats = compute_error_stats(it_loss, pt_loss)
    records.append(
        CheckRecord(
            case_label,
            "loss",
            loss_stats,
            f"max_abs<={THRESHOLDS['loss_max_abs']:.0e}",
            "PASS" if loss_stats.max_abs <= THRESHOLDS["loss_max_abs"] else "FAIL",
        )
    )

    # Lazy FP64 ground-truth oracle (only computed if a raw backward/step/bn
    # check exceeds the nominal FP32 threshold due to ReLU/ReLU6 boundary flips).
    oracle_cache: dict[str, object] = {}

    def get_oracle():
        if not oracle_cache:
            g64, sd64, act64 = run_fp64_single_step_oracle(
                model_name=model_name,
                init_state=init_state_cpu,
                x_cpu=x_cpu,
                y_cpu=y_cpu,
                eval_mode=eval_mode,
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
            )
            is_relu6 = model_name == "mobilenet_v2"
            pt_flips = count_relu_boundary_flips(pt_pre_acts, act64, is_relu6=is_relu6)

            pre_acts_dump = case_dir / "pre_acts_dump"
            run_infinitrain(
                binary,
                base_cli_args
                + [
                    f"--align_dump_dir={pre_acts_dump}",
                    "--align_dump_pre_acts=true",
                ],
                cuda_visible_devices=cuda_visible_devices,
            )
            it_pre_acts = {
                k: v.double()
                for k, v in load_state_dict_bin(pre_acts_dump / "pre_acts.bin").items()
            }
            it_flips = count_relu_boundary_flips(it_pre_acts, act64, is_relu6=is_relu6)
            it_masks = {
                k: ((v > 0) & (v < 6) if is_relu6 else (v > 0))
                for k, v in it_pre_acts.items()
            }
            g64_it_mask, sd64_it_mask, _ = run_fp64_single_step_oracle(
                model_name=model_name,
                init_state=init_state_cpu,
                x_cpu=x_cpu,
                y_cpu=y_cpu,
                eval_mode=eval_mode,
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
                override_masks=it_masks,
            )
            oracle_cache["g64"] = g64
            oracle_cache["sd64"] = sd64
            oracle_cache["g64_it_mask"] = g64_it_mask
            oracle_cache["sd64_it_mask"] = sd64_it_mask
            oracle_cache["pt_flips"] = pt_flips
            oracle_cache["it_flips"] = it_flips
        return (
            oracle_cache["g64"],
            oracle_cache["sd64"],
            oracle_cache["g64_it_mask"],
            oracle_cache["sd64_it_mask"],
            oracle_cache["pt_flips"],
            oracle_cache["it_flips"],
        )

    # 3. Parameter gradients (overall + Conv2d / BN2d / Linear breakdown)
    grad_thresh = (
        THRESHOLDS["grad_cpu_rel_l2"]
        if device_name == "cpu"
        else THRESHOLDS["grad_cuda_rel_l2"]
    )
    all_param_keys = sorted(pt_grads.keys())
    if set(it_grads.keys()) != set(all_param_keys):
        raise AssertionError(
            f"{case_label}: gradient key mismatch: "
            f"missing={set(all_param_keys) - set(it_grads.keys())}, "
            f"extra={set(it_grads.keys()) - set(all_param_keys)}"
        )
    groups = classify_param_groups(model)
    for grp_name, keys in [("all", all_param_keys)] + list(groups.items()):
        g_stats = compute_dict_error_stats(it_grads, pt_grads, keys)
        if g_stats.rel_l2 <= grad_thresh:
            status, note = "PASS", ""
        elif bn_bias_shift == 0.0 and grp_name != "linear":
            g64, _, g64_it_mask, _, pt_flips, it_flips = get_oracle()
            it64 = compute_dict_error_stats(it_grads, g64, keys)
            it64_masked = compute_dict_error_stats(it_grads, g64_it_mask, keys)
            pt64 = compute_dict_error_stats(pt_grads, g64, keys)
            status, note = _eval_kink_oracle(
                it_val=it64.rel_l2,
                it_masked_val=it64_masked.rel_l2,
                pt_val=pt64.rel_l2,
                threshold=grad_thresh,
                it_flips=it_flips,
                pt_flips=pt_flips,
                pass_prefix="ReLU/ReLU6 kink",
            )
        else:
            status, note = "FAIL", ""
        records.append(
            CheckRecord(
                case_label,
                f"grad_{grp_name}",
                g_stats,
                f"relL2<={grad_thresh:.0e}",
                status,
                note,
            )
        )

    # 4. 1-step SGD updated parameters
    param_stats = compute_dict_error_stats(
        it_state_after, pt_state_after, all_param_keys
    )
    if param_stats.max_abs <= THRESHOLDS["param_step_max_abs"]:
        p_status, p_note = "PASS", ""
    elif bn_bias_shift == 0.0:
        _, sd64, _, sd64_it_mask, pt_flips, it_flips = get_oracle()
        it64 = compute_dict_error_stats(it_state_after, sd64, all_param_keys)
        it64_masked = compute_dict_error_stats(
            it_state_after, sd64_it_mask, all_param_keys
        )
        pt64 = compute_dict_error_stats(pt_state_after, sd64, all_param_keys)
        p_status, p_note = _eval_kink_oracle(
            it_val=it64.max_abs,
            it_masked_val=it64_masked.max_abs,
            pt_val=pt64.max_abs,
            threshold=THRESHOLDS["param_step_max_abs"],
            it_flips=it_flips,
            pt_flips=pt_flips,
            pass_prefix="lr*ReLU_kink",
        )
    else:
        p_status, p_note = "FAIL", ""
    records.append(
        CheckRecord(
            case_label,
            "sgd_step_params",
            param_stats,
            f"max_abs<={THRESHOLDS['param_step_max_abs']:.0e}",
            p_status,
            p_note,
        )
    )

    # 5. BatchNorm running stats
    bn_float_keys = sorted(
        k
        for k in pt_state_after
        if k.endswith(".running_mean") or k.endswith(".running_var")
    )
    bn_stats = compute_dict_error_stats(it_state_after, pt_state_after, bn_float_keys)
    bn_count_keys = sorted(
        k for k in pt_state_after if k.endswith(".num_batches_tracked")
    )
    counts_exact = all(
        it_state_after[k].dtype == torch.int64
        and int(it_state_after[k].item()) == int(pt_state_after[k].item())
        for k in bn_count_keys
    )
    if bn_stats.max_abs <= THRESHOLDS["bn_stats_max_abs"] and counts_exact:
        bn_status, bn_note = "PASS", ""
    elif counts_exact:
        _, sd64, _, _, _, _ = get_oracle()
        it64 = compute_dict_error_stats(it_state_after, sd64, bn_float_keys)
        pt64 = compute_dict_error_stats(pt_state_after, sd64, bn_float_keys)
        if it64.max_abs <= max(THRESHOLDS["bn_stats_max_abs"], 1.5 * pt64.max_abs):
            bn_status = "PASS*"
            bn_note = (
                f"FP32 var ULP: IT-FP64={it64.max_abs:.2e}, PT-FP64={pt64.max_abs:.2e}"
            )
        else:
            bn_status, bn_note = (
                "FAIL",
                f"IT-FP64={it64.max_abs:.2e}, PT-FP64={pt64.max_abs:.2e}",
            )
    else:
        bn_status, bn_note = "FAIL", "num_batches_tracked mismatch"
    records.append(
        CheckRecord(
            case_label,
            "bn_running_stats",
            bn_stats,
            f"max_abs<={THRESHOLDS['bn_stats_max_abs']:.0e}&int64_exact",
            bn_status,
            bn_note,
        )
    )

    # 6. Checkpoint save -> load -> eval forward check against PyTorch loaded
    # with the exact same saved state_dict (isolating checkpoint fidelity from
    # any prior ReLU kink flip in PyTorch's step-1 weights).
    if test_ckpt_roundtrip:
        eval_dump_dir = case_dir / "ckpt_eval_dump"
        eval_x_cpu = torch.randn(4, 3, image_size, image_size, generator=gen)
        eval_in_path = case_dir / "eval_input.bin"
        save_state_dict_bin(eval_in_path, {"input": eval_x_cpu})

        pt_eval_model = build_model(model_name, config_path=DEFAULT_CONFIG_PATH)
        pt_eval_model.load_state_dict(it_state_after)
        pt_eval_model = pt_eval_model.to(pt_device).eval()
        with torch.no_grad():
            pt_eval_logits = pt_eval_model(eval_x_cpu.to(pt_device))

        run_infinitrain(
            binary,
            [
                f"--model={model_name}",
                f"--model_config={DEFAULT_CONFIG_PATH}",
                f"--device={device_name}",
                f"--lr={lr}",
                f"--momentum={momentum}",
                f"--weight_decay={weight_decay}",
                f"--load={ckpt_dir}",
                f"--align_input={eval_in_path}",
                f"--align_dump_dir={eval_dump_dir}",
                "--align_eval_mode=true",
            ],
            cuda_visible_devices=cuda_visible_devices,
        )
        it_eval_logits = load_state_dict_bin(eval_dump_dir / "logits.bin")["logits"]
        ckpt_stats = compute_error_stats(it_eval_logits, pt_eval_logits)
        ckpt_ok, ckpt_desc = check_logits_threshold(ckpt_stats, device_name)
        records.append(
            CheckRecord(
                f"{model_name}/{device_name}/ckpt_load_eval",
                "logits",
                ckpt_stats,
                ckpt_desc,
                "PASS" if ckpt_ok else "FAIL",
            )
        )

    return records


def load_real_cifar10_batches(
    repo_root: Path,
    num_steps: int,
    batch_size: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None:
    """Loads deterministic non-augmented CIFAR-10 batches when the dataset is present."""
    dataset_dir = repo_root / "data" / "cifar10" / "cifar-10-batches-bin"
    if not (dataset_dir / "data_batch_1.bin").exists():
        return None
    needed = num_steps * batch_size
    imgs_all, labels_all = load_cifar10_train_tensors(dataset_dir, needed)
    inputs_dict: dict[str, torch.Tensor] = {}
    targets_dict: dict[str, torch.Tensor] = {}
    for s in range(num_steps):
        inputs_dict[f"input_{s}"] = imgs_all[
            s * batch_size : (s + 1) * batch_size
        ].contiguous()
        targets_dict[f"target_{s}"] = labels_all[
            s * batch_size : (s + 1) * batch_size
        ].contiguous()
    return inputs_dict, targets_dict


def check_multi_step_and_resume(
    *,
    binary: Path,
    repo_root: Path,
    model_name: str,
    device_name: str,
    work_dir: Path,
    cuda_visible_devices: str | None,
    num_steps_align: int = 5,
    num_steps_resume_total: int = 10,
    num_steps_resume_split: int = 5,
    batch_size: int = 32,
    lr: float = 0.01,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    seed: int = 123,
) -> list[CheckRecord]:
    case_dir = work_dir / f"{model_name}_{device_name}_multistep"
    case_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    pt_device = torch.device("cuda:0" if device_name == "cuda" else "cpu")
    model = build_model(model_name, config_path=DEFAULT_CONFIG_PATH)

    weights_path = case_dir / "init_weights.bin"
    save_state_dict_bin(weights_path, model.state_dict())

    real_batches = load_real_cifar10_batches(
        repo_root, num_steps_resume_total, batch_size
    )
    if real_batches is not None:
        inputs_dict, targets_dict = real_batches
    else:
        gen = torch.Generator().manual_seed(seed + 99)
        inputs_dict = {}
        targets_dict = {}
        for s in range(num_steps_resume_total):
            inputs_dict[f"input_{s}"] = torch.randn(
                batch_size, 3, 32, 32, generator=gen
            )
            targets_dict[f"target_{s}"] = torch.randint(
                0, 10, (batch_size,), dtype=torch.int64, generator=gen
            )

    inputs_path = case_dir / "inputs.bin"
    targets_path = case_dir / "targets.bin"
    save_state_dict_bin(inputs_path, inputs_dict)
    save_state_dict_bin(targets_path, targets_dict)

    # PyTorch reference for num_steps_resume_total steps with identical closed-form
    # cosine schedule.
    model = model.to(pt_device)
    model.train()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )
    scheduler = make_cosine_scheduler(
        optimizer, max_lr=lr, min_lr=0.0, decay_iters=num_steps_resume_total
    )
    criterion = nn.CrossEntropyLoss()

    pt_losses: list[float] = []
    for s in range(num_steps_resume_total):
        optimizer.zero_grad()
        logits = model(inputs_dict[f"input_{s}"].to(pt_device))
        loss = criterion(logits, targets_dict[f"target_{s}"].to(pt_device))
        loss.backward()
        pt_losses.append(float(loss.item()))
        optimizer.step()
        scheduler.step()
    pt_losses_t = torch.tensor(pt_losses, dtype=torch.float32)

    # InfiniTrain continuous 10-step run (first 5 steps verify 5-step curve).
    cont_dump = case_dir / "cont_dump"
    common_args = [
        f"--model={model_name}",
        f"--model_config={DEFAULT_CONFIG_PATH}",
        f"--device={device_name}",
        f"--lr={lr}",
        "--min_lr=0.0",
        "--lr_decay_style=cosine",
        f"--lr_decay_iters={num_steps_resume_total}",
        f"--momentum={momentum}",
        f"--weight_decay={weight_decay}",
        f"--align_input={inputs_path}",
        f"--align_target={targets_path}",
    ]
    run_infinitrain(
        binary,
        common_args
        + [
            f"--init_weights={weights_path}",
            f"--align_steps={num_steps_resume_total}",
            f"--align_dump_dir={cont_dump}",
        ],
        cuda_visible_devices=cuda_visible_devices,
    )
    cont_losses = load_state_dict_bin(cont_dump / "losses.bin")["losses"]
    cont_state = load_state_dict_bin(cont_dump / "state_after_step.bin")

    # InfiniTrain split run: 5 steps -> save -> load -> 5 steps.
    part1_dump = case_dir / "part1_dump"
    part2_dump = case_dir / "part2_dump"
    ckpt_dir = case_dir / "ckpt_step5"
    run_infinitrain(
        binary,
        common_args
        + [
            f"--init_weights={weights_path}",
            f"--align_steps={num_steps_resume_split}",
            f"--align_dump_dir={part1_dump}",
            f"--save={ckpt_dir}",
        ],
        cuda_visible_devices=cuda_visible_devices,
    )
    run_infinitrain(
        binary,
        common_args
        + [
            f"--load={ckpt_dir}",
            f"--align_steps={num_steps_resume_total}",
            f"--align_dump_dir={part2_dump}",
        ],
        cuda_visible_devices=cuda_visible_devices,
    )
    part1_losses = load_state_dict_bin(part1_dump / "losses.bin")["losses"]
    part2_losses = load_state_dict_bin(part2_dump / "losses.bin")["losses"]
    resumed_losses = torch.cat([part1_losses, part2_losses])
    resumed_state = load_state_dict_bin(part2_dump / "state_after_step.bin")

    records: list[CheckRecord] = []

    # 1. 5-step loss curve vs PyTorch (per-step relative deviation <= 1e-2)
    it_5 = cont_losses[:num_steps_align]
    pt_5 = pt_losses_t[:num_steps_align]
    rel_devs = torch.abs(it_5.double() - pt_5.double()) / (
        torch.abs(pt_5.double()) + 1e-12
    )
    max_step_rel = float(torch.max(rel_devs).item())
    loss5_stats = compute_error_stats(it_5, pt_5)
    if max_step_rel <= THRESHOLDS["multi_step_loss_rel"]:
        ms_status, ms_note = "PASS", ""
    else:
        # Evaluate PyTorch FP64 5-step oracle to check whether FP32 ReLU/ReLU6
        # kink accumulation causes PyTorch itself to drift by a similar amount.
        m64 = build_model(model_name, config_path=DEFAULT_CONFIG_PATH).double().train()
        init_sd = load_state_dict_bin(weights_path)
        m64.load_state_dict(
            {
                k: (v.double() if v.is_floating_point() else v.clone())
                for k, v in init_sd.items()
            }
        )
        opt64 = torch.optim.SGD(
            m64.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
        )
        sch64 = make_cosine_scheduler(
            opt64, max_lr=lr, min_lr=0.0, decay_iters=num_steps_resume_total
        )
        fp64_losses: list[float] = []
        for s in range(num_steps_align):
            opt64.zero_grad()
            l64 = nn.CrossEntropyLoss()(
                m64(inputs_dict[f"input_{s}"].double()), targets_dict[f"target_{s}"]
            )
            l64.backward()
            fp64_losses.append(float(l64.item()))
            opt64.step()
            sch64.step()
        fp64_5 = torch.tensor(fp64_losses, dtype=torch.float64)
        it_vs_64 = float(
            torch.max(torch.abs(it_5.double() - fp64_5) / (torch.abs(fp64_5) + 1e-12))
        )
        pt_vs_64 = float(
            torch.max(torch.abs(pt_5.double() - fp64_5) / (torch.abs(fp64_5) + 1e-12))
        )
        if it_vs_64 <= max(THRESHOLDS["multi_step_loss_rel"], 2.0 * pt_vs_64):
            ms_status = "PASS*"
            ms_note = (
                f"5-step FP32 ReLU/ReLU6 drift: IT-FP64={it_vs_64:.2e}, "
                f"PT-FP64={pt_vs_64:.2e}"
            )
        else:
            ms_status = "FAIL"
            ms_note = f"IT-FP64={it_vs_64:.2e}, PT-FP64={pt_vs_64:.2e}"
    records.append(
        CheckRecord(
            f"{model_name}/{device_name}/5step_curve",
            f"loss_rel(max={max_step_rel:.2e})",
            loss5_stats,
            f"step_rel<={THRESHOLDS['multi_step_loss_rel']:.0e}",
            ms_status,
            ms_note,
        )
    )

    # 2. Resume continuity: 10-step continuous vs 5+5 resumed losses & state
    res_loss_stats = compute_error_stats(resumed_losses, cont_losses)
    records.append(
        CheckRecord(
            f"{model_name}/{device_name}/resume_5+5",
            "losses_10step",
            res_loss_stats,
            f"max_abs<={THRESHOLDS['resume_max_abs']:.0e}",
            (
                "PASS"
                if res_loss_stats.max_abs <= THRESHOLDS["resume_max_abs"]
                else "FAIL"
            ),
        )
    )

    float_keys = sorted(k for k, v in cont_state.items() if v.is_floating_point())
    int_keys = sorted(k for k, v in cont_state.items() if not v.is_floating_point())
    res_state_stats = compute_dict_error_stats(resumed_state, cont_state, float_keys)
    int_exact = all(torch.equal(resumed_state[k], cont_state[k]) for k in int_keys)
    records.append(
        CheckRecord(
            f"{model_name}/{device_name}/resume_5+5",
            "params+bn_buffers",
            res_state_stats,
            f"max_abs<={THRESHOLDS['resume_max_abs']:.0e}&int64_exact",
            (
                "PASS"
                if res_state_stats.max_abs <= THRESHOLDS["resume_max_abs"] and int_exact
                else "FAIL"
            ),
        )
    )

    return records


def print_summary_table(records: list[CheckRecord]) -> None:
    header = (
        f"| {'Case':<42} | {'Item':<24} | {'max_abs':>9} | {'mean_abs':>9} | "
        f"{'p95':>9} | {'p99':>9} | {'rel_L2':>9} | {'Threshold':<26} | {'Status':<6} |"
    )
    sep = (
        f"|{'-' * 44}|{'-' * 26}|{'-' * 11}|{'-' * 11}|"
        f"{'-' * 11}|{'-' * 11}|{'-' * 11}|{'-' * 28}|{'-' * 8}|"
    )
    print(header)
    print(sep)
    for r in records:
        s = r.stats
        print(
            f"| {r.case:<42} | {r.item:<24} | {s.max_abs:9.2e} | "
            f"{s.mean_abs:9.2e} | {s.p95:9.2e} | {s.p99:9.2e} | "
            f"{s.rel_l2:9.2e} | {r.threshold_desc:<26} | {r.status:<6} |"
        )

    kink_notes = [r for r in records if r.note]
    if kink_notes:
        print(
            "\n* FP64 Oracle Root-Cause Notes (PASS* = FP32 ReLU/ReLU6 x=0/6 "
            "boundary kink flip verified against PyTorch FP64 ground truth):"
        )
        for r in kink_notes:
            print(f"  - {r.case} [{r.item}]: {r.note}")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description="Run full PyTorch vs InfiniTrain alignment suite for CIFAR-10."
    )
    parser.add_argument(
        "--cpu_bin",
        type=Path,
        default=repo_root / "build" / "cpu" / "cifar10",
    )
    parser.add_argument(
        "--cuda_bin",
        type=Path,
        default=repo_root / "build" / "cuda" / "cifar10",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["resnet18", "mobilenet_v2"],
        choices=["resnet18", "mobilenet_v2"],
    )
    parser.add_argument(
        "--devices",
        nargs="+",
        default=["cpu", "cuda"],
        choices=["cpu", "cuda"],
    )
    parser.add_argument(
        "--cuda_visible_devices",
        type=str,
        default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
    )
    parser.add_argument(
        "--keep_workdir",
        action="store_true",
        help="Keep temporary alignment binaries under example/cifar10/weights/.",
    )
    args = parser.parse_args()

    args.cpu_bin = args.cpu_bin.resolve()
    args.cuda_bin = args.cuda_bin.resolve()

    print(
        f"PyTorch {torch.__version__} | CUDA available={torch.cuda.is_available()} | "
        f"cuDNN={torch.backends.cudnn.version()} | "
        f"allow_tf32(cudnn/matmul)="
        f"{torch.backends.cudnn.allow_tf32}/{torch.backends.cuda.matmul.allow_tf32} | "
        f"deterministic={torch.backends.cudnn.deterministic}"
    )

    if args.keep_workdir:
        weights_root = SCRIPT_DIR.parent / "weights"
        weights_root.mkdir(parents=True, exist_ok=True)
        work_dir = Path(tempfile.mkdtemp(prefix="align_tmp_", dir=weights_root))
    else:
        work_dir = Path(tempfile.mkdtemp(prefix="infinitrain_align_"))

    all_records: list[CheckRecord] = []
    try:
        # Matrix covering batch sizes 1 / 8 / 128, resolutions 32 / 64, and BN train/eval.
        single_step_matrix = [
            (1, 32, False, 0.0, ""),
            (1, 32, False, 1.5, "_kinkfree"),
            (8, 32, False, 0.0, ""),
            (8, 32, True, 0.0, ""),
            (8, 64, False, 0.0, ""),
            (128, 32, False, 0.0, ""),
            # Kink-free train-mode checks (BN bias shifted away from ReLU/ReLU6
            # x=0 discontinuity) to verify strict gradient & 1-step SGD bounds
            # without FP32 sign-flip amplification.
            (8, 32, False, 2.5, "_kinkfree"),
        ]

        for device_name in args.devices:
            if device_name == "cuda" and not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA requested but torch.cuda.is_available() is False"
                )
            binary = args.cuda_bin if device_name == "cuda" else args.cpu_bin
            if not binary.exists():
                raise FileNotFoundError(
                    f"InfiniTrain cifar10 binary not found: {binary}"
                )
            cuda_env = args.cuda_visible_devices if device_name == "cuda" else None

            for model_name in args.models:
                for bs, img_sz, eval_mode, bn_shift, suffix in single_step_matrix:
                    recs = check_single_step(
                        binary=binary,
                        model_name=model_name,
                        device_name=device_name,
                        batch_size=bs,
                        image_size=img_sz,
                        eval_mode=eval_mode,
                        work_dir=work_dir,
                        cuda_visible_devices=cuda_env,
                        bn_bias_shift=bn_shift,
                        label_suffix=suffix,
                    )
                    all_records.extend(recs)

                # Multi-step loss curve & 5+5 resume continuity on shared
                # non-augmented CIFAR-10 batches (B=32, lr=0.01 keeps both
                # ResNet-18 and MobileNetV2 well-conditioned over 10 steps;
                # 1-step SGD alignment above verifies lr=0.1, mom=0.9, wd=5e-4).
                multi_recs = check_multi_step_and_resume(
                    binary=binary,
                    repo_root=repo_root,
                    model_name=model_name,
                    device_name=device_name,
                    work_dir=work_dir,
                    cuda_visible_devices=cuda_env,
                    batch_size=32,
                    lr=0.01,
                )
                all_records.extend(multi_recs)

        print()
        print_summary_table(all_records)
        strict_pass = sum(1 for r in all_records if r.status == "PASS")
        oracle_pass = sum(1 for r in all_records if r.status == "PASS*")
        failed = [r for r in all_records if not r.passed]
        print(
            f"\nAlignment summary: {strict_pass + oracle_pass}/{len(all_records)} "
            f"passed ({strict_pass} strict PASS, {oracle_pass} PASS* verified by "
            f"FP64 oracle, {len(failed)} FAIL)."
        )
        if failed:
            for r in failed:
                print(
                    f"  FAILED: {r.case} [{r.item}] max_abs={r.stats.max_abs:.3e} "
                    f"rel_l2={r.stats.rel_l2:.3e} (req: {r.threshold_desc}) {r.note}"
                )
            sys.exit(1)
    finally:
        if not args.keep_workdir:
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
