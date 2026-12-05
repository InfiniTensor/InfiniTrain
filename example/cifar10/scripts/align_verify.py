"""Export PyTorch weights/inputs and verify InfiniTrain numerical alignment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from ckpt_io import load_ckpt_state_dict, save_ckpt_state_dict
from pytorch_models import build_model


def compute_error_metrics(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
    """Compute max_abs, mean_abs, p95, p99, and relative L2 against reference b."""
    a_f = a.detach().cpu().to(torch.float64).reshape(-1)
    b_f = b.detach().cpu().to(torch.float64).reshape(-1)
    diff = (a_f - b_f).abs()
    rel_l2 = float(torch.linalg.norm(a_f - b_f) / (torch.linalg.norm(b_f) + 1e-12))
    arr = diff.numpy()
    return {
        "max_abs": float(arr.max()) if arr.size else 0.0,
        "mean_abs": float(arr.mean()) if arr.size else 0.0,
        "p95_abs": float(np.percentile(arr, 95)) if arr.size else 0.0,
        "p99_abs": float(np.percentile(arr, 99)) if arr.size else 0.0,
        "rel_l2": rel_l2,
    }


def export_reference_case(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True

    model = build_model(args.model, width_mult=args.width_mult).to(device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save initial model state_dict (weights + biases + BN running stats).
    save_ckpt_state_dict(out_dir / "init_weights.bin", model.state_dict())

    # Generate deterministic synthetic inputs & labels for steps.
    inputs_dict: Dict[str, torch.Tensor] = {}
    for step in range(args.steps):
        x = torch.randn(args.batch_size, 3, args.resolution, args.resolution)
        y = torch.randint(0, 10, (args.batch_size,), dtype=torch.int64)
        inputs_dict[f"input_{step}"] = x
        inputs_dict[f"target_{step}"] = y
    save_ckpt_state_dict(out_dir / "inputs.bin", inputs_dict)

    # Run PyTorch reference steps.
    if args.eval_mode:
        model.eval()
    else:
        model.train()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    step_losses: List[float] = []
    for step in range(args.steps):
        x = inputs_dict[f"input_{step}"].to(device)
        y = inputs_dict[f"target_{step}"].to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        step_losses.append(float(loss.item()))

        if step == 0:
            save_ckpt_state_dict(
                out_dir / "ref_step0_forward.bin",
                {"logits": logits, "loss": loss.reshape(1)},
            )

        if not args.eval_mode:
            loss.backward()
            if step == 0:
                grads = {
                    name: param.grad
                    for name, param in model.named_parameters()
                    if param.grad is not None
                }
                save_ckpt_state_dict(out_dir / "ref_step0_grads.bin", grads)
            optimizer.step()
            if step == 0:
                save_ckpt_state_dict(
                    out_dir / "ref_step0_after_step.bin", model.state_dict()
                )

    meta = {
        "model": args.model,
        "device": args.device,
        "batch_size": args.batch_size,
        "resolution": args.resolution,
        "steps": args.steps,
        "eval_mode": args.eval_mode,
        "lr": args.lr,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "step_losses": step_losses,
    }
    (out_dir / "ref_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported PyTorch reference case to {out_dir}")
    print(f"Step losses: {step_losses}")


def compare_dumps(args: argparse.Namespace) -> None:
    ref_dir = Path(args.ref_dir)
    it_dir = Path(args.infinitrain_dir)
    is_cuda = args.device == "cuda"

    ref_meta = json.loads((ref_dir / "ref_meta.json").read_text(encoding="utf-8"))
    it_meta = json.loads((it_dir / "it_meta.json").read_text(encoding="utf-8"))

    rows: List[Tuple[str, Dict[str, float], bool, str]] = []

    # 1. Forward logits & loss
    ref_fwd = load_ckpt_state_dict(ref_dir / "ref_step0_forward.bin")
    it_fwd = load_ckpt_state_dict(it_dir / "it_step0_forward.bin")

    logit_m = compute_error_metrics(it_fwd["logits"], ref_fwd["logits"])
    logit_ok = (
        (logit_m["max_abs"] <= 1e-3 and logit_m["rel_l2"] <= 1e-4)
        if is_cuda
        else (logit_m["max_abs"] <= 1e-4)
    )
    rows.append(
        (
            "Forward logits",
            logit_m,
            logit_ok,
            "CUDA max<=1e-3 & relL2<=1e-4" if is_cuda else "CPU max<=1e-4",
        )
    )

    loss_m = compute_error_metrics(it_fwd["loss"], ref_fwd["loss"])
    rows.append(("Loss", loss_m, loss_m["max_abs"] <= 1e-5, "max_abs<=1e-5"))

    if not ref_meta["eval_mode"]:
        # 2. Parameter gradients
        ref_grads = load_ckpt_state_dict(ref_dir / "ref_step0_grads.bin")
        it_grads = load_ckpt_state_dict(it_dir / "it_step0_grads.bin")
        grad_thresh = 1e-3 if is_cuda else 1e-4
        worst_grad: Dict[str, float] | None = None
        worst_grad_key = ""
        worst_grad_eff_rel = -1.0
        all_grad_ok = True
        for key, ref_g in ref_grads.items():
            if key not in it_grads:
                raise KeyError(f"Missing gradient key in InfiniTrain dump: {key}")
            m = compute_error_metrics(it_grads[key], ref_g)
            eff_rel = 0.0 if m["max_abs"] <= 1e-6 else m["rel_l2"]
            if eff_rel > grad_thresh:
                all_grad_ok = False
            if worst_grad is None or eff_rel > worst_grad_eff_rel:
                worst_grad = m
                worst_grad_key = key
                worst_grad_eff_rel = eff_rel
        assert worst_grad is not None
        rows.append(
            (
                f"Param grads (worst: {worst_grad_key})",
                worst_grad,
                all_grad_ok,
                f"rel_L2<={grad_thresh:.0e}",
            )
        )

        # 3. Params & BN running stats after 1 optimizer step
        ref_post = load_ckpt_state_dict(ref_dir / "ref_step0_after_step.bin")
        it_post = load_ckpt_state_dict(it_dir / "it_step0_after_step.bin")
        worst_param: Dict[str, float] | None = None
        worst_param_key = ""
        all_param_ok = True
        worst_bn: Dict[str, float] | None = None
        worst_bn_key = ""
        all_bn_ok = True

        for key, ref_t in ref_post.items():
            if key.endswith("num_batches_tracked"):
                continue
            if key not in it_post:
                raise KeyError(f"Missing post-step tensor key: {key}")
            m = compute_error_metrics(it_post[key], ref_t)
            if "running_mean" in key or "running_var" in key:
                if m["max_abs"] > 1e-5:
                    all_bn_ok = False
                if worst_bn is None or m["max_abs"] > worst_bn["max_abs"]:
                    worst_bn = m
                    worst_bn_key = key
            else:
                if m["max_abs"] > 1e-5:
                    all_param_ok = False
                if worst_param is None or m["max_abs"] > worst_param["max_abs"]:
                    worst_param = m
                    worst_param_key = key

        if worst_param is not None:
            rows.append(
                (
                    f"Post-step params (worst: {worst_param_key})",
                    worst_param,
                    all_param_ok,
                    "max_abs<=1e-5",
                )
            )
        if worst_bn is not None:
            rows.append(
                (
                    f"BN running stats (worst: {worst_bn_key})",
                    worst_bn,
                    all_bn_ok,
                    "max_abs<=1e-5",
                )
            )

        # 4. Multi-step loss trend
        ref_losses = np.array(ref_meta["step_losses"], dtype=np.float64)
        it_losses = np.array(it_meta["step_losses"], dtype=np.float64)
        abs_errs = np.abs(it_losses - ref_losses)
        rel_errs = np.where(
            np.abs(ref_losses) >= 1e-4,
            abs_errs / (np.abs(ref_losses) + 1e-12),
            abs_errs,
        )
        multi_m = {
            "max_abs": float(abs_errs.max()),
            "mean_abs": float(abs_errs.mean()),
            "p95_abs": float(np.percentile(abs_errs, 95)),
            "p99_abs": float(np.percentile(abs_errs, 99)),
            "rel_l2": float(rel_errs.max()),
        }
        rows.append(
            (
                f"Multi-step loss ({len(ref_losses)} steps, max_rel_dev)",
                multi_m,
                bool(np.all((rel_errs <= 1e-2) | (abs_errs <= 1e-5))),
                "step rel_dev<=1e-2 (or abs<=1e-5)",
            )
        )

    print(
        "| Item | max_abs | mean_abs | p95_abs | p99_abs | rel_L2 | Threshold | Status |"
    )
    print("| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |")
    overall_ok = True
    for label, m, ok, thresh in rows:
        overall_ok = overall_ok and ok
        status = "PASS" if ok else "FAIL"
        print(
            f"| {label} | {m['max_abs']:.3e} | {m['mean_abs']:.3e} | "
            f"{m['p95_abs']:.3e} | {m['p99_abs']:.3e} | {m['rel_l2']:.3e} | "
            f"{thresh} | {status} |"
        )
    if not overall_ok:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="InfiniTrain <-> PyTorch Alignment Tool"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Export weights, inputs & PyTorch reference")
    p_exp.add_argument("--model", choices=["resnet18", "mobilenetv2"], required=True)
    p_exp.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p_exp.add_argument("--batch_size", type=int, default=8)
    p_exp.add_argument("--resolution", type=int, default=32)
    p_exp.add_argument("--steps", type=int, default=5)
    p_exp.add_argument("--lr", type=float, default=0.1)
    p_exp.add_argument("--momentum", type=float, default=0.9)
    p_exp.add_argument("--weight_decay", type=float, default=5e-4)
    p_exp.add_argument("--width_mult", type=float, default=None)
    p_exp.add_argument("--eval_mode", action="store_true")
    p_exp.add_argument("--seed", type=int, default=42)
    p_exp.add_argument("--out_dir", required=True)

    p_cmp = sub.add_parser("compare", help="Compare InfiniTrain dumps against PyTorch")
    p_cmp.add_argument("--ref_dir", required=True)
    p_cmp.add_argument("--infinitrain_dir", required=True)
    p_cmp.add_argument("--device", choices=["cpu", "cuda"], default="cpu")

    args = parser.parse_args()
    if args.cmd == "export":
        export_reference_case(args)
    else:
        compare_dumps(args)


if __name__ == "__main__":
    main()
