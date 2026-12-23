"""创建固定对齐输入、执行 PyTorch 参考并核验 InfiniTrain 结果。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from reference_models import make_model, read_state_dict, write_state_dict


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def configure(device, threads):
    if threads <= 0:
        raise ValueError("threads must be positive")
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA device is unavailable")


def generate(args):
    args.directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    model = make_model(args.model)
    if args.nontrivial_bn:
        with torch.no_grad():
            for layer in model.modules():
                if isinstance(layer, torch.nn.BatchNorm2d):
                    layer.running_mean.copy_(
                        torch.linspace(-0.125, 0.125, layer.num_features)
                    )
                    layer.running_var.copy_(
                        torch.linspace(0.75, 1.25, layer.num_features)
                    )
    generator = torch.Generator().manual_seed(args.seed)
    fixture = {}
    for step in range(args.batches):
        fixture[f"input.{step}"] = torch.randn(
            (args.batch_size, 3, args.image_size, args.image_size), generator=generator
        )
        fixture[f"target.{step}"] = torch.randint(
            10, (args.batch_size,), generator=generator, dtype=torch.int64
        )
    weights = args.directory / "weights.bin"
    inputs = args.directory / "inputs.bin"
    write_state_dict(weights, model.state_dict())
    write_state_dict(inputs, fixture)
    info = {
        "model": args.model,
        "shape": [args.batch_size, 3, args.image_size, args.image_size],
        "seed": args.seed,
        "batches": args.batches,
        "nontrivial_bn": args.nontrivial_bn,
        "torch": torch.__version__,
        "weights_sha256": digest(weights),
        "inputs_sha256": digest(inputs),
    }
    (args.directory / "fixture.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(info))


def reference(args):
    configure(args.device, args.threads)
    model = make_model(args.model)
    model.load_state_dict(read_state_dict(args.directory / "weights.bin"), strict=True)
    model.to(args.device)
    model.train(args.mode == "train")
    if args.diagnostic_mask_from is not None:
        masks = read_state_dict(args.diagnostic_mask_from / "relu-inputs.bin")
        activation_names = iter(sorted(masks))

        class ReferenceMask(torch.autograd.Function):
            @staticmethod
            def forward(ctx, value, mask, upper):
                ctx.save_for_backward(mask)
                return F.relu(value) if upper == 0 else F.relu6(value)

            @staticmethod
            def backward(ctx, gradient):
                (mask,) = ctx.saved_tensors
                return gradient * mask, None, None

        def apply_mask(value, name, upper):
            key = next(activation_names)
            if key.split(".", 2)[2] != name:
                raise ValueError(f"activation order differs at {key} and {name}")
            values = masks[key].to(value.device)
            if values.shape != value.shape:
                raise ValueError(f"activation shape differs at {key}")
            mask = values > 0
            if upper:
                mask &= values < 6
            return ReferenceMask.apply(value, mask, upper)

        for name, layer in model.named_modules():
            if isinstance(layer, (torch.nn.ReLU, torch.nn.ReLU6)):
                upper = 6 if isinstance(layer, torch.nn.ReLU6) else 0
                layer.forward = lambda value, name=name, upper=upper: apply_mask(
                    value, name, upper
                )
    activations = {}
    if args.trace_relu:

        def record(layer, values, name):
            key = f"{len(activations):04}.{type(layer).__name__}.{name}"
            activations[key] = values[0].detach().clone()

        for name, layer in model.named_modules():
            if isinstance(layer, (torch.nn.ReLU, torch.nn.ReLU6)):
                layer.register_forward_pre_hook(
                    lambda layer, values, name=name: record(layer, values, name)
                )
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    tensors = read_state_dict(args.directory / "inputs.bin")
    batches = [
        tuple(tensors[f"{key}.{index}"].to(args.device) for key in ("input", "target"))
        for index in range(len(tensors) // 2)
    ]
    if not batches:
        raise ValueError("missing input batches")
    if not args.benchmark:
        args.output.mkdir(parents=True, exist_ok=True)
        metadata = {"diagnostic_mask_injected": args.diagnostic_mask_from is not None}
        (args.output / "reference-run.json").write_text(
            json.dumps(metadata) + "\n", encoding="utf-8"
        )
    cuda = args.device.startswith("cuda")
    elapsed = 0.0
    samples = 0
    for iteration in range(args.steps + args.warmup):
        if cuda and iteration == args.warmup:
            torch.cuda.synchronize(args.device)
            torch.cuda.reset_peak_memory_stats(args.device)
        inputs, targets = batches[iteration % len(batches)]
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(args.mode != "eval"):
            logits = model(inputs)
            loss = F.cross_entropy(logits, targets)
            if args.mode != "eval":
                loss.backward()
                optimizer.step()
        if cuda:
            torch.cuda.synchronize(args.device)
        if iteration < args.warmup:
            continue
        if args.benchmark:
            elapsed += time.perf_counter() - start
            samples += inputs.shape[0]
            continue
        result = {"logits": logits.detach(), "loss": loss.detach()}
        if args.mode != "eval":
            result.update(
                (f"grad.{name}", param.grad.detach())
                for name, param in model.named_parameters()
            )
        result.update(
            (f"state.{name}", tensor) for name, tensor in model.state_dict().items()
        )
        write_state_dict(
            args.output / f"step_{iteration - args.warmup + 1}.bin", result
        )
    if args.trace_relu:
        if not activations:
            raise RuntimeError("No activation inputs were captured")
        write_state_dict(args.output / "relu-inputs.bin", activations)
    if args.benchmark:
        print(
            json.dumps(
                {
                    "event": "benchmark",
                    "model": args.model,
                    "device": args.device,
                    "torch": torch.__version__,
                    "cudnn": torch.backends.cudnn.version() if cuda else None,
                    "threads": args.threads,
                    "warmup": args.warmup,
                    "steps": args.steps,
                    "samples": samples,
                    "step_seconds": elapsed / args.steps,
                    "samples_per_second": samples / elapsed,
                    "peak_used_mib": (
                        torch.cuda.max_memory_allocated(args.device) / 2**20
                        if cuda
                        else None
                    ),
                    "peak_reserved_mib": (
                        torch.cuda.max_memory_reserved(args.device) / 2**20
                        if cuda
                        else None
                    ),
                }
            )
        )


def error_stats(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError(
            f"shape/dtype mismatch {actual.shape}/{actual.dtype} vs {expected.shape}/{expected.dtype}"
        )
    left = actual.detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1)
    right = expected.detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1)
    if left.size == 0 or not (np.isfinite(left).all() and np.isfinite(right).all()):
        raise ValueError("empty or non-finite comparison")
    difference = np.abs(left - right)
    p50, p95, p99 = np.quantile(difference, [0.5, 0.95, 0.99])
    return {
        "elements": int(left.size),
        "max_abs": float(np.max(difference)),
        "mean_abs": float(np.mean(difference)),
        "p50_abs": float(p50),
        "p95_abs": float(p95),
        "p99_abs": float(p99),
        "relative_l2": float(
            np.linalg.norm(difference) / (np.linalg.norm(right) + 1e-12)
        ),
    }


def check_thresholds(key, step, metrics, device):
    if step != 1:
        return True
    if key == "logits":
        if device == "cuda":
            return metrics["max_abs"] <= 1e-3 and metrics["relative_l2"] <= 1e-4
        return metrics["max_abs"] <= 1e-4
    if key == "loss":
        return metrics["max_abs"] <= 1e-5
    if key.startswith("grad."):
        return metrics["relative_l2"] <= (1e-3 if device == "cuda" else 1e-4)
    if key.endswith(".num_batches_tracked"):
        return metrics["max_abs"] == 0
    if key.startswith("state."):
        return metrics["max_abs"] <= 1e-5
    raise ValueError(f"unexpected result key {key}")


def save_report(destination, report):
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    status = {
        key: value
        for key, value in report.items()
        if key in ("passed", "failures", "comparisons", "loss_steps", "ranks")
    }
    print(json.dumps(status, allow_nan=False))
    return 0 if report["passed"] else 1


def compare(args):
    metadata_file = args.reference / "reference-run.json"
    metadata = (
        json.loads(metadata_file.read_text(encoding="utf-8"))
        if metadata_file.exists()
        else {}
    )
    mask_injected = metadata.get("diagnostic_mask_injected")
    if mask_injected and not args.allow_diagnostic_mask:
        raise ValueError("diagnostic mask injection is not an acceptance reference")
    rows = []
    failures = []
    losses = []
    for step in range(1, args.steps + 1):
        filename = f"step_{step}.bin"
        actual = read_state_dict(args.actual / filename)
        reference = read_state_dict(args.reference / filename)
        if actual.keys() != reference.keys() or not {"logits", "loss"} <= actual.keys():
            raise ValueError(f"step {step} has inconsistent tensor keys")
        for key in sorted(reference):
            metrics = error_stats(actual[key], reference[key])
            passed = check_thresholds(key, step, metrics, args.device)
            rows.append({"step": step, "tensor": key, "passed": passed, **metrics})
            if not passed:
                failures.append(f"step {step} {key}")
        actual_loss = actual["loss"].item()
        reference_loss = reference["loss"].item()
        relative = abs(actual_loss - reference_loss) / (abs(reference_loss) + 1e-12)
        if relative > 1e-2:
            failures.append(f"step {step} relative loss")
        losses.append(
            {
                "step": step,
                "actual": actual_loss,
                "reference": reference_loss,
                "relative": relative,
            }
        )
    actual_trend = np.sign(np.diff([value["actual"] for value in losses]))
    reference_trend = np.sign(np.diff([value["reference"] for value in losses]))
    if not np.array_equal(actual_trend, reference_trend):
        failures.append("loss trend")
    return save_report(
        args.report,
        {
            "device": args.device,
            "passed": not failures,
            "diagnostic_mask_injected": mask_injected,
            "failures": failures,
            "comparisons": len(rows),
            "loss_steps": losses,
            "tensors": rows,
        },
    )


def compare_ddp(args):
    single = read_state_dict(args.single / "rank_0" / "step_1.bin")
    gradients = sorted(key for key in single if key.startswith("grad."))
    if not gradients or args.world_size < 2:
        raise ValueError(
            "provide at least two ranks and a single-device gradient reference"
        )
    rows = []
    failures = []
    for rank in range(args.world_size):
        candidate = read_state_dict(args.distributed / f"rank_{rank}" / "step_1.bin")
        if candidate.keys() != single.keys():
            raise ValueError(f"rank {rank} has inconsistent tensor keys")
        for key in gradients:
            metrics = error_stats(candidate[key], single[key])
            if metrics["max_abs"] > 1e-5:
                failures.append(f"rank {rank} {key}")
            rows.append({"rank": rank, "tensor": key, **metrics})
    return save_report(
        args.report,
        {
            "passed": not failures,
            "failures": failures,
            "ranks": args.world_size,
            "comparisons": len(rows),
            "tensors": rows,
        },
    )


def compare_masks(args):
    actual = read_state_dict(args.actual / "relu-inputs.bin")
    expected = read_state_dict(args.reference / "relu-inputs.bin")
    if actual.keys() != expected.keys() or not expected:
        raise ValueError("mismatched activation traces")
    rows = []
    for name in sorted(expected):
        lhs, rhs = actual[name], expected[name]
        kind = name.split(".", 2)[1]
        if lhs.shape != rhs.shape or not (
            torch.isfinite(lhs).all() and torch.isfinite(rhs).all()
        ):
            raise ValueError(f"mismatched shape or non-finite activation at {name}")
        lhs_mask = lhs > 0
        rhs_mask = rhs > 0
        if kind == "ReLU6":
            lhs_mask &= lhs < 6
            rhs_mask &= rhs < 6
        mismatch = lhs_mask != rhs_mask
        margin = (
            rhs.abs() if kind == "ReLU" else torch.minimum(rhs.abs(), (rhs - 6).abs())
        )
        rows.append(
            {
                "activation": name,
                "elements": lhs.numel(),
                "mask_flips": int(mismatch.sum()),
                "max_abs": (lhs - rhs).abs().max().item(),
                "largest_reference_margin": (
                    margin[mismatch].max().item() if mismatch.any() else 0.0
                ),
            }
        )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "activations": len(rows),
                "mask_flips": sum(row["mask_flips"] for row in rows),
            }
        )
    )


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("generate")
    create.add_argument("directory", type=Path)
    create.add_argument("--model", choices=("resnet18", "mobilenet_v2"), required=True)
    create.add_argument("--batch-size", type=int, default=8)
    create.add_argument("--image-size", type=int, default=32)
    create.add_argument("--batches", type=int, default=1)
    create.add_argument("--seed", type=int, default=42)
    create.add_argument("--nontrivial-bn", action="store_true")
    create.set_defaults(run=generate)
    run = commands.add_parser("reference")
    run.add_argument("directory", type=Path)
    run.add_argument("--output", type=Path)
    run.add_argument("--model", choices=("resnet18", "mobilenet_v2"), required=True)
    run.add_argument("--device", default="cpu")
    run.add_argument(
        "--threads", type=int, default=int(os.getenv("OMP_NUM_THREADS", "4"))
    )
    run.add_argument("--mode", choices=("train", "eval", "frozen"), default="train")
    run.add_argument("--steps", type=int, default=1)
    run.add_argument("--warmup", type=int, default=0)
    run.add_argument("--benchmark", action="store_true")
    run.add_argument("--trace-relu", action="store_true")
    run.add_argument("--diagnostic-mask-from", type=Path)
    run.add_argument("--lr", type=float, default=0.1)
    run.add_argument("--momentum", type=float, default=0.9)
    run.add_argument("--weight-decay", type=float, default=0.0005)
    run.set_defaults(run=reference)
    check = commands.add_parser("compare")
    check.add_argument("--actual", type=Path, required=True)
    check.add_argument("--reference", type=Path, required=True)
    check.add_argument("--report", type=Path, required=True)
    check.add_argument("--device", choices=("cpu", "cuda"), required=True)
    check.add_argument("--steps", type=int, default=1)
    check.add_argument("--allow-diagnostic-mask", action="store_true")
    check.set_defaults(run=compare)
    ddp = commands.add_parser("compare-ddp")
    ddp.add_argument("--single", type=Path, required=True)
    ddp.add_argument("--distributed", type=Path, required=True)
    ddp.add_argument("--report", type=Path, required=True)
    ddp.add_argument("--world-size", type=int, default=2)
    ddp.set_defaults(run=compare_ddp)
    masks = commands.add_parser("compare-masks")
    masks.add_argument("--actual", type=Path, required=True)
    masks.add_argument("--reference", type=Path, required=True)
    masks.add_argument("--report", type=Path, required=True)
    masks.set_defaults(run=compare_masks)
    return parser


def main():
    parser = arguments()
    args = parser.parse_args()
    if (
        args.command == "generate"
        and min(args.batch_size, args.image_size, args.batches) <= 0
    ):
        parser.error("fixture dimensions and batch count must be positive")
    if args.command in ("reference", "compare") and args.steps <= 0:
        parser.error("steps must be positive")
    if args.command == "reference" and (
        args.warmup < 0
        or (args.benchmark and args.mode != "train")
        or (not args.benchmark and (args.output is None or args.warmup != 0))
    ):
        parser.error("reference requires --output, benchmark requires --mode train")
    if (
        args.command == "reference"
        and args.trace_relu
        and (args.benchmark or args.steps != 1)
    ):
        parser.error("activation tracing requires one non-benchmark step")
    if (
        args.command == "reference"
        and args.diagnostic_mask_from is not None
        and (args.benchmark or args.steps != 1 or args.mode != "train")
    ):
        parser.error(
            "mask injection is diagnostic and requires exactly one training step"
        )
    result = args.run(args)
    return result if result is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
