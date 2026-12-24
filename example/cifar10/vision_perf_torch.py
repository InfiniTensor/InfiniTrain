"""Independent PyTorch benchmark matching the InfiniTrain synthetic workload."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from verify_resnet18_step import CifarMobileNetV2, CifarResNet18

CASES = {
    "dense": (64, 64, 32, 3, 1, 1, 1),
    "pointwise": (144, 24, 16, 1, 1, 0, 1),
    "grouped": (32, 64, 16, 3, 2, 1, 4),
    "depthwise": (144, 144, 16, 3, 1, 1, 144),
}


def emit_sample(index, phase, duration):
    print(f"sample,{index},{phase},{duration:.12g}", flush=True)


def pattern(shape, modulus, subtract, divisor):
    return (torch.arange(math.prod(shape), dtype=torch.int64) % modulus - subtract).to(
        torch.float32
    ).reshape(shape) / divisor


def run(args):
    device = (
        torch.device(args.device, 0) if args.device == "cuda" else torch.device("cpu")
    )

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = args.cudnn_tune
    assert torch.backends.cudnn.enabled
    print(
        "torch_config,"
        + json.dumps(
            {
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "cudnn": (
                    torch.backends.cudnn.version() if device.type == "cuda" else None
                ),
                "device": str(device),
                "fp32_matmul": torch.get_float32_matmul_precision(),
                "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
                "torch_threads": torch.get_num_threads(),
            }
        )
    )
    if args.scope == "conv":
        cin, cout, width, kernel, stride, pad, groups = CASES[args.conv]
        out = (width + 2 * pad - kernel) // stride + 1
        x = (
            pattern((args.batch, cin, width, width), 251, 125, 128)
            .to(device)
            .requires_grad_()
        )
        w = (
            pattern((cout, cin // groups, kernel, kernel), 29, 14, 512)
            .to(device)
            .requires_grad_()
        )
        dy = pattern((args.batch, cout, out, out), 31, 15, 64).to(device)
        select_backend = getattr(torch._C, "_select_conv_backend", None)
        try:
            choice = str(
                select_backend(
                    x, w, None, [stride] * 2, [pad] * 2, [1, 1], False, [0, 0], groups
                )
            )
        except (TypeError, RuntimeError):
            choice = "not-verified"
        print(f"conv_backend,{choice}")

        def step(mark):
            x.grad = None
            w.grad = None
            mark("zero")
            y = F.conv2d(x, w, stride=stride, padding=pad, groups=groups)
            mark("forward")
            y.backward(dy)
            mark("backward")

        def finite():
            return (
                x.grad is not None
                and w.grad is not None
                and (
                    math.isfinite(x.grad.flatten()[0].item())
                    and math.isfinite(w.grad.flatten()[0].item())
                )
            )

        if args.check_conv is not None:
            # Reference arithmetic remains on CPU even for CUDA dumps.
            if device.type != "cpu":
                raise ValueError(
                    "the independent operator oracle must use --device=cpu"
                )
            y = F.conv2d(x, w, stride=stride, padding=pad, groups=groups)
            dx, dw = torch.autograd.grad(y, (x, w), dy)
            for key, reference in (("y", y), ("dx", dx), ("dw", dw)):
                observed = torch.from_numpy(np.load(args.check_conv / f"{key}.npy"))
                torch.testing.assert_close(observed, reference, atol=5e-4, rtol=2e-4)
                print(
                    f"conv_check,{args.conv},{key},max_abs={(observed-reference).abs().max().item():.9g}"
                )
            return

    else:
        model = CifarResNet18() if args.arch == "resnet18" else CifarMobileNetV2()
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.ndim == 1:
                    p.fill_(0 if name.endswith(".bias") else 1)
                else:
                    p.copy_(pattern(p.shape, 29, 14, 512))
        model.to(device).train()
        optimizer = torch.optim.SGD(
            model.parameters(), 0.001, foreach=False, fused=False
        )
        host_x = pattern((args.batch, 3, 32, 32), 251, 125, 128)
        host_labels = torch.arange(args.batch, dtype=torch.int64) % 10
        x, labels = host_x.to(device), host_labels.to(device)
        transfer = args.scope == "transfer"
        last_loss = None

        def step(mark):
            nonlocal last_loss
            if transfer:
                inputs, target = host_x.to(device), host_labels.to(device)
                mark("h2d")
            else:
                inputs, target = x, labels
            optimizer.zero_grad(set_to_none=True)
            mark("zero")
            loss = F.cross_entropy(model(inputs), target)
            mark("forward_loss")
            loss.backward()
            mark("backward")
            optimizer.step()
            mark("optimizer")
            last_loss = loss.detach().cpu() if transfer else loss.detach()
            if transfer:
                mark("d2h")

        def finite():
            return last_loss is not None and math.isfinite(last_loss.item())

    def observe(index, phases):
        marks = []
        sync()
        start = time.perf_counter()

        def mark(name):
            if phases:
                sync()
                marks.append((name, time.perf_counter()))

        step(mark)
        sync()
        end = time.perf_counter()
        if index < 0:
            return
        prev = start
        for phase, stamp in marks:
            emit_sample(index, phase, stamp - prev)
            prev = stamp
        emit_sample(index, "total", end - start)

    for i in range(-args.warmup, 0):
        observe(i, False)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for i in range(args.samples):
        observe(i, args.phases)
    if device.type == "cuda":
        print(
            f"memory,torch_allocated_MiB,{torch.cuda.max_memory_allocated(device)/1048576:.6f}"
        )
        print(
            f"memory,torch_reserved_MiB,{torch.cuda.max_memory_reserved(device)/1048576:.6f}"
        )
    if not finite():
        raise RuntimeError("non-finite or missing result")
    # Never mix profiler overhead into the measured samples. The pipeline
    # requests a separate run when collecting operator-level evidence.
    if args.trace:
        from torch.profiler import ProfilerActivity, profile

        activities = [ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)
        with profile(
            activities=activities, record_shapes=True, profile_memory=True
        ) as capture:
            with torch.profiler.record_function(f"vision/{args.scope}"):
                observe(-1, False)
        capture.export_chrome_trace(str(args.trace))
        print(
            "trace_ops," + json.dumps(sorted({x.key for x in capture.key_averages()}))
        )


def config():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--arch", choices=("resnet18", "mobilenetv2"), default="resnet18"
    )
    parser.add_argument(
        "--scope", choices=("resident", "transfer", "conv"), default="resident"
    )
    parser.add_argument("--conv", choices=CASES, default="dense")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--phases", action="store_true")
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--check-conv", type=Path)
    parser.add_argument("--cudnn-tune", action="store_true")
    args = parser.parse_args()
    if args.batch < 2 or min(args.warmup, args.samples) < 1:
        parser.error("batch >= 2 and warmup/samples >= 1")
    if args.check_conv is not None and args.scope != "conv":
        parser.error("--check-conv requires --scope=conv")
    return args


if __name__ == "__main__":
    run(config())
