"""Measure one-step mixed-precision drift on shared CIFAR-10 inputs.

These measurements are diagnostic. verify_cpu.py checks the FP32 tolerances,
and train_precision.py checks the full 20-epoch accuracy targets.
"""

import argparse
import copy
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import state_dict
from benchmark_precision import digest
from torch_reference import (
    MODELS,
    batch,
    configure_cuda,
    load_model,
    records,
    capture_training,
    training_step,
)
from verify_cpu import native


def reference(model, weights, x, y, amp):
    net = load_model(model, weights).cuda()
    x, y = x.cuda(), y.cuda()
    if amp != "fp32":
        net.to(memory_format=torch.channels_last)
        x = x.contiguous(memory_format=torch.channels_last)
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    scale = 128.0 if amp == "fp16" else 1.0
    opt = torch.optim.SGD(
        net.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, foreach=False
    )
    with torch.amp.autocast("cuda", dtype=dtype, enabled=amp != "fp32"):
        logits = net(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
    (loss * scale).backward()
    for p in net.parameters():
        p.grad.div_(scale)
    opt.step()
    net.eval()
    with torch.no_grad():
        output = {
            **net.state_dict(),
            **{"grad." + k: p.grad for k, p in net.named_parameters()},
            "probe.logits": logits.float(),
            "probe.loss": loss,
            "probe.eval": net(x),
        }
        return {k: v.detach().cpu().numpy() for k, v in output.items()}


def check_reference_graph(args, name, weights, amp):
    """Check warmup, full/tail replay, and the device learning rate."""
    rows = records(args.data, True, 336)
    opts = SimpleNamespace(device="cuda", amp=amp, batch=128, warmup=2, lr=0.1)
    net = load_model(name, weights).cuda()
    if amp != "fp32":
        net.to(memory_format=torch.channels_last)
    eager = copy.deepcopy(net)

    def optimizer(model):
        return torch.optim.SGD(
            model.parameters(), lr=opts.lr, momentum=0.9, weight_decay=5e-4, fused=True
        )

    opt, ref = optimizer(net), optimizer(eager)
    graphs = capture_training(opts, net, opt, rows)

    def same(actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    same(net.state_dict(), eager.state_dict())
    for state in opt.state.values():
        buffer = state["momentum_buffer"]
        same(buffer, torch.zeros_like(buffer))
    steps = []
    for size, lr in [(128, 0.1), (80, 0.0), (128, 0.032), (80, 0.01)]:
        x, y = batch(rows, list(range(size)), True, args.seed, len(steps))
        graph, inputs, labels, loss = graphs[size]
        opt.param_groups[0]["lr"].fill_(lr)
        ref.param_groups[0]["lr"] = lr
        inputs.copy_(x)
        labels.copy_(y)
        graph.replay()
        expected = training_step(opts, eager, ref, inputs, labels)
        same(loss, expected)
        same(net.state_dict(), eager.state_dict())
        for param, other in zip(net.parameters(), eager.parameters()):
            same(
                opt.state[param]["momentum_buffer"], ref.state[other]["momentum_buffer"]
            )
        steps.append(dict(batch=size, lr=lr, loss=loss.item()))
    return dict(model=name, amp=amp, exact_state=True, exact_momentum=True, steps=steps)


def metrics(actual, expected):
    if actual.keys() != expected.keys():
        raise ValueError("probe keys differ")
    groups = {}
    for name in sorted(actual):
        a, b = actual[name], expected[name]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f"shape or dtype differs for {name}")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"non-finite value in {name}")
        if name.endswith("num_batches_tracked"):
            if a.item() != 1 or b.item() != 1:
                raise ValueError(f"invalid BN counter {name}")
            continue
        if name.startswith("grad."):
            key = "gradients"
        elif name.endswith(("running_mean", "running_var")):
            key = "bn"
        elif name.startswith("probe."):
            key = name[6:]
        else:
            key = "parameters"
        groups.setdefault(key, []).append(name)
    result = {}
    for key, names in groups.items():

        def vector(state):
            return np.concatenate(
                [state[k].reshape(-1) for k in names], dtype=np.float64
            )

        a, b = vector(actual), vector(expected)
        diff = np.abs(a - b)
        norm = np.linalg.norm(b)
        p50, p95, p99 = np.percentile(diff, [50, 95, 99])
        result[key] = dict(
            elements=a.size,
            relative_l2=np.linalg.norm(diff) / (norm + 1e-12),
            cosine=np.dot(a, b) / (np.linalg.norm(a) * norm + 1e-12),
            max_abs=diff.max(),
            mean_abs=diff.mean(),
            p50=p50,
            p95=p95,
            p99=p99,
        )
    return result


def probe(args, directory, weights, inputs, model, n, amp):
    output = directory / "probe.bin"
    native(
        args.binary,
        mode="probe",
        device="cuda",
        model=model,
        weights=weights,
        input=inputs,
        output=output,
        batch=n,
        steps=1,
        amp=amp,
        cuda_graph=False,
    )
    return state_dict.read(output)


def compare(args, directory, model):
    weights = directory / (model + ".bin")
    native(
        args.binary,
        mode="init",
        device="cuda",
        model=model,
        seed=args.seed,
        output=weights,
    )
    rows = records(args.data, True, max(args.batches))
    for size in args.batches:
        x, y = batch(rows, list(range(size)), False, args.seed, 0)
        inputs = directory / "input.bin"
        state_dict.write(inputs, dict(x=x, y=y))
        base = probe(args, directory, weights, inputs, model, size, "fp32")
        for precision in ("fp32", "bf16", "fp16"):
            target = reference(model, weights, x, y, precision)
            trial = (
                base
                if precision == "fp32"
                else probe(args, directory, weights, inputs, model, size, precision)
            )
            row = dict(
                model=model,
                batch=size,
                amp=precision,
                weights_sha256=digest(weights),
                input_sha256=digest(inputs),
                loss=trial["probe.loss"].item(),
                torch_loss=target["probe.loss"].item(),
                vs_torch=metrics(trial, target),
            )
            if precision == "fp32":
                torch_base = target
            else:
                row["vs_fp32"] = metrics(trial, base)
                row["torch_vs_fp32"] = metrics(target, torch_base)
            print(
                model,
                size,
                precision,
                "gradient cosine vs torch",
                round(row["vs_torch"]["gradients"]["cosine"], 6),
                flush=True,
            )
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/cifar-10-batches-bin"))
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--batches", type=int, nargs="+", default=[128, 80])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--heuristic",
        action="store_true",
        help="allow nondeterministic cuDNN reference convolutions",
    )
    parser.add_argument(
        "--check-graph",
        action="store_true",
        help="also verify PyTorch training graph state and optimizer updates",
    )
    args = parser.parse_args()
    if args.check_graph and args.heuristic:
        parser.error("--check-graph needs the deterministic reference")
    if min(args.batches) < 1 or max(args.batches) > 50000:
        parser.error("batch size must be between 1 and 50000")
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    configure_cuda(deterministic=not args.heuristic)
    root = Path(__file__).resolve().parents[1] / "weights"
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        directory = Path(tmp)
        results = [r for m in args.models for r in compare(args, directory, m)]
        checks = []
        if args.check_graph:
            for name in args.models:
                for amp in ("fp32", "bf16", "fp16"):
                    checks.append(
                        check_reference_graph(
                            args, name, directory / (name + ".bin"), amp
                        )
                    )
                    print(name, amp, "reference graph matched", flush=True)
    report = dict(
        seed=args.seed,
        device=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        binary_sha256=digest(args.binary),
        tf32=False,
        deterministic_torch_cudnn=not args.heuristic,
        torch_cudnn_v8_disabled=os.getenv("TORCH_CUDNN_V8_API_DISABLED") == "1",
        torch_addmm_lt_disabled=os.getenv("DISABLE_ADDMM_CUDA_LT") == "1",
        reference="Same precision PyTorch with FP32 SGD and static loss scaling. vs_fp32 compares native AMP to native FP32. torch_vs_fp32 gives the same comparison within PyTorch. One step, no augmentation.",
        results=results,
        reference_graph_checks=checks,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
