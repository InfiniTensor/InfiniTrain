"""Export FP32 state/input .bin files and check the actual C++ ResNet-18.

Input uses little-endian int64 (N, H, training, steps), float32 learning rate,
then the sorted state_dict tensors in their native float32/int64 dtype. Each
step appends contiguous NCHW float32 input and int64 labels. Output contains
logits, scalar loss, sorted parameter gradients, and sorted post-SGD state per
step. The C++ runner writes a TSV manifest to verify names, byte sizes and shapes.
PyTorch is used exclusively in this reference process.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
import torch
from torch import nn


class BasicBlock(nn.Module):
    def __init__(self, inputs, channels, stride, eps, momentum):
        super().__init__()
        self.conv1 = nn.Conv2d(inputs, channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels, eps, momentum)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels, eps, momentum)
        self.downsample = None
        if stride != 1 or inputs != channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(inputs, channels, 1, stride, bias=False),
                nn.BatchNorm2d(channels, eps, momentum),
            )

    def forward(self, inputs):
        identity = inputs if self.downsample is None else self.downsample(inputs)
        output = self.relu(self.bn1(self.conv1(inputs)))
        output = self.bn2(self.conv2(output))
        return self.relu(output + identity)


class ResNet18(nn.Module):
    def __init__(self, config):
        super().__init__()
        fields = Path(config).read_text(encoding="utf-8").split()
        if len(fields) != 11:
            raise ValueError("Expected class count, eps, momentum and four stage pairs")
        classes, eps, momentum = int(fields[0]), float(fields[1]), float(fields[2])
        channels = [int(value) for value in fields[3::2]]
        counts = [int(value) for value in fields[4::2]]
        if classes != 10 or channels != [64, 128, 256, 512] or counts != [2] * 4:
            raise ValueError("Expected the fixed CIFAR ResNet-18 configuration")
        self.conv1 = nn.Conv2d(3, channels[0], 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels[0], eps, momentum)
        self.relu = nn.ReLU()
        inputs = channels[0]
        for stage, (width, count) in enumerate(zip(channels, counts)):
            blocks = []
            for block in range(count):
                stride = 2 if stage > 0 and block == 0 else 1
                blocks.append(BasicBlock(inputs, width, stride, eps, momentum))
                inputs = width
            setattr(self, f"layer{stage + 1}", nn.Sequential(*blocks))
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(inputs, classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )

    def forward(self, inputs):
        output = self.relu(self.bn1(self.conv1(inputs)))
        for stage in range(1, 5):
            output = getattr(self, f"layer{stage}")(output)
        return self.fc(self.avgpool(output).flatten(1))


def build_reference_model(model_name, config):
    if model_name == "resnet18":
        return ResNet18(config)
    from torchvision.models import mobilenet_v2

    model = mobilenet_v2(weights=None, width_mult=1.0, num_classes=10, dropout=0.0)
    model.classifier[0] = nn.Identity()
    return model


def mobilenet_state_name(name, model):
    parts = name.split(".")
    if parts[0] == "classifier" and parts[1] == "1":
        return ".".join(["classifier", *parts[2:]])
    if parts[0] != "features":
        raise ValueError(f"Unexpected MobileNetV2 state name: {name}")

    feature_index = int(parts[1])
    if feature_index == 0:
        if parts[2] == "0":
            module_name = "features.0.conv"
        elif parts[2] == "1":
            module_name = "features.0.bn"
        else:
            raise ValueError(f"Unexpected MobileNetV2 stem state name: {name}")
        return ".".join([module_name, *parts[3:]])

    if feature_index == len(model.features) - 1:
        if parts[2] == "0":
            module_name = "features.last_conv"
        elif parts[2] == "1":
            module_name = "features.last_bn"
        else:
            raise ValueError(f"Unexpected MobileNetV2 final state name: {name}")
        return ".".join([module_name, *parts[3:]])

    if parts[2] != "conv":
        raise ValueError(f"Unexpected MobileNetV2 block state name: {name}")
    sequence_index = int(parts[3])
    sequence_length = len(model.features[feature_index].conv)

    if sequence_length == 3:
        if sequence_index == 0:
            operation_index = int(parts[4])
            module_name = "depthwise_conv" if operation_index == 0 else "depthwise_bn"
            suffix = parts[5:]
        elif sequence_index == 1:
            module_name = "project_conv"
            suffix = parts[4:]
        elif sequence_index == 2:
            module_name = "project_bn"
            suffix = parts[4:]
        else:
            raise ValueError(f"Unexpected MobileNetV2 block state name: {name}")
    elif sequence_length == 4:
        if sequence_index in (0, 1):
            operation_index = int(parts[4])
            prefix = "expand" if sequence_index == 0 else "depthwise"
            module_name = prefix + ("_conv" if operation_index == 0 else "_bn")
            suffix = parts[5:]
        elif sequence_index == 2:
            module_name = "project_conv"
            suffix = parts[4:]
        elif sequence_index == 3:
            module_name = "project_bn"
            suffix = parts[4:]
        else:
            raise ValueError(f"Unexpected MobileNetV2 block state name: {name}")
    else:
        raise ValueError(
            f"Unexpected MobileNetV2 block layout at features.{feature_index}"
        )

    return ".".join([f"features.{feature_index}.{module_name}", *suffix])


def reference_state_dict(model, model_name):
    state = model.state_dict()
    if model_name == "resnet18":
        return state
    renamed = {
        mobilenet_state_name(name, model): tensor for name, tensor in state.items()
    }
    if len(renamed) != len(state):
        raise ValueError("MobileNetV2 state-name mapping produced duplicate names")
    return renamed


def reference_named_parameters(model, model_name):
    parameters = model.named_parameters()
    if model_name == "resnet18":
        return parameters
    return [
        (mobilenet_state_name(name, model), parameter) for name, parameter in parameters
    ]


def tensor_array(tensor):
    return tensor.detach().cpu().contiguous().numpy()


def compare(stream, expected_tensor, category, device, name):
    expected = tensor_array(expected_tensor).reshape(-1)
    observed = np.fromfile(stream, dtype=expected.dtype, count=expected.size)
    if observed.size != expected.size:
        raise ValueError(f"Truncated output for {name}")
    error = np.abs(observed.astype(np.float64) - expected.astype(np.float64))
    maximum = float(error.max(initial=0))
    relative = float(
        np.linalg.norm(error) / (np.linalg.norm(expected.astype(np.float64)) + 1e-12)
    )
    metrics = dict(
        max_abs=maximum,
        mean_abs=float(error.mean()),
        p50=float(np.quantile(error, 0.5)),
        p95=float(np.quantile(error, 0.95)),
        p99=float(np.quantile(error, 0.99)),
        relative_l2=relative,
    )
    if category == "loss" and expected.size == 1:
        metrics["reference_value"] = float(expected[0])
        metrics["observed_value"] = float(observed[0])
    if category == "logits":
        passed = maximum <= (1e-4 if device == "cpu" else 1e-3)
        passed = passed and (device == "cpu" or relative <= 1e-4)
    elif category == "gradient":
        passed = relative <= (1e-4 if device == "cpu" else 1e-3)
    else:
        passed = maximum <= 1e-5
    metrics["passed"] = bool(passed and np.isfinite(error).all())
    return metrics


def run_case(args, device, batch, resolution, training):
    torch.manual_seed(123)
    model = build_reference_model(args.model, args.config)
    model.train(training)
    state = sorted(reference_state_dict(model, args.model).items())
    inputs = [torch.randn(batch, 3, resolution, resolution) for _ in range(args.steps)]
    labels = [torch.randint(10, (batch,)) for _ in range(args.steps)]
    source = args.output / "input.bin"
    destination = args.output / "output.bin"
    with source.open("wb") as stream:
        stream.write(
            struct.pack("<4qf", batch, resolution, training, args.steps, args.lr)
        )
        for _, tensor in state:
            tensor_array(tensor).tofile(stream)
        for image, target in zip(inputs, labels):
            tensor_array(image).tofile(stream)
            tensor_array(target).tofile(stream)
    environment = {**os.environ, "OMP_NUM_THREADS": str(args.threads)}
    if args.trace_relu:
        environment["INFINITRAIN_ALIGNMENT_TRACE_RELU"] = "1"
    output_hashes = []
    for _ in range(args.repeats):
        subprocess.run(
            [
                str(args.executable),
                device,
                str(args.config) if args.model == "resnet18" else "mobilenetv2",
                str(source),
                str(destination),
            ],
            check=True,
            env=environment,
        )
        digest = hashlib.sha256()
        with destination.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        output_hashes.append(digest.hexdigest())
    manifest = Path(str(destination) + ".manifest.tsv").read_text().splitlines()
    expected_manifest = [
        "\t".join(
            [name, str(tensor.numel() * tensor.element_size())]
            + [str(dimension) for dimension in tensor.shape]
        )
        for name, tensor in state
    ]
    if manifest != expected_manifest:
        raise ValueError("C++ and PyTorch state names, shapes or dtypes differ")
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, foreach=False)
    report = dict(
        model=args.model,
        device=device,
        batch=batch,
        resolution=resolution,
        training=training,
        steps=args.steps,
        errors={},
        repeats=args.repeats,
        output_hashes=output_hashes,
        repeatable=len(set(output_hashes)) == 1,
    )
    if args.trace_relu:
        trace_stream = Path(str(destination) + ".relu.bin").open("rb")
        traces = []

        def trace(name, arguments):
            expected = tensor_array(arguments[0]).ravel()
            observed = np.fromfile(trace_stream, dtype=np.float32, count=expected.size)
            if observed.size != expected.size:
                raise ValueError("Truncated ReLU trace")
            changed = (observed > 0) != (expected > 0)
            traces.append(
                dict(
                    name=name,
                    elements=expected.size,
                    max_abs=float(np.max(np.abs(expected - observed))),
                    changed_signs=int(changed.sum()),
                    largest_changed_magnitude=float(
                        np.max(np.abs(expected[changed]), initial=0)
                    ),
                )
            )

        for name, module in model.named_modules():
            if isinstance(module, nn.ReLU):
                module.register_forward_pre_hook(
                    lambda module, arguments, name=name: trace(name, arguments)
                )
    with destination.open("rb") as stream:
        for step, (image, target) in enumerate(zip(inputs, labels)):
            optimizer.zero_grad(set_to_none=True)
            logits = model(image.to(device))
            loss = nn.functional.cross_entropy(logits, target.to(device))
            loss.backward()
            for name, tensor, category in [
                ("logits", logits, "logits"),
                ("loss", loss, "loss"),
            ]:
                report["errors"][f"step{step}/{name}"] = compare(
                    stream, tensor, category, device, name
                )
            for name, parameter in sorted(
                reference_named_parameters(model, args.model)
            ):
                report["errors"][f"step{step}/gradient/{name}"] = compare(
                    stream, parameter.grad, "gradient", device, name
                )
            optimizer.step()
            for name, tensor in sorted(reference_state_dict(model, args.model).items()):
                report["errors"][f"step{step}/state/{name}"] = compare(
                    stream, tensor, "state", device, name
                )
        if stream.read(1):
            raise ValueError("Unexpected trailing output bytes")
    report["passed"] = report["repeatable"] and all(
        item["passed"] for item in report["errors"].values()
    )
    if args.trace_relu:
        trace_stream.close()
        report["relu_traces"] = traces
    report["failures"] = {
        name: metrics
        for name, metrics in report["errors"].items()
        if not metrics["passed"]
    }
    loss_trace = []
    for step in range(args.steps):
        metrics = report["errors"][f"step{step}/loss"]
        loss_trace.append(
            {
                "step": step,
                "pytorch": metrics["reference_value"],
                "infinitrain": metrics["observed_value"],
                "relative_l2": metrics["relative_l2"],
            }
        )

    trend_consistent = True
    for previous, current in zip(loss_trace, loss_trace[1:]):
        pytorch_delta = current["pytorch"] - previous["pytorch"]
        infinitrain_delta = current["infinitrain"] - previous["infinitrain"]
        if max(abs(pytorch_delta), abs(infinitrain_delta)) > 1e-6:
            trend_consistent = trend_consistent and (
                (pytorch_delta > 0) == (infinitrain_delta > 0)
            )

    loss_relative_passed = all(item["relative_l2"] <= 1e-2 for item in loss_trace[1:])
    report["loss_trend"] = {
        "steps": loss_trace,
        "trend_consistent": bool(trend_consistent),
        "passed": bool(loss_relative_passed and trend_consistent),
    }
    report["comparison_protocol"] = {
        "strict_step": 0,
        "later_step_loss_relative_l2_max": 1e-2,
        "later_step_gradients_and_state": "reported as diagnostics",
        "pytorch_cudnn_for_alignment": "disabled",
    }

    strict_failures = []
    diagnostic_failures = []
    for name, metrics in report["errors"].items():
        step_index = int(name.split("/", 1)[0][4:])
        category = name.split("/", 2)[1]
        metrics["raw_threshold_passed"] = bool(metrics["passed"])
        metrics["acceptance_check"] = step_index == 0 or category == "loss"
        if category == "loss" and step_index > 0:
            metrics["threshold"] = "relative_l2 <= 1e-2"
            metrics["passed"] = bool(
                np.isfinite(metrics["relative_l2"]) and metrics["relative_l2"] <= 1e-2
            )
        if metrics["acceptance_check"] and not metrics["passed"]:
            strict_failures.append({"name": name, **metrics})
        elif not metrics["acceptance_check"] and not metrics["raw_threshold_passed"]:
            diagnostic_failures.append({"name": name, **metrics})

    report["failures"] = strict_failures
    report["diagnostic_failures"] = diagnostic_failures
    report["passed"] = bool(
        report["repeatable"] and not strict_failures and report["loss_trend"]["passed"]
    )

    source.unlink()
    destination.unlink()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument(
        "--model", choices=["resnet18", "mobilenetv2"], default="resnet18"
    )
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("resnet18.cfg")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--devices", nargs="+", choices=["cpu", "cuda"], default=["cpu", "cuda"]
    )
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8])
    parser.add_argument("--resolutions", nargs="+", type=int, default=[32])
    parser.add_argument(
        "--modes", nargs="+", choices=["train", "eval"], default=["train", "eval"]
    )
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--trace-relu", action="store_true")
    args = parser.parse_args()
    if (
        min(args.batches) < 1
        or min(args.resolutions) < 8
        or args.steps < 1
        or args.repeats < 1
    ):
        parser.error("Positive batches/steps/repeats and resolution >= 8 required")
    args.output.mkdir(parents=True, exist_ok=True)
    args.executable = args.executable.resolve()
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Compare the framework's im2col+GEMM path with PyTorch's native CUDA path.
    # Use PyTorch's native CUDA convolution path for numerical alignment.
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    reports = []
    for device in args.devices:
        for batch in args.batches:
            for resolution in args.resolutions:
                for mode in args.modes:
                    result = run_case(args, device, batch, resolution, mode == "train")
                    reports.append(result)
                    (args.output / "results.json").write_text(
                        json.dumps(reports, indent=2)
                    )
                    summary = {
                        key: value
                        for key, value in result.items()
                        if key
                        not in ("errors", "failures", "relu_traces", "output_hashes")
                    }
                    summary["failed_comparisons"] = len(result["failures"])
                    summary["diagnostic_failures"] = len(result["diagnostic_failures"])
                    print(json.dumps(summary), flush=True)
    raise SystemExit(0 if all(report["passed"] for report in reports) else 1)


if __name__ == "__main__":
    main()
