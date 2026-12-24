"""Compare one saved InfiniTrain CIFAR-10 training step against PyTorch FP32."""

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class BasicBlock(nn.Module):
    def __init__(self, in_channels, channels, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()
        if stride != 1 or in_channels != channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(channels),
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x):
        residual = self.downsample(x)
        x = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(x)) + residual)


class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.layer1 = self._stage(64, 64, 1)
        self.layer2 = self._stage(64, 128, 2)
        self.layer3 = self._stage(128, 256, 2)
        self.layer4 = self._stage(256, 512, 2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, 10)

    @staticmethod
    def _stage(in_channels, channels, stride):
        return nn.Sequential(
            BasicBlock(in_channels, channels, stride), BasicBlock(channels, channels, 1)
        )

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        for stage in (self.layer1, self.layer2, self.layer3, self.layer4):
            x = stage(x)
        return self.fc(self.avgpool(x).flatten(1))


def conv_bn_relu6(in_channels, channels, kernel, stride, groups=1):
    return [
        nn.Conv2d(
            in_channels,
            channels,
            kernel,
            stride,
            kernel // 2,
            groups=groups,
            bias=False,
        ),
        nn.BatchNorm2d(channels),
        nn.ReLU6(),
    ]


class InvertedResidual(nn.Module):
    def __init__(self, in_channels, channels, stride, expansion):
        super().__init__()
        expanded = in_channels * expansion
        layers = []
        if expansion != 1:
            layers.extend(conv_bn_relu6(in_channels, expanded, 1, 1))
        layers.extend(conv_bn_relu6(expanded, expanded, 3, stride, expanded))
        layers.extend(
            [nn.Conv2d(expanded, channels, 1, bias=False), nn.BatchNorm2d(channels)]
        )
        self.conv = nn.Sequential(*layers)
        self.residual = stride == 1 and in_channels == channels

    def forward(self, x):
        output = self.conv(x)
        return output + x if self.residual else output


class MobileNetV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1, self.bn1, self.relu = conv_bn_relu6(3, 32, 3, 1)
        stages = (
            (1, 16, 1, 1),
            (6, 24, 2, 1),
            (6, 32, 3, 2),
            (6, 64, 4, 2),
            (6, 96, 3, 1),
            (6, 160, 3, 2),
            (6, 320, 1, 1),
        )
        layers = []
        in_channels = 32
        for expansion, channels, blocks, stride in stages:
            for block in range(blocks):
                layers.append(
                    InvertedResidual(
                        in_channels, channels, stride if block == 0 else 1, expansion
                    )
                )
                in_channels = channels
        layers.extend(conv_bn_relu6(in_channels, 1280, 1, 1))
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(1280, 10)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        return self.fc(self.avgpool(self.features(x)).flatten(1))


def read_exact(stream, length):
    data = stream.read(length)
    if len(data) != length:
        raise ValueError(f"Truncated checkpoint: {stream.name}")
    return data


def read_checkpoint(path):
    if sys.byteorder != "little":
        raise ValueError("This reader expects a little-endian host")
    tensors = {}
    with path.open("rb") as stream:
        magic, version, count = struct.unpack("<4sII", read_exact(stream, 12))
        if magic != b"CKPT" or version != 1:
            raise ValueError(f"Unsupported checkpoint format: {path}")
        for _ in range(count):
            (length,) = struct.unpack("<I", read_exact(stream, 4))
            name = read_exact(stream, length).decode()
            dtype, rank = struct.unpack("<bI", read_exact(stream, 5))
            shape = struct.unpack(f"<{rank}q", read_exact(stream, 8 * rank))
            (nbytes,) = struct.unpack("<Q", read_exact(stream, 8))
            if dtype not in (1, 11):
                raise ValueError(f"Unsupported dtype {dtype}: {name}")
            expected = math.prod(shape) * (1 if dtype == 1 else 4)
            if nbytes != expected or name in tensors:
                raise ValueError(f"Invalid checkpoint entry: {name}")
            data = bytearray(read_exact(stream, nbytes))
            tensor_dtype = torch.uint8 if dtype == 1 else torch.float32
            tensors[name] = torch.frombuffer(data, dtype=tensor_dtype).reshape(shape)
        if stream.read(1):
            raise ValueError(f"Unexpected trailing data: {path}")
    return tensors


def tensor_error(actual, reference):
    expected = reference.detach().cpu()
    if actual.shape != expected.shape:
        raise ValueError(f"Shape mismatch: {actual.shape} vs {expected.shape}")
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise ValueError("Non-finite data in parity comparison")
    error = (actual - expected).abs().flatten()
    return error, expected.flatten()


def summarize(errors, references):
    sorted_errors = torch.cat(errors).sort().values

    def percentile(fraction):
        index = math.ceil(fraction * sorted_errors.numel()) - 1
        return sorted_errors[index].item()

    delta_squared = sum(
        torch.sum(item.square(), dtype=torch.float64).item() for item in errors
    )
    ref_squared = sum(
        torch.sum(item.square(), dtype=torch.float64).item() for item in references
    )
    return {
        "count": sorted_errors.numel(),
        "max_abs": sorted_errors[-1].item(),
        "mean_abs": sorted_errors.mean(dtype=torch.float64).item(),
        "p50_abs": percentile(0.50),
        "p95_abs": percentile(0.95),
        "p99_abs": percentile(0.99),
        "relative_l2": math.sqrt(delta_squared) / (math.sqrt(ref_squared) + 1e-12),
    }


def compare(actual, reference):
    if actual.keys() != reference.keys():
        raise ValueError(f"Checkpoint keys differ: {actual.keys() ^ reference.keys()}")
    errors, expected, per_tensor = [], [], {}
    for name in sorted(actual):
        error, target = tensor_error(actual[name], reference[name])
        errors.append(error)
        expected.append(target)
        delta_norm = torch.linalg.vector_norm(error.double()).item()
        ref_norm = torch.linalg.vector_norm(target.double()).item()
        per_tensor[name] = {
            "max_abs": error.max().item(),
            "relative_l2": delta_norm / (ref_norm + 1e-12),
        }
    return {"summary": summarize(errors, expected), "per_tensor": per_tensor}


def capture_relu_inputs(model):
    activations = {}

    def hook_for(name):
        calls = 0

        def capture(_module, inputs):
            nonlocal calls
            activations[f"{name}.{calls}"] = inputs[0].detach()
            calls += 1

        return capture

    for name, module in model.named_modules():
        if isinstance(module, (nn.ReLU, nn.ReLU6)):
            module.register_forward_pre_hook(hook_for(name))
    return activations


def compare_relu_masks(actual, reference, clipped):
    if actual.keys() != reference.keys():
        raise ValueError(f"ReLU trace keys differ: {actual.keys() ^ reference.keys()}")
    mismatches = {}
    for name, actual_input in actual.items():
        reference_input = reference[name].cpu()
        if actual_input.shape != reference_input.shape:
            raise ValueError(f"ReLU trace shape differs: {name}")
        actual_mask = actual_input > 0
        reference_mask = reference_input > 0
        if clipped:
            actual_mask &= actual_input < 6
            reference_mask &= reference_input < 6
        different = actual_mask != reference_mask
        count = torch.count_nonzero(different).item()
        if count:
            mismatches[name] = {
                "count": count,
                "max_abs_infinitrain_input": actual_input[different].abs().max().item(),
                "max_abs_pytorch_input": reference_input[different].abs().max().item(),
            }
    return mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump", type=Path)
    parser.add_argument(
        "--model", choices=("resnet18", "mobilenet_v2"), default="resnet18"
    )
    parser.add_argument("--infinitrain-device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--reference-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = ResNet18() if args.model == "resnet18" else MobileNetV2()
    initial = read_checkpoint(args.dump / "before.bin")
    model_keys = {
        name for name in model.state_dict() if not name.endswith(".num_batches_tracked")
    }
    if initial.keys() != model_keys:
        raise ValueError(f"Model state differs: {initial.keys() ^ model_keys}")
    missing, unexpected = model.load_state_dict(initial, strict=False)
    if unexpected or any(not key.endswith(".num_batches_tracked") for key in missing):
        raise ValueError(f"Unexpected load result: {missing}, {unexpected}")
    model.to(args.reference_device).train()
    reference_relu_inputs = capture_relu_inputs(model)

    batch = read_checkpoint(args.dump / "batch.bin")
    images = batch["images"].to(args.reference_device)
    labels = batch["labels"].view(-1).to(args.reference_device, dtype=torch.long)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    logits = model(images)
    loss = F.cross_entropy(logits, labels)
    loss.backward()

    result = read_checkpoint(args.dump / "result.bin")
    grads = read_checkpoint(args.dump / "grads.bin")
    parameter_grads = {
        name: parameter.grad for name, parameter in model.named_parameters()
    }
    optimizer.step()
    updated = read_checkpoint(args.dump / "after.bin")
    state = model.state_dict()
    parameter_names = {name for name, _ in model.named_parameters()}
    buffer_names = model_keys - parameter_names

    groups = {
        "logits": compare({"logits": result["logits"]}, {"logits": logits}),
        "loss": compare({"loss": result["loss"]}, {"loss": loss}),
        "gradients": compare(grads, parameter_grads),
        "updated_parameters": compare(
            {name: updated[name] for name in parameter_names},
            {name: state[name] for name in parameter_names},
        ),
        "running_statistics": compare(
            {name: updated[name] for name in buffer_names},
            {name: state[name] for name in buffer_names},
        ),
    }
    is_cuda = args.infinitrain_device == "cuda"
    thresholds = {
        "logits": {"max_abs": 1e-3 if is_cuda else 1e-4},
        "loss": {"max_abs": 1e-5},
        "gradients": {"relative_l2": 1e-3 if is_cuda else 1e-4},
        "updated_parameters": {"max_abs": 1e-5},
        "running_statistics": {"max_abs": 1e-5},
    }
    if is_cuda:
        thresholds["logits"]["relative_l2"] = 1e-4
    print(
        f"{args.model} InfiniTrain {args.infinitrain_device}; "
        f"PyTorch {torch.__version__} {args.reference_device}"
    )
    passed = True
    for name, group in groups.items():
        actual = group["summary"]
        group["thresholds"] = thresholds[name]
        group["passed"] = all(
            actual[metric] <= limit for metric, limit in thresholds[name].items()
        )
        passed &= group["passed"]
        status = "PASS" if group["passed"] else "FAIL"
        print(
            f"{name:20} {status} max_abs={actual['max_abs']:.6g} "
            f"relative_l2={actual['relative_l2']:.6g}"
        )
    report = {
        "model": args.model,
        "infinitrain_device": args.infinitrain_device,
        "reference_device": args.reference_device,
        "torch_version": torch.__version__,
        "lr": args.lr,
        "images_shape": list(images.shape),
        "passed": passed,
        "groups": groups,
    }
    trace = args.dump / "relu_inputs.bin"
    if trace.is_file():
        mismatches = compare_relu_masks(
            read_checkpoint(trace), reference_relu_inputs, args.model == "mobilenet_v2"
        )
        report["relu_mask_mismatches"] = mismatches
        count = sum(item["count"] for item in mismatches.values())
        print(f"ReLU gradient-mask differences: {count}")
    (args.dump / "parity-report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
