#!/usr/bin/env python3
"""Compare CIFAR-10 model outputs, gradients, and updates with PyTorch."""

import argparse
import json
import math
import platform
import struct
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2, resnet18

MAGIC = 0x54504B43
DTYPE_CODES = {torch.float32: 11, torch.int64: 8}
MODEL_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "example" / "cifar10" / "model_config.json"
)


def load_model_config():
    return json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))


def default_init(name):
    return "training" if name == "mobilenetv2" else "torchvision"


def make_model(name, *, nonzero_residual=False, init=None):
    init = init or default_init(name)
    cfg = load_model_config()
    num_classes = cfg["num_classes"]
    if name == "resnet18":
        rn = cfg["resnet18"]
        model = resnet18(
            weights=None,
            zero_init_residual=rn["zero_init_residual"] and not nonzero_residual,
        )
        model.conv1 = nn.Conv2d(
            rn["stem_in_channels"],
            rn["stem_out_channels"],
            rn["stem_kernel_size"],
            stride=rn["stem_stride"],
            padding=rn["stem_padding"],
            bias=False,
        )
        model.maxpool = nn.Identity()
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        mv2 = cfg["mobilenetv2"]
        model = mobilenet_v2(
            weights=None,
            width_mult=mv2["width_mult"],
            inverted_residual_setting=mv2["inverted_residual_setting"],
        )
        model.classifier[0] = nn.Identity()
        model.classifier[1] = nn.Linear(mv2["last_channel"], num_classes)
        if init == "training":
            nn.init.constant_(model.features[-1][1].weight, mv2["relu6_bn_scale"])
            nn.init.constant_(model.features[-1][1].bias, mv2["head_bn_bias"])
            for block in model.features[1:-1]:
                # Expansion (when present) and depthwise Conv-BN-ReLU6.
                for layer in block.conv[:-2]:
                    bn = layer[1]
                    nn.init.constant_(bn.weight, mv2["relu6_bn_scale"])
                    nn.init.constant_(bn.bias, mv2["relu6_bn_bias"])
                if block.use_res_connect:
                    nn.init.constant_(block.conv[-1].weight, mv2["residual_bn_scale"])
    if init == "training":
        # Match the training example's fan-in uniform convolution weights.
        for layer in model.modules():
            if isinstance(layer, nn.Conv2d):
                layer.reset_parameters()
    return model


def write_state_dict(path, state):
    with path.open("wb") as output:
        output.write(struct.pack("<III", MAGIC, 1, len(state)))
        for name, tensor in state.items():
            tensor = tensor.detach().cpu()
            if name.endswith("num_batches_tracked"):
                tensor = tensor.reshape(1)
            value = tensor.contiguous().numpy()
            name_bytes = name.encode("utf-8")
            output.write(struct.pack("<I", len(name_bytes)))
            output.write(name_bytes)
            output.write(struct.pack("<bI", DTYPE_CODES[tensor.dtype], value.ndim))
            output.write(struct.pack(f"<{value.ndim}q", *value.shape))
            payload = value.tobytes(order="C")
            output.write(struct.pack("<Q", len(payload)))
            output.write(payload)


def read_state_dict(path):
    data = memoryview(path.read_bytes())
    magic, version, count = struct.unpack_from("<III", data)
    if (magic, version) != (MAGIC, 1):
        raise ValueError(f"Invalid InfiniTrain state-dict file: {path}")
    offset = 12
    result = {}
    for _ in range(count):
        name_length = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        name = bytes(data[offset : offset + name_length]).decode("utf-8")
        offset += name_length
        dtype_code, ndim = struct.unpack_from("<bI", data, offset)
        offset += 5
        shape = struct.unpack_from(f"<{ndim}q", data, offset)
        offset += ndim * 8
        size = struct.unpack_from("<Q", data, offset)[0]
        offset += 8
        dtype = np.dtype("<f4") if dtype_code == 11 else np.dtype("<i8")
        result[name] = np.frombuffer(data[offset : offset + size], dtype=dtype).reshape(
            shape
        )
        offset += size
    if offset != len(data):
        raise ValueError(f"Trailing bytes in InfiniTrain state-dict file: {path}")
    return result


def tensor_map(values, prefix=""):
    result = {}
    for name, value in values.items():
        result[prefix + name] = value.detach().cpu().clone()
    return result


def comparison(actual, expected):
    actual = np.asarray(actual, dtype=np.float64).reshape(-1)
    expected = np.asarray(expected, dtype=np.float64).reshape(-1)
    if actual.size != expected.size:
        raise ValueError(f"Element count mismatch: {actual.size} vs {expected.size}")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("Non-finite tensor in numerical comparison")
    difference = np.abs(actual - expected)
    return {
        "elements": int(actual.size),
        "max_abs": float(difference.max(initial=0.0)),
        "mean_abs": float(difference.mean()) if difference.size else 0.0,
        "p50_abs": float(np.percentile(difference, 50)) if difference.size else 0.0,
        "p90_abs": float(np.percentile(difference, 90)) if difference.size else 0.0,
        "p99_abs": float(np.percentile(difference, 99)) if difference.size else 0.0,
        "relative_l2": float(
            np.linalg.norm(actual - expected) / (np.linalg.norm(expected) + 1e-12)
        ),
    }


def check_metrics(name, actual, expected, maximum, failures, relative=None):
    metrics = comparison(actual, expected)
    if metrics["max_abs"] > maximum:
        failures.append(f"{name}: max_abs {metrics['max_abs']:.6g} > {maximum:g}")
    if relative is not None and metrics["relative_l2"] > relative:
        failures.append(
            f"{name}: relative_l2 {metrics['relative_l2']:.6g} > {relative:g}"
        )
    return metrics


def flatten_state(values, prefix=None):
    names = sorted(name for name in values if prefix is None or name.startswith(prefix))
    return np.concatenate([np.asarray(values[name]).reshape(-1) for name in names])


def worst_tensor_differences(actual, expected, limit=12):
    differences = []
    if actual.keys() != expected.keys():
        raise ValueError(
            "State-dict keys differ. "
            f"Missing={sorted(expected.keys() - actual.keys())[:8]}, "
            f"unexpected={sorted(actual.keys() - expected.keys())[:8]}"
        )
    for name in actual:
        metrics = comparison(actual[name], expected[name])
        differences.append({"name": name, **metrics})
    return sorted(differences, key=lambda item: item["max_abs"], reverse=True)[:limit]


def diagnose_relu6(model, images, labels, output, infini_gradients):
    """Isolate the effect of ReLU6 boundary crossings in a separate backward pass."""
    initial = read_state_dict(output / "initial_weights.bin")
    model.load_state_dict(
        {
            name: torch.from_numpy(initial[name].copy()).reshape(t.shape)
            for name, t in model.state_dict().items()
        }
    )
    model.zero_grad(set_to_none=True)
    counts = {"elements": 0, "different_masks": 0}

    def backward_with_mask(mask):
        def hook(module, grad_input, grad_output):
            return (grad_output[0] * mask.reshape_as(grad_output[0]),)

        return hook

    for name, layer in model.named_modules():
        if not isinstance(layer, nn.ReLU6):
            continue
        actual = np.fromfile(
            output / "infinitrain" / "activations" / f"{name}.bin", dtype="<f4"
        )
        expected = np.fromfile(
            output / "torch_activations" / f"{name}.bin", dtype="<f4"
        )
        mask = (actual > 0) & (actual < 6)
        counts["elements"] += mask.size
        counts["different_masks"] += int(
            np.count_nonzero(mask != ((expected > 0) & (expected < 6)))
        )
        layer.inplace = False
        layer.register_full_backward_hook(
            backward_with_mask(torch.from_numpy(mask).to(images.device))
        )
    F.cross_entropy(model(images), labels).backward()
    gradients = tensor_map(
        {name: p.grad for name, p in model.named_parameters()}, prefix="grad/"
    )
    counts["gradient_relative_l2_with_shared_mask"] = comparison(
        flatten_state(infini_gradients, "grad/"), flatten_state(gradients, "grad/")
    )["relative_l2"]
    return counts


def run(args):
    # NNPACK can select a different convolution algorithm on ARM. Keep the
    # reference in FP32 and isolate the backend setting to this comparison.
    if args.device == "cpu" and not args.allow_nnpack:
        with torch.backends.nnpack.flags(enabled=False):
            compare_model(args)
    else:
        compare_model(args)


def compare_model(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    init = args.init or default_init(args.model)
    model = make_model(args.model, nonzero_residual=args.nonzero_residual, init=init)
    model = model.to(device=device, dtype=torch.float32)
    model.train()
    write_state_dict(output / "initial_weights.bin", model.state_dict())

    generator = torch.Generator().manual_seed(args.seed + 17)
    images = torch.randn(
        args.batch_size, 3, args.height, args.width, generator=generator
    ).to(device)
    labels = torch.randint(
        0, 10, (args.batch_size,), generator=generator, dtype=torch.int64
    ).to(device)
    images.cpu().contiguous().numpy().tofile(output / "input.bin")
    labels.cpu().contiguous().numpy().tofile(output / "labels.bin")

    model.eval()
    with torch.no_grad():
        torch_eval_logits = model(images).detach().cpu().numpy()
    model.train()

    capture_features = args.dump_features
    capture_gradients = False
    torch_features = {}
    torch_grad_activations = {}
    handles = []
    if args.dump_features and args.model == "mobilenetv2":
        activation_dir = output / "torch_activations"
        activation_dir.mkdir(exist_ok=True)
        for name, module in model.named_modules():
            if not name.startswith("features."):
                continue

            def save_feature(_module, _inputs, result, module_name=name):
                if capture_features:
                    value = result.detach().cpu().contiguous().numpy().copy()
                    torch_features[module_name] = value
                    value.tofile(activation_dir / f"{module_name}.bin")

            handles.append(module.register_forward_hook(save_feature))
    if args.dump_gradients and args.model == "mobilenetv2":
        gradient_dir = output / "torch_grad_activations"
        gradient_dir.mkdir(exist_ok=True)
        for name, module in model.named_modules():
            if not name.startswith("features."):
                continue

            def register_gradient_hook(_module, _inputs, result, module_name=name):
                if not capture_gradients or not isinstance(result, torch.Tensor):
                    return

                def save_gradient(gradient):
                    value = gradient.detach().cpu().contiguous().numpy().copy()
                    torch_grad_activations[module_name] = value
                    value.tofile(gradient_dir / f"{module_name}.bin")

                result.register_hook(save_gradient)

            handles.append(module.register_forward_hook(register_gradient_hook))

    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4, foreach=False
    )
    capture_gradients = args.dump_gradients
    logits = model(images)
    capture_features = False
    capture_gradients = False
    logits.retain_grad()
    loss = F.cross_entropy(logits, labels)
    loss.backward()

    torch_logits = logits.detach().cpu().numpy()
    torch_logits_gradient = logits.grad.detach().cpu().numpy()
    torch_logits_gradient.tofile(output / "torch_logits_gradient.bin")
    torch_loss = [float(loss.detach().cpu())]
    gradients = tensor_map(
        {name: parameter.grad for name, parameter in model.named_parameters()},
        prefix="grad/",
    )
    running_stats = tensor_map(
        {
            name: value
            for name, value in model.named_buffers()
            if "running_" in name or name.endswith("num_batches_tracked")
        }
    )
    write_state_dict(output / "torch_running_stats.bin", running_stats)
    write_state_dict(output / "torch_gradients.bin", gradients)

    optimizer.step()
    torch_parameters = tensor_map(dict(model.named_parameters()))
    write_state_dict(output / "torch_parameters_after_step.bin", torch_parameters)
    for _ in range(1, args.steps):
        optimizer.zero_grad(set_to_none=True)
        next_logits = model(images)
        next_loss = F.cross_entropy(next_logits, labels)
        torch_loss.append(float(next_loss.detach().cpu()))
        next_loss.backward()
        optimizer.step()

    infini_command = [
        args.executable,
        f"--model={args.model}",
        f"--device={args.device}",
        f"--weights={output / 'initial_weights.bin'}",
        f"--input={output / 'input.bin'}",
        f"--labels={output / 'labels.bin'}",
        f"--output={output / 'infinitrain'}",
        f"--batch_size={args.batch_size}",
        f"--height={args.height}",
        f"--width={args.width}",
        f"--num_steps={args.steps}",
    ]
    if args.dump_features:
        infini_command.append("--dump_features")
    if args.dump_gradients:
        infini_command.append("--dump_gradients")
    subprocess.run(infini_command, check=True)
    infini_dir = output / "infinitrain"
    infini_eval_logits = np.fromfile(infini_dir / "eval_logits.bin", dtype="<f4")
    infini_logits = np.fromfile(infini_dir / "logits.bin", dtype="<f4")
    infini_logits_gradient = np.fromfile(
        infini_dir / "logits_gradient.bin", dtype="<f4"
    )
    infini_losses = np.fromfile(infini_dir / "losses.bin", dtype="<f4")
    infini_gradients = read_state_dict(infini_dir / "gradients.bin")
    infini_running = read_state_dict(infini_dir / "running_stats.bin")
    state = read_state_dict(infini_dir / "parameters_after_step.bin")
    infini_parameters = {k: v for k, v in state.items() if k not in running_stats}

    failures = []
    is_cuda = args.device == "cuda"
    logits_max = 1e-3 if is_cuda else 1e-4
    logits_relative = 1e-4 if is_cuda else None
    gradient_relative = 1e-3 if is_cuda else 1e-4
    metrics = {
        "model": args.model,
        "init": init,
        "nonzero_residual": args.nonzero_residual,
        "seed": args.seed,
        "device": args.device,
        "architecture": platform.machine(),
        "nnpack_disabled_for_comparison": args.device == "cpu"
        and not args.allow_nnpack,
        "batch_size": args.batch_size,
        "resolution": [args.height, args.width],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "eval_logits": check_metrics(
            "evaluation logits",
            infini_eval_logits,
            torch_eval_logits,
            logits_max,
            failures,
            logits_relative,
        ),
        "logits": check_metrics(
            "logits", infini_logits, torch_logits, logits_max, failures, logits_relative
        ),
        "logits_gradient": check_metrics(
            "logits gradient",
            infini_logits_gradient,
            torch_logits_gradient,
            logits_max,
            failures,
            logits_relative,
        ),
        "loss": check_metrics(
            "loss", infini_losses[:1], torch_loss[:1], 1e-5, failures
        ),
        "gradients": check_metrics(
            "gradients",
            flatten_state(infini_gradients, "grad/"),
            flatten_state(gradients, "grad/"),
            math.inf,
            failures,
            gradient_relative,
        ),
        "optimizer_step_parameters": check_metrics(
            "optimizer parameters",
            flatten_state(infini_parameters),
            flatten_state(torch_parameters),
            1e-5,
            failures,
        ),
        "batch_norm_running_stats": check_metrics(
            "BatchNorm running stats",
            flatten_state(infini_running),
            flatten_state(running_stats),
            1e-5,
            failures,
        ),
        "multi_step_losses": check_metrics(
            "multi-step losses",
            infini_losses,
            torch_loss,
            math.inf,
            failures,
        ),
        "torch_losses": torch_loss,
        "infinitrain_losses": infini_losses.tolist(),
        "worst_parameter_differences": worst_tensor_differences(
            infini_parameters,
            read_state_dict(output / "torch_parameters_after_step.bin"),
        ),
        "worst_batch_norm_differences": worst_tensor_differences(
            infini_running, read_state_dict(output / "torch_running_stats.bin")
        ),
        "worst_gradient_differences": worst_tensor_differences(
            infini_gradients, read_state_dict(output / "torch_gradients.bin")
        ),
        "failures": failures,
    }
    if args.dump_features and args.model == "mobilenetv2":
        feature_metrics = {}
        for name, expected in sorted(torch_features.items()):
            actual = np.fromfile(
                infini_dir / "activations" / f"{name}.bin", dtype="<f4"
            )
            feature_metrics[name] = comparison(actual, expected)
        metrics["feature_activations"] = feature_metrics
        for handle in handles:
            handle.remove()
        metrics["relu6_diagnostic"] = diagnose_relu6(
            model, images, labels, output, infini_gradients
        )
    if args.dump_gradients and args.model == "mobilenetv2":
        gradient_metrics = {}
        for name, expected in sorted(torch_grad_activations.items()):
            actual = np.fromfile(
                infini_dir / "grad_activations" / f"{name}.bin", dtype="<f4"
            )
            gradient_metrics[name] = comparison(actual, expected)
        metrics["gradient_activations"] = gradient_metrics
    loss_relative = np.abs(infini_losses - np.asarray(torch_loss)) / np.maximum(
        np.abs(torch_loss), 1e-12
    )
    metrics["multi_step_loss_relative_errors"] = loss_relative.tolist()
    if np.any(loss_relative > 1e-2):
        failures.append(
            "multi-step loss relative error exceeds 1e-2 at steps "
            + ", ".join(str(i) for i in np.flatnonzero(loss_relative > 1e-2))
        )
        metrics["failures"] = failures

    metrics_path = output / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    if failures:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", required=True)
    parser.add_argument("--model", choices=("resnet18", "mobilenetv2"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--init",
        choices=("training", "torchvision"),
        help="Defaults to training for MobileNetV2 and torchvision for ResNet-18",
    )
    parser.add_argument(
        "--nonzero-residual",
        action="store_true",
        help="Reproduce the original ResNet-18 comparison without zeroing bn2.weight",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--height", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dump-features", action="store_true")
    parser.add_argument("--dump-gradients", action="store_true")
    parser.add_argument(
        "--allow-nnpack",
        action="store_true",
        help="Keep PyTorch's default CPU backend selection for diagnostics",
    )
    args = parser.parse_args()
    single_mobile = args.model == "mobilenetv2" and args.batch_size == 1
    default_side = 64 if single_mobile else 32
    if args.height is None:
        args.height = default_side
    if args.width is None:
        args.width = default_side
    if min(args.batch_size, args.height, args.width, args.threads, args.steps) < 1:
        parser.error(
            "Batch size, image dimensions, thread count and steps must be positive"
        )
    if single_mobile and max(args.height, args.width) <= 32:
        parser.error(
            "MobileNetV2 training BatchNorm needs more than one value per channel. "
            "Use --height 64 --width 64 or --batch-size 8."
        )
    run(args)


if __name__ == "__main__":
    main()
