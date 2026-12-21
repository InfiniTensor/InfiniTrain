"""Export and independently compare CIFAR ResNet-18 or MobileNetV2 fixtures."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from torch_baseline import model_for, normalize, records


def export(
    data,
    root,
    batch,
    replay=None,
    reference_device="cpu",
    name="resnet18",
    fixture=False,
    side=32,
    steps=2,
):
    torch.manual_seed(5090)
    torch.set_num_threads(2)
    torch.backends.mkldnn.enabled = fixture and reference_device == "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    memory_format = (
        torch.contiguous_format if reference_device == "cpu" else torch.channels_last
    )
    model = model_for(name, reference_device, memory_format)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.1, momentum=0.9, weight_decay=0.0005
    )
    images, labels = records(data, True)
    manifest = {}
    phase = ""

    def save(key, value):
        key = key.replace(".downsample.0.", ".projection.").replace(
            ".downsample.1.", ".projection_bn."
        )
        a = value.detach().cpu().contiguous().numpy()
        a.tofile(root / key)
        manifest[key] = [a.dtype.str, list(a.shape)]

    def hook(key):
        def record(module, inputs, value):
            save(phase + key, value.flatten(1) if key == "pool" else value)
            if (
                name == "mobilenet_v2"
                and value.requires_grad
                and key.startswith("features.")
            ):
                prefix = phase + key
                value.register_hook(lambda g: save(prefix + ".dy", g))

        return record

    if not fixture and name == "resnet18":
        for key in ["relu", "layer1", "layer2", "layer3", "layer4", "avgpool"]:
            getattr(model, key).register_forward_hook(
                hook({"relu": "stem", "avgpool": "pool"}.get(key, key))
            )
    elif not fixture:
        for index, feature in enumerate(model.features):
            feature.register_forward_hook(hook(f"features.{index}"))
    calls = {}

    def relu_hook(name, capped):
        def pre(module, inputs):
            idx = calls.get(name, 0)
            calls[name] = idx + 1
            key = phase + "relu_input." + name + "." + str(idx)
            x = inputs[0]
            save(key, x)
            if replay and torch.is_grad_enabled():
                # Replay only the derivative; retain PyTorch's own forward values.
                actual = np.fromfile(replay / key, np.float32).reshape(x.shape)
                mask = actual > 0
                if capped:
                    mask &= actual < 6
                module.replay_mask = torch.from_numpy(mask).to(x.device)

        return pre

    for key, mod in () if fixture else model.named_modules():
        if isinstance(mod, (torch.nn.ReLU, torch.nn.ReLU6)):
            capped = isinstance(mod, torch.nn.ReLU6)
            if replay:

                class Replay(torch.autograd.Function):
                    @staticmethod
                    def forward(ctx, t, mask, capped):
                        ctx.save_for_backward(mask)
                        return F.relu6(t) if capped else t.relu()

                    @staticmethod
                    def backward(ctx, g):
                        return g * ctx.saved_tensors[0], None, None

                def apply_relu(t, mod=mod, capped=capped):
                    if torch.is_grad_enabled():
                        return Replay.apply(t, mod.replay_mask, capped)
                    return F.relu6(t) if capped else t.relu()

                mod.forward = apply_relu
            mod.register_forward_pre_hook(relu_hook(key, capped))
    for key, value in model.state_dict().items():
        save("init." + key, value)
    if batch < 1 or steps < 1 or batch * steps > len(images):
        raise ValueError("Invalid fixture batch/step count")
    if fixture:
        (root / "input-shape.txt").write_text(f"{batch} {side} {steps}\n")
    for i in range(steps):
        x = normalize(images[i * batch : (i + 1) * batch])
        if side != 32:
            # Pixel replication yields a deterministic larger fixture.
            x = x.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
        y = labels[i * batch : (i + 1) * batch]
        if fixture:
            save(f"input.{i+1}.x", x)
            save(f"input.{i+1}.y", y)
        x = x.to(reference_device).requires_grad_()
        y = y.to(reference_device)

        def forward():
            calls.clear()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            save(phase + "logits", logits)
            save(phase + "loss", loss)
            return loss

        if i == 0:
            phase = "init_eval."
            model.eval()
            with torch.no_grad():
                forward()
        model.train()
        phase = f"{i+1}."
        optimizer.zero_grad()
        forward().backward()
        optimizer.step()
        save(phase + "dx", x.grad)
        for key, p in model.named_parameters():
            save(phase + "grad." + key, p.grad)
            save(phase + "sgd.m." + key, optimizer.state[p]["momentum_buffer"])
        for key, p in model.state_dict().items():
            save(phase + "state." + key, p)
        if i == 0:
            phase = "eval."
            model.eval()
            with torch.no_grad():
                forward()
            for key, p in model.named_buffers():
                save(phase + key, p)
    (root / "manifest.json").write_text(json.dumps(manifest))


def export_blocks(root):
    torch.manual_seed(5090)
    torch.set_num_threads(2)
    torch.backends.mkldnn.enabled = False
    model = model_for("mobilenet_v2", "cpu", torch.contiguous_format)
    manifest = {}
    shapes = []

    def save(key, value, compare=False):
        a = value.detach().contiguous().numpy()
        a.tofile(root / key)
        if compare:
            manifest[key] = [a.dtype.str, list(a.shape)]

    for key, value in model.state_dict().items():
        save("init." + key, value)
    shape = (2, 32, 32, 32)
    for index, block in enumerate(model.features[1:-1], start=1):
        key = f"features.{index}"
        shapes.append(f"{key} " + " ".join(map(str, shape)))
        x = torch.randn(shape, requires_grad=True)
        y = block(x)
        dy = torch.randn_like(y)
        y.backward(dy)
        save(key + ".x", x)
        save(key + ".upstream", dy)
        save(key + ".y", y, True)
        save(key + ".dx", x.grad, True)
        for name, p in block.named_parameters():
            save(key + ".grad." + name, p.grad, True)
        shape = tuple(y.shape)
    (root / "block-shapes.txt").write_text("\n".join(shapes) + "\n")
    (root / "manifest.json").write_text(json.dumps(manifest))


def compare(root, output, device, model):
    manifest = json.loads((root / "manifest.json").read_text())
    failures = 0
    losses = []
    for key, (dtype, shape) in manifest.items():
        if key.startswith(("init.", "input.")):
            continue
        ref = np.fromfile(root / key, dtype).reshape(shape).astype(np.float64)
        val = np.fromfile(output / key, dtype).reshape(shape).astype(np.float64)
        diff = np.abs(val - ref)
        max_abs = diff.max().item()
        rel = np.linalg.norm(diff.ravel()) / (np.linalg.norm(ref.ravel()) + 1e-12)
        if "grad." in key or "sgd.m." in key or key.endswith((".dx", ".dy")):
            passed = rel <= (1e-3 if device == "cuda" else 1e-4)
        elif key.endswith("num_batches_tracked"):
            passed = max_abs == 0
        elif key.endswith(".loss") or "state." in key or "running_" in key:
            passed = max_abs <= 1e-5
        elif key.endswith("logits"):
            passed = max_abs <= (1e-3 if device == "cuda" else 1e-4) and (
                device == "cpu" or rel <= 1e-4
            )
        elif ".features." in key or key.endswith(".y"):
            passed = max_abs <= (1e-3 if device == "cuda" else 1e-4)
        else:
            passed = np.isfinite(rel)  # ResNet intermediate stages are diagnostic
        relative_loss_error = None
        if key.endswith(".loss") and key.split(".")[0].isdigit():
            relative_loss_error = max_abs / (abs(ref.item()) + 1e-12)
            losses.append((int(key.split(".")[0]), ref.item(), val.item()))
            passed = passed and relative_loss_error <= 1e-2
        signs = None
        upper_crossings = None
        if ".relu_input." in key:
            signs = int(((val > 0) != (ref > 0)).sum())
            if model == "mobilenet_v2":
                upper_crossings = int(((val < 6) != (ref < 6)).sum())
        failures += int(not passed)
        print(
            json.dumps(
                dict(
                    key=key,
                    sign_changes=signs,
                    relu6_upper_crossings=upper_crossings,
                    shape=shape,
                    n=diff.size,
                    max_abs=max_abs,
                    mean_abs=diff.mean(),
                    percentiles=np.percentile(diff, [50, 95, 99]).tolist(),
                    relative_l2=rel,
                    relative_loss_error=relative_loss_error,
                    worst=int(diff.argmax()),
                    passed=bool(passed),
                )
            )
        )
    if len(losses) > 1:
        losses.sort()
        trend = np.sign(np.diff([r for _, r, _ in losses]))
        actual_trend = np.sign(np.diff([v for _, _, v in losses]))
        passed = np.array_equal(trend, actual_trend)
        failures += int(not passed)
        print(json.dumps(dict(key="loss_trend", losses=losses, passed=bool(passed))))
    return int(failures > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["export", "export-blocks", "cpu", "cuda"])
    parser.add_argument("root", type=Path)
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--side", type=int, choices=[32, 64], default=32)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--reference-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--model", choices=["resnet18", "mobilenet_v2"], default="resnet18"
    )
    a = parser.parse_args()
    if a.mode == "export-blocks":
        a.root.mkdir(parents=True, exist_ok=True)
        export_blocks(a.root)
    elif a.path is None:
        parser.error("path required unless exporting isolated blocks")
    elif a.mode == "export":
        a.root.mkdir(parents=True, exist_ok=True)
        if (a.fixture and a.replay) or (
            not a.fixture and (a.side != 32 or a.steps != 2)
        ):
            parser.error(
                "Use --fixture for alternate sizes and step counts, --replay for traced runs"
            )
        export(
            a.path,
            a.root,
            a.batch,
            a.replay,
            a.reference_device,
            a.model,
            a.fixture,
            a.side,
            a.steps,
        )
    else:
        raise SystemExit(compare(a.root, a.path, a.mode, a.model))
