"""Compare the CIFAR-10 smoke step with an independently constructed PyTorch model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODEL_SPECS = json.loads((Path(__file__).with_name("model_specs.json")).read_text())


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = (
            nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)
            )
            if cin != cout or stride != 1
            else None
        )

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        y = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        return F.relu(y + residual)


class CifarResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        spec = MODEL_SPECS["resnet18"]
        cin = spec["stem_channels"]
        self.conv1 = nn.Conv2d(MODEL_SPECS["input_channels"], cin, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cin)
        self.stage_names = []
        for stage in spec["stages"]:
            blocks = []
            for i in range(stage["blocks"]):
                blocks.append(
                    BasicBlock(
                        cin,
                        stage["out_channels"],
                        stage["stride"] if i == 0 else 1,
                    )
                )
                cin = stage["out_channels"]
            setattr(self, stage["name"], nn.Sequential(*blocks))
            self.stage_names.append(stage["name"])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten(1)
        self.fc = nn.Linear(cin, MODEL_SPECS["num_classes"])

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        for name in self.stage_names:
            x = getattr(self, name)(x)
        return self.fc(self.flatten(self.avgpool(x)))


def conv_bn(cin, cout, kernel, stride, groups=1, activate=True):
    layers = [
        nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(cout),
    ]
    return layers + ([nn.ReLU6()] if activate else [])


class InvertedResidual(nn.Module):
    def __init__(self, cin, cout, expansion, stride):
        super().__init__()
        hidden = cin * expansion
        layers = conv_bn(cin, hidden, 1, 1) if expansion != 1 else []
        layers += conv_bn(hidden, hidden, 3, stride, hidden)
        layers += conv_bn(hidden, cout, 1, 1, activate=False)
        self.conv = nn.Sequential(*layers)
        self.skip = stride == 1 and cin == cout

    def forward(self, x):
        y = self.conv(x)
        return x + y if self.skip else y


class CifarMobileNetV2(nn.Module):
    def __init__(self):
        super().__init__()
        spec = MODEL_SPECS["mobilenetv2"]
        cin = spec["stem_channels"]
        layers = conv_bn(MODEL_SPECS["input_channels"], cin, 3, 1)
        for stage in spec["stages"]:
            for i in range(stage["blocks"]):
                layers.append(
                    InvertedResidual(
                        cin,
                        stage["out_channels"],
                        stage["expansion"],
                        stage["stride"] if i == 0 else 1,
                    )
                )
                cin = stage["out_channels"]
        last_channels = spec["last_channels"]
        self.features = nn.Sequential(*layers, *conv_bn(cin, last_channels, 1, 1))
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten(1)
        self.fc = nn.Linear(last_channels, MODEL_SPECS["num_classes"])

    def forward(self, x):
        return self.fc(self.flatten(self.avgpool(self.features(x))))


def read(path):
    return torch.from_numpy(np.load(path, allow_pickle=False))


def errors(actual, expected):
    if actual.shape != expected.shape:
        raise AssertionError(f"shape mismatch: {actual.shape} != {expected.shape}")
    expected = expected.detach()
    delta = actual - expected
    return delta.abs().max().item(), (delta.norm() / (expected.norm() + 1e-12)).item()


def check_group(items, *, abs_limit=None, rel_limit=None, abs_floor=0.0):
    worst_abs = (0.0, "")
    worst_rel = (0.0, "")
    abs_chunks = []
    count = 0
    for name, actual, expected in items:
        absolute, relative = errors(actual, expected)
        if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
            raise AssertionError(f"{name}: non-finite comparison")
        abs_chunks.append((actual - expected.detach()).abs().reshape(-1).numpy())
        worst_abs = max(worst_abs, (absolute, name))
        worst_rel = max(worst_rel, (relative, name))
        count += 1
        if (abs_limit is not None and absolute > abs_limit) or (
            rel_limit is not None and relative > rel_limit and absolute > abs_floor
        ):
            raise AssertionError(
                f"{name}: max_abs={absolute:.8g} rel_l2={relative:.8g}"
            )
    assert count > 0
    flat = np.concatenate(abs_chunks) if abs_chunks else np.zeros(1)
    mean_abs = float(np.mean(flat))
    p50, p95, p99 = (float(x) for x in np.percentile(flat, [50, 95, 99]))
    print(
        f"{count} tensor(s): max_abs={worst_abs[0]:.8g} ({worst_abs[1]}), "
        f"mean_abs={mean_abs:.8g}, p50={p50:.8g}, p95={p95:.8g}, p99={p99:.8g}, "
        f"max_rel_l2={worst_rel[0]:.8g} ({worst_rel[1]})"
    )
    return {
        "count": count,
        "max_abs": worst_abs[0],
        "worst_abs_tensor": worst_abs[1],
        "mean_abs": mean_abs,
        "p50": p50,
        "p95": p95,
        "p99": p99,
        "max_rel_l2": worst_rel[0],
        "worst_rel_tensor": worst_rel[1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump", type=Path)
    parser.add_argument(
        "--arch", choices=("resnet18", "mobilenetv2"), default="resnet18"
    )
    parser.add_argument("--json_out", type=Path, default=None)
    args = parser.parse_args()
    dump = args.dump
    torch.set_num_threads(1)
    model = CifarResNet18() if args.arch == "resnet18" else CifarMobileNetV2()
    state = model.state_dict()
    floats = {name for name, t in state.items() if t.is_floating_point()}
    assert {path.stem for path in (dump / "before").glob("*.npy")} == floats
    for name in floats:
        state[name] = read(dump / "before" / f"{name}.npy")
    model.load_state_dict(state, strict=True)
    assert {path.stem for path in (dump / "after").glob("*.npy")} == floats
    assert {path.stem for path in (dump / "grads").glob("*.npy")} == dict(
        model.named_parameters()
    ).keys()
    x = read(dump / "input.npy")
    target_path = dump / "target.txt"
    if target_path.exists():
        target = torch.tensor(
            [
                int(line)
                for line in target_path.read_text().splitlines()
                if line.strip()
            ],
            dtype=torch.long,
        )
    else:
        target = torch.tensor([1, 7], dtype=torch.long)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    logits = model(x)
    loss = F.cross_entropy(logits, target)
    loss.backward()
    print(f"PyTorch {torch.__version__}, loss={loss.item():.8f}")
    metrics = {}
    metrics["train_logits"] = check_group(
        [("train logits", read(dump / "logits.npy"), logits)], abs_limit=1e-3
    )
    metrics["loss"] = check_group(
        [("loss", read(dump / "loss.npy"), loss)], abs_limit=1e-5
    )
    print("Gradients:")
    metrics["grads"] = check_group(
        [
            (name, read(dump / "grads" / f"{name}.npy"), param.grad)
            for name, param in model.named_parameters()
        ],
        rel_limit=1e-3 if args.arch == "mobilenetv2" else 1e-3,
        abs_floor=1e-5 if args.arch == "mobilenetv2" else 0.0,
    )
    optimizer.step()
    print("Updated parameters:")
    metrics["params"] = check_group(
        [
            (name, read(dump / "after" / f"{name}.npy"), param)
            for name, param in model.named_parameters()
        ],
        abs_limit=1e-5,
    )
    print("BN running statistics:")
    metrics["bn_stats"] = check_group(
        [
            (name, read(dump / "after" / f"{name}.npy"), buf)
            for name, buf in model.named_buffers()
            if name.endswith(("running_mean", "running_var"))
        ],
        abs_limit=1e-5,
    )
    model.eval()
    with torch.no_grad():
        eval_logits = model(x)
    metrics["eval_logits"] = check_group(
        [("eval logits", read(dump / "eval_logits.npy"), eval_logits)], abs_limit=1e-3
    )
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
