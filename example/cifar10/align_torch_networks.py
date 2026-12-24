"""PyTorch reference for full-network numerical alignment.

The two networks below deliberately mirror the module names and structure of
example/cifar10/models.cc, so parameter names and gradients map 1:1.
By default this preserves the original constant-weight stress case. Supply
per-model checkpoints to compare realistic, shared PyTorch weights instead.
"""

import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride):
        super().__init__()
        self.has_shortcut = stride != 1 or in_ch != out_ch
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        if self.has_shortcut:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, 0, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        if self.has_shortcut:
            x = self.shortcut(x)
        return self.relu(y + x)


class ResNet18(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        channels = [64, 128, 256, 512]
        for stage in range(4):
            for block in range(2):
                in_ch = (
                    (64 if stage == 0 else channels[stage - 1])
                    if block == 0
                    else channels[stage]
                )
                stride = 2 if stage > 0 and block == 0 else 1
                setattr(
                    self,
                    f"layer{stage + 1}_{block}",
                    BasicBlock(in_ch, channels[stage], stride),
                )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        for stage in range(1, 5):
            for block in range(2):
                x = getattr(self, f"layer{stage}_{block}")(x)
        return self.fc(self.flatten(self.gap(x)))


class InvertedResidual(nn.Module):
    def __init__(self, in_ch, out_ch, stride, expand_ratio):
        super().__init__()
        hidden = in_ch * expand_ratio
        self.has_residual = stride == 1 and in_ch == out_ch
        self.expand = nn.Conv2d(in_ch, hidden, 1, 1, 0, bias=False)
        self.bn_expand = nn.BatchNorm2d(hidden)
        self.relu_expand = nn.ReLU6()
        self.depthwise = nn.Conv2d(
            hidden, hidden, 3, stride, 1, groups=hidden, bias=False
        )
        self.bn_depthwise = nn.BatchNorm2d(hidden)
        self.relu_depthwise = nn.ReLU6()
        self.project = nn.Conv2d(hidden, out_ch, 1, 1, 0, bias=False)
        self.bn_project = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        y = self.relu_expand(self.bn_expand(self.expand(x)))
        y = self.relu_depthwise(self.bn_depthwise(self.depthwise(y)))
        y = self.bn_project(self.project(y))
        return y + x if self.has_residual else y


class MobileNetV2(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU6()
        config = [
            (1, 16, 1, 1),
            (6, 24, 2, 2),
            (6, 32, 3, 2),
            (6, 64, 4, 2),
            (6, 96, 3, 1),
            (6, 160, 3, 2),
            (6, 320, 1, 1),
        ]
        in_ch = 32
        idx = 0
        for t, c, n, s in config:
            for i in range(n):
                setattr(
                    self,
                    f"block{idx}",
                    InvertedResidual(in_ch, c, s if i == 0 else 1, t),
                )
                in_ch = c
                idx += 1
        self.conv_final = nn.Conv2d(in_ch, 1280, 1, 1, 0, bias=False)
        self.bn_final = nn.BatchNorm2d(1280)
        self.relu_final = nn.ReLU6()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(1280, num_classes)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        for i in range(17):
            x = getattr(self, f"block{i}")(x)
        x = self.relu_final(self.bn_final(self.conv_final(x)))
        return self.fc(self.flatten(self.gap(x)))


def configure(model):
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(0.01)
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.running_mean.zero_()
                m.running_var.fill_(1.0)
                m.weight.fill_(1.0)
                m.bias.zero_()
    model.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="torch_network_ref.npz")
    parser.add_argument("--resnet18-checkpoint")
    parser.add_argument("--mobilenetv2-checkpoint")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    x = torch.empty(2, 3, 32, 32)
    flat = x.view(-1)
    for i in range(flat.numel()):
        flat[i] = ((i * 2654435761) & 0xFFFFFF) / 16777215.0 - 0.5
    x = (x * 0.2).requires_grad_(True)

    out = {}
    checkpoints = {
        "resnet18": args.resnet18_checkpoint,
        "mobilenetv2": args.mobilenetv2_checkpoint,
    }
    for name, cls in (("resnet18", ResNet18), ("mobilenetv2", MobileNetV2)):
        model = cls()
        checkpoint = checkpoints[name]
        if checkpoint:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            if state and all(key.startswith("module.") for key in state):
                state = {key[len("module.") :]: value for key, value in state.items()}
            model.load_state_dict(state, strict=True)
            model.eval()
        else:
            configure(model)
        model = model.to(args.device)
        model_input = x.to(args.device).detach().requires_grad_(True)
        y = model(model_input)
        loss = (y * y).sum()
        loss.backward()
        out[f"{name}_logits"] = y.detach().cpu().numpy()
        out[f"{name}_loss"] = np.asarray([loss.detach().cpu().item()], dtype=np.float32)
        out[f"{name}_input_grad"] = model_input.grad.detach().cpu().numpy()
        params = dict(model.named_parameters())
        names = sorted(params)
        out[f"{name}_param_names"] = np.array(names)
        out[f"{name}_param_grads"] = np.concatenate(
            [params[k].grad.detach().cpu().numpy().reshape(-1) for k in names]
        )
        model_input.grad = None
    np.savez(args.output, **out)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
