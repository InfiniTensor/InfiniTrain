"""PyTorch CIFAR reference networks. The two full nets share the native stage CSV."""

import csv

from torch import nn


def conv(cin, cout, kernel, stride=1, groups=1):
    return nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False)


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = conv(cin, cout, 3, stride)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = conv(cout, cout, 3)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = (
            nn.Sequential(conv(cin, cout, 1, stride), nn.BatchNorm2d(cout))
            if stride != 1 or cin != cout
            else nn.Identity()
        )

    def forward(self, x):
        main = self.bn1(self.conv1(x)).relu()
        return (self.bn2(self.conv2(main)) + self.downsample(x)).relu()


def conv_bn_relu6(cin, cout, kernel, stride=1, groups=1):
    return nn.Sequential(
        conv(cin, cout, kernel, stride, groups), nn.BatchNorm2d(cout), nn.ReLU6()
    )


class InvertedResidual(nn.Module):
    def __init__(self, cin, cout, stride, expand):
        super().__init__()
        mid = cin * expand
        layers = [] if expand == 1 else [conv_bn_relu6(cin, mid, 1)]
        layers += [
            conv_bn_relu6(mid, mid, 3, stride, mid),
            conv(mid, cout, 1),
            nn.BatchNorm2d(cout),
        ]
        self.conv = nn.Sequential(*layers)
        self.residual = stride == 1 and cin == cout

    def forward(self, x):
        main = self.conv(x)
        return main + x if self.residual else main


class BlockProbe(nn.Module):
    def __init__(self, name):
        super().__init__()
        if name == "projection":
            self.block = BasicBlock(3, 4, 2)
            out_channels = 4
        elif name == "depthwise":
            self.block = InvertedResidual(3, 3, 1, 2)
            out_channels = 3
        else:
            raise ValueError(name)
        self.head = nn.Linear(out_channels, 5)

    def forward(self, x):
        features = self.block(x)
        return self.head(features.mean((2, 3)))


class CifarModel(nn.Module):
    def __init__(self, model, spec):
        super().__init__()
        with spec.open(encoding="utf8") as stream:
            stages = [r for r in csv.DictReader(stream) if r["model"] == model]
        if not stages or model not in {"resnet18", "mobilenet_v2"}:
            raise ValueError(f"No supported stage configuration for {model} in {spec}")
        self.resnet = model == "resnet18"
        self.stage_names = []
        cin = 64 if self.resnet else 32
        if self.resnet:
            self.conv1 = conv(3, cin, 3)
            self.bn1 = nn.BatchNorm2d(cin)
        else:
            features = [conv_bn_relu6(3, cin, 3)]
        for n, row in enumerate(stages, 1):
            cout, repeats, stride, expand = (
                int(row[k]) for k in ("channels", "repeats", "stride", "expand")
            )
            blocks = []
            for i in range(repeats):
                step = stride if i == 0 else 1
                blocks.append(
                    BasicBlock(cin, cout, step)
                    if self.resnet
                    else InvertedResidual(cin, cout, step, expand)
                )
                cin = cout
            if self.resnet:
                name = f"layer{n}"
                self.stage_names.append(name)
                setattr(self, name, nn.Sequential(*blocks))
            else:
                features.extend(blocks)
        if self.resnet:
            self.fc = nn.Linear(cin, 10)
        else:
            features.append(conv_bn_relu6(cin, 1280, 1))
            self.features = nn.Sequential(*features)
            self.classifier = nn.Sequential(nn.Identity(), nn.Linear(1280, 10))

    def forward(self, x):
        if self.resnet:
            x = self.bn1(self.conv1(x)).relu()
            for name in self.stage_names:
                x = getattr(self, name)(x)
            return self.fc(x.mean((2, 3)))
        return self.classifier(self.features(x).mean((2, 3)))
