"""Generate deterministic residual-block and real CIFAR transformation oracles."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torchvision.transforms import functional as TF
from torch_baseline import records, transform


def dump(path, tensors):
    with path.open("w") as stream:
        for key, value in tensors.items():
            a = value.detach().reshape(-1).tolist()
            print(key, len(a), *(format(v, ".9g") for v in a), file=stream)


class Block(nn.Module):
    def __init__(self, projection):
        super().__init__()
        out, stride = (3, 2) if projection else (2, 1)
        self.conv1 = nn.Conv2d(2, out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out)
        self.conv2 = nn.Conv2d(out, out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out)
        if projection:
            self.projection = nn.Conv2d(2, out, 1, stride, bias=False)
            self.projection_bn = nn.BatchNorm2d(out)

    def forward(self, x):
        main = self.bn2(self.conv2(self.bn1(self.conv1(x)).relu()))
        skip = (
            self.projection_bn(self.projection(x)) if hasattr(self, "projection") else x
        )
        return (main + skip).relu()


def block_fixture(path, projection):
    torch.manual_seed(5090)
    block = Block(projection)
    opt = torch.optim.SGD(block.parameters(), lr=0.03)
    data = {}

    def save(prefix, pairs):
        for key, value in pairs:
            data[prefix + key] = value.detach().clone()

    save("init.", block.named_parameters())
    for step in (1, 2):
        prefix = str(step) + "."
        block.train()
        opt.zero_grad(set_to_none=True)
        x = torch.randn(2, 2, 5, 5, requires_grad=True)
        y = block(x)
        target = torch.randn_like(y)
        loss = (y - target).square().mean()
        loss.backward()
        save(prefix, dict(x=x, target=target, y=y, loss=loss, dx=x.grad).items())
        save(prefix + "grad.", ((k, p.grad) for k, p in block.named_parameters()))
        opt.step()
        save(prefix + "param.", block.named_parameters())
        save(prefix + "buf.", block.named_buffers())
        if step == 1:
            with torch.no_grad():
                block.eval()
                save("eval.", [("y", block(x))])
                save("eval.buf.", block.named_buffers())
    dump(path, data)


def cifar_fixture(root, path):
    tensors = {}
    for train in (True, False):
        x, y = records(root, train)
        cases = (
            [(0, 0, 8, 1), (9999, 8, 0, 0), (10000, 4, 5, 0), (49999, 6, 0, 1)]
            if train
            else [(0, 4, 4, 0), (9999, 4, 4, 0)]
        )
        for i, t, l, f in cases:
            key = f"{int(train)}.{i}.{t}.{l}.{f}"
            a = TF.crop(TF.pad(x[i], 4), t, l, 32, 32)
            if f:
                a = TF.hflip(a)
            ref = TF.normalize(
                TF.convert_image_dtype(a, torch.float32),
                [0.4914, 0.4822, 0.4465],
                [0.2470, 0.2435, 0.2616],
            )
            values = [torch.tensor([v]) for v in (t, l, bool(f))]
            torch.testing.assert_close(
                transform(x[i : i + 1], *values)[0], ref, rtol=0, atol=0
            )
            tensors[key] = ref
            tensors[key + ".label"] = y[i]
    dump(path, tensors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("cifar_oracle", type=Path)
    args = parser.parse_args()
    out = Path(__file__).parent / "weights"
    torch.set_num_threads(1)
    for proj, name in [(False, "identity"), (True, "projection")]:
        block_fixture(out / f"block_{name}.txt", proj)
    cifar_fixture(args.root, args.cifar_oracle)
