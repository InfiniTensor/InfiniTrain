"""Regenerate FP32 grouped-convolution references for tests/module/test_conv2d.cc."""

from pathlib import Path

import torch
from torch.nn import functional as F


def values(shape, phase):
    count = torch.Size(shape).numel()
    return (((torch.arange(count) + phase) % 17 - 8).float() / 8).reshape(shape)


def main():
    root = Path(__file__).parent / "weights"
    root.mkdir(exist_ok=True)
    cases = [
        ("standard", 2, 4, 3, 1, 1, 1, True),
        ("grouped", 4, 6, 3, 2, 1, 2, True),
        ("depthwise", 3, 6, 3, 2, 0, 3, False),
        ("pointwise", 3, 2, 1, 1, 0, 1, False),
    ]
    for name, c, o, k, stride, pad, groups, affine in cases:
        x = values((2, c, 4, 5), 1).requires_grad_()
        w = values((o, c // groups, k, k), 3).requires_grad_()
        b = values((o,), 7).requires_grad_() if affine else None
        y = F.conv2d(x, w, b, stride, pad, groups=groups)
        dy = values(y.shape, 5)
        y.backward(dy)
        with (root / f"conv_{name}.bin").open("wb") as stream:
            for t in (x, w, b, dy, y, x.grad, w.grad, b.grad if affine else None):
                if t is not None:
                    stream.write(
                        t.detach().contiguous().numpy().astype("<f4").tobytes()
                    )


if __name__ == "__main__":
    main()
