"""Rebuild the small FP32 CPU PyTorch oracle for the BatchNorm training test."""

from pathlib import Path

import torch
from torch import nn


def main():
    torch.manual_seed(5090)
    torch.set_num_threads(1)
    conv = nn.Conv2d(2, 3, 3, padding=1, bias=False)
    bn = nn.BatchNorm2d(3, eps=0.001, momentum=0.25)
    with torch.no_grad():
        bn.weight.copy_(torch.tensor([1.3, -0.7, 0.8]))
        bn.bias.copy_(torch.tensor([-0.2, 0.15, 0.3]))
    params = dict(kernel=conv.weight, gamma=bn.weight, beta=bn.bias)
    optimizer = torch.optim.SGD(params.values(), lr=0.07)
    rows = []

    def save(name, tensor):
        values = tensor.detach().flatten().tolist()
        rows.append(
            f"{name} {len(values)} " + " ".join(format(x, ".9g") for x in values)
        )

    def stats(prefix):
        save(prefix + "_mean", bn.running_mean)
        save(prefix + "_var", bn.running_var)

    for key, value in params.items():
        save(key, value)
    x = torch.randn(2, 2, 4, 5, requires_grad=True)
    target = torch.randn(2, 3, 4, 5)
    save("input", x)
    save("target", target)
    z = conv(x)
    z.retain_grad()
    y = bn(z)
    y.retain_grad()
    act = y.relu()
    loss = (act - target).square().mean()
    for key, value in dict(conv=z, bn=y, relu=act, loss=loss).items():
        save(key, value)
    loss.backward()
    for key, value in dict(dx=x.grad, dz=z.grad, dy=y.grad).items():
        save(key, value)
    for key, value in params.items():
        save("grad_" + key, value.grad)
    stats("first")
    optimizer.step()
    for key, value in params.items():
        save("updated_" + key, value)
    x2 = torch.randn(1, 2, 4, 5)
    save("input2", x2)
    z2 = conv(x2)
    save("conv2", z2)
    save("second", bn(z2).relu())
    stats("second")
    bn.eval()
    e = z2.detach().requires_grad_()
    eval_y = bn(e)
    save("eval", eval_y)
    upstream = torch.randn_like(eval_y)
    save("upstream", upstream)
    optimizer.zero_grad()
    eval_y.backward(upstream)
    save("eval_dx", e.grad)
    save("eval_dw", bn.weight.grad)
    save("eval_db", bn.bias.grad)
    bn.train()
    save("resumed", bn(z2))
    stats("resumed")
    edge = torch.randn(1, 3, 3, 5)
    edge[:, 0].fill_(0.5)
    edge[:, 1].mul_(1e-4)
    edge.requires_grad_()
    edge_bn = nn.BatchNorm2d(3, eps=0.001, momentum=0.25)
    edge_y = edge_bn(edge)
    edge_grad = torch.randn_like(edge_y)
    edge_y.backward(edge_grad)
    for key, value in dict(
        edge=edge,
        edge_y=edge_y,
        edge_grad=edge_grad,
        edge_dx=edge.grad,
        edge_dw=edge_bn.weight.grad,
        edge_db=edge_bn.bias.grad,
    ).items():
        save(key, value)
    path = Path(__file__).parent / "weights" / "bn_step.txt"
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
