from pathlib import Path

import torch


def main():
    torch.manual_seed(1729)
    data = {}
    source = torch.randn(2, 3, 4)
    data["source"] = source
    for name in ("chain", "expand", "split", "chunk", "shared"):
        param = source.clone().requires_grad_()
        if name == "chain":
            outputs = [param.transpose(0, 1).permute(2, 1, 0)[::2].reshape(-1)]
        elif name == "expand":
            outputs = [param[:1, :1, :].expand(3, 2, 5, -1)]
        elif name == "split":
            outputs = param.split(2, 1)
        elif name == "chunk":
            outputs = param.chunk(3, -1)
        else:
            outputs = [param.transpose(0, 1), param[:, 1:]]
        loss = 0
        for index, output in enumerate(outputs):
            weight = torch.randn_like(output)
            data[f"{name}_out{index}"] = output
            data[f"{name}_weight{index}"] = weight
            loss = loss + (output * weight).sum()
        loss.backward()
        data[f"{name}_grad"] = param.grad
        if name == "shared":
            for optimizer in (torch.optim.SGD, torch.optim.Adam):
                updated = torch.nn.Parameter(source.clone())
                updated.grad = param.grad.clone()
                optimizer([updated], lr=0.01).step()
                data[optimizer.__name__] = updated

    lines = ["#pragma once", "#include <vector>", "namespace view_reference {"]
    for name, tensor in data.items():
        values = ", ".join(f"{val:.9e}f" for val in tensor.detach().flatten().tolist())
        lines.append(f"inline const std::vector<float> {name} = {{{values}}};")
    ints = torch.arange(10, dtype=torch.int64).reshape(2, 5) + 2**40
    for name, blocks in (("split", ints.split(2, -1)), ("chunk", ints.chunk(3, -1))):
        values = torch.cat([block.flatten() for block in blocks]).tolist()
        literals = ", ".join(map(str, values))
        lines.append(
            f"inline const std::vector<long long> {name}_ints = {{{literals}}};"
        )
    empty = torch.empty(2, 0)
    for name, blocks in (("split", empty.split(2, 1)), ("chunk", empty.chunk(3, 1))):
        lines.append(f"inline constexpr int {name}_empty = {len(blocks)};")
    folder = Path(__file__).parent / "data"
    folder.mkdir(exist_ok=True)
    (folder / "view_reference.h").write_text("\n".join(lines + ["}", ""]))


if __name__ == "__main__":
    main()
