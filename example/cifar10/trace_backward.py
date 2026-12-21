"""Compare an isolated second backward pass in autograd traversal order."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch_baseline import model_for, normalize, records


def read(path, like):
    return torch.from_numpy(
        np.fromfile(path, like.detach().numpy().dtype).reshape(like.shape)
    )


def compare(key, actual, ref):
    diff = (actual.double() - ref.detach().double()).abs()
    return dict(
        key=key,
        rel=(diff.norm() / (ref.detach().double().norm() + 1e-12)).item(),
        max_abs=diff.max().item(),
        worst=diff.argmax().item(),
    )


def trace(data, state, dump, batch):
    torch.backends.mkldnn.enabled = False
    torch.set_num_threads(2)
    model = model_for("resnet18").cpu().to(memory_format=torch.contiguous_format)

    def name(k):
        return k.replace("downsample.0", "projection").replace(
            "downsample.1", "projection_bn"
        )

    model.load_state_dict(
        {
            k: read(state / ("1.state." + name(k)), v)
            for k, v in model.state_dict().items()
        }
    )
    images, labels = records(data, True)
    calls = {}
    rows = []

    def observe(k, mod, inputs, out):
        idx = calls.get(k, 0)
        calls[k] = idx + 1
        prefix = f"{k}.{idx}"
        x = inputs[0].detach()

        def backward(g):
            actual = read(dump / (prefix + ".dy"), g)
            rows.append(compare(prefix + ".dy", actual, g))
            if isinstance(mod, torch.nn.ReLU):
                device_x = read(dump / (prefix + ".x"), x)
                mismatch = (x > 0) != (device_x > 0)
                device_dx = read(dump / (prefix + ".dx"), x)
                row = compare(prefix + ".dx", device_dx, g * (x > 0))
                row["mask_residual"] = (
                    (device_dx - actual * (device_x > 0)).abs().max().item()
                )
                row["sign_changes"] = int(mismatch.sum())
                if row["sign_changes"]:
                    j = mismatch.flatten().nonzero()[0].item()
                    row.update(
                        index=j,
                        reference_x=x.flatten()[j].item(),
                        device_x=device_x.flatten()[j].item(),
                        dy=actual.flatten()[j].item(),
                    )
                rows.append(row)
            if isinstance(mod, torch.nn.BatchNorm2d):
                device_x = read(dump / (prefix + ".x"), x).requires_grad_()
                isolated = F.batch_norm(
                    device_x, None, None, mod.weight, mod.bias, True, 0.1, mod.eps
                )
                dx, dw, db = torch.autograd.grad(
                    isolated, (device_x, mod.weight, mod.bias), actual
                )
                rows.append(
                    compare("local." + k + ".dx", read(dump / (prefix + ".dx"), dx), dx)
                )
                for key, ref in [("weight", dw), ("bias", db)]:
                    rows.append(
                        compare(
                            "local." + k + "." + key,
                            read(dump / ("grad." + k + "." + key), ref),
                            ref,
                        )
                    )

        out.register_hook(lambda g: run_grad(backward, g))

    def run_grad(fn, g):
        with torch.enable_grad():
            fn(g)

    for k, mod in model.named_modules():
        if isinstance(
            mod, (torch.nn.ReLU, torch.nn.BatchNorm2d, torch.nn.Linear, torch.nn.Conv2d)
        ):
            if isinstance(mod, torch.nn.ReLU):
                mod.inplace = False
            mod.register_forward_hook(lambda m, i, o, k=name(k): observe(k, m, i, o))
    x = normalize(images[batch : 2 * batch]).requires_grad_()
    F.cross_entropy(model(x), labels[batch : 2 * batch]).backward()
    for row in rows:
        print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "state", "dump"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--batch", type=int, default=2)
    args = parser.parse_args()
    trace(args.data, args.state, args.dump, args.batch)
