"""Cross-check InfiniTrain (CPU or CUDA) against eager PyTorch on CPU."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def reference(seed):
    def make(shape, offset=0, grad=True):
        indices = torch.arange(math.prod(shape), dtype=torch.int64)
        x = ((indices * 37 + seed + 13 * offset) % 101 - 50).float() / 32
        return x.reshape(shape).requires_grad_(grad)

    results = {}

    def record(name, x, base=None):
        value = {"shape": list(x.shape), "data": x.detach().flatten()}
        if base is not None:
            value.update(
                stride=list(x.stride()),
                offset=x.storage_offset(),
                contiguous=x.is_contiguous(),
                alias=x.untyped_storage().data_ptr()
                == base.untyped_storage().data_ptr(),
            )
        results[name] = value

    def verify(name, y, inputs):
        record(name + "/out", y)
        y.backward(make(y.shape, 31, False))
        for i, x in enumerate(inputs):
            record(f"{name}/grad{i}", x.grad)

    x = make((2, 3, 6))
    sliced = x[:, :, 1:6:2]
    record("slice", sliced, x)
    record("unsqueeze_step", sliced.unsqueeze(-1), x)
    record("unsqueeze_transpose", sliced.transpose(0, 2).unsqueeze(1), x)
    record("squeeze_kept", sliced.squeeze(1), x)
    scalar = make(())
    record("scalar_expand", scalar.expand(1, 1), scalar)
    record("scalar_transpose", scalar.transpose(0, -1), scalar)
    record("permute", sliced.permute(2, 0, 1), x)
    record("step_view", sliced.view(-1, 6), x)
    t = x.transpose(0, 2)
    record("transpose", t, x)
    try:
        t.view(-1)
        rejected = False
    except RuntimeError:
        rejected = True
    results["invalid_view"] = {"rejected": rejected}
    record("reshape_copy", t.reshape(-1), x)
    record("dense_offset", x.narrow(0, -1, 1).contiguous(), x)
    record("expand", x.narrow(1, 1, 1).expand(4, 2, 3, 6), x)
    record("empty", x[:, 1:1], x)
    record("split", x.split(4, 2)[1], x)
    record("chunk", x.chunk(4, 2)[2], x)
    verify("reshape", sliced.transpose(0, 1).reshape(3, 6), [x])

    a, b = make((2, 3, 4)), make((1, 6), 1)
    u = a[:, :, 1:4:2].transpose(1, 2)[:, :, :1]
    v = b[:, ::2]
    verify("broadcast", u**2 * v - v, [a, b])
    a, b = make((2, 3, 4, 5)), make((2, 1, 4, 1), 1)
    verify("disjoint_broadcast_axes", a * b, [a, b])
    a, b = make((3, 5, 7)), make((5, 1), 2)
    verify("middle_broadcast_axis", a * b, [a, b])
    x = make((2, 1, 3))
    y = x.expand(4, 2, 5, 3)
    verify("expand_reduce", (y * y).mean(2).sum(0), [x])
    x = make((3, 7))
    parts = x.chunk(3, -1)
    verify("chunk_partial", parts[1] * parts[0], [x])
    a, b = make((4, 7)), make((3, 5), 1)
    verify("matmul", a[:, 1:6] @ b.T, [a, b])
    a, b = make((2, 4, 3, 5)), make((2, 1, 2, 5), 1)
    verify("bmm", a.transpose(1, 2) @ b.expand(2, 3, 2, 5).transpose(-1, -2), [a, b])
    a, b, bias = make((2, 3, 7)), make((5, 4), 2), make((4,), 3)
    verify("linear", F.linear(a[:, :, 1:6], b.T, bias), [a, b, bias])
    x = make((2, 3, 8))
    w = torch.ones(4, requires_grad=True)
    b = torch.zeros(4, requires_grad=True)
    z = x.transpose(0, 1)[:, :, 1::2]
    verify("layer_norm", F.layer_norm(z, (4,), w, b, eps=1e-5), [x, w, b])
    x, w = make((2, 3, 8)), torch.ones(4, requires_grad=True)
    verify("rms_norm", F.rms_norm(x[:, :, 1::2], (4,), w, eps=1e-5), [x, w])

    x = make((2, 3, 4, 4))
    q, k, v = [a.transpose(1, 2) for a in x.split([2, 1, 1], 2)]
    k, v = k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1)
    verify(
        "grouped_attention_products",
        ((q @ k.transpose(-2, -1)) @ v).transpose(1, 2),
        [x],
    )

    for interleaved in [False, True]:
        x = make((2, 3, 12))
        freq = make((3, 2, 2), 2, False).view(1, 3, 1, 2, 2)
        cos, sin = freq.unbind(-1)

        def rotate(value):
            if interleaved:
                a, b = value[..., ::2], value[..., 1::2]
            else:
                a, b = value.chunk(2, -1)
            pair = (a * cos - b * sin, a * sin + b * cos)
            if interleaved:
                return torch.stack(pair, -1).flatten(-2)
            return torch.cat(pair, -1)

        q, k = x.split([8, 4], 2)
        y = rotate(q.view(2, 3, 2, 4)) + rotate(k.view(2, 3, 1, 4))
        verify("rope_interleaved" if interleaved else "rope_half", y, [x])

    state = seed

    def draw(limit):
        nonlocal state
        state = (state * 1664525 + 1013904223) % (2**32)
        return (state >> 8) % limit

    for trial in range(16):
        batch, rows, width = 1 + draw(3), 2 + draw(5), 4 + draw(11)
        start, step, copies = draw(3), 1 + draw(3), 2 + draw(3)
        swap = draw(2)
        label = f"sweep_{trial}"
        x = make((batch, rows, width), trial)
        v = x[:, :, start:width:step].permute((1, 0, 2) if swap else (0, 2, 1))
        record(label + "/layout", v, x)
        record(label + "/flatten", v.reshape(-1), x)
        repeated = v.unsqueeze(1).expand(-1, copies, -1, -1)
        factor = make((1, copies, 1, v.shape[-1]), 21 + trial)
        verify(label, (repeated * factor).sum(1), [x, factor])

    a, b = make((2, 3, 9)), make((2, 4, 7), 3)
    verify("stepped_bmm", a[..., 1:9:2] @ b[..., 0:7:2], [a, b])
    x = make((3, 37, 11))
    verify("pitched_short_axis", x[..., 1:10:3].transpose(-1, -2).sum(1), [x])

    owner = make((2, 6), 0, False)
    x = owner[:, 1::2].detach().requires_grad_()
    sgd = torch.optim.SGD([x], lr=0.125)
    adam = torch.optim.Adam([x], lr=0.002)
    for t in range(3):
        sgd.zero_grad()
        (x * x).backward(make(x.shape, 31 + t, False))
        (adam if t else sgd).step()
        record(f"adam_{t}" if t else "sgd", owner.clone())
    z = owner[:, ::2]
    z.fill_(-3.5)
    record("fill", owner)
    record("cast", z.long().float())
    return results


def compare(args, seed):
    expected = reference(seed)
    completed = subprocess.run(
        [args.binary.resolve(), args.device, str(seed)]
        + (["--dense"] if args.dense else []),
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    records = [
        json.loads(line)
        for line in completed.stdout.splitlines()
        if line.startswith("{")
    ]
    actual = {item.pop("name"): item for item in records}
    if len(records) != len(actual) or set(actual) != set(expected):
        raise AssertionError(
            f"missing, extra or duplicate records: {actual.keys() ^ expected.keys()}"
        )
    checks = []
    for name, ref in expected.items():
        got = actual[name]
        result = {"seed": seed, "name": name, "pass": True}
        try:
            if got.keys() != ref.keys():
                raise AssertionError(f"record keys: {got.keys()} vs {ref.keys()}")
            for key, value in ref.items():
                if key == "data":
                    a = torch.tensor(got[key], dtype=torch.float32)
                    err = (a - value).abs()
                    result.update(
                        elements=a.numel(),
                        max_abs=err.max().item() if err.numel() else 0.0,
                        max_rel=(
                            (err / value.abs().clamp_min(1e-6)).max().item()
                            if err.numel()
                            else 0.0
                        ),
                    )
                    torch.testing.assert_close(a, value, atol=args.atol, rtol=args.rtol)
                elif got[key] != value:
                    raise AssertionError(f"{key}: {got[key]} vs {value}")
        except (AssertionError, RuntimeError) as error:
            result["pass"] = False
            result["error"] = str(error)
            print(seed, name, error, file=sys.stderr)
        checks.append(result)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[20261225, 17, 113, 997]
    )
    parser.add_argument(
        "--dense", action="store_true", help="test the dense reference policy"
    )
    parser.add_argument("--atol", type=float, default=2e-5)
    parser.add_argument("--rtol", type=float, default=2e-5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    checks = [check for seed in args.seeds for check in compare(args, seed)]
    summary = dict(
        torch=str(torch.__version__),
        reference="cpu",
        dense_policy=args.dense,
        device=args.device,
        seeds=args.seeds,
        atol=args.atol,
        rtol=args.rtol,
        records=len(checks),
        passed=sum(r["pass"] for r in checks),
        elements=sum(r.get("elements", 0) for r in checks),
        max_abs=max(r.get("max_abs", 0) for r in checks),
        max_rel=max(r.get("max_rel", 0) for r in checks),
    )
    print(json.dumps(summary))
    args.output.write_text(
        json.dumps({"summary": summary, "checks": checks}, indent=2, allow_nan=False)
        + "\n"
    )
    return int(summary["passed"] != len(checks))


if __name__ == "__main__":
    sys.exit(main())
