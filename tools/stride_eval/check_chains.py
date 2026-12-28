"""Compare the built entry's composed views and gradients to eager PyTorch."""

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import torch

SEED = 20261225
STAGES = ("slice", "permute", "expand", "view", "reshape")


def make_case(rng, i):
    while True:
        rank = rng.randint(1, 4)
        dims = [rng.randint(1, 6) for _ in range(rank)]
        empty = i % 11 == 0
        if i % 22 == 0:
            dims[rng.randrange(rank)] = 0
        starts = []
        ends = []
        steps = []
        size = []
        for n in dims:
            a = rng.randrange(n) if n else 0
            b = rng.randint(a + 1, n) if n else 0
            if rng.random() < 0.4:
                a = 0
                b = n
            if a != 0 and rng.random() < 0.5:
                a -= n
            if b != n and rng.random() < 0.5:
                b -= n
            if a == 0 and rng.random() < 0.4:
                a = -n - rng.randint(0, 3)
            if b == n and rng.random() < 0.4:
                b = n + rng.randint(0, 3)
            step = rng.choice([1, 1, 1, 2, 3, 4])
            starts.append(a)
            ends.append(b)
            steps.append(step)
            size.append(len(range(n)[a:b:step]))
        if empty and 0 not in size:
            k = rng.randrange(rank)
            starts[k] = dims[k]
            ends[k] = rng.randint(0, dims[k])
            size[k] = 0
        axes = list(range(rank))
        rng.shuffle(axes)
        shape = [size[k] for k in axes]
        axes = [v - rank if rng.random() < 0.33 else v for v in axes]
        enlarged = [rng.choice([1, 2, 3]) for _ in range(rng.choice([0, 0, 0, 1, 2]))]
        enlarged += [rng.choice([1, 1, 1, 2, 3, 4]) if n == 1 else n for n in shape]
        if math.prod(max(1, v) for v in enlarged) > 2048:
            continue
        count = math.prod(enlarged)
        style = rng.randrange(8)
        if style == 0:
            target = enlarged.copy()
        elif style == 1:
            target = [-1]
        elif style == 2:
            target = [1, count, 1]
        elif style == 3:
            a = rng.randrange(len(enlarged))
            b = rng.randint(a + 1, len(enlarged))
            target = enlarged[:a] + [math.prod(enlarged[a:b])] + enlarged[b:]
        elif style == 4:
            target = enlarged.copy()
            target.insert(rng.randint(0, len(target)), 1)
        elif count == 0:
            target = [0, rng.randint(1, 7), 1]
        elif count == 1 and style == 5:
            target = []
        else:
            divisor = rng.choice(
                [i for i in range(1, min(16, count) + 1) if count % i == 0]
            )
            target = [divisor, count // divisor]
            if style == 6:
                target.insert(1, 1)
            if style == 7:
                target[rng.randrange(len(target))] = -1
        return [dims, starts, ends, steps, axes, enlarged, target]


def encode(i, c):
    return (
        " ".join(map(str, [i] + [v for field in c for v in [len(field), *field]]))
        + "\n"
    )


def oracle(i, case):
    dims, start, end, step, axes, expand, target = case
    root = (
        torch.arange(1, math.prod(dims) + 1, dtype=torch.float32)
        .reshape(dims)
        .requires_grad_()
    )

    def info(x):
        return [
            list(x.shape),
            list(x.stride()),
            x.storage_offset(),
            int(x.is_contiguous()),
            int(x.untyped_storage() == root.untyped_storage()),
        ]

    first = root[tuple(slice(*q) for q in zip(start, end, step))]
    second = first.permute(axes)
    third = second.expand(expand)
    try:
        v = third.view(target)
    except RuntimeError:
        v = None
    out = third.reshape(target)
    grad = ((torch.arange(out.numel()) * 7 + 3) % 17 - 8).float().reshape(out.shape)
    out.backward(grad)
    return {
        "id": i,
        "slice": info(first),
        "permute": info(second),
        "expand": info(third),
        "view_ok": int(v is not None),
        "view": info(v) if v is not None else None,
        "reshape": info(out),
        "values": out.detach().flatten().tolist(),
        "grad": root.grad.flatten().tolist(),
    }


def compare(a, b):
    problems = []
    for field in ("values", "grad", "view_ok"):
        if a[field] != b[field]:
            problems.append(field)
    for key in STAGES:
        x, y = a[key], b[key]
        if x == y:
            continue
        if x is None or y is None:
            problems.append(key + ".existence")
            continue
        for idx, name in ((0, "size"), (2, "offset"), (3, "contiguous"), (4, "alias")):
            if x[idx] != y[idx]:
                problems.append(key + "." + name)
        if x[1] != y[1]:
            unused = x[0] == y[0] and (
                math.prod(x[0]) == 0
                or all(n <= 1 or l == r for n, l, r in zip(x[0], x[1], y[1]))
            )
            problems.append(key + (".unused_stride" if unused else ".stride"))
    return problems


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("device", choices=("cpu", "cuda"))
    p.add_argument("output", type=Path)
    p.add_argument("--cases", type=int, default=4096)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--save-output", action="store_true")
    args = p.parse_args()
    if args.cases < 1:
        p.error("positive case count required")
    d = args.output.resolve()
    d.mkdir(parents=True, exist_ok=False)
    rng = random.Random(args.seed)
    torch.set_num_threads(1)
    cases = [make_case(rng, i) for i in range(args.cases)]
    inp = "".join(encode(i, c) for i, c in enumerate(cases))
    (d / "cases.txt").write_text(inp)
    proc = subprocess.run(
        [str(args.binary.resolve()), args.device],
        input=inp,
        text=True,
        capture_output=True,
        timeout=600,
    )
    if proc.returncode:
        print(proc.stderr[-1100:], flush=True)
        print("Last response", proc.stdout[-200:])
        proc.check_returncode()
    if args.save_output:
        (d / "observations.txt").write_text(proc.stdout, encoding="utf-8", newline="\n")
    got = [json.loads(line) for line in proc.stdout.splitlines()]
    if [r["id"] for r in got] != list(range(args.cases)):
        raise ValueError("Incomplete or unordered output")
    errors = collections.Counter()
    counters = collections.Counter()
    summary = []
    examples = {}
    for i, (case, x) in enumerate(zip(cases, got, strict=True)):
        y = oracle(i, case)
        if x.keys() != y.keys():
            raise ValueError("missing field")
        delta = compare(x, y)
        key = (
            "match"
            if not delta
            else (
                "unused_stride"
                if all(t.endswith(".unused_stride") for t in delta)
                else "different"
            )
        )
        counters[key] += 1
        counters["checked_forward_elements"] += len(y["values"])
        counters["checked_gradient_elements"] += len(y["grad"])
        counters["empty_outputs"] += not y["values"]
        counters["noncontiguous_inputs"] += not y["expand"][3]
        counters["broadcast"] += any(
            n > 1 and s == 0 for n, s in zip(y["expand"][0], y["expand"][1])
        )
        counters["nonzero_offsets"] += y["slice"][2] != 0
        counters["reshape_copy"] += not y["reshape"][4]
        counters["view_rejected"] += not y["view_ok"]
        if delta:
            errors.update(delta)
            for item in delta:
                if item not in examples:
                    examples[item] = dict(id=i, case=case, observed=x, expected=y)
        summary.append([i, key, delta])
    s = {
        "seed": args.seed,
        "device": args.device,
        "cases": args.cases,
        "torch": str(torch.__version__),
        "probe_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        "case_sha256": hashlib.sha256(inp.encode()).hexdigest(),
        "observation_sha256": hashlib.sha256(proc.stdout.encode()).hexdigest(),
        "statistics": dict(counters),
        "differences": dict(errors),
    }
    for name, items in (
        ("summary", s),
        ("examples", examples),
        ("case_results", summary),
    ):
        (d / (name + ".json")).write_text(
            json.dumps(items, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
    print(json.dumps(s, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    run()
