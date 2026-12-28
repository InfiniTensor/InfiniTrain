"""Execute real InfiniTrain operators with an isolated CPU file transport.
Compare all forward results and gradients with one global PyTorch graph.
"""

import argparse
import collections
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

import torch
from torch.nn.functional import linear

TOL = 1e-5
SP = ("tp", "plain", "overlap", "bulk", "split", "disable", "ag", "rs")
CP = ("gather", "exchange", "attn", "a2a", "ring", "hier")


def matrix():
    for n, strided in itertools.product((2, 4), (0, 1)):
        for mode in SP:
            yield n, mode, "sp", strided
        for mode, layout in itertools.product(CP, ("contiguous", "zigzag")):
            if mode != "hier" or n == 4:
                yield n, mode, layout, strided


def values(dims, salt, div, strided=False):
    if strided:
        dense = values((*dims[:-1], 2 * dims[-1] + 1), salt, div)
        return dense[..., 1::2].clone()
    index = torch.arange(math.prod(dims))
    v = (index * (salt * 2 + 3) + (index // 3) * (salt + 9) + salt * 5) % 23
    return (v.float() - 11).reshape(dims) / div


def reference_sp(n, mode, strided):
    b, t, i, h, o = 3, 4, 5, 3, 7
    seq = mode != "tp"

    def shards(shape, salt, div, dim, holes=False):
        return torch.cat([values(shape, salt + r, div, holes) for r in range(n)], dim)

    x = (
        shards((b, t, i), 1, 8, 1, strided)
        if seq
        else values((b, t * n, i), 1, 8, strided)
    )
    wt1 = shards((h, i), 9, 16, 0)
    bias1 = shards((h,), 20, 8, 0)
    wt2 = shards((o, h), 31, 16, 1)
    bias2 = values((o,), 41, 8)
    for var in (x, wt1, bias1, wt2, bias2):
        var.requires_grad_()
    z = linear(x, wt1, bias1)
    y = linear(z.square(), wt2, bias2)
    dy = (
        shards((b, t, o), 52, 8, 1, strided) if seq else values(y.shape, 52, 8, strided)
    )
    y.backward(dy)
    result = []
    for r in range(n):
        tokens = slice(r * t, (r + 1) * t) if seq else slice(None)
        heads = slice(r * h, (r + 1) * h)
        # For SP the row bias is replicated. This is its local gradient
        # before a subsequent model-level FinalizeModelGrads all-reduce.
        result.append(
            dict(
                col=z[..., heads],
                row=y[:, tokens],
                dx=x.grad[:, tokens],
                dw1=wt1.grad[heads],
                db1=bias1.grad[heads],
                dw2=wt2.grad[:, heads],
                db2=dy[:, tokens].sum((0, 1)),
            )
        )
    return result


def reference_cp(n, mode, layout, strided):
    b, h, t, d = 2, 2 * n, 4, 4
    positions = torch.arange(t * n)
    if layout == "contiguous":
        owners = positions.chunk(n)
    else:
        pieces = positions.chunk(2 * n)
        owners = [torch.cat((pieces[r], pieces[-1 - r])) for r in range(n)]
    inv = torch.argsort(torch.cat(owners))

    def global_tensor(heads, salt, div):
        local = [values((b, heads, t, d), salt + r, div, strided) for r in range(n)]
        return torch.cat(local, dim=2).index_select(2, inv).requires_grad_()

    if mode in ("gather", "exchange"):
        x = global_tensor(h, 1, 8)
        ys = [x] * n if mode == "gather" else x.chunk(n, dim=1)
        grads = [values(y.shape, 40 + r, 8, strided) for r, y in enumerate(ys)]
        torch.autograd.backward(ys, grads)
        return [
            dict(out=ys[r], dx=x.grad.index_select(2, idx))
            for r, idx in enumerate(owners)
        ]
    q = global_tensor(h, 1, 16)
    k = global_tensor(n, 11, 16)
    v = global_tensor(n, 21, 16)
    score = q @ k.repeat_interleave(2, 1).transpose(2, 3) / math.sqrt(d)
    mask = positions[None, :] > positions[:, None]
    p = score.masked_fill(mask, -torch.inf).softmax(-1)
    y = p @ v.repeat_interleave(2, 1)
    dy = global_tensor(h, 31, 8)
    y.backward(dy.detach())
    return [
        dict(
            out=y.index_select(2, idx),
            dq=q.grad.index_select(2, idx),
            dk=k.grad.index_select(2, idx),
            dv=v.grad.index_select(2, idx),
        )
        for idx in owners
    ]


def decode(text):
    tensors = {}
    for line in text.splitlines():
        key, nd, *items = line.split()
        if key in tensors:
            raise ValueError("duplicate observation")
        dims = list(map(int, items[: int(nd)]))
        data = list(map(float, items[int(nd) :]))
        if not all(map(math.isfinite, data)):
            raise ValueError("non-finite observation")
        tensors[key] = torch.tensor(data, dtype=torch.float32).reshape(dims)
    return tensors


def launch(binary, case):
    n, mode, layout, strided = case
    with tempfile.TemporaryDirectory(prefix="infini-ranks-") as wd:
        procs = []
        try:
            for rank in range(n):
                env = dict(
                    os.environ,
                    WORLD_SIZE=str(n),
                    LOCAL_WORLD_SIZE="1",
                    RANK=str(rank),
                    LOCAL_RANK="0",
                    INFINI_RUN_ID="local",
                    OMP_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                )
                with (Path(wd) / f"{rank}.out").open("wb") as out, (
                    Path(wd) / f"{rank}.err"
                ).open("wb") as err:
                    p = subprocess.Popen(
                        [binary, *map(str, case)],
                        cwd=wd,
                        env=env,
                        stdout=out,
                        stderr=err,
                    )
                procs.append(p)
            end = time.monotonic() + 20
            while any(p.poll() is None for p in procs):
                if (
                    any(p.poll() not in (0, None) for p in procs)
                    or time.monotonic() > end
                ):
                    break
                time.sleep(0.01)
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
                p.wait()
        outputs = [(Path(wd) / f"{r}.out").read_text() for r in range(n)]
        status = [p.returncode for p in procs]
        if any(status):
            for r in range(n):
                err = (Path(wd) / f"{r}.err").read_text(errors="replace")
                if err:
                    print("aborted", case, r, status, err[:400], flush=True)
        return {"status": status, "records": outputs}


def analyze(case, record):
    n, mode, layout, strided = case
    if len(record["status"]) != n or len(record["records"]) != n:
        raise ValueError("missing rank")
    if any(record["status"]):
        return {
            "ok": False,
            "status": record["status"],
            "counts": {},
            "errors": {},
            "over": {},
        }
    expected = (
        reference_sp(n, mode, strided)
        if layout == "sp"
        else reference_cp(n, mode, layout, strided)
    )
    counts = collections.Counter()
    errors = collections.defaultdict(float)
    over = collections.Counter()
    for text, ref in zip(record["records"], expected, strict=True):
        observed = decode(text)
        if observed.keys() != ref.keys():
            raise ValueError(f"key mismatch {observed.keys()} {ref.keys()}")
        for key, truth in ref.items():
            if observed[key].shape != truth.shape:
                raise ValueError(f"shape mismatch {key}")
            diff = (observed[key] - truth.detach()).abs()
            if not torch.isfinite(diff).all():
                raise ValueError("invalid difference")
            errors[key] = max(errors[key], float(diff.max()))
            counts[key] += diff.numel()
            over[key] += int((diff > TOL).sum())
    return dict(
        ok=not sum(over.values()),
        counts=dict(counts),
        errors=dict(errors),
        over=dict(over),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument(
        "--binary",
        type=Path,
        help="Run once into a new directory. Omit to audit saved observations.",
    )
    ap.add_argument(
        "--control",
        action="store_true",
        help="Report baseline failures without returning a failure exit code.",
    )
    ns = ap.parse_args()
    torch.set_num_threads(1)
    out = ns.directory.resolve()
    if ns.binary:
        binary = ns.binary.resolve(strict=True)
        out.mkdir(parents=True, exist_ok=False)
        meta = dict(
            binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
            source_sha256=hashlib.sha256(
                Path(__file__).with_name("multi.cc").read_bytes()
            ).hexdigest(),
            torch=torch.__version__,
            fp32_atol=TOL,
        )
        (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    else:
        meta = json.loads((out / "metadata.json").read_text())
        if (
            meta["fp32_atol"] != TOL
            or meta["source_sha256"]
            != hashlib.sha256(
                Path(__file__).with_name("multi.cc").read_bytes()
            ).hexdigest()
        ):
            raise ValueError("probe source or tolerance changed")
    cases = {}
    totals = collections.Counter()
    success = collections.Counter()
    for case in matrix():
        key = "-".join(map(str, case))
        path = out / (key + ".json")
        if ns.binary:
            path.write_text(json.dumps(launch(binary, case), ensure_ascii=True) + "\n")
        result = analyze(case, json.loads(path.read_text()))
        cases[key] = result
        mode = case[1]
        totals[mode] += 1
        success[mode] += int(result["ok"])
        if not result["ok"]:
            print(
                key,
                "FAIL",
                result.get("status")
                or {k: round(e, 9) for k, e in result["errors"].items() if e > TOL},
                flush=True,
            )
    report = dict(
        complete=sum(success.values()),
        total=len(cases),
        aborted=sum("status" in c for c in cases.values()),
        tensors=sum(
            int(key.split("-")[0]) * len(c["counts"]) for key, c in cases.items()
        ),
        scalars=sum(sum(c["counts"].values()) for c in cases.values()),
        exceeded=sum(sum(c["over"].values()) for c in cases.values()),
        max_abs=max(
            (max(c["errors"].values(), default=0.0) for c in cases.values()),
            default=0.0,
        ),
        modes={k: [success[k], totals[k]] for k in totals},
    )
    print(json.dumps(report, indent=2))
    summary = dict(report=report, cases=cases)
    if ns.binary:
        (out / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
    elif json.loads((out / "summary.json").read_text()) != summary:
        raise ValueError("recomputed summary differs")
    if not ns.control and report["complete"] != report["total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
