"""Exercise native operators, whole-model alignment, replay and two real ranks."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import state_dict
from torch_reference import (
    MODELS,
    batch,
    configure_cuda,
    epoch_order,
    load_model,
    records,
)


def native(binary, **options):
    options.setdefault("device", os.environ.get("CIFAR_VERIFY_DEVICE", "cpu"))
    cmd = [
        str(binary),
        *(
            f"--{key}={str(value).lower() if isinstance(value,bool) else value}"
            for key, value in options.items()
        ),
    ]
    run = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, check=True)
    return [json.loads(s) for s in run.stdout.splitlines() if s.startswith("{")]


def metric(case, key, actual, ref, kind, limit):
    if hasattr(ref, "detach"):
        ref = ref.detach().cpu().numpy()
    a, b = np.asarray(actual), np.asarray(ref)
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(f"{case}/{key} shape or dtype mismatch")
    d = np.abs(a.astype("f8") - b).reshape(-1)
    l2 = float(
        np.sqrt(np.sum(d * d)) / (np.sqrt(np.sum(np.square(b, dtype="f8"))) + 1e-12)
    )
    maximum = float(np.max(d))
    p50, p95, p99 = np.percentile(d, [50, 95, 99])
    value = l2 if kind == "relative_l2" else maximum
    return dict(
        case=case,
        tensor=key,
        check=kind,
        limit=limit,
        max_abs=maximum,
        mean_abs=float(d.mean()),
        p50=float(p50),
        p95=float(p95),
        p99=float(p99),
        relative_l2=l2,
        passed=bool(np.isfinite(value) and value <= limit),
    )


def ops(binary, tmp, full):
    rows = []
    for n, side in (
        [(n, s) for n in (1, 8, 128) for s in (32, 64)] if full else [(1, 32), (8, 64)]
    ):
        for name, k, stride, pad, groups, bias in [
            ("conv", 3, 1, 1, 1, True),
            ("conv", 3, 2, 0, 2, True),
            ("conv", 3, 2, 1, 4, False),
            ("conv", 1, 1, 0, 1, False),
            ("bn", 1, 1, 0, 1, True),
            ("bn", 1, 1, 0, 1, False),
            ("relu", 1, 1, 0, 1, False),
            ("relu6", 1, 1, 0, 1, False),
            ("maxpool", 3, 2, 1, 1, False),
            ("avgpool", 1, 1, 0, 1, False),
        ]:
            torch.manual_seed(67)
            x = torch.randn(n, 4, side, side, requires_grad=True)
            if name == "conv":
                op = nn.Conv2d(
                    4, 4 if groups == 4 else 8, k, stride, pad, groups=groups, bias=bias
                )
            elif name == "bn":
                op = nn.BatchNorm2d(4)
                with torch.no_grad():
                    op.weight.uniform_(-1, 1)
                    op.bias.uniform_(-1, 1)
                    op.running_mean.normal_()
                    op.running_var.uniform_(0.3, 1.5)
                op.train(bias)
            elif name == "relu":
                op = nn.ReLU()
            elif name == "relu6":
                op = nn.ReLU6()
            elif name == "maxpool":
                op = nn.MaxPool2d(k, stride, pad)
            else:
                op = nn.AdaptiveAvgPool2d(1)
            if name in ("relu", "relu6", "maxpool"):
                with torch.no_grad():
                    x.reshape(-1)[:6] = torch.tensor([-1.0, 0.0, 3.0, 6.0, 7.0, 7.0])
            initial = {k: v.clone() for k, v in op.state_dict().items()}
            y = op(x)
            dy = torch.randn_like(y)
            y.backward(dy)
            state_dict.write(tmp / "in", {**initial, "x": x, "dy": dy})
            native(
                binary,
                mode="operator",
                input=tmp / "in",
                output=tmp / "out",
                op=name,
                kernel=k,
                stride=stride,
                padding=pad,
                groups=groups,
                training=bias,
            )
            actual = state_dict.read(tmp / "out")
            wanted = {
                **op.state_dict(),
                "y": y,
                "dx": x.grad,
                **{"grad." + n: p.grad for n, p in op.named_parameters()},
            }
            assert actual.keys() == wanted.keys()
            case = f"{name}/b{n}/{side}/k{k}s{stride}p{pad}g{groups}/{int(bias)}"
            for key, val in wanted.items():
                gradient = key.startswith("grad.") or key == "dx"
                rows.append(
                    metric(
                        case,
                        key,
                        actual[key],
                        val,
                        "relative_l2" if gradient else "max_abs",
                        1e-4 if gradient or key == "y" else 1e-5,
                    )
                )
    return rows


def vision_ptx_cases(binary, tmp):
    """Exercise the FP32 shapes dispatched by the CIFAR CUDA kernels."""
    rows = []
    for n, side, ci, co, k, stride, groups in (
        (3, 16, 24, 144, 1, 1, 1),
        (3, 8, 32, 192, 1, 1, 1),
        (3, 32, 96, 96, 3, 2, 96),
        (3, 2, 5, 5, 0, 1, 1),
        (3, 4, 5, 5, 0, 1, 1),
        # Batch three exercises the generic implementations. Larger
        # batches also cover the tiled forward, dX and dW dispatches.
        (32, 32, 24, 144, 1, 1, 1),
        (32, 32, 144, 24, 1, 1, 1),
        (32, 32, 16, 96, 1, 1, 1),
        (32, 32, 96, 96, 3, 2, 96),
        (32, 32, 64, 64, 3, 1, 1),
        (32, 16, 128, 128, 3, 1, 1),
        (32, 8, 256, 256, 3, 1, 1),
        (32, 4, 512, 512, 3, 1, 1),
        (80, 4, 512, 512, 3, 1, 1),
        (128, 4, 512, 512, 3, 1, 1),
        (32, 32, 64, 128, 1, 2, 1),
        (32, 16, 128, 256, 1, 2, 1),
        (32, 8, 256, 512, 1, 2, 1),
        # Check incomplete reductions, the last batch and full-size tiles.
        (17, 32, 64, 128, 3, 2, 1),
        (32, 32, 64, 128, 3, 2, 1),
        (128, 32, 64, 128, 3, 2, 1),
        (32, 16, 128, 256, 3, 2, 1),
        (128, 16, 128, 256, 3, 2, 1),
        (32, 8, 256, 512, 3, 2, 1),
        (80, 8, 256, 512, 3, 2, 1),
        (128, 8, 256, 512, 3, 2, 1),
    ):
        torch.manual_seed(121)
        x = torch.randn(n, ci, side, side, requires_grad=True)
        tensors = {"x": x}
        if k:
            weight = torch.randn(co, ci // groups, k, k, requires_grad=True)
            tensors["weight"] = weight
            y = F.conv2d(x, weight, stride=stride, padding=k // 2, groups=groups)
        else:
            y = F.adaptive_avg_pool2d(x, 1)
        dy = torch.randn_like(y)
        y.backward(dy)
        state_dict.write(tmp / "in", {**tensors, "dy": dy})
        native(
            binary,
            mode="operator",
            op="conv" if k else "avgpool",
            input=tmp / "in",
            output=tmp / "out",
            kernel=k or 1,
            padding=k // 2,
            stride=stride,
            groups=groups,
        )
        actual = state_dict.read(tmp / "out")
        case = f"ptx/b{n}/{side}/c{ci}-{co}/k{k}s{stride}g{groups}"
        for key, ref in {
            "y": y,
            "dx": x.grad,
            **({"grad.weight": weight.grad} if k else {}),
        }.items():
            rows.append(
                metric(
                    case,
                    key,
                    actual[key],
                    ref,
                    "max_abs" if key == "y" else "relative_l2",
                    1e-4,
                )
            )
    return rows


def network(binary, tmp, model_name, n, side, steps, input_seed=83):
    torch.manual_seed(input_seed)
    native(binary, mode="init", model=model_name, output=tmp / "initial")
    model = load_model(model_name, tmp / "initial").to(torch.get_default_device())
    x = torch.randn(n, 3, side, side)
    y = torch.randint(0, 10, (n,))
    state_dict.write(tmp / "batch", {"x": x, "y": y})
    log = native(
        binary,
        mode="probe",
        model=model_name,
        weights=tmp / "initial",
        input=tmp / "batch",
        output=tmp / "out",
        batch=n,
        side=side,
        steps=steps,
    )
    actual = state_dict.read(tmp / "out")
    opt = torch.optim.SGD(
        model.parameters(), lr=0.1, momentum=0.9, weight_decay=0.0005, foreach=False
    )
    case = f"{model_name}/b{n}/{side}"
    results = []
    previous = None
    for i, record in enumerate(log):
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()
        if i == 0:
            reference = {
                **model.state_dict(),
                "probe.logits": logits,
                "probe.loss": loss,
                **{"grad." + name: p.grad for name, p in model.named_parameters()},
            }
            model.eval()
            with torch.no_grad():
                reference["probe.eval"] = model(x)
            model.train()
            assert actual.keys() == reference.keys()
            for name, t in reference.items():
                gradient = name.startswith("grad.")
                logits_tensor = name in ("probe.logits", "probe.eval")
                cuda = x.is_cuda
                if gradient:
                    kind, limit = "relative_l2", 1e-3 if cuda else 1e-4
                elif logits_tensor:
                    kind, limit = "max_abs", 1e-3 if cuda else 1e-4
                else:
                    kind, limit = "max_abs", 1e-5
                row = metric(case, name, actual[name], t, kind, limit)
                if logits_tensor and cuda:
                    row["relative_l2_limit"] = 1e-4
                    row["passed"] = row["passed"] and row["relative_l2"] <= 1e-4
                results.append(row)
        a = np.array(record["loss"], dtype=np.float32)
        b = loss.detach().cpu().numpy()
        row = metric(case, f"trajectory.{i+1}", a, b, "relative_l2", 1e-2)
        current = np.array([float(a), float(b)])
        row.update(native_loss=float(a), pytorch_loss=float(b))
        if previous is not None:
            native_direction, reference_direction = np.sign(current - previous)
            row["same_direction"] = bool(native_direction == reference_direction)
            row["passed"] = row["passed"] and row["same_direction"]
        results.append(row)
        previous = current
    assert len(log) == steps
    return results


def equality(actual, expected, omit=()):
    assert actual.keys() == expected.keys()
    for k in actual:
        if k not in omit:
            np.testing.assert_array_equal(actual[k], expected[k], err_msg=k)


def replay(binary, tmp, data, model, world):
    # Cross a shuffled epoch boundary, include an uneven final batch and evaluate.
    opts = dict(
        model=model,
        world=world,
        batch=4,
        epochs=2,
        train_limit=9,
        test_limit=5,
        data=data,
        lr=0.01,
    )
    first = native(binary, **opts, checkpoint=tmp / "continuous", indices=tmp / "a")
    before = native(
        binary, **opts, stop_after=2, checkpoint=tmp / "mid", indices=tmp / "b"
    )
    after = native(
        binary,
        **opts,
        resume=tmp / "mid",
        checkpoint=tmp / "restored",
        indices=tmp / "c",
    )

    def events(log):
        # CUDA graph memory belongs to the process. A replay may start with
        # fewer mapped pages than an uninterrupted run on the same GPU.
        for row in log:
            if "graph_peak_mib" in row:
                assert 0 <= row["graph_peak_mib"] <= row["graph_reserved_peak_mib"]
        return [
            {
                k: v
                for k, v in r.items()
                if k
                not in (
                    "images_s",
                    "seconds",
                    "train_seconds",
                    "graph_peak_mib",
                    "graph_reserved_peak_mib",
                )
            }
            for r in log
        ]

    assert events(first) == events(before + after)
    equality(state_dict.read(tmp / "continuous"), state_dict.read(tmp / "restored"))
    for rank in range(world):

        def log(prefix):
            return (tmp / f"{prefix}.rank{rank}.csv").read_text().splitlines()[1:]

        assert log("a") == log("b") + log("c")
    # Reusing the original index prefix after rolling back to the same mid-epoch
    # checkpoint removes any stale tail before appending the replayed batches.
    native(binary, **opts, resume=tmp / "mid", indices=tmp / "a")
    for rank in range(world):
        assert (tmp / f"a.rank{rank}.csv").read_text().splitlines()[1:] == (
            tmp / f"b.rank{rank}.csv"
        ).read_text().splitlines()[1:] + (
            tmp / f"c.rank{rank}.csv"
        ).read_text().splitlines()[
            1:
        ]
    restored_eval = native(
        binary,
        mode="eval",
        model=model,
        resume=tmp / "restored",
        test_limit=5,
        data=data,
        batch=4,
    )
    assert events(restored_eval) == [events(first)[-1]]
    return dict(
        model=model,
        world=world,
        steps=6,
        epochs=2,
        test_samples=5,
        exact_state=True,
        exact_losses=True,
        exact_indices=True,
        final_eval=restored_eval[0],
    )


def data_alignment(binary, tmp, root):
    comparisons = []
    for split, augment, epoch in (
        ("train", True, 0),
        ("train", True, 1),
        ("train", False, 0),
        ("test", False, 0),
    ):
        native(
            binary,
            mode="batch",
            data=root,
            split=split,
            augment=augment,
            epoch_index=epoch,
            batch=8,
            train_limit=65,
            test_limit=33,
            output=tmp / "batch",
        )
        actual = state_dict.read(tmp / "batch")
        rows = records(root, split == "train", 65 if split == "train" else 33)
        ids = (
            epoch_order(len(rows), 42, epoch)
            if split == "train"
            else list(range(len(rows)))
        )[:8]
        x, y = batch(rows, ids, augment, 42, epoch)
        equality(
            actual,
            {
                "x": x.numpy(),
                "y": y.numpy(),
                "indices": np.asarray(ids, dtype=np.int64),
            },
        )
        comparisons.append(
            dict(
                split=split,
                augment=augment,
                epoch=epoch,
                samples=len(ids),
                pixel_max_abs=0,
            )
        )
    return comparisons


def distributed(binary, tmp, data):
    native(binary, mode="shards", world=2, indices=tmp / "full", batch=128)
    sets = []
    for rank in range(2):
        with (tmp / f"full.rank{rank}.csv").open() as f:
            rows = list(csv.DictReader(f))
        ids = [int(row["index"]) for row in rows]
        sets.append(set(ids))
        assert len(ids) == len(sets[-1]) == 25000
        assert sum(r["step"] == "390" for r in rows) == 40
    assert sets[0].isdisjoint(sets[1]) and sets[0] | sets[1] == set(range(50000))
    common = dict(mode="probe", model="resnet18", batch=4, steps=1)
    native(binary, **common, world=1, output=tmp / "single")
    native(binary, **common, world=2, output=tmp / "pair", rank_outputs=True)
    one, two = state_dict.read(tmp / "single"), state_dict.read(tmp / "pair")
    equality(two, state_dict.read(tmp / "pair.rank1"))
    assert one.keys() == two.keys()
    grad_names = [k for k in one if k.startswith("grad.")]
    error = max(float(np.max(np.abs(one[k] - two[k]))) for k in grad_names)
    assert error <= 1e-5
    # Independent local backward passes also exercise the weighted reduction
    # on disjoint, uneven real CIFAR shards (3 + 2). Rank zero owns BN buffers.
    opts = dict(model="resnet18", lr=0.01)
    native(binary, mode="init", model="resnet18", output=tmp / "weights")
    initial = state_dict.read(tmp / "weights")
    native(
        binary,
        **opts,
        world=2,
        batch=5,
        train_limit=5,
        test_limit=2,
        epochs=1,
        data=data,
        checkpoint=tmp / "weighted",
    )
    result = state_dict.read(tmp / "weighted")
    order = epoch_order(5, 42, 0)
    rows = records(data, True, 5)
    gradients = {}
    for rank in range(2):
        ids = order[rank::2]
        x, y = batch(rows, ids, True, 42, 0)
        state_dict.write(tmp / "input", {"x": x, "y": y})
        native(
            binary,
            **opts,
            mode="probe",
            batch=len(ids),
            steps=1,
            input=tmp / "input",
            output=tmp / "local",
        )
        local = state_dict.read(tmp / "local")
        for k in grad_names:
            v = local[k] * np.float32(len(ids) / 5)
            if rank == 0:
                gradients[k] = v
            else:
                gradients[k] += v
        if rank == 0:
            for k in initial:
                if "running_" in k or k.endswith("num_batches_tracked"):
                    np.testing.assert_array_equal(local[k], result[k])
    weighted = max(
        float(
            np.max(
                np.abs(
                    result["sgd.momentum." + k[5:]]
                    - (g + np.float32(0.0005) * initial[k[5:]])
                )
            )
        )
        for k, g in gradients.items()
    )
    assert weighted <= 1e-5, weighted
    return dict(
        world=2,
        weighted_gradient_max_abs=weighted,
        distinct_shard_sizes=[3, 2],
        both_ranks_equal=True,
        rank_samples=[len(s) for s in sets],
        union=50000,
        intersection=0,
        tail=[40, 40],
        gradient_tensors=len(grad_names),
        same_input_gradient_max_abs=error,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--binary", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/cifar-10-batches-bin"))
    p.add_argument(
        "--suite",
        choices=("all", "ops", "models", "resume", "data", "distributed"),
        default="all",
    )
    p.add_argument("--full", action="store_true", help="all 6 batch/size combinations")
    p.add_argument(
        "--extra-batches",
        nargs="+",
        type=int,
        default=[],
        help="also check these model batches, e.g. 32 64 80 256 (80 is the CIFAR tail)",
    )
    p.add_argument(
        "--input-seed", type=int, default=83, help="network probe input seed"
    )
    p.add_argument(
        "--single-gpu", action="store_true", help="only run single-rank CUDA checks"
    )
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--output", type=Path)
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    if a.single_gpu and (a.device != "cuda" or a.suite == "distributed"):
        p.error("--single-gpu requires a single-rank CUDA suite")
    if a.binary is None:
        a.binary = Path("build") / a.device / "cifar10"
    if a.output is None:
        a.output = Path("build") / f"{a.device}-check" / "validation.json"
    if min(a.steps, a.threads, *a.extra_batches) < 1:
        p.error("steps, threads and batches must be positive")
    torch.set_num_threads(a.threads)
    os.environ["CIFAR_VERIFY_DEVICE"] = a.device
    if a.device == "cuda":
        configure_cuda(deterministic=True)
    torch.set_default_device(a.device)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    # The native probes run in fresh processes and must use the same
    # intra-op thread count as the PyTorch reference above.
    for name in (
        "VECLIB_MAXIMUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[name] = str(a.threads)
    os.environ["MKL_DYNAMIC"] = "FALSE"
    # Compare direct FP32 convolution on both sides. NNPACK can select a
    # transformed convolution for large batches. Timing uses stock PyTorch.
    torch.backends.nnpack.set_flags(False)
    torch.backends.mkldnn.enabled = False
    report = {
        "reference_convolution": (
            "PyTorch CUDA FP32, deterministic cuDNN, TF32 disabled"
            if a.device == "cuda"
            else "native CPU; NNPACK and oneDNN disabled"
        ),
        "device": a.device,
        "torch": torch.__version__,
        "threads": a.threads,
        "input_seed": a.input_seed,
        "metrics": [],
        "replay": [],
    }
    models = [a.model] if a.model else MODELS

    def persist():
        report["failed"] = [
            r["case"] + "/" + r["tensor"] for r in report["metrics"] if not r["passed"]
        ]
        a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    with tempfile.TemporaryDirectory(dir=a.output.parent) as d:
        tmp = Path(d)
        exe = a.binary.resolve()
        if a.suite in ("all", "ops"):
            report["metrics"].extend(ops(exe, tmp, a.full))
            if a.full and a.device == "cuda":
                report["metrics"].extend(vision_ptx_cases(exe, tmp))
            persist()
        if a.suite in ("all", "models"):
            batches = [1, 8, 128] if a.full else [8]
            batches = list(dict.fromkeys(batches + a.extra_batches))
            sides = (32, 64) if a.full else (32,)
            for model in models:
                for n, side in ((n, s) for n in batches for s in sides):
                    rs = network(exe, tmp, model, n, side, a.steps, a.input_seed)
                    report["metrics"].extend(rs)
                    persist()
                    print(
                        model,
                        n,
                        side,
                        sum(not r["passed"] for r in rs),
                        "out of",
                        len(rs),
                        flush=True,
                    )
        if a.suite in ("all", "resume"):
            for model in models:
                for world in ((1,) if a.single_gpu else (1, 2)):
                    report["replay"].append(replay(exe, tmp, a.data, model, world))
                    persist()
        if a.suite in ("all", "data"):
            report["data_alignment"] = data_alignment(exe, tmp, a.data)
            persist()
        if not a.single_gpu and a.suite in ("all", "distributed"):
            report["distributed"] = distributed(exe, tmp, a.data)
            persist()
    print(
        f'{len(report["metrics"])} metrics, {len(report["failed"])} outside tolerance; {a.output}'
    )
    if report["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
