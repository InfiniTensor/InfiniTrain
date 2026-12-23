"""Reduce CIFAR-10 verification, performance and training logs to portable tables."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median, pstdev

ERRORS = ("max_abs", "mean_abs", "p50", "p95", "p99", "relative_l2")


def named_path(text):
    label, sep, filename = text.partition("=")
    if not sep or not label or not filename:
        raise argparse.ArgumentTypeError("expected LABEL=PATH")
    return label, Path(filename)


def write_table(path, rows):
    if not rows:
        return
    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    data = output.getvalue().encode()
    if path.suffix == ".gz":
        data = gzip.compress(data, mtime=0)
    path.write_bytes(data)


def category(metric):
    case, tensor = metric["case"].split("/")[0], metric["tensor"]
    if case not in ("resnet18", "mobilenetv2"):
        return case
    if tensor.startswith(("probe.", "trajectory.")):
        return tensor if tensor.startswith("probe.") else "trajectory"
    if tensor.startswith("grad."):
        return "grad"
    if tensor.endswith(("running_mean", "running_var", "num_batches_tracked")):
        return "bn_buffer"
    return "parameter"


def validation(files, dest):
    full, summary = [], []
    for label, path in files:
        result = json.loads(path.read_text())
        metrics = result["metrics"]
        if result["failed"] or not metrics:
            raise ValueError(f"{path} has missing or failing comparisons")
        groups = defaultdict(list)
        for item in metrics:
            check, limit = item["check"], item["limit"]
            if (
                not item["passed"]
                or not item[check] <= limit
                or not item.get("same_direction", True)
                or item["relative_l2"] > item.get("relative_l2_limit", math.inf)
                or not all(math.isfinite(item[field]) for field in ERRORS)
            ):
                raise ValueError(f"Failed comparison in {path}: {item}")
            full.append(dict(run=label, **item))
            groups[category(item), check, limit, item.get("relative_l2_limit")].append(
                item
            )
        for (name, check, limit, l2_limit), group in sorted(groups.items()):
            # These are maxima of tensor-level statistics. A small layer cannot
            # disappear behind a large layer in the summary.
            worst = max(group, key=lambda x: x[check])
            summary.append(
                dict(
                    run=label,
                    category=name,
                    check=check,
                    limit=limit,
                    relative_l2_limit=l2_limit,
                    count=len(group),
                    **{
                        f"worst_{field}": max(x[field] for x in group)
                        for field in ERRORS
                    },
                    case=worst["case"],
                    tensor=worst["tensor"],
                )
            )
    write_table(dest / "validation.csv.gz", full)
    write_table(dest / "validation-summary.csv", summary)


def benchmarks(files, dest):
    rows, trials, groups = [], [], defaultdict(list)
    for label, path in files:
        result = json.loads(path.read_text())
        for group in result["results"]:
            # benchmark_cpu.py stores one pair per group. The CUDA matrix
            # stores multiple paired trials with up to four backends each.
            if "trials" in group:
                paired = group["trials"]
                if len(paired) != result["repeat"] or any(
                    trial.keys() != group["median_images_s"].keys() for trial in paired
                ):
                    raise ValueError(f"Incomplete benchmark group in {path}")
            else:
                paired = [{k: group[k] for k in ("native", "pytorch")}]
            for trial in paired:
                order = result.get("run_order", list(trial))
                if len(order) != len(trial) or set(order) != set(trial):
                    raise ValueError(f"Invalid benchmark order in {path}")
                for backend, r in trial.items():
                    key = dict(
                        run=label,
                        device=r["device"],
                        world=r["world"],
                        threads=result.get("threads", 1),
                        model=group["model"],
                        amp=group.get("amp", "fp32"),
                        batch=group["batch"],
                        backend=backend,
                        cuda_graph=r["cuda_graph"],
                        warmup=r["warmup"],
                        steps=r["steps"],
                    )
                    if (
                        r["model"] != key["model"]
                        or r["amp"] != key["amp"]
                        or r["batch"] != key["batch"]
                        or r["world"] != group.get("world", 1)
                        or r["steps"] <= 0
                        or not 0 < r["images_s"] < math.inf
                        # The V6 graph benchmark didn't return its final loss.
                        or ("last_loss" not in r and backend != "baseline")
                        or ("last_loss" in r and not math.isfinite(r["last_loss"]))
                        or not math.isclose(
                            r["ms_step"] * r["images_s"],
                            1000 * r["batch"],
                            rel_tol=1e-6,
                        )
                    ):
                        raise ValueError(f"Inconsistent benchmark {key} in {path}")
                    groups[tuple(key.items())].append(
                        dict(r, position=order.index(backend) + 1)
                    )
    for items, runs in groups.items():
        key = dict(items)
        speeds = [r["images_s"] for r in runs]
        for i, r in enumerate(runs, 1):
            trials.append(
                dict(
                    **key,
                    trial=i,
                    position=r["position"],
                    images_s=r["images_s"],
                    ms_step=r["ms_step"],
                    last_loss=r.get("last_loss"),
                    peak_rss_mib=r.get("rank0_peak_rss_mib"),
                    peak_mib=r["rank0_peak_device_mib"],
                    graph_peak_mib=r.get("rank0_graph_peak_mib"),
                    graph_reserved_peak_mib=r.get("rank0_graph_reserved_peak_mib"),
                    driver_samples=r.get("driver_memory", {}).get("samples"),
                    driver_peak_mib=r.get("driver_memory", {}).get("peak_mib"),
                )
            )
        rows.append(
            dict(
                **key,
                repeats=len(runs),
                median_images_s=median(speeds),
                min_images_s=min(speeds),
                max_images_s=max(speeds),
                std_images_s=pstdev(speeds),
                median_ms_step=median(r["ms_step"] for r in runs),
                max_peak_mib=max(r["rank0_peak_device_mib"] for r in runs),
                max_rank0_rss_mib=max(
                    (
                        r["rank0_peak_rss_mib"]
                        for r in runs
                        if r.get("rank0_peak_rss_mib") is not None
                    ),
                    default=None,
                ),
            )
        )
    # Eager CUDA has an extra untimed warmup in place of graph replay.
    # Reject ambiguous comparisons if a label covers more than one recipe.
    fields = ("run", "device", "threads", "model", "amp", "batch", "steps")
    by_config = {}
    for row in rows:
        sig = tuple(row[k] for k in fields) + (row["world"], row["backend"])
        if sig in by_config:
            raise ValueError(
                f"Multiple recipes for {sig}. Give each recipe its own label."
            )
        by_config[sig] = row["median_images_s"]
    for row in rows:
        sig = tuple(row[k] for k in fields)
        speed = row["median_images_s"]
        if row["backend"] == "native":
            for other in ("baseline", "pytorch", "eager", "graph"):
                target = by_config.get(sig + (row["world"], other))
                if target:
                    row[f"ratio_vs_{other}"] = speed / target
        if row["world"] > 1:
            target = by_config.get(sig + (1, row["backend"]))
            if target:
                row["speedup_fixed_global_batch"] = speed / target
    write_table(dest / "benchmarks.csv", rows)
    write_table(dest / "trials.csv", trials)
    return rows


def training_runs(path):
    if path.suffix == ".jsonl":
        # torch_reference.py records one JSON object per epoch.
        epochs = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
        if not epochs or any(
            r["event"] != "epoch" or r["samples"] != 50000 for r in epochs
        ):
            raise ValueError(f"Expected full CIFAR-10 epoch records in {path}")
        r = epochs[-1]
        if any(
            any(e[k] != r[k] for k in ("model", "amp", "batch", "seed", "cuda_graph"))
            or e.get("augment", True) != r.get("augment", True)
            or e["steps"] != math.ceil(50000 / r["batch"])
            or not math.isclose(e["images_s"] * e["train_seconds"], 50000, rel_tol=1e-6)
            for e in epochs
        ):
            raise ValueError(f"Inconsistent PyTorch configuration in {path}")
        clock = path.with_suffix(".clock")
        wall = None
        if clock.is_file():
            start, end = map(float, clock.read_text().split())
            wall = end - start
        return [
            dict(
                model=r["model"],
                amp=r["amp"],
                seed=r["seed"],
                batch=r["batch"],
                augment=r.get("augment", True),
                steps=sum(x["steps"] for x in epochs),
                peak_mib=max(x["peak_device_mib"] for x in epochs),
                cuda_graph=r["cuda_graph"],
                log_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                wall_seconds=wall,
                accuracy=r["accuracy"],
                epochs=epochs,
            )
        ]
    result = json.loads(path.read_text())
    if not result["runs"] or not all(r["reload_matches"] for r in result["runs"]):
        raise ValueError(f"Missing or non-matching checkpoint in {path}")
    return [
        dict(
            run,
            binary_sha256=result.get("binary_sha256"),
            cuda_graph=result.get("cuda_graph"),
            threads=result.get("threads"),
        )
        for run in result["runs"]
    ]


def training_summary(runs):
    """Aggregate whole runs. The epoch with the highest accuracy isn't selected."""
    groups = defaultdict(list)
    keys = ("run", "model", "amp", "augment", "batch")
    for r in runs:
        groups[tuple(r[k] for k in keys)].append(r)
    rows = []
    for key, group in groups.items():
        row = dict(zip(keys, key))
        row["seeds"] = " ".join(map(str, sorted(r["seed"] for r in group)))
        for field in (
            "images_s",
            "accuracy",
            "ms_step",
            "seconds_epoch",
            "wall_seconds",
        ):
            values = [r[field] for r in group]
            if None in values:
                continue
            row[f"median_{field}"] = median(values)
            if field in ("images_s", "accuracy"):
                row[f"min_{field}"] = min(values)
                row[f"max_{field}"] = max(values)
        row["max_peak_mib"] = max(r["peak_mib"] for r in group)
        rows.append(row)
    return rows


def training(files, dest):
    runs, curves, seen = [], [], set()
    for label, path in files:
        for r in training_runs(path):
            key = dict(
                run=label,
                model=r["model"],
                amp=r["amp"],
                augment=r["augment"],
                batch=r["batch"],
                seed=r["seed"],
            )
            signature = tuple(key.values())
            if signature in seen:
                raise ValueError(f"Duplicate training run {key}")
            seen.add(signature)
            epochs = r["epochs"]
            seconds = sum(e["train_seconds"] for e in epochs)
            if [e["epoch"] for e in epochs] != list(range(1, 21)) or r[
                "steps"
            ] != 20 * math.ceil(50000 / r["batch"]):
                raise ValueError(f"Incomplete training run {key}")
            wall = r.get("wall_seconds")
            if (
                not 0 < seconds < math.inf
                or epochs[-1]["accuracy"] != r["accuracy"]
                or (wall is not None and not seconds <= wall < math.inf)
            ):
                raise ValueError(f"Invalid training summary {key}")
            runs.append(
                dict(
                    **key,
                    cuda_graph=r.get("cuda_graph"),
                    threads=r.get("threads"),
                    steps=r["steps"],
                    accuracy=r["accuracy"],
                    images_s=1e6 / seconds,
                    ms_step=1000 * seconds / r["steps"],
                    seconds_epoch=seconds / 20,
                    train_seconds=seconds,
                    eval_seconds=sum(e.get("eval_seconds", 0) for e in epochs) or None,
                    wall_seconds=wall,
                    peak_mib=r["peak_mib"],
                    graph_peak_mib=r.get("graph_peak_mib"),
                    graph_reserved_peak_mib=r.get("graph_reserved_peak_mib"),
                    reload_matches=r.get("reload_matches"),
                    tuning_sha256=r.get("tuning_sha256"),
                    checkpoint_sha256=r.get("checkpoint_sha256"),
                    log_sha256=r.get("log_sha256"),
                    binary_sha256=r.get("binary_sha256"),
                )
            )
            for e in epochs:
                loss = e["loss"] if "loss" in e else e["train_loss"]
                if (
                    not all(
                        math.isfinite(v) for v in (loss, e["test_loss"], e["accuracy"])
                    )
                    or not 0 < e["train_seconds"] < math.inf
                    or not math.isclose(
                        e["lr"],
                        0.05 * (1 + math.cos(math.pi * (e["epoch"] - 1) / 20)),
                        abs_tol=1e-7,
                    )
                    or not 0 <= e["accuracy"] <= 1
                ):
                    raise ValueError(f"Invalid metrics {key} epoch {e['epoch']}")
                curves.append(
                    dict(
                        **key,
                        epoch=e["epoch"],
                        lr=e["lr"],
                        train_loss=loss,
                        test_loss=e["test_loss"],
                        accuracy=e["accuracy"],
                        train_seconds=e["train_seconds"],
                        eval_seconds=e.get("eval_seconds"),
                    )
                )
    write_table(dest / "training.csv", runs)
    write_table(dest / "training-summary.csv", training_summary(runs))
    write_table(dest / "epochs.csv", curves)
    return curves


def style_axes(ax):
    ax.grid(axis="y", color="#dce4e9", lw=0.65)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5, labelsize=9, colors="#455d70")


def plot_training(curves, label, dest):
    """Show per-epoch medians and the full range across seeds."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    models = {"resnet18": "ResNet-18", "mobilenetv2": "MobileNetV2"}
    colors = {"fp32": "#146b62", "bf16": "#4254be", "fp16": "#c96122"}
    keys = {
        "train_loss": "Train loss",
        "test_loss": "Test loss",
        "accuracy": "Test accuracy (%)",
    }
    samples = defaultdict(dict)
    for r in curves:
        if r["run"] == label and r["augment"] and r["batch"] == 128:
            samples[r["model"], r["amp"], r["epoch"]][r["seed"]] = r
    seeds = sorted(samples["resnet18", "fp32", 1])
    if not seeds or any(
        sorted(samples[m, p, e]) != seeds
        for m in models
        for p in colors
        for e in range(1, 21)
    ):
        raise ValueError(
            f"{label} needs both models, all three precisions and matching seeds"
        )

    fig = Figure(figsize=(12, 6.7), facecolor="white")
    FigureCanvasAgg(fig)
    grid = fig.subplots(2, 3, sharex=True, sharey="col")
    fig.subplots_adjust(
        left=0.078, right=0.978, top=0.812, bottom=0.124, hspace=0.43, wspace=0.215
    )
    fig.text(
        0.043,
        0.935,
        f"CIFAR-10    /    {label}",
        fontsize=17,
        color="#182b3b",
        weight="bold",
    )
    fig.text(
        0.043,
        0.89,
        "Batch 128   ·   20 epochs   ·   Random crop and horizontal flip",
        fontsize=10,
        color="#4b5c6a",
    )
    x = list(range(1, 21))
    for i, (model, name) in enumerate(models.items()):
        for j, (key, title) in enumerate(keys.items()):
            ax = grid[i][j]
            for p, color in colors.items():
                values = [
                    [
                        v[key] * (100 if key == "accuracy" else 1)
                        for v in samples[model, p, e].values()
                    ]
                    for e in x
                ]
                ax.fill_between(
                    x,
                    list(map(min, values)),
                    list(map(max, values)),
                    color=color,
                    alpha=0.10,
                    linewidth=0,
                )
                ax.plot(
                    x,
                    list(map(median, values)),
                    color=color,
                    lw=1.75,
                    marker="o",
                    markersize=2.5,
                    label=p.upper(),
                )
            ax.set_title(
                title, loc="left", fontsize=11, weight="bold", color="#223746", pad=8
            )
            if j == 0:
                ax.set_ylabel(
                    name, fontsize=11, weight="bold", color="#223746", labelpad=8
                )
            ax.set(xlim=(1, 20), xticks=[1, 5, 10, 15, 20])
            if key == "accuracy":
                ax.set(ylim=(0, 100), yticks=range(0, 101, 20))
            elif i == len(models) - 1:
                ax.set_ylim(bottom=0)
            style_axes(ax)
    fig.legend(
        *grid[0][0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.965),
        ncol=3,
        frameon=False,
        handlelength=2,
        fontsize=10,
    )
    fig.text(
        0.078,
        0.035,
        "Horizontal axis shows epoch. Lines show medians and shading shows min–max across seeds "
        + ", ".join(map(str, seeds))
        + ".",
        color="#4b5c6a",
        fontsize=9,
    )
    fig.savefig(dest / "training.png", dpi=165)


def plot_benchmark(rows, label, dest):
    """Compare the same resident batch with and without graph replay."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    models = ("resnet18", "mobilenetv2")
    names = ("ResNet-18", "MobileNetV2")
    modes = ("fp32", "bf16", "fp16")
    sizes = (32, 64, 128, 256)
    styles = {
        "native": ("InfiniTrain", "#146b62", "o", "-"),
        "baseline": ("Previous build", "#647789", "^", "--"),
        "graph": ("PyTorch Graph", "#4254be", "s", "-"),
        "eager": ("PyTorch eager", "#c96122", "D", "--"),
    }
    data = {}
    for r in rows:
        if r["run"] != label or r["world"] != 1 or r["device"] != "cuda":
            continue
        key = (r["model"], r["amp"], r["batch"], r["backend"])
        if key in data:
            raise ValueError(f"Ambiguous benchmark series {label} {key}")
        data[key] = r
    series = [k for k in styles if any(row[3] == k for row in data)]
    if "native" not in series or any(
        (m, p, n, b) not in data
        for m in models
        for p in modes
        for n in sizes
        for b in series
    ):
        raise ValueError(
            f"{label} needs both models, three precisions and all four batch sizes"
        )

    fig = Figure(figsize=(12, 6.6), facecolor="white")
    FigureCanvasAgg(fig)
    grid = fig.subplots(2, 3, sharex=True, sharey="col")
    fig.subplots_adjust(
        left=0.077, right=0.975, top=0.804, bottom=0.133, hspace=0.37, wspace=0.22
    )
    fig.text(
        0.043,
        0.932,
        f"CIFAR-10    /    {label}",
        fontsize=17,
        color="#182b3b",
        weight="bold",
    )
    fig.text(
        0.043,
        0.884,
        "Resident batch   ·   Forward, loss, backward and SGD   ·   Thousand images per second",
        fontsize=10,
        color="#4b5c6a",
    )
    for i, model in enumerate(models):
        for j, mode in enumerate(modes):
            ax = grid[i][j]
            for b in series:
                name, color, marker, line = styles[b]
                points = [data[model, mode, n, b] for n in sizes]
                x = range(len(sizes))
                ax.fill_between(
                    x,
                    [a["min_images_s"] / 1000 for a in points],
                    [a["max_images_s"] / 1000 for a in points],
                    color=color,
                    alpha=0.12,
                    linewidth=0,
                )
                ax.plot(
                    x,
                    [a["median_images_s"] / 1000 for a in points],
                    color=color,
                    marker=marker,
                    markersize=4.5,
                    linestyle=line,
                    lw=2.3 if b == "native" else 1.6,
                    label=name,
                )
            ax.set_title(
                mode.upper(),
                loc="left",
                fontsize=11,
                weight="bold",
                color="#223746",
                pad=7,
            )
            if j == 0:
                ax.set_ylabel(
                    names[i], fontsize=11, weight="bold", color="#223746", labelpad=8
                )
            ax.set_xticks(x, labels=sizes)
            # A shared limit set before the second row freezes autoscaling.
            if i == len(models) - 1:
                ax.set_ylim(bottom=0)
            style_axes(ax)
    fig.legend(
        *grid[0][0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.964),
        ncol=len(series),
        frameon=False,
        handlelength=2,
        fontsize=10,
    )
    fig.text(
        0.077,
        0.035,
        "Horizontal axis shows batch size. Lines show medians and shading shows min–max across trials.",
        color="#4b5c6a",
        fontsize=9,
    )
    fig.savefig(dest / "throughput.png", dpi=165)


def source_artifacts(args):
    rows = []
    for kind in ("train", "benchmark", "validation"):
        seen = set()
        for label, path in getattr(args, kind):
            if path.resolve() in seen:
                raise ValueError(f"Repeated {kind} source {path}")
            seen.add(path.resolve())
            for file in [path] + (
                [path.with_suffix(".clock")] if path.suffix == ".jsonl" else []
            ):
                if file != path and not file.is_file():
                    continue
                data = file.read_bytes()
                row = dict(
                    run=label,
                    category=kind,
                    file=file.name,
                    sha256=hashlib.sha256(data).hexdigest(),
                )
                if file.suffix == ".json":
                    info = json.loads(data)
                    for k in (
                        "device",
                        "processor",
                        "threads",
                        "torch",
                        "cuda",
                        "cudnn",
                        "input_seed",
                        "seed",
                        "tf32",
                        "binary_sha256",
                    ):
                        if k in info:
                            row[k] = info[k]
                    for k, digest in info.get("sha256", {}).items():
                        if k in ("native", "baseline"):
                            row[k + "_sha256"] = digest
                elif file.suffix == ".jsonl":
                    info = json.loads(
                        next(line for line in data.splitlines() if line.strip())
                    )
                    row["seed"] = info["seed"]
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--validation",
        action="append",
        type=named_path,
        default=[],
        metavar="LABEL=JSON",
    )
    parser.add_argument(
        "--benchmark",
        action="append",
        type=named_path,
        default=[],
        metavar="LABEL=JSON",
    )
    parser.add_argument(
        "--train",
        action="append",
        type=named_path,
        default=[],
        metavar="LABEL=FILE",
        help="train_precision JSON or an augmented torch_reference train JSONL",
    )
    parser.add_argument(
        "--plot", metavar="LABEL", help="plot one training series with Matplotlib"
    )
    parser.add_argument(
        "--plot-benchmark",
        metavar="LABEL",
        help="plot a complete CUDA benchmark series",
    )
    args = parser.parse_args()
    if not (args.validation or args.benchmark or args.train):
        parser.error("provide at least one input")
    args.output.mkdir(parents=True, exist_ok=True)
    sources = source_artifacts(args)
    validation(args.validation, args.output)
    rows = benchmarks(args.benchmark, args.output)
    if args.plot_benchmark:
        plot_benchmark(rows, args.plot_benchmark, args.output)
    curves = training(args.train, args.output)
    if args.plot:
        plot_training(curves, args.plot, args.output)
    write_table(args.output / "sources.csv", sources)


if __name__ == "__main__":
    main()
