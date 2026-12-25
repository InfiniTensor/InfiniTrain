"""Run two-rank gradient and restore checks, or audit an actual training epoch."""

import argparse
import json
import os
import socket
import subprocess
from pathlib import Path

import numpy as np

from sampling import epoch_order
from state_bin import read_bin


def compare(left, right, limit):
    a, b = read_bin(left), read_bin(right)
    if not a or a.keys() != b.keys():
        raise ValueError(f"Different tensor keys: {left}, {right}")
    errors = {}
    for key in a:
        if a[key].shape != b[key].shape or a[key].dtype != b[key].dtype:
            raise ValueError(f"Different tensor layout: {key}")
        errors[key] = float(np.abs(a[key].astype(np.float64) - b[key]).max())
    worst = max(errors, key=errors.get)
    if not all(np.isfinite(v) and v <= limit for v in errors.values()):
        raise ValueError(f"{left} vs {right}: {worst} max_abs={errors[worst]}")
    return {"tensor_count": len(a), "worst": worst, "max_abs": errors[worst]}


def audit_epoch(folder, epoch, size, global_batch=None, seed=None):
    if size < 2 or size % 2 or epoch < 0:
        raise ValueError(
            "Two ranks require a positive even dataset size and epoch >= 0"
        )
    if global_batch is not None and (global_batch < 2 or global_batch % 2):
        raise ValueError("Two ranks require a positive even global batch")
    order = None
    if seed is not None:
        if global_batch is None or not 0 <= seed < 2**64:
            raise ValueError("Seeded audit requires a global batch and a uint64 seed")
        order = epoch_order(size, seed, epoch)
        first_step = epoch * ((size + global_batch - 1) // global_batch)
    partitions = []
    for rank in range(2):
        steps = {}
        position = rank
        with (folder / f"samples-rank-{rank}.tsv").open() as lines:
            for line in lines:
                logged_epoch, step, sample = map(int, line.split())
                if logged_epoch == epoch:
                    if order is not None:
                        if position >= size:
                            raise ValueError(f"Extra sample in rank {rank}")
                        expected_step = first_step + position // global_batch
                        if (step, sample) != (expected_step, order[position]):
                            raise ValueError(
                                f"Rank {rank} global position {position}: expected "
                                f"step {expected_step} sample {order[position]}, "
                                f"observed step {step} sample {sample}"
                            )
                        position += 2
                    steps.setdefault(step, []).append(sample)
        if not steps:
            raise ValueError(f"Rank {rank} logged no samples for epoch {epoch}")
        partitions.append(steps)
    if partitions[0].keys() != partitions[1].keys():
        raise ValueError("Ranks executed different steps")
    sets = [{i for ids in rank.values() for i in ids} for rank in partitions]
    for rank, seen in zip(partitions, sets):
        if sum(map(len, rank.values())) != len(seen):
            raise ValueError("Sample repeated within one rank")
    if sets[0] & sets[1] or sets[0] | sets[1] != set(range(size)):
        raise ValueError("Rank partitions overlap or omit samples")
    if global_batch is not None:
        steps = (size + global_batch - 1) // global_batch
        first = epoch * steps
        expected = {
            first + i: min(global_batch, size - i * global_batch) // 2
            for i in range(steps)
        }
        for r, rank in enumerate(partitions):
            if {step: len(ids) for step, ids in rank.items()} != expected:
                raise ValueError(f"Rank {r} has an incorrect step number or batch size")
    result = {
        "epoch": epoch,
        "steps": len(partitions[0]),
        "rank_counts": list(map(len, sets)),
        "last_local_batch": [len(s[max(s)]) for s in partitions],
    }
    if order is not None:
        result["verified_order_seed"] = seed
    return result


def compare_rank_steps(straight, split, resumed, rank):
    name = f"steps-rank-{rank}.tsv"

    def read(folder):
        return np.loadtxt(folder / name, ndmin=2)

    expected, prefix, suffix = (read(folder) for folder in (straight, split, resumed))
    actual = np.vstack((prefix, suffix))
    if expected.shape != (4, 3) or len(suffix) != 1 or actual.shape != expected.shape:
        raise ValueError(f"Incomplete rank {rank} four-step audit")
    if not np.array_equal(expected[:, 0], np.arange(1, 5)) or not np.array_equal(
        actual[:, :2], expected[:, :2]
    ):
        raise ValueError(f"Rank {rank} differs in step or learning rate")
    error = float(np.abs(expected[:, 2] - actual[:, 2]).max())
    if not np.isfinite(expected).all() or not np.isfinite(error) or error > 1e-5:
        raise ValueError(f"Rank {rank} step loss differs: max_abs={error}")
    return {"steps": len(expected), "next_lr": suffix[0, 1], "loss_max_abs": error}


def compare_short_epoch(straight, resumed):
    records = [
        json.loads((folder / "epochs.jsonl").read_text().strip())
        for folder in (straight, resumed)
    ]
    for result in records:
        if result["measured_train_samples"] != 16 or result["test_samples"] != 4:
            raise ValueError("Incorrect global sample counts after the four-step epoch")
    errors = {
        key: abs(records[0][key] - records[1][key])
        for key in ("train_loss", "test_loss", "test_accuracy")
    }
    if errors["test_accuracy"] != 0 or not all(
        np.isfinite(value) and value <= 1e-5 for value in errors.values()
    ):
        raise ValueError(f"Restored epoch metrics differ: {errors}")
    return {"train_samples": 16, "test_samples": 4, "absolute_errors": errors}


def run_checks(args):
    args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    prefix = [
        str(args.binary.resolve()),
        f"--dataset={args.dataset.resolve()}",
        "--model=resnet18",
        "--device=cuda",
        "--limit_train=16",
        "--limit_test=4",
        "--epochs=2",
        "--seed=42",
        "--log_every=1",
    ]

    def launch(name, ranks, *flags):
        folder = args.output / name
        cmd = prefix + [f"--output={folder.resolve()}", *flags]
        if ranks == 2:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            cmd = [
                str(args.launcher.resolve()),
                "--nproc_per_node=2",
                f"--rdzv_endpoint=127.0.0.1:{port}",
                *cmd,
            ]
        with (args.output / (name + ".log")).open("w") as log:
            subprocess.run(
                cmd,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "NVIDIA_TF32_OVERRIDE": "0"},
            )
        return folder

    for case, single_batch, common in [
        ("same", 2, ["--replicate_batch"]),
        ("disjoint", 4, ["--freeze_bn"]),
    ]:
        single = launch(
            case + "-single",
            1,
            f"--batch_size={single_batch}",
            "--stop_after_step=1",
            "--dump_gradients",
            *common,
        )
        dual = launch(
            case + "-dual",
            2,
            "--batch_size=4",
            "--stop_after_step=1",
            "--dump_gradients",
            *common,
        )
        for r in (0, 1):
            results[f"{case}_rank{r}"] = compare(
                single / "gradient-rank-0.bin", dual / f"gradient-rank-{r}.bin", 1e-5
            )

    base = ["--batch_size=4", "--sample_log", "--audit_resume"]
    straight = launch("continuous", 2, "--stop_after_step=4", *base)
    split = launch("split", 2, "--stop_after_step=3", *base)
    saved = split / "step-3"
    resumed = launch(
        "resumed",
        2,
        f"--resume={saved.resolve()}",
        "--stop_after_step=4",
        *base,
    )
    for r in (0, 1):
        results[f"restore_rank{r}"] = compare(
            saved / "rank_000000/model.ckpt", resumed / f"reloaded-rank-{r}.bin", 0
        )

        def rows(directory):
            return (directory / f"samples-rank-{r}.tsv").read_text().splitlines()

        if rows(straight) != rows(split) + rows(resumed):
            raise ValueError(f"Restored rank {r} uses different samples")
        results[f"reload_optimizer_rank{r}"] = compare(
            split / f"stopped-optimizer-rank-{r}.bin",
            resumed / f"reloaded-optimizer-rank-{r}.bin",
            0,
        )
        for kind in ("stopped", "stopped-optimizer"):
            name = f"{kind}-rank-{r}.bin"
            results[f"{kind}_rank{r}"] = compare(straight / name, resumed / name, 1e-5)
        results[f"steps_rank{r}"] = compare_rank_steps(straight, split, resumed, r)
    for kind in ("model", "optimizer"):
        results["continued_" + kind] = compare(
            straight / f"step-4/rank_000000/{kind}.ckpt",
            resumed / f"step-4/rank_000000/{kind}.ckpt",
            1e-5,
        )
    results["short_epoch"] = audit_epoch(straight, 0, 16, 4, seed=42)
    results["restored_epoch"] = compare_short_epoch(straight, resumed)
    (args.output / "distributed.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    for field in ("binary", "launcher", "dataset", "output"):
        run.add_argument(field, type=Path)
    audit = sub.add_parser("audit-epoch")
    audit.add_argument("folder", type=Path)
    audit.add_argument("--epoch", type=int, default=0, help="Zero-based epoch")
    audit.add_argument("--size", type=int, default=50000)
    audit.add_argument("--seed", type=int, help="Verify the shuffled sample stream")
    audit.add_argument(
        "--global-batch",
        type=int,
        help="Validate per-rank batch sizes and global step numbers",
    )
    opts = p.parse_args()
    if opts.action == "run":
        run_checks(opts)
    else:
        print(
            json.dumps(
                audit_epoch(
                    opts.folder, opts.epoch, opts.size, opts.global_batch, opts.seed
                )
            )
        )
