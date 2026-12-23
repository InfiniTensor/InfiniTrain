"""Train the competition configuration and verify logs and checkpoint reloads."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from itertools import zip_longest
from pathlib import Path

import numpy as np

import state_dict

MIN_ACCURACY = {"resnet18": 0.80, "mobilenetv2": 0.70}
BATCH = 128
EPOCHS = 20
SAMPLES = 50000
STEPS = math.ceil(SAMPLES / BATCH)
TUNING = "trainer.cuda_tuning"
TUNING_PEER = TUNING + ".rank1"
TUNING_FIELDS = ("trainer.recipe", "trainer.precision", TUNING)


TIMING_FIELDS = {
    "seconds",
    "images_s",
    "train_seconds",
    "peak_device_mib",
    "graph_peak_mib",
    "graph_reserved_peak_mib",
}


def training_event(row):
    """Compare the actual learning trajectory independently of runtime noise."""
    return {k: v for k, v in row.items() if k not in TIMING_FIELDS}


def check_state(lhs, rhs, label):
    """Check names, metadata and bytes, independent of serialization order."""
    check(lhs.keys() == rhs.keys(), f"{label}: checkpoint keys differ")
    for k, a in lhs.items():
        b = rhs[k]
        check(
            a.shape == b.shape
            and a.dtype == b.dtype
            and np.isfinite(a).all()
            and a.tobytes() == b.tobytes(),
            f"{label}: checkpoint differs in {k}",
        )


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_events(path):
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            for key, value in row.items():
                if isinstance(value, float):
                    check(math.isfinite(value), f"{path}: non-finite {key}")
            yield row


def compare_run(path, state, reference):
    """Verify a second full run, including every saved optimizer and RNG value."""
    previous = reference / path.name
    current_ckpt = path.with_suffix(".ckpt")
    previous_ckpt = previous.with_suffix(".ckpt")
    for a, b in ((path, previous), (current_ckpt, previous_ckpt)):
        check(not a.samefile(b), f"Expected independent files, got {a} twice")
    digest = hashlib.sha256()
    rows = zip_longest(read_events(path), read_events(previous))
    count = 0
    for count, (left, right) in enumerate(rows, start=1):
        label = f"{path.name} event {count}"
        check(left is not None and right is not None, f"{label}: log length differs")
        a, b = training_event(left), training_event(right)
        check(a == b, f"{label}: {a} != {b}")
        digest.update(json.dumps(a, sort_keys=True).encode())
    check_state(state, state_dict.read(previous_ckpt), path.name)
    return dict(
        events=count,
        events_sha256=digest.hexdigest(),
        state_tensors=len(state),
        reference_log_sha256=sha256(previous),
        reference_checkpoint_sha256=sha256(previous_ckpt),
    )


def save_tuning(path, state):
    """Keep only algorithm selections and the configuration they belong to."""
    check(not path.exists(), f"{path}: refusing to overwrite a tuning file")
    fields = TUNING_FIELDS
    if state["trainer.recipe"][-1] == 2:
        fields += (TUNING_PEER,)
    state_dict.write(path, {k: state[k] for k in fields})


def audit_indices(directory, name):
    """Audit the two actual training logs, including the smaller last step."""
    files = [directory / f"{name}.rank{rank}.csv" for rank in range(2)]
    parts = []
    expected = np.arange(SAMPLES, dtype=np.int64)
    for rank, path in enumerate(files):
        with path.open() as stream:
            check(stream.readline().strip() == "epoch,step,index", "index header")
            rows = np.loadtxt(stream, dtype=np.int64, delimiter=",", ndmin=2)
        check(rows.shape == (EPOCHS * SAMPLES // 2, 3), f"{name}: rank {rank} count")
        part = rows.reshape(EPOCHS, -1, 3)
        check(
            np.all(part[:, :, 0] == np.arange(EPOCHS)[:, None])
            and np.all(
                part[:, :, 1]
                == np.arange(EPOCHS)[:, None] * STEPS + expected[rank::2] // BATCH
            ),
            f"{name}: unexpected epoch or step in rank {rank} log",
        )
        parts.append(part[:, :, 2])
    epochs = []
    for epoch, (a, b) in enumerate(zip(*parts), 1):
        check(
            np.array_equal(np.sort(np.concatenate((a, b))), expected),
            f"{name}: missing or repeated samples in epoch {epoch}",
        )
        epochs.append(
            dict(epoch=epoch, rank0=len(a), rank1=len(b), union=SAMPLES, intersection=0)
        )
    return dict(sha256=[sha256(path) for path in files], epochs=epochs)


def summarize(
    directory,
    model,
    amp,
    augment,
    seed,
    device="cuda",
    export=None,
    replay=None,
    reference=None,
    world=1,
):
    name = f"{model}-{amp}" + ("" if augment else "-noaug")
    path = directory / (name + ".jsonl")
    events = iter(read_events(path))
    curve = []
    for epoch in range(1, EPOCHS + 1):
        partial_loss = elapsed = 0.0
        expected_lr = 0.05 * (1 + math.cos(math.pi * (epoch - 1) / EPOCHS))
        for index in range(STEPS):
            number = (epoch - 1) * STEPS + index + 1
            step = next(events, {})
            size = min(BATCH, SAMPLES - BATCH * index)
            check(
                step.get("event") == "step"
                and step["step"] == number
                and step["epoch"] == epoch
                and step["samples"] == size
                and math.isclose(step["lr"], expected_lr, abs_tol=1e-7)
                and step["seconds"] > 0,
                f"{name}: invalid step {number}",
            )
            elapsed += step["seconds"]
            partial_loss += step["loss"] * size
        train, test = next(events, {}), next(events, {})
        check(
            train.get("event") == "epoch"
            and train["epoch"] == epoch
            and train["samples"] == SAMPLES
            and math.isclose(train["train_seconds"], elapsed, rel_tol=1e-6)
            and math.isclose(train["train_loss"], partial_loss / SAMPLES, rel_tol=1e-6)
            and (
                train["peak_device_mib"] > 0
                if device == "cuda"
                else train["peak_device_mib"] == 0
            )
            and train.get("model", model) == model
            and train.get("amp", amp) == amp
            and math.isclose(train["images_s"], SAMPLES / elapsed, rel_tol=1e-6),
            f"{name}: inconsistent training statistics in epoch {epoch}",
        )
        check(
            test.get("event") == "eval"
            and test["epoch"] == epoch
            and test["samples"] == 10000
            and 0 <= test["accuracy"] <= 1,
            f"{name}: invalid evaluation in epoch {epoch}",
        )
        curve.append(
            dict(
                epoch=epoch,
                lr=step["lr"],
                loss=train["train_loss"],
                train_seconds=train["train_seconds"],
                peak_mib=train["peak_device_mib"],
                graph_peak_mib=train.get("graph_peak_mib"),
                graph_reserved_peak_mib=train.get("graph_reserved_peak_mib"),
                test_loss=test["loss"],
                accuracy=test["accuracy"],
                eval_seconds=test["seconds"],
            )
        )
    check(next(events, None) is None, f"{name}: trailing records")
    (reloaded,) = read_events(directory / (name + ".reload.jsonl"))
    for key in ("event", "epoch", "samples", "loss", "accuracy"):
        check(reloaded[key] == test[key], f"{name}: checkpoint reload differs in {key}")
    checkpoint = directory / (name + ".ckpt")
    state = state_dict.read(checkpoint)
    if "trainer.precision" in state:
        check(
            tuple(state["trainer.precision"])
            == (int(amp == "fp16"), int(amp == "bf16"), 128 if amp == "fp16" else 1),
            f"{name}: incorrect precision or loss scale",
        )
    check(
        tuple(state["trainer.cursor"]) == (EPOCHS, 0, STEPS * EPOCHS, EPOCHS),
        f"{name}: checkpoint cursor",
    )
    check(
        tuple(state["trainer.recipe"])
        == (
            1,
            18 if model == "resnet18" else 2,
            seed,
            EPOCHS,
            BATCH,
            SAMPLES,
            int(augment),
            world,
        ),
        f"{name}: checkpoint recipe",
    )
    check(
        np.allclose(state["trainer.hyper"], [0.1, 0.9, 0.0005]),
        f"{name}: optimizer settings",
    )
    for key, tensor in state.items():
        check(np.isfinite(tensor).all(), f"{name}: non-finite state {key}")
        if key.endswith("num_batches_tracked"):
            check(tensor.item() == EPOCHS * STEPS, f"{name}: incorrect counter {key}")
    if replay:
        expected = state_dict.read(replay)
        for key in ((TUNING, TUNING_PEER) if world == 2 else (TUNING,)):
            check(np.array_equal(expected[key], state[key]), f"{name}: {key} changed")
    seconds = sum(t["train_seconds"] for t in curve)
    start, end = map(float, (directory / (name + ".clock")).read_text().split())
    check(
        math.isfinite(end - start) and end - start > seconds,
        f"{name}: invalid process time",
    )
    target = MIN_ACCURACY[model] - (0 if augment else 0.05)
    check(test["accuracy"] >= target, f"{name}: accuracy below {target}")
    comparison = compare_run(path, state, reference) if reference else None
    if export:
        save_tuning(export, state)
    return dict(
        model=model,
        amp=amp,
        augment=augment,
        seed=seed,
        world=world,
        shards=audit_indices(directory, name) if world == 2 else None,
        batch=BATCH,
        steps=STEPS * EPOCHS,
        images_s=SAMPLES * EPOCHS / seconds,
        ms_step=1000 * seconds / (STEPS * EPOCHS),
        seconds_epoch=seconds / EPOCHS,
        train_seconds=seconds,
        wall_seconds=end - start,
        peak_mib=max(e["peak_mib"] for e in curve),
        graph_peak_mib=curve[-1]["graph_peak_mib"],
        graph_reserved_peak_mib=curve[-1]["graph_reserved_peak_mib"],
        accuracy=test["accuracy"],
        threshold=target,
        checkpoint_sha256=sha256(checkpoint),
        tuning_sha256=sha256(export or replay) if export or replay else None,
        reused_tuning=bool(replay),
        log_sha256=sha256(path),
        reload_matches=True,
        comparison=comparison,
        epochs=curve,
    )


def run(
    binary, directory, model, amp, augment, seed, device, data, replay=None, world=1
):
    name = f"{model}-{amp}" + ("" if augment else "-noaug")
    path = directory / (name + ".jsonl")
    ckpt = directory / (name + ".ckpt")
    common = [
        binary.resolve(),
        f"--device={device}",
        f"--data={data.resolve()}",
        f"--world={world}",
        "--cuda_graph=true" if device == "cuda" else "--cuda_graph=false",
        f"--model={model}",
        f"--batch={BATCH}",
        f"--epochs={EPOCHS}",
        f"--amp={amp}",
        f"--seed={seed}",
        "--lr=0.1",
        "--momentum=0.9",
        "--weight_decay=0.0005",
    ]
    if not augment:
        common.append("--noaugment")
    train = [*common, "--mode=train", f"--checkpoint={ckpt}"]
    if world == 2:
        train.append(f"--indices={directory / name}")
    if replay:
        train.append(f"--cuda_tuning={replay}")
    env = os.environ.copy()
    if device == "cuda" and world > 1:
        # Some NCCL versions print their banner to stdout even at WARN.
        # Keep diagnostics per rank, separate from the strict JSONL stream.
        env.setdefault(
            "NCCL_DEBUG_FILE", str((directory / f"{name}.nccl.%p.log").resolve())
        )
    with (directory / (name + ".stderr")).open("x") as log:
        start = time.time()
        with path.open("x") as out:
            subprocess.run(
                train,
                stdout=out,
                stderr=log,
                env=env,
                check=True,
            )
        (directory / (name + ".clock")).write_text(f"{start} {time.time()}\n")
        with (directory / (name + ".reload.jsonl")).open("x") as out:
            subprocess.run(
                [*common, "--mode=eval", f"--resume={ckpt}"],
                stdout=out,
                stderr=log,
                env=env,
                check=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/cifar-10-batches-bin"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--world", type=int, choices=(1, 2), default=1)
    parser.add_argument(
        "--directory",
        type=Path,
        required=True,
        help="New directory for checkpoints and raw logs",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate and summarize a complete run without changing its logs",
    )
    parser.add_argument(
        "--compare-directory",
        type=Path,
        metavar="DIR",
        help="Require identical training events and all checkpoint values versus a previous run",
    )
    tuning = parser.add_mutually_exclusive_group()
    tuning.add_argument(
        "--save-tuning",
        type=Path,
        metavar="DIR",
        help="Export small, reusable per-rank AMP algorithm selections",
    )
    tuning.add_argument(
        "--reuse-tuning",
        type=Path,
        metavar="DIR",
        help="Use exported selections for AMP and check them after training",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--models", choices=list(MIN_ACCURACY), nargs="+", default=list(MIN_ACCURACY)
    )
    parser.add_argument(
        "--precisions",
        choices=["fp32", "bf16", "fp16"],
        nargs="+",
        help="Default to all three on CUDA, FP32 on CPU",
    )
    parser.add_argument(
        "--include-noaug",
        action="store_true",
        help="Include FP32 training without random augmentation",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.precisions is None:
        args.precisions = ["fp32"] if args.device == "cpu" else ["fp32", "bf16", "fp16"]
    if args.threads < 1 or (args.device == "cpu" and args.precisions != ["fp32"]):
        parser.error("threads must be positive and CPU training uses FP32")
    mixed = [a for a in args.precisions if a != "fp32"]
    if (args.save_tuning or args.reuse_tuning) and not mixed:
        parser.error("tuning applies to CUDA AMP training only")
    if args.reuse_tuning:
        for model in args.models:
            for amp in mixed:
                path = args.reuse_tuning / f"{model}-{amp}.bin"
                if not path.is_file():
                    parser.error(f"missing tuning file {path}")
    if args.compare_directory and not args.compare_directory.is_dir():
        parser.error("--compare-directory requires an existing directory")
    if args.save_tuning and args.save_tuning.exists():
        parser.error("--save-tuning requires a new directory")
    if not args.binary.is_file():
        parser.error("expected a compiled cifar10 executable")
    os.environ.update(
        OMP_NUM_THREADS=str(args.threads),
        OPENBLAS_NUM_THREADS=str(args.threads),
        VECLIB_MAXIMUM_THREADS=str(args.threads),
        MKL_NUM_THREADS=str(args.threads),
        MKL_DYNAMIC="FALSE",
        NVIDIA_TF32_OVERRIDE="0",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    if not args.check_only:
        args.directory.mkdir(parents=True, exist_ok=False)
    if args.save_tuning:
        args.save_tuning.mkdir(parents=True, exist_ok=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(
        binary_sha256=sha256(args.binary),
        device=args.device,
        threads=args.threads,
        world=args.world,
        collective_env={
            k: os.environ[k]
            for k in ("NCCL_MIN_CTAS", "NCCL_MAX_CTAS")
            if k in os.environ
        },
        allocator_env={
            k: os.environ[k]
            for k in ("MALLOC_MMAP_THRESHOLD_", "MALLOC_TRIM_THRESHOLD_")
            if k in os.environ
        },
        cuda_graph=args.device == "cuda",
        tf32=False,
        epochs=EPOCHS,
        learning_rate=0.1,
        schedule="cosine",
        momentum=0.9,
        weight_decay=0.0005,
        timing="Train steps include data preparation. Wall time also includes initialization, capture, evaluation and checkpoint writes. Separate reload excluded.",
        runs=[],
    )
    for model in args.models:
        settings = [(amp, True) for amp in args.precisions]
        if args.include_noaug:
            settings.append(("fp32", False))
        for amp, aug in settings:
            filename = f"{model}-{amp}.bin"
            export = (
                args.save_tuning / filename
                if args.save_tuning and amp in mixed
                else None
            )
            replay = (
                args.reuse_tuning / filename
                if args.reuse_tuning and amp in mixed
                else None
            )
            if not args.check_only:
                print(f"Starting {model} {amp} augmentation={aug}", flush=True)
                run(
                    args.binary,
                    args.directory,
                    model,
                    amp,
                    aug,
                    args.seed,
                    args.device,
                    args.data,
                    replay,
                    args.world,
                )
            result = summarize(
                args.directory,
                model,
                amp,
                aug,
                args.seed,
                args.device,
                export,
                replay,
                args.compare_directory,
                args.world,
            )
            report["runs"].append(result)
            print(
                model,
                amp,
                aug,
                round(result["images_s"], 1),
                result["accuracy"],
                flush=True,
            )
            # A later training failure must not discard the checked runs.
            partial = args.output.with_name(args.output.name + ".tmp")
            partial.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            partial.replace(args.output)


if __name__ == "__main__":
    main()
