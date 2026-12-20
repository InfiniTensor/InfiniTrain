"""Verify that a separate CIFAR-10 CPU process can exactly resume training."""

import argparse
import json
import os
from pathlib import Path
import struct
import subprocess


def run(executable, dataset, output, name, steps, arch, resume=None, device="cpu"):
    options = [
        str(executable),
        f"--arch={arch}",
        f"--device={device}",
        f"--dataset={dataset}",
        "--batch_size=4",
        "--eval_batches=1",
        "--lr=0.01",
        "--momentum=0.9",
        "--weight_decay=0.0005",
        "--schedule_steps=6",
        "--seed=2026",
        f"--train_steps={steps}",
        f"--save_checkpoint={output / name}",
    ]
    if resume is not None:
        options.append(f"--resume_checkpoint={resume}")
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    log = output / (name + ".log")
    err_log = output / (name + ".stderr.log")
    with log.open("w") as out_stream, err_log.open("w") as err_stream:
        subprocess.run(
            options, env=env, stdout=out_stream, stderr=err_stream, check=True
        )
    lines = log.read_text().splitlines()
    return [line for line in lines if line.startswith("step=")]


def read_state_dict(path):
    """Read an InfiniTrain binary state-dict file and return raw payloads."""
    tensors = {}

    def read_exact(stream, size):
        value = stream.read(size)
        if len(value) != size:
            raise ValueError(f"truncated checkpoint: {path}")
        return value

    with path.open("rb") as stream:
        magic, version, count = struct.unpack("<III", read_exact(stream, 12))
        assert (magic, version) == (0x54504B43, 1)
        for _ in range(count):
            size = struct.unpack("<I", read_exact(stream, 4))[0]
            name = read_exact(stream, size).decode("utf-8")
            dtype, ndim = struct.unpack("<bI", read_exact(stream, 5))
            dims = struct.unpack("<" + "q" * ndim, read_exact(stream, 8 * ndim))
            nbytes = struct.unpack("<Q", read_exact(stream, 8))[0]
            assert name not in tensors
            tensors[name] = (dtype, dims, read_exact(stream, nbytes))
        assert stream.read(1) == b""
    return tensors


def read_lr_scheduler(path):
    """Read an InfiniTrain lr_scheduler.ckpt file and return key -> raw bytes."""
    values = {}

    def read_exact(stream, size):
        value = stream.read(size)
        if len(value) != size:
            raise ValueError(f"truncated scheduler checkpoint: {path}")
        return value

    with path.open("rb") as stream:
        magic, version, count = struct.unpack("<III", read_exact(stream, 12))
        assert (magic, version) == (0x53524C53, 1)
        for _ in range(count):
            size = struct.unpack("<I", read_exact(stream, 4))[0]
            name = read_exact(stream, size).decode("utf-8")
            value_type = struct.unpack("<B", read_exact(stream, 1))[0]
            if value_type == 1:
                payload = read_exact(stream, 8)
            elif value_type == 2:
                payload = read_exact(stream, 4)
            elif value_type == 3:
                payload = read_exact(stream, 8)
            elif value_type == 4:
                str_len = struct.unpack("<I", read_exact(stream, 4))[0]
                payload = read_exact(stream, str_len)
            elif value_type == 5:
                vec_len = struct.unpack("<Q", read_exact(stream, 8))[0]
                payload = read_exact(stream, 4 * vec_len)
            else:
                raise ValueError(f"unknown scheduler value type: {value_type}")
            assert name not in values
            values[name] = (value_type, payload)
        assert stream.read(1) == b""
    return values


def read_checkpoint_dir(directory):
    model = read_state_dict(directory / "rank_000000" / "model.ckpt")
    optimizer = read_state_dict(directory / "rank_000000" / "optimizer.ckpt")
    scheduler = read_lr_scheduler(directory / "lr_scheduler.ckpt")
    trainer_state = json.loads((directory / "trainer_state.json").read_text())
    return model, optimizer, scheduler, trainer_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("new_output_directory", type=Path)
    parser.add_argument(
        "--arch", choices=("resnet18", "mobilenetv2"), default="resnet18"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    exe = args.executable.resolve(strict=True)
    data = args.dataset.resolve(strict=True)
    output = args.new_output_directory.resolve()
    output.mkdir()
    full = run(exe, data, output, "continuous", 6, args.arch, device=args.device)
    first = run(exe, data, output, "before_restart", 3, args.arch, device=args.device)
    rest = run(
        exe,
        data,
        output,
        "after_restart",
        3,
        args.arch,
        output / "before_restart",
        device=args.device,
    )
    assert len(full) == 6 and len(first) == len(rest) == 3
    if full != first + rest:
        for a, b in zip(full, first + rest, strict=True):
            if a != b:
                raise AssertionError(f"Training trace differs: {a!r} vs {b!r}")

    exp_model, exp_opt, exp_sched, exp_state = read_checkpoint_dir(
        output / "continuous"
    )
    res_model, res_opt, res_sched, res_state = read_checkpoint_dir(
        output / "after_restart"
    )
    assert exp_model.keys() == res_model.keys()
    model_diffs = [k for k, v in exp_model.items() if res_model[k] != v]
    if model_diffs:
        raise AssertionError(f"Model checkpoint payload differs: {model_diffs}")
    assert exp_opt.keys() == res_opt.keys()
    opt_diffs = [k for k, v in exp_opt.items() if res_opt[k] != v]
    if opt_diffs:
        raise AssertionError(f"Optimizer checkpoint payload differs: {opt_diffs}")
    assert exp_sched == res_sched, "LR scheduler checkpoint differs"
    assert exp_state == res_state, f"TrainerState differs: {exp_state} vs {res_state}"

    momentum = sum(key.startswith("sgd.momentum.") for key in exp_opt)
    assert len(exp_model) > 0 and momentum > 0 and len(exp_sched) == 3
    assert exp_state["global_step"] == 6 and exp_state["rng_seed"] == 2026
    print("First step after restart matches:", rest[0])
    print(
        f"All six step logs match. {len(exp_model)} model tensors, {momentum} "
        f"momentum buffers, {len(exp_sched)} scheduler values, and trainer_state "
        "match bit for bit."
    )


if __name__ == "__main__":
    main()
