"""Verify that a separate CIFAR-10 CPU process can exactly resume training."""

import argparse
import os
from pathlib import Path
import struct
import subprocess


def run(executable, dataset, output, name, steps, arch, resume=None):
    options = [
        str(executable),
        f"--arch={arch}",
        f"--dataset={dataset}",
        "--batch_size=4",
        "--eval_batches=1",
        "--lr=0.01",
        "--momentum=0.9",
        "--weight_decay=0.0005",
        "--schedule_steps=6",
        "--seed=2026",
        f"--train_steps={steps}",
        f"--save_checkpoint={output / (name + '.bin')}",
    ]
    if resume is not None:
        options.append(f"--resume_checkpoint={resume}")
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    log = output / (name + ".log")
    with log.open("w") as stream:
        subprocess.run(
            options, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True
        )
    lines = log.read_text().splitlines()
    return [line for line in lines if line.startswith("step=")]


def read_checkpoint(path):
    """Read only the files this verifier just created; compare full payloads."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("new_output_directory", type=Path)
    parser.add_argument(
        "--arch", choices=("resnet18", "mobilenetv2"), default="resnet18"
    )
    args = parser.parse_args()
    exe = args.executable.resolve(strict=True)
    data = args.dataset.resolve(strict=True)
    output = args.new_output_directory.resolve()
    output.mkdir()
    full = run(exe, data, output, "continuous", 6, args.arch)
    first = run(exe, data, output, "before_restart", 3, args.arch)
    rest = run(
        exe, data, output, "after_restart", 3, args.arch, output / "before_restart.bin"
    )
    assert len(full) == 6 and len(first) == len(rest) == 3
    if full != first + rest:
        for a, b in zip(full, first + rest, strict=True):
            if a != b:
                raise AssertionError(f"Training trace differs: {a!r} vs {b!r}")
    expected = read_checkpoint(output / "continuous.bin")
    restored = read_checkpoint(output / "after_restart.bin")
    assert expected.keys() == restored.keys()
    differences = [key for key, value in expected.items() if restored[key] != value]
    if differences:
        raise AssertionError(f"Checkpoint payload differs: {differences}")
    model = sum(key.startswith("model.") for key in expected)
    momentum = sum(key.startswith("optimizer.sgd.momentum.") for key in expected)
    scheduler = sum(key.startswith("scheduler.") for key in expected)
    assert model > 0 and momentum > 0 and scheduler == 3
    print("First step after restart matches:", rest[0])
    print(
        f"All six step logs match. {model} model tensors, {momentum} momentum "
        f"buffers, and {scheduler} scheduler values match bit for bit."
    )


if __name__ == "__main__":
    main()
