"""Run CPU rejection tests against fixtures from check_train_resume.py."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def check(exe, fixture):
    settings = [
        str(exe.resolve()),
        "--mode=train",
        "--device=cpu",
        "--model=resnet18",
        "--batch_size=4",
        "--epochs=2",
        "--augment=true",
    ]

    def reject(message, *args):
        result = subprocess.run(
            [*settings, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=60,
        )
        if result.returncode == 0 or message.encode() not in result.stdout:
            raise AssertionError(f"Expected {message!r}, got {result.stdout[-1000:]!r}")
        print(f"PASS: {message}")

    with tempfile.TemporaryDirectory(dir=fixture) as work:
        tmp = Path(os.path.relpath(work))
        data = tmp / "subset"
        shutil.copytree(fixture / "subset", data)
        settings.append(f"--data_dir={data}")
        batch = data / "data_batch_1.bin"
        valid = batch.read_bytes()
        for content, message in [
            (b"", "Empty CIFAR-10 batch file"),
            (valid[:-1], "Incomplete CIFAR-10 record"),
            (bytes([10]) + valid[1:], "Invalid CIFAR-10 label"),
        ]:
            batch.write_bytes(content)
            reject(message)
        batch.write_bytes(valid)
        saved = fixture / "full" / "step_000002"
        reject("original --seed", f"--resume_from={saved}", "--seed=1")
        partial = tmp / "partial"
        shutil.copytree(saved, partial, ignore=shutil.ignore_patterns("rng_state*"))
        reject(
            "Missing or invalid RNG state", f"--resume_from={partial}", "--seed=2026"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument(
        "--fixture",
        type=Path,
        required=True,
        help="Output of a CPU ResNet-18 epoch-schedule resume check.",
    )
    args = parser.parse_args()
    check(args.exe, args.fixture)
