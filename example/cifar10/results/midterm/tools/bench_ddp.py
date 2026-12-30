"""Run from the InfiniTrain root with CUDA_VISIBLE_DEVICES=0,1. No single-GPU tuning."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path("example/cifar10/scripts").resolve()))
M = ("resnet18", "mobilenetv2")
A = ("fp32", "bf16", "fp16")
BASE = Path("example/cifar10/weights/local")
SCAN = [
    ("b4c8", 4, 8),
    ("b4auto", 4, None),
    ("b1c4", 1, 4),
    ("b4c4", 4, 4),
    ("b8c8", 8, 8),
]
PAIR = [("serial", 0, 8), ("overlap", 4, 8)]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def flag(name, val):
    return "--" + name + "=" + str(val)


def prepare(args):
    import state_dict
    from torch_reference import batch, records
    from train_precision import save_tuning

    q = args.inputs
    q.mkdir(parents=True, exist_ok=False)
    t = args.tuning
    t.mkdir(parents=True, exist_ok=False)
    rows = records(Path("data/cifar-10-batches-bin"), True, 512)
    for n in (128, 256):
        x, y = batch(rows, list(range(n)), False, 0, 0)
        for rank in range(2):
            state_dict.write(
                q / f"b{n}-{rank}.bin",
                dict(x=x[rank::2].contiguous(), y=y[rank::2].contiguous()),
            )
    for m in M:
        cmd = [str(args.binary.resolve()), flag("model", m), "--seed=42"]
        subprocess.run(
            [*cmd, "--mode=init", flag("output", q / (m + ".bin"))], check=True
        )
        for a in A[1:]:
            source = args.training / "tuning" / f"{m}-{a}.bin"
            shutil.copyfile(source, t / f"{m}-{a}-128.bin")
            with tempfile.TemporaryDirectory(dir=q) as folder:
                p = Path(folder) / "state.bin"
                subprocess.run(
                    [
                        *cmd,
                        "--mode=train",
                        "--device=cuda",
                        "--world=2",
                        flag("amp", a),
                        "--batch=256",
                        "--epochs=20",
                        "--stop_after=1",
                        "--train_limit=592",
                        flag("checkpoint", p),
                    ],
                    check=True,
                    timeout=240,
                )
                save_tuning(t / f"{m}-{a}-256.bin", state_dict.read(p))


def run(args):
    scan = args.phase == "scan"
    trace = args.phase == "trace"
    settings = SCAN if scan else PAIR
    sizes = (128, 256) if args.phase == "ab" else (128,)
    rounds = 1 if trace else 4
    steps, warm = (14, 8) if trace else (200, 20)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    files = [
        args.binary,
        Path(__file__),
        args.inputs / "resnet18.bin",
        args.inputs / "mobilenetv2.bin",
    ]
    for n in sizes:
        files += [args.inputs / f"b{n}-{r}.bin" for r in (0, 1)]
        files += [args.tuning / f"{m}-{a}-{n}.bin" for m in M for a in A[1:]]
    digest = {p: sha(p) for p in files}
    (out / "inputs.sha256").write_text(
        "".join(f"{v}  {k.name}\n" for k, v in digest.items())
    )
    with (out / (args.phase + ".jsonl")).open("x") as log:
        for i in range(rounds):
            for m in M:
                for amp in A:
                    for n in sizes:
                        order = settings[::-1] if i % 2 else settings
                        if scan and i >= 2:
                            order = settings[2:] + settings[:2]
                            if i % 2:
                                order = order[::-1]
                        losses = []
                        for pos, (name, bucket, ctas) in enumerate(order, 1):
                            env = {
                                **os.environ,
                                "OMP_NUM_THREADS": "1",
                                "MKL_NUM_THREADS": "1",
                                "OPENBLAS_NUM_THREADS": "1",
                                "NVIDIA_TF32_OVERRIDE": "0",
                                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                                "NCCL_DEBUG": "WARN",
                                "NCCL_DEBUG_FILE": str(out.resolve() / "nccl.%p.log"),
                            }
                            for key in ("NCCL_MIN_CTAS", "NCCL_MAX_CTAS"):
                                env.pop(key, None)
                                if ctas is not None:
                                    env[key] = str(ctas)
                            argv = [
                                str(args.binary.resolve()),
                                "--mode=benchmark",
                                "--device=cuda",
                                "--world=2",
                                "--cuda_graph=true",
                                flag("batch", n // 2),
                                flag("model", m),
                                flag("amp", amp),
                                flag("warmup", warm),
                                flag("steps", steps),
                                flag("weights", args.inputs / (m + ".bin")),
                                flag("input", args.inputs / f"b{n}-{{rank}}.bin"),
                                flag("ddp_bucket_mib", bucket),
                            ]
                            tuning = None
                            if amp != "fp32":
                                tuning = args.tuning / f"{m}-{amp}-{n}.bin"
                                argv.append(flag("cuda_tuning", tuning))
                            if trace:
                                stem = (
                                    out
                                    / f"{'serial' if not bucket else 'r5'}-{m}-{amp}-{n}"
                                )
                                argv = [
                                    "nsys",
                                    "profile",
                                    "--sample=none",
                                    "--cpuctxsw=none",
                                    "--trace=cuda,nvtx",
                                    "--cuda-graph-trace=node",
                                    "--trace-fork-before-exec=true",
                                    flag("output", stem),
                                    *argv,
                                ]
                            start = time.perf_counter()
                            res = subprocess.run(
                                argv,
                                env=env,
                                capture_output=True,
                                text=True,
                                timeout=240,
                            )
                            if res.returncode:
                                print(res.stderr[-2500:], file=sys.stderr)
                                res.check_returncode()
                            (row,) = [
                                json.loads(s)
                                for s in res.stdout.splitlines()
                                if s.startswith('{"event":"benchmark"')
                            ]
                            if (
                                row["world"] != 2
                                or row["batch"] != n
                                or not math.isfinite(row["last_loss"])
                                or row["images_s"] <= 0
                            ):
                                raise ValueError(row)
                            row.update(
                                variant=name,
                                bucket=bucket,
                                ctas=ctas,
                                trial=i + 1,
                                position=pos,
                                tuning_sha256=digest[tuning] if tuning else None,
                                sha256=digest[args.binary],
                                wall_seconds=time.perf_counter() - start,
                            )
                            print(
                                json.dumps(row, allow_nan=False), file=log, flush=True
                            )
                            print(
                                m,
                                amp,
                                n,
                                i + 1,
                                name,
                                round(row["images_s"], 1),
                                row["last_loss"],
                                flush=True,
                            )
                            losses.append(row["last_loss"])
                            if trace:
                                subprocess.run(
                                    [
                                        "nsys",
                                        "export",
                                        "--type=sqlite",
                                        flag("output", stem.with_suffix(".sqlite")),
                                        str(stem.with_suffix(".nsys-rep")),
                                    ],
                                    check=True,
                                    timeout=240,
                                )
                        if len(set(losses)) != 1:
                            raise RuntimeError(f"end losses differ: {losses}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "ab", "trace", "scan"))
    p.add_argument(
        "--binary",
        type=Path,
        default=Path(os.environ.get("CIFAR_GPU_BUILD_DIR", "build/cuda")) / "cifar10",
    )
    p.add_argument("--inputs", type=Path, default=BASE / "controlled" / "inputs")
    p.add_argument("--tuning", type=Path, default=BASE / "controlled" / "tuning")
    p.add_argument("--training", type=Path, default=BASE / "review" / "train")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.phase == "prepare":
        prepare(args)
    else:
        if not args.output:
            args.output = BASE / "controlled" / args.phase
        run(args)


if __name__ == "__main__":
    main()
