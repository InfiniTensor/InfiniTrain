"""Test NCCL settings on 2 GPUs with fixed, resident BF16 inputs and FP32 reductions."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

MODELS = ("resnet18", "mobilenetv2")
OPTIONS = [
    ("baseline", {}),
    ("buffer_256k", {"NCCL_BUFFSIZE": "262144"}),
    ("buffer_1m", {"NCCL_BUFFSIZE": "1048576"}),
    ("buffer_8m", {"NCCL_BUFFSIZE": "8388608"}),
    ("threads_128", {"NCCL_NTHREADS": "128"}),
    ("threads_256", {"NCCL_NTHREADS": "256"}),
    ("ring", {"NCCL_ALGO": "allreduce:ring"}),
    ("tree", {"NCCL_ALGO": "allreduce:tree"}),
]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--tuning", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--binary",
        type=Path,
        default=Path(os.environ.get("CIFAR_GPU_BUILD_DIR", "build/cuda")) / "cifar10",
    )
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    paths = [Path(__file__), args.binary]
    paths += [args.inputs / f"{m}.bin" for m in MODELS]
    paths += [args.inputs / f"b128-{r}.bin" for r in [0, 1]]
    paths += [args.tuning / f"{m}-bf16-128.bin" for m in MODELS]
    hashes = {p.name: digest(p) for p in paths}
    (out / "inputs.sha256").write_text(
        "".join(f"{v}  {k}\n" for k, v in hashes.items())
    )
    base = dict(os.environ)
    for name in ["NCCL_ALGO", "NCCL_PROTO", "NCCL_BUFFSIZE", "NCCL_NTHREADS"]:
        base.pop(name, None)
    base.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NCCL_DEBUG="WARN",
        NCCL_DEBUG_FILE=str(out / "nccl.%p.log"),
        NCCL_MIN_CTAS="8",
        NCCL_MAX_CTAS="8",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        NVIDIA_TF32_OVERRIDE="0",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
    )
    with (out / "runs.jsonl").open("x") as f:
        for trial in (1, 2, 3, 4):
            order = OPTIONS if trial < 3 else OPTIONS[4:] + OPTIONS[:4]
            if trial % 2 == 0:
                order = order[::-1]
            for m in MODELS:
                losses = []
                for position, (label, settings) in enumerate(order, 1):
                    cfg = args.tuning / f"{m}-bf16-128.bin"
                    cmd = [
                        str(args.binary.resolve()),
                        "--mode=benchmark",
                        "--device=cuda",
                        "--world=2",
                        "--cuda_graph=true",
                        "--batch=64",
                        f"--model={m}",
                        "--amp=bf16",
                        "--warmup=20",
                        "--steps=300",
                        "--ddp_bucket_mib=4",
                        f"--weights={args.inputs / (m+'.bin')}",
                        f"--input={args.inputs/'b128-{rank}.bin'}",
                        f"--cuda_tuning={cfg}",
                    ]
                    start = time.perf_counter()
                    p = subprocess.run(
                        cmd,
                        env={**base, **settings},
                        stdout=subprocess.PIPE,
                        text=True,
                        check=True,
                        timeout=120,
                    )
                    (v,) = [
                        json.loads(s)
                        for s in p.stdout.splitlines()
                        if s.startswith('{"event":"benchmark"')
                    ]
                    if (
                        v["world"] != 2
                        or v["batch"] != 128
                        or not math.isfinite(v["last_loss"])
                        or not v["images_s"] > 0
                    ):
                        raise ValueError((label, m))
                    losses.append(v["last_loss"])
                    v.update(
                        trial=trial,
                        position=position,
                        variant=label,
                        settings=settings,
                        bucket=4,
                        ctas=8,
                        tuning_sha256=hashes[cfg.name],
                        sha256=hashes[args.binary.name],
                        wall_seconds=time.perf_counter() - start,
                    )
                    f.write(json.dumps(v, allow_nan=False) + "\n")
                    f.flush()
                    print(trial, m, label, round(v["images_s"], 1), flush=True)
                if len(set(losses)) != 1:
                    raise ValueError((trial, m, losses))


if __name__ == "__main__":
    main()
