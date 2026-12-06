"""Compare full FP32 optimizer steps on identical CIFAR batches and weights."""

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import numpy as np
import torch
import state_dict
from torch_reference import MODELS, batch, records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--binary", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/cifar-10-batches-bin"))
    p.add_argument("--batches", nargs="+", type=int, default=[32, 64, 128, 256])
    p.add_argument(
        "--pair-batch",
        type=int,
        default=128,
        help="also compare two processes at this included global batch; 0 disables",
    )
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.binary is None:
        a.binary = Path("build") / a.device / "cifar10"
    if a.output is None:
        a.output = Path("build") / f"{a.device}-check" / "benchmark.json"
    if (
        min(a.threads, a.steps, *a.batches) < 1
        or a.warmup < 0
        or max(a.batches) > 50000
    ):
        p.error("invalid measurement settings")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        **{
            k: str(a.threads)
            for k in (
                "VECLIB_MAXIMUM_THREADS",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
    }
    env.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu_name = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        )
        if cpu_name.returncode == 0:
            cpu = cpu_name.stdout.strip()
    report = dict(
        device=a.device,
        processor=cpu,
        platform=platform.platform(),
        logical_cpus=os.cpu_count(),
        torch=torch.__version__,
        numpy=np.__version__,
        threads=a.threads,
        precision="FP32",
        timing="resident real CIFAR-10 batch; forward, cross-entropy, backward, SGD; excludes loading and augmentation",
        peak_gpu_memory_bytes=None,
        results=[],
    )
    if a.device == "cuda":
        report["collective"] = "NCCL" if a.pair_batch in a.batches else None
        report["peak_memory"] = (
            "rank 0 live allocation high water, MiB; InfiniTrain CUDA pool / PyTorch CUDA allocator"
        )
        report.update(
            gpu=torch.cuda.get_device_name(),
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            tf32=False,
        )
        report.pop("peak_gpu_memory_bytes")
    if a.pair_batch in a.batches and a.pair_batch % 2:
        p.error("two-rank benchmark needs an even global batch")
    data = records(a.data, True, max(a.batches))
    with tempfile.TemporaryDirectory(dir=a.output.parent) as d:
        tmp = Path(d)
        exe = str(a.binary.resolve())
        for model in ([a.model] if a.model else MODELS):
            weights = tmp / "weights"
            subprocess.run(
                [exe, "--mode=init", f"--model={model}", f"--output={weights}"],
                env=env,
                check=True,
            )
            runs = [(n, 1) for n in a.batches]
            if a.pair_batch in a.batches:
                runs.append((a.pair_batch, 2))
            if (
                a.device == "cuda"
                and a.pair_batch in a.batches
                and 2 * a.pair_batch in a.batches
            ):
                runs.append((2 * a.pair_batch, 2))
            for n, world in runs:
                x, y = batch(data, list(range(n)), False, 0, 0)
                template = str(tmp / "input.{rank}")
                for rank in range(world):
                    state_dict.write(
                        template.replace("{rank}", str(rank)),
                        {
                            "x": x[rank::world].contiguous(),
                            "y": y[rank::world].contiguous(),
                        },
                    )
                common = [
                    f"--model={model}",
                    f"--device={a.device}",
                    f"--batch={n//world}",
                    f"--weights={weights}",
                    f"--input={template}",
                    f"--warmup={a.warmup}",
                    f"--steps={a.steps}",
                ]
                torch_launch = [sys.executable]
                if world == 2:
                    torch_launch += [
                        "-m",
                        "torch.distributed.run",
                        "--rdzv-backend=c10d",
                        "--local-addr=127.0.0.1",
                        "--rdzv-endpoint=127.0.0.1:0",
                        "--nnodes=1",
                        "--nproc-per-node=2",
                    ]
                cmds = [
                    [exe, "--mode=benchmark", f"--world={world}", *common],
                    [
                        *torch_launch,
                        str(Path(__file__).with_name("torch_reference.py")),
                        "benchmark",
                        f"--threads={a.threads}",
                        *common,
                    ],
                ]
                pair = []
                for cmd in cmds:
                    out = subprocess.check_output(cmd, text=True, env=env)
                    events = []
                    for line in out.splitlines():
                        if line.lstrip().startswith("{"):
                            record = json.loads(line)
                            if record.get("event") == "benchmark":
                                events.append(record)
                    if len(events) != 1:
                        raise ValueError(
                            f"Expected a single rank-zero benchmark record, got {events!r}"
                        )
                    pair.append(events[0])
                row = dict(
                    model=model,
                    world=world,
                    batch=n,
                    native=pair[0],
                    pytorch=pair[1],
                    ratio=pair[0]["images_s"] / pair[1]["images_s"],
                )
                if world > 1:
                    single = next(
                        r
                        for r in report["results"]
                        if r["model"] == model and r["batch"] == n and r["world"] == 1
                    )
                    row["native_speedup_fixed_global_batch"] = (
                        row["native"]["images_s"] / single["native"]["images_s"]
                    )
                    row["pytorch_speedup_fixed_global_batch"] = (
                        row["pytorch"]["images_s"] / single["pytorch"]["images_s"]
                    )
                if world == 2 and n // 2 in a.batches:
                    single = next(
                        r
                        for r in report["results"]
                        if r["model"] == model
                        and r["batch"] == n // 2
                        and r["world"] == 1
                    )
                    row["native_speedup_fixed_per_gpu_batch"] = (
                        row["native"]["images_s"] / single["native"]["images_s"]
                    )
                    row["pytorch_speedup_fixed_per_gpu_batch"] = (
                        row["pytorch"]["images_s"] / single["pytorch"]["images_s"]
                    )
                report["results"].append(row)
                a.output.write_text(json.dumps(report, indent=2) + "\n")
                print(
                    f"{model} batch {n} world {world}: {pair[0]['images_s']:.2f} vs {pair[1]['images_s']:.2f} images/s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
