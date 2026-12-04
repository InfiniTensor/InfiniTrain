"""Reproducible CIFAR-10 correctness, performance, and diagnostics entrypoint."""

import argparse
import csv
import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ARCHES = ("resnet18", "mobilenetv2")
CONVS = ("dense", "pointwise", "grouped", "depthwise")
GPU_FIELDS = "index,uuid,name,driver_version,memory.total,compute_cap"


@dataclass(frozen=True)
class Case:
    scope: str
    label: str
    option: str


def utc():
    return datetime.now(timezone.utc).isoformat()


def json_save(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def sha256(path):
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def quantile(samples, p):
    values = sorted(samples)
    i = (len(values) - 1) * p
    lo, hi = math.floor(i), math.ceil(i)
    return values[lo] + (values[hi] - values[lo]) * (i - lo)


def parse_log(path, samples, phases=()):
    records = {}
    memory = {}
    metadata = {}
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("sample,"):
            _, raw_index, phase, raw_value = line.split(",")
            index, value = int(raw_index), float(raw_value)
            if not (0 <= index < samples and math.isfinite(value) and value > 0):
                raise ValueError(f"{path}: invalid sample: {line}")
            step = records.setdefault(index, {})
            if phase in step:
                raise ValueError(f"{path}: duplicate phase: {line}")
            step[phase] = value
        elif line.startswith("memory,"):
            _, key, raw_value = line.split(",")
            memory[key] = float(raw_value)
            if not math.isfinite(memory[key]) or memory[key] < 0:
                raise ValueError(f"{path}: invalid memory: {line}")
        elif line.startswith("conv_backend,"):
            metadata["conv_backend"] = line.split(",", 1)[1]
        elif line.startswith(("torch_config,", "trace_ops,")):
            key, value = line.split(",", 1)
            metadata[key] = json.loads(value)
    if len(records) != samples:
        raise ValueError(f"{path}: received {len(records)} of {samples} steps")
    for index, row in records.items():
        if set(row) != {"total", *phases}:
            raise ValueError(
                f"{path}: phase set mismatch at step {index}: {row.keys()}"
            )
    return records, memory, metadata


def command_result(cmd, **kwargs):
    try:
        result = subprocess.run(
            cmd, text=True, capture_output=True, check=False, timeout=15, **kwargs
        )
        return {
            "status": result.returncode,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": None, "error": str(exc)}


class Run:
    def __init__(self, args):
        self.args = args
        self.path = args.out.resolve()
        self.path.mkdir(parents=True, exist_ok=False)
        self.raw = self.path / "raw"
        self.raw.mkdir()
        self.bin = args.build.resolve()
        self.env = os.environ.copy()
        self.env.update(
            OMP_NUM_THREADS=str(args.threads),
            MKL_NUM_THREADS=str(args.threads),
            OPENBLAS_NUM_THREADS=str(args.threads),
            NVIDIA_TF32_OVERRIDE="0",
        )
        if args.device == "cuda" and args.gpu is not None:
            self.env["CUDA_VISIBLE_DEVICES"] = args.gpu
        self.data = []
        self.clock_before = (
            self.gpu_snapshot("before") if args.device == "cuda" else None
        )

    def gpu_snapshot(self, moment):
        cmd = [
            "nvidia-smi",
            "--query-gpu=timestamp,index,uuid,memory.used,utilization.gpu,pstate,temperature.gpu,clocks.sm,power.draw",
            "--format=csv,nounits",
        ]
        status = command_result(cmd)
        json_save(self.raw / f"gpu-{moment}.json", status)
        return status

    def manifest(self):
        env = {
            key: self.env.get(key)
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "NVIDIA_TF32_OVERRIDE",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
            )
        }
        cache = self.bin / "CMakeCache.txt"
        cache_values = (
            [
                line
                for line in cache.read_text(errors="replace").splitlines()
                if line.startswith(
                    (
                        "CMAKE_BUILD_TYPE:",
                        "CMAKE_CXX_COMPILER:",
                        "CMAKE_CUDA_ARCHITECTURES:",
                        "CMAKE_CUDA_COMPILER:",
                        "PROFILE_MODE:",
                        "USE_CUDA:",
                        "USE_NCCL:",
                        "USE_OMP:",
                        "USE_ONEDNN_",
                    )
                )
            ]
            if cache.is_file()
            else []
        )
        return {
            "schema": 1,
            "started_utc": utc(),
            "mode": self.args.mode,
            "args": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(self.args).items()
            },
            "env": env,
            "python": sys.version,
            "system": platform.platform(),
            "git_head": command_result(["git", "-C", str(REPO), "rev-parse", "HEAD"]),
            "git_dirty": command_result(
                ["git", "-C", str(REPO), "status", "--porcelain"]
            ),
            "cmake_cache": cache_values,
            "profile_binary_sha256": (
                sha256(self.args.profile_build.resolve() / "cifar10_vision_perf")
                if self.args.profile_build
                else None
            ),
            "binary_sha256": {
                name: sha256(self.bin / name)
                for name in ("cifar10_vision_perf", "cifar10_resnet18_smoke")
            },
            "nvcc": command_result(["nvcc", "--version"]),
            "gpu_processes_before": (
                command_result(
                    [
                        "nvidia-smi",
                        "--query-compute-apps=gpu_uuid,pid,used_memory",
                        "--format=csv",
                    ]
                )
                if self.args.device == "cuda"
                else None
            ),
            "gpu": (
                command_result(
                    ["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv"]
                )
                if self.args.device == "cuda"
                else None
            ),
            "benchmark": {
                "format": "FP32 contiguous NCHW synthetic tensors",
                "timing": "host perf counter, accelerator synchronized at sample boundaries",
                "optimizer": "plain SGD lr=0.001, gradients set to None",
                "conv": "forward + input and weight backward; no bias, no optimizer",
                "resident": "model step on resident input; backend may internally sync or copy",
                "transfer": "synthetic pageable H2D and scalar D2H, no decoding/augmentation",
                "device_memory": "allocator-specific absolute high-water marks, not GPU-wide usage",
            },
        }

    def invoke(self, cmd, log):
        print(f"{utc()} {log.name}", flush=True)
        with (self.path / "commands.jsonl").open("a") as output:
            output.write(
                json.dumps({"utc": utc(), "args": [str(x) for x in cmd]}) + "\n"
            )
        with log.open("w") as output:
            subprocess.run(
                list(map(str, cmd)),
                env=self.env,
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=self.args.timeout,
                check=True,
            )

    def correctness(self):
        if self.args.device == "cuda":
            self.invoke(
                ["bash", HERE / "run_cuda_smoke.sh", self.bin, self.path / "smoke"],
                self.raw / "correctness.log",
            )
        else:
            for arch in self.args.models:
                dump = self.path / arch
                self.invoke(
                    [self.bin / "cifar10_resnet18_smoke", dump, arch, "cpu"],
                    self.raw / f"{arch}-smoke.log",
                )
                self.invoke(
                    [
                        sys.executable,
                        HERE / "verify_resnet18_step.py",
                        dump,
                        "--arch",
                        arch,
                    ],
                    self.raw / f"{arch}-oracle.log",
                )

        for conv in self.args.convs:
            dump = self.path / f"conv-{conv}"
            flags = ["--scope=conv", f"--conv={conv}", "--batch=2"]
            self.invoke(
                [
                    self.bin / "cifar10_vision_perf",
                    f"--device={self.args.device}",
                    f"--conv_dump={dump}",
                    *flags,
                ],
                self.raw / f"conv-{conv}-smoke.log",
            )
            self.invoke(
                [
                    sys.executable,
                    HERE / "vision_perf_torch.py",
                    "--device=cpu",
                    "--check-conv",
                    dump,
                    *flags,
                ],
                self.raw / f"conv-{conv}-oracle.log",
            )

    def cases(self):
        for scope in self.args.scopes:
            if scope == "conv":
                for conv in self.args.convs:
                    yield Case("conv", conv, "--conv")
            else:
                for model in self.args.models:
                    yield Case(scope, model, "--arch")

    def bench_command(self, case, backend, phases=False, trace=None):
        a = self.args
        cmd = (
            [self.bin / "cifar10_vision_perf"]
            if backend == "infinitrain"
            else [sys.executable, HERE / "vision_perf_torch.py"]
        )
        cmd += [
            f"--device={a.device}",
            f"--scope={case.scope}",
            f"{case.option}={case.label}",
            f"--batch={a.batch}",
            f"--warmup={a.warmup}",
            f"--samples={a.samples}",
        ]
        if phases:
            cmd += ["--phases"] if backend == "torch" else ["--phases=true"]
        if backend == "torch":
            if a.cudnn_tune:
                cmd.append("--cudnn-tune")
            if trace:
                cmd += ["--trace", trace]
        return cmd

    def collect(self, case, backend, repeat, phases=False, trace=None):
        name = f"{case.scope}-{case.label}-{repeat:02d}-{backend}"
        log = self.raw / f"{name}.log"
        self.invoke(self.bench_command(case, backend, phases, trace), log)
        required = ()
        if phases:
            required = (
                ("zero", "forward", "backward")
                if case.scope == "conv"
                else ("zero", "forward_loss", "backward", "optimizer")
            )
            if case.scope == "transfer":
                required += ("h2d", "d2h")
        rows, memory, info = parse_log(log, self.args.samples, required)
        entry = {
            "scope": case.scope,
            "case": case.label,
            "backend": backend,
            "repeat": repeat,
            "diagnostic": phases,
            "metadata": info,
            "memory": memory,
            "timings": rows,
            "log": str(log.relative_to(self.path)),
        }
        self.data.append(entry)
        self.flush_samples()
        return entry

    def flush_samples(self):
        json_save(self.path / "runs.json", self.data)
        with (self.path / "samples.csv").open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(
                ["scope", "case", "backend", "pair", "step", "phase", "seconds"]
            )
            for item in self.data:
                prefix = [item["scope"], item["case"], item["backend"], item["repeat"]]
                for step, row in item["timings"].items():
                    for phase, seconds in row.items():
                        writer.writerow([*prefix, step, phase, seconds])

    def write_performance_summary(self, summary):
        lines = [
            "# Vision performance pilot",
            "",
            f"Device: {self.args.device}, batch: {self.args.batch}, pairs: {self.args.pairs}.",
            "Ratio = InfiniTrain throughput / PyTorch throughput (median of paired runs).",
            "PyTorch dispatch is not the organizer's formal cuDNN reference.",
            "",
            "| Scope | Case | Infini P50 / P95 ms | Torch P50 / P95 ms | Ratio | Torch conv backend |",
            "|---|---|---:|---:|---:|---|",
        ]
        for row in summary:
            inf = row["infinitrain"]
            torch = row["torch"]
            backend = ", ".join(row["pytorch_conv_dispatch"] or []) or "n/a"
            ratio = row["infinitrain_throughput_over_torch"]
            lines.append(
                f"| {row['scope']} | {row['case']} | "
                f"{inf['p50_ms']:.3f} / {inf['p95_ms']:.3f} | "
                f"{torch['p50_ms']:.3f} / {torch['p95_ms']:.3f} | "
                f"{ratio:.3f}x | {backend} |"
            )
        (self.path / "summary.md").write_text("\n".join(lines) + "\n")

    def performance(self):
        summary = []
        for case in self.cases():
            entries = []
            for rep in range(self.args.pairs):
                order = (
                    ("infinitrain", "torch")
                    if rep % 2 == 0
                    else ("torch", "infinitrain")
                )
                entries.extend(self.collect(case, backend, rep) for backend in order)
            result = {"case": case.label, "scope": case.scope, "paired_ratios": []}
            for backend in ("infinitrain", "torch"):
                own = [e for e in entries if e["backend"] == backend]
                values = [row["total"] for e in own for row in e["timings"].values()]
                p50 = quantile(values, 0.50)
                result[backend] = {
                    "count": len(values),
                    "p50_ms": 1000 * p50,
                    "p95_ms": 1000 * quantile(values, 0.95),
                    "images_per_s_at_p50": (
                        None if case.scope == "conv" else self.args.batch / p50
                    ),
                    "memory": [e["memory"] for e in own],
                }
            for rep in range(self.args.pairs):
                ordered = {
                    e["backend"]: statistics.median(
                        x["total"] for x in e["timings"].values()
                    )
                    for e in entries
                    if e["repeat"] == rep
                }
                result["paired_ratios"].append(
                    ordered["torch"] / ordered["infinitrain"]
                )
            result["infinitrain_throughput_over_torch"] = statistics.median(
                result["paired_ratios"]
            )
            result["pytorch_conv_dispatch"] = (
                sorted(
                    {
                        e["metadata"].get("conv_backend", "not-verified")
                        for e in entries
                        if e["backend"] == "torch"
                    }
                )
                if case.scope == "conv"
                else None
            )
            result["formal_contest_baseline"] = False
            summary.append(result)
            json_save(self.path / "performance.json", summary)
            self.write_performance_summary(summary)
        self.real_training()

    def real_training(self):
        if not self.args.dataset:
            return
        results = {}
        for model in self.args.models:
            log = self.raw / f"real-{model}.log"
            self.invoke(
                [
                    self.bin / "cifar10_resnet18_cpu",
                    f"--device={self.args.device}",
                    f"--arch={model}",
                    f"--dataset={self.args.dataset.resolve()}",
                    f"--batch_size={self.args.batch}",
                    f"--train_steps={self.args.real_steps}",
                    f"--eval_batches={self.args.real_eval_batches}",
                    "--seed=2026",
                ],
                log,
            )
            records = log.read_text().splitlines()
            throughput = next(
                line for line in records if line.startswith("train_samples=")
            )
            evaluation = next(line for line in records if line.startswith("after "))
            results[model] = {
                "train": dict(word.split("=", 1) for word in throughput.split()),
                "after": dict(word.split("=", 1) for word in evaluation.split()[1:]),
                "baseline": None,
                "scope": "real-training-loop including loader, transfers and step logging, excluding evaluation",
                "log": str(log.relative_to(self.path)),
            }
            json_save(self.path / "real_training.json", results)

    def diagnose(self):
        phase_result = []
        for case in self.cases():
            tag = f"{case.scope}-{case.label}"
            traces = self.path / "traces"
            traces.mkdir(exist_ok=True)
            infini = self.collect(case, "infinitrain", 0, phases=True)
            torch = self.collect(
                case, "torch", 0, phases=True, trace=traces / f"{tag}-torch.json"
            )
            for entry in (infini, torch):
                phase_result.append(
                    {
                        "scope": case.scope,
                        "case": case.label,
                        "backend": entry["backend"],
                        "phase_p50_ms": {
                            phase: 1000
                            * statistics.median(
                                row[phase] for row in entry["timings"].values()
                            )
                            for phase in entry["timings"][0]
                        },
                        "allocator_peak": entry["memory"],
                    }
                )
            json_save(self.path / "diagnostic.json", phase_result)
            if self.args.profile_build:
                cmd = self.bench_command(case, "infinitrain", phases=True)
                cmd[0] = self.args.profile_build.resolve() / "cifar10_vision_perf"
                cmd.append(f"--operator_report={traces / (tag+'-dispatcher')}")
                self.invoke(cmd, self.raw / f"{tag}-operator-profile.log")
                if not list(traces.glob(f"{tag}-dispatcher.calls.rank*")):
                    raise RuntimeError("dispatcher trace was requested but not written")
            if self.args.nsys:
                nsys = shutil.which("nsys")
                if not nsys:
                    json_save(
                        traces / f"{tag}-nsys-unavailable.json",
                        {"reason": "nsys not installed"},
                    )
                    continue
                for backend in ("infinitrain", "torch"):
                    prefix = traces / f"{tag}-{backend}"
                    self.invoke(
                        [
                            nsys,
                            "profile",
                            "--trace=cuda,cudnn,osrt",
                            "--sample=none",
                            "--cpuctxsw=none",
                            "-o",
                            prefix,
                            *self.bench_command(case, backend),
                        ],
                        self.raw / f"{tag}-{backend}-nsys.log",
                    )
                    report = prefix.with_suffix(".nsys-rep")
                    for key in ("cuda_gpu_kern_sum", "cuda_gpu_mem_time_sum"):
                        self.invoke(
                            [nsys, "stats", "--report", key, "--format", "csv", report],
                            traces / f"{tag}-{backend}-{key}.csv",
                        )


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("correctness", "performance", "diagnose"))
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument(
        "--gpu", help="Optional physical GPU index or UUID to expose as device zero"
    )
    p.add_argument("--models", choices=ARCHES, nargs="+", default=ARCHES)
    p.add_argument(
        "--scopes",
        choices=("resident", "transfer", "conv"),
        nargs="+",
        default=("resident", "transfer", "conv"),
    )
    p.add_argument("--convs", choices=CONVS, nargs="+", default=CONVS)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--pairs", type=int, default=4)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument(
        "--timeout", type=int, default=900, help="Per child process timeout in seconds"
    )
    p.add_argument(
        "--cudnn-tune",
        action="store_true",
        help="Enable PyTorch cuDNN autotuning during warmup",
    )
    p.add_argument(
        "--nsys",
        action="store_true",
        help="Also run a separate InfiniTrain Nsight Systems trace",
    )
    p.add_argument(
        "--profile-build",
        type=Path,
        help="Optional separate PROFILE_MODE=ON build for dispatcher diagnostics",
    )
    p.add_argument(
        "--dataset",
        type=Path,
        help="Optional extracted CIFAR-10 directory for an unpaired real-data run",
    )
    p.add_argument("--real-steps", type=int, default=10)
    p.add_argument("--real-eval-batches", type=int, default=2)
    a = p.parse_args()
    if a.batch < 2 or min(a.warmup, a.samples, a.pairs, a.threads, a.timeout) < 1:
        p.error("batch >= 2 and warmup/samples/pairs/threads/timeout >= 1")
    for values in (a.models, a.scopes, a.convs):
        if len(set(values)) != len(values):
            p.error("case lists must not contain duplicates")
    if a.nsys and (a.mode != "diagnose" or a.device != "cuda"):
        p.error("--nsys requires CUDA diagnose mode")
    if min(a.real_steps, a.real_eval_batches) < 1:
        p.error("real-steps and real-eval-batches must be positive")
    if a.dataset and (a.mode != "performance" or not a.dataset.is_dir()):
        p.error("--dataset requires an existing directory in performance mode")
    if a.profile_build and a.mode != "diagnose":
        p.error("--profile-build requires diagnose mode")
    return a


def main():
    a = options()
    run = Run(a)
    manifest = run.manifest()
    manifest["status"] = "running"
    json_save(run.path / "manifest.json", manifest)
    try:
        if a.device == "cuda" and manifest["gpu"]["status"] != 0:
            raise RuntimeError(
                "nvidia-smi did not confirm GPU availability; see manifest.json"
            )
        getattr(run, a.mode)()
    except KeyboardInterrupt:
        manifest["status"] = "interrupted"
        raise
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        raise
    else:
        manifest["status"] = "complete"
    finally:
        if a.device == "cuda":
            run.gpu_snapshot("after")
        manifest["finished_utc"] = utc()
        json_save(run.path / "manifest.json", manifest)


if __name__ == "__main__":
    main()
