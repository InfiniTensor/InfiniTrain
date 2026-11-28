"""Compare the default pool with 30528 MiB on one 5090 and one llama3 build."""

import argparse
import json
import os
import re
import shlex
import subprocess
from pathlib import Path
from statistics import mean

THRESHOLD = "INFINITRAIN_CUDA_MEMPOOL_RELEASE_THRESHOLD_MIB"
KEEP_MIB = 30528
STEP = re.compile(
    r"step\s+(\d+)/10 \| train loss ([\d.]+) \| lr \S+ \| "
    r"\(([\d.]+) ms \| (\d+) tok/s \|"
)


def training_command(binary, config):
    (args,) = [
        test["args"]
        for group in config["test_groups"]
        if group["tag"] == "basic"
        for test in group["tests"]
        if test["id"] == "2_bfloat16"
    ]
    expected = dict(
        dtype="bfloat16", num_iteration=10, batch_size=8, total_batch_size=5120
    )
    if (
        any(str(args.get(k)) != str(v) for k, v in expected.items())
        or int(args.get("sequence_length", 64)) != 64
        or int(args.get("nthread_per_process", 1)) != 1
    ):
        raise ValueError("Expected single-GPU BF16, B8 × S64, 5120 tokens, 10 steps")
    variables = config["variables"]
    return [
        str(binary),
        "--device=cuda",
        f"--input_bin={variables['LLAMA3_INPUT_BIN']}",
        f"--llmc_filepath={variables['LLAMA3_LLMC_FILEPATH']}",
        *(
            f"--{k}={str(v).lower() if isinstance(v, bool) else v}"
            for k, v in args.items()
        ),
        "--cumulative_mem_pool_peaks",
    ]


def read_run(path, requested):
    log = path.read_text()
    readbacks = re.findall(
        r"CUDA mempool device=(\d+) requested_mib=(\S+) actual_bytes=(\d+)\b", log
    )
    if len(readbacks) != 1 or readbacks[0][:2] != ("0", requested):
        raise ValueError(
            f"{path}: expected one device 0 readback for {requested}, got {readbacks}"
        )
    actual = int(readbacks[0][2])
    if requested != "unset" and actual != int(requested) * 2**20:
        raise ValueError(f"{path}: unexpected CUDA readback {actual}")
    (peaks,) = re.findall(r"Run mempool peak used_mib=(\d+) reserved_mib=(\d+)", log)
    rows = STEP.findall(log)
    if [int(row[0]) for row in rows] != list(range(1, 11)):
        raise ValueError(f"{path}: expected 10 consecutive finite step records")
    loss = [float(row[1]) for row in rows]
    metrics = (
        mean(float(row[2]) for row in rows[1:]),
        mean(int(row[3]) for row in rows[1:]),
        *map(int, peaks),
    )
    return actual, loss, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("runner_config", type=Path)
    parser.add_argument("gpu_uuid", help="Full UUID from nvidia-smi")
    parser.add_argument("output", type=Path, help="New directory for this pair")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            args.gpu_uuid,
            "--query-gpu=uuid,name,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    if gpu.split(",")[0] != args.gpu_uuid or "5090" not in gpu:
        parser.error(f"Expected a 5090 identified by its full GPU UUID, got {gpu}")

    output = args.output.resolve()
    output.mkdir()
    config = json.loads(args.runner_config.read_text())
    config["variables"].pop("prefix", None)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    command = training_command(binary, config)
    env = os.environ.copy()
    for key in (
        "LD_PRELOAD",
        "INFINITRAIN_AB_POOL_MIB",
        THRESHOLD,
        THRESHOLD + "_0",
        "INFINITRAIN_STRIDE_MODE",
    ):
        env.pop(key, None)
    env.update(
        CUDA_VISIBLE_DEVICES=args.gpu_uuid,
        GLOG_logtostderr="1",
        GLOG_minloglevel="0",
        INFINITRAIN_STRIDE_FEEDBACK="0",
    )

    checksum = subprocess.check_output(["sha256sum", binary], text=True)
    checksum_file = output / "binary.sha256"
    checksum_file.write_text(checksum)
    (output / "gpu.csv").write_text(gpu + "\n")
    results = []
    for name, requested in (("default", "unset"), ("keep30528", str(KEEP_MIB))):
        subprocess.run(["sha256sum", "--check", checksum_file], check=True)
        if requested != "unset":
            env[THRESHOLD + "_0"] = requested
        path = output / f"{name}.log"
        print(f"Running {name} on {args.gpu_uuid}, log {path}", flush=True)
        with path.open("w") as log:
            print(shlex.join(command), file=log, flush=True)
            rc = subprocess.run(
                command,
                cwd=binary.parent,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            ).returncode
            print(f"RUN_EXIT={rc}", file=log)
        if rc:
            raise SystemExit(f"{path}: llama3 exited with {rc}")
        results.append(read_run(path, requested))
    subprocess.run(["sha256sum", "--check", checksum_file], check=True)

    (a_bytes, a_loss, a), (b_bytes, b_loss, b) = results
    report = [
        f"GPU `{gpu}`，llama3 SHA-256 `{checksum.split()[0]}`，日志 `{output}`。",
        "",
        "| 指标 | 默认 | 显式 30,528 MiB | 显式减默认 |",
        "| --- | ---: | ---: | ---: |",
        f"| 阈值读回（bytes） | {a_bytes} | {b_bytes} | {b_bytes-a_bytes:+d} |",
    ]
    for label, x, y in zip(
        (
            "第 2–10 步平均 ms",
            "第 2–10 步平均 tok/s",
            "全程峰值已用 MiB",
            "全程峰值保留 MiB",
        ),
        a,
        b,
    ):
        change = f"{y-x:+.2f}"
        if label.startswith("第"):
            change += f"（{(y/x-1)*100:+.2f}%）"
        report.append(f"| {label} | {x:.2f} | {y:.2f} | {change} |")
    report.extend(
        [
            "",
            "| 步 | 默认 Loss | 显式 Loss | 显式减默认 |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )
    for i, (x, y) in enumerate(zip(a_loss, b_loss), 1):
        report.append(f"| {i} | {x:.6f} | {y:.6f} | {y-x:+.6f} |")
    differences = [abs(y - x) for x, y in zip(a_loss, b_loss)]
    largest = max(differences)
    report.extend(
        [
            "",
            f"10 步 Loss 最大绝对差为 {largest:.6f}（第 {differences.index(largest)+1} 步）。",
        ]
    )
    summary = "\n".join(report) + "\n"
    (output / "summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
