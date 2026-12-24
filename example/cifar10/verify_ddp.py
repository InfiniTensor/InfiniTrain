"""End-to-end 2-GPU DDP verification suite for InfiniTrain CIFAR-10 models.

Checks:
1. Sample sharding full coverage (union == {0..49999}, overlap == 0) for both
   Candidate A (`contiguous`) and Candidate B (`interleaved`).
2. Gradient synchronization accuracy:
   - rank 0 vs rank 1 synchronized gradients (`max_abs <= 1e-5`)
   - 2-GPU DDP gradients vs 1-GPU 2-microbatch accumulated reference (`max_abs <= 1e-5`)
3. BatchNorm `broadcast_buffers` A/B comparison (rank 0 vs rank 1 BN buffers & eval).
4. 1-GPU vs 2-GPU throughput speedup (target >= 1.5x).
5. 2-GPU distributed checkpoint save/load resume consistency (6 steps vs 3+3).
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from verify_cpu_resume import read_checkpoint_dir, read_state_dict

# Match DataType in infini_train/include/datatype.h. BF16 is unsupported.
DTYPE_MAP = {
    0: np.bool_,
    1: np.uint8,
    2: np.int8,
    3: np.uint16,
    4: np.int16,
    5: np.uint32,
    6: np.int32,
    7: np.uint64,
    8: np.int64,
    10: np.float16,
    11: np.float32,
    12: np.float64,
}


def decode_state_dict(path):
    raw = read_state_dict(path)
    out = {}
    for name, (dtype_code, dims, payload) in raw.items():
        if dtype_code not in DTYPE_MAP:
            raise ValueError(f"unsupported dtype code {dtype_code} for {name}")
        arr = np.frombuffer(payload, dtype=DTYPE_MAP[dtype_code])
        if dims:
            arr = arr.reshape(dims)
        out[name] = arr
    return out


def compare_tensor_dicts(lhs, rhs, name_filter=None):
    lhs_keys = sorted(k for k in lhs if name_filter is None or name_filter(k))
    rhs_keys = sorted(k for k in rhs if name_filter is None or name_filter(k))
    if lhs_keys != rhs_keys:
        raise AssertionError(f"key mismatch: {set(lhs_keys) ^ set(rhs_keys)}")
    max_abs = 0.0
    worst_key = ""
    per_key = {}
    for key in lhs_keys:
        a = lhs[key].astype(np.float64)
        b = rhs[key].astype(np.float64)
        diff = float(np.max(np.abs(a - b))) if a.size > 0 else 0.0
        if not np.isfinite(diff):
            raise ValueError(f"non-finite difference for {key}")
        per_key[key] = diff
        if diff > max_abs:
            max_abs = diff
            worst_key = key
    return {
        "count": len(lhs_keys),
        "max_abs": max_abs,
        "worst_key": worst_key,
        "per_key": per_key,
    }


STEP_TIMEOUT_SECONDS = None


def build_ddp_launch(launcher, infini_run, numa_wrapper):
    if launcher == "thread":
        return [], "--nthread_per_process=2"
    prefix = [str(infini_run), "--nnodes=1", "--nproc_per_node=2"]
    if numa_wrapper is not None:
        prefix.append(str(numa_wrapper))
    return prefix, "--nthread_per_process=1"


def run_trainer(
    executable, args_list, log_path, env_overrides=None, launcher_prefix=None
):
    env = dict(os.environ)
    if env_overrides:
        env.update(env_overrides)
    err_path = log_path.with_suffix(".stderr.log")
    cmd = [*(launcher_prefix or []), str(executable), *args_list]
    try:
        with log_path.open("w") as out_f, err_path.open("w") as err_f:
            subprocess.run(
                cmd,
                env=env,
                stdout=out_f,
                stderr=err_f,
                check=True,
                timeout=STEP_TIMEOUT_SECONDS,
            )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"trainer timed out after {STEP_TIMEOUT_SECONDS}s: {log_path}"
        ) from exc
    return log_path.read_text()


def parse_metric(text, pattern):
    matches = re.findall(pattern, text)
    if not matches:
        raise ValueError(f"failed to parse {pattern!r} from log")
    return float(matches[-1])


def check_sample_coverage(dump_dir, world_size, expected_total):
    per_rank = []
    all_samples = []
    for rank in range(world_size):
        lines = (dump_dir / f"samples_rank_{rank}.txt").read_text().splitlines()
        ids = [int(x) for x in lines if x.strip()]
        per_rank.append(ids)
        all_samples.extend(ids)
    unique_samples = set(all_samples)
    overlap = len(all_samples) - len(unique_samples)
    missing = expected_total - len(unique_samples)
    ok = (
        overlap == 0
        and missing == 0
        and min(unique_samples) == 0
        and max(unique_samples) == expected_total - 1
    )
    return {
        "ok": ok,
        "per_rank_counts": [len(x) for x in per_rank],
        "total_seen": len(all_samples),
        "unique_seen": len(unique_samples),
        "overlap": overlap,
        "missing": missing,
    }


def verify_grad_sync(
    exe, dataset, out_dir, arch, batch_size, backend, ddp_prefix, ddp_thread_flag
):
    env = {"INFINI_CONV_BACKEND": backend}
    ref_dir = out_dir / "grad_ref_1gpu_accum2"
    ddp_dir = out_dir / "grad_ddp_2gpu_interleaved"

    run_trainer(
        exe,
        [
            f"--arch={arch}",
            "--device=cuda",
            f"--dataset={dataset}",
            f"--batch_size={batch_size}",
            "--grad_accum_steps=2",
            "--train_steps=1",
            "--eval_batches=1",
            "--eval_each_epoch=false",
            "--augment=false",
            "--lr=0.01",
            "--momentum=0.0",
            "--weight_decay=0.0",
            "--seed=2026",
            f"--dump_ddp_state={ref_dir}",
        ],
        out_dir / "grad_ref_1gpu.log",
        env,
    )
    run_trainer(
        exe,
        [
            f"--arch={arch}",
            "--device=cuda",
            ddp_thread_flag,
            "--ddp_tail_mode=interleaved",
            f"--dataset={dataset}",
            f"--batch_size={batch_size}",
            "--train_steps=1",
            "--eval_batches=1",
            "--eval_each_epoch=false",
            "--augment=false",
            "--lr=0.01",
            "--momentum=0.0",
            "--weight_decay=0.0",
            "--seed=2026",
            f"--dump_ddp_state={ddp_dir}",
        ],
        out_dir / "grad_ddp_2gpu.log",
        env,
        launcher_prefix=ddp_prefix,
    )

    ref_grads = decode_state_dict(ref_dir / "grads_rank_0.ckpt")
    r0_grads = decode_state_dict(ddp_dir / "grads_rank_0.ckpt")
    r1_grads = decode_state_dict(ddp_dir / "grads_rank_1.ckpt")
    r0_vs_r1 = compare_tensor_dicts(r0_grads, r1_grads)
    ddp_vs_ref = compare_tensor_dicts(r0_grads, ref_grads)

    return {
        "backend": backend,
        "batch_size_per_rank": batch_size,
        "rank0_vs_rank1_max_abs": r0_vs_r1["max_abs"],
        "rank0_vs_rank1_worst": r0_vs_r1["worst_key"],
        "ddp_vs_1gpu_accum2_max_abs": ddp_vs_ref["max_abs"],
        "ddp_vs_1gpu_accum2_worst": ddp_vs_ref["worst_key"],
        "param_count": ddp_vs_ref["count"],
        "pass": r0_vs_r1["max_abs"] <= 1e-5 and ddp_vs_ref["max_abs"] <= 1e-5,
    }


def verify_tail_modes(
    exe, dataset, out_dir, arch, batch_size, backend, ddp_prefix, ddp_thread_flag
):
    env = {"INFINI_CONV_BACKEND": backend}
    results = {}
    for mode in ("contiguous", "interleaved"):
        dump_dir = out_dir / f"coverage_{mode}"
        run_trainer(
            exe,
            [
                f"--arch={arch}",
                "--device=cuda",
                ddp_thread_flag,
                f"--ddp_tail_mode={mode}",
                f"--dataset={dataset}",
                f"--batch_size={batch_size}",
                "--epochs=1",
                "--eval_batches=1",
                "--eval_each_epoch=false",
                "--log_interval=100",
                "--seed=2026",
                f"--dump_ddp_state={dump_dir}",
            ],
            out_dir / f"coverage_{mode}.log",
            env,
            launcher_prefix=ddp_prefix,
        )
        results[mode] = check_sample_coverage(dump_dir, 2, 50000)
    return results


def verify_broadcast_buffers_ab(
    exe, dataset, out_dir, arch, batch_size, backend, ddp_prefix, ddp_thread_flag
):
    env = {"INFINI_CONV_BACKEND": backend}
    results = {}
    for flag in ("true", "false"):
        dump_dir = out_dir / f"bn_bcast_{flag}"
        log = run_trainer(
            exe,
            [
                f"--arch={arch}",
                "--device=cuda",
                ddp_thread_flag,
                "--ddp_tail_mode=interleaved",
                f"--broadcast_buffers={flag}",
                "--log_all_ranks=true",
                f"--dataset={dataset}",
                f"--batch_size={batch_size}",
                "--epochs=1",
                "--eval_batches=0",
                "--eval_each_epoch=true",
                "--log_interval=100",
                "--lr=0.1",
                "--schedule_steps=-1",
                "--seed=2026",
                f"--dump_ddp_state={dump_dir}",
            ],
            out_dir / f"bn_bcast_{flag}.log",
            env,
            launcher_prefix=ddp_prefix,
        )
        s0 = decode_state_dict(dump_dir / "state_rank_0.ckpt")
        s1 = decode_state_dict(dump_dir / "state_rank_1.ckpt")
        bn_diff = compare_tensor_dicts(
            s0,
            s1,
            name_filter=lambda k: "running_" in k or "num_batches_tracked" in k,
        )
        param_diff = compare_tensor_dicts(
            s0,
            s1,
            name_filter=lambda k: "running_" not in k
            and "num_batches_tracked" not in k,
        )
        eval_accs = [
            float(x)
            for x in re.findall(r"after rank=\d+ .*?test_accuracy=([0-9.eE+-]+)", log)
        ]
        ips = parse_metric(log, r"train_samples=\d+ .*?images_per_second=([0-9.eE+-]+)")
        results[flag] = {
            "bn_buffer_max_abs_r0_vs_r1": bn_diff["max_abs"],
            "bn_buffer_worst": bn_diff["worst_key"],
            "param_max_abs_r0_vs_r1": param_diff["max_abs"],
            "rank_eval_accuracies": eval_accs,
            "eval_acc_gap": (
                abs(eval_accs[0] - eval_accs[1]) if len(eval_accs) == 2 else None
            ),
            "images_per_second": ips,
        }
    return results


def verify_speedup(
    exe,
    dataset,
    out_dir,
    arch,
    batch_size,
    epochs,
    backend,
    ddp_prefix,
    ddp_thread_flag,
):
    env = {"INFINI_CONV_BACKEND": backend}
    log_1gpu = run_trainer(
        exe,
        [
            f"--arch={arch}",
            "--device=cuda",
            f"--dataset={dataset}",
            f"--batch_size={batch_size}",
            f"--epochs={epochs}",
            "--eval_batches=1",
            "--eval_each_epoch=false",
            "--log_interval=200",
            "--lr=0.1",
            "--schedule_steps=-1",
            "--seed=2026",
        ],
        out_dir / f"speedup_{arch}_1gpu.log",
        env,
    )
    log_2gpu = run_trainer(
        exe,
        [
            f"--arch={arch}",
            "--device=cuda",
            ddp_thread_flag,
            "--ddp_tail_mode=interleaved",
            "--broadcast_buffers=true",
            f"--dataset={dataset}",
            f"--batch_size={batch_size}",
            f"--epochs={epochs}",
            "--eval_batches=1",
            "--eval_each_epoch=false",
            "--log_interval=200",
            "--lr=0.1",
            "--schedule_steps=-1",
            "--seed=2026",
        ],
        out_dir / f"speedup_{arch}_2gpu.log",
        env,
        launcher_prefix=ddp_prefix,
    )
    ips_1 = parse_metric(
        log_1gpu, r"train_samples=\d+ .*?images_per_second=([0-9.eE+-]+)"
    )
    ips_2 = parse_metric(
        log_2gpu, r"train_samples=\d+ .*?images_per_second=([0-9.eE+-]+)"
    )
    sec_1 = parse_metric(log_1gpu, r"train_seconds=([0-9.eE+-]+)")
    sec_2 = parse_metric(log_2gpu, r"train_seconds=([0-9.eE+-]+)")
    speedup = ips_2 / max(ips_1, 1e-9)
    return {
        "arch": arch,
        "backend": backend,
        "batch_size_per_rank": batch_size,
        "epochs": epochs,
        "single_gpu_ips": ips_1,
        "two_gpu_ips": ips_2,
        "single_gpu_seconds": sec_1,
        "two_gpu_seconds": sec_2,
        "speedup": speedup,
        "pass": speedup >= 1.5,
    }


def verify_ddp_resume(
    exe, dataset, out_dir, arch, batch_size, backend, ddp_prefix, ddp_thread_flag
):
    env = {"INFINI_CONV_BACKEND": backend}
    common = [
        f"--arch={arch}",
        "--device=cuda",
        ddp_thread_flag,
        "--ddp_tail_mode=interleaved",
        "--broadcast_buffers=true",
        f"--dataset={dataset}",
        f"--batch_size={batch_size}",
        "--eval_batches=1",
        "--eval_each_epoch=false",
        "--augment=true",
        "--lr=0.01",
        "--momentum=0.9",
        "--weight_decay=0.0005",
        "--schedule_steps=6",
        "--seed=2026",
    ]
    straight_dir = out_dir / "resume_straight"
    part1_dir = out_dir / "resume_part1"
    part2_dir = out_dir / "resume_part2"

    log_straight = run_trainer(
        exe,
        [*common, "--train_steps=6", f"--save_checkpoint={straight_dir}"],
        out_dir / "resume_straight.log",
        env,
        launcher_prefix=ddp_prefix,
    )
    log_p1 = run_trainer(
        exe,
        [*common, "--train_steps=3", f"--save_checkpoint={part1_dir}"],
        out_dir / "resume_part1.log",
        env,
        launcher_prefix=ddp_prefix,
    )
    log_p2 = run_trainer(
        exe,
        [
            *common,
            "--train_steps=3",
            f"--resume_checkpoint={part1_dir}",
            f"--save_checkpoint={part2_dir}",
        ],
        out_dir / "resume_part2.log",
        env,
        launcher_prefix=ddp_prefix,
    )

    m_s, o_s, sched_s, ts_s = read_checkpoint_dir(straight_dir)
    m_r, o_r, sched_r, ts_r = read_checkpoint_dir(part2_dir)
    m_diff = compare_tensor_dicts(
        decode_state_dict(straight_dir / "rank_000000" / "model.ckpt"),
        decode_state_dict(part2_dir / "rank_000000" / "model.ckpt"),
    )
    o_diff = compare_tensor_dicts(
        decode_state_dict(straight_dir / "rank_000000" / "optimizer.ckpt"),
        decode_state_dict(part2_dir / "rank_000000" / "optimizer.ckpt"),
    )
    steps_straight = [l for l in log_straight.splitlines() if l.startswith("step=")]
    steps_resumed = [l for l in log_p1.splitlines() if l.startswith("step=")] + [
        l for l in log_p2.splitlines() if l.startswith("step=")
    ]

    exact = (
        m_s == m_r
        and o_s == o_r
        and sched_s == sched_r
        and ts_s == ts_r
        and steps_straight == steps_resumed
    )
    return {
        "backend": backend,
        "bitwise_exact": exact,
        "model_max_abs": m_diff["max_abs"],
        "optimizer_max_abs": o_diff["max_abs"],
        "trainer_state_match": ts_s == ts_r,
        "scheduler_match": sched_s == sched_r,
        "steps_match": steps_straight == steps_resumed,
        "pass": exact
        or (m_diff["max_abs"] <= 1e-5 and o_diff["max_abs"] <= 1e-5 and ts_s == ts_r),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--arch", choices=("resnet18", "mobilenetv2"), default="resnet18"
    )
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--speedup_epochs", type=int, default=3)
    parser.add_argument("--backend", default="gemm", choices=("gemm", "cudnn"))
    parser.add_argument(
        "--launcher",
        choices=("thread", "process"),
        default="thread",
        help="2-GPU DDP launch mode: thread (--nthread_per_process=2) or process (infini_run)",
    )
    parser.add_argument(
        "--infini_run",
        type=Path,
        default=None,
        help="Path to infini_run launcher (defaults to sibling of --exe when --launcher=process)",
    )
    parser.add_argument(
        "--numa_bind",
        action="store_true",
        help="With --launcher=process, bind each rank to NUMA node LOCAL_RANK via numactl",
    )
    parser.add_argument(
        "--step_timeout",
        type=int,
        default=900,
        help="Per-subprocess timeout in seconds (<=0 disables)",
    )
    args = parser.parse_args()

    global STEP_TIMEOUT_SECONDS
    STEP_TIMEOUT_SECONDS = args.step_timeout if args.step_timeout > 0 else None

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    infini_run_path = args.infini_run or args.exe.with_name("infini_run")
    numa_wrapper = None
    if args.launcher == "process":
        if not infini_run_path.exists():
            parser.error(f"--infini_run executable not found: {infini_run_path}")
        if args.numa_bind:
            numa_wrapper = out_dir / "_numa_exec.sh"
            numa_wrapper.write_text(
                "#!/usr/bin/env bash\n"
                "if command -v numactl >/dev/null 2>&1; then\n"
                '  rank="${LOCAL_RANK:-0}"\n'
                '  node=""\n'
                "  if command -v nvidia-smi >/dev/null 2>&1; then\n"
                '    bus_id="$(nvidia-smi --id="${rank}" '
                "--query-gpu=pci.bus_id --format=csv,noheader 2>/dev/null "
                '| head -n1 | tr "[:upper:]" "[:lower:]" '
                '| sed -E "s/^00000000:/0000:/")"\n'
                '    if [ -n "${bus_id}" ] && '
                '[ -r "/sys/bus/pci/devices/${bus_id}/numa_node" ]; then\n'
                '      cand="$(cat "/sys/bus/pci/devices/${bus_id}/numa_node")"\n'
                '      if [ "${cand}" -ge 0 ] 2>/dev/null; then node="${cand}"; fi\n'
                "    fi\n"
                "  fi\n"
                '  if [ -z "${node}" ]; then node="${rank}"; fi\n'
                '  if numactl --cpunodebind="${node}" --membind="${node}" '
                "true 2>/dev/null; then\n"
                '    exec numactl --cpunodebind="${node}" '
                '--membind="${node}" "$@"\n'
                '  elif numactl --cpunodebind="${node}" '
                "true 2>/dev/null; then\n"
                '    exec numactl --cpunodebind="${node}" "$@"\n'
                "  fi\n"
                "fi\n"
                'exec "$@"\n'
            )
            numa_wrapper.chmod(0o755)
    ddp_prefix, ddp_thread_flag = build_ddp_launch(
        args.launcher, infini_run_path, numa_wrapper
    )

    summary = {"launcher": args.launcher, "numa_bind": bool(args.numa_bind)}
    summary["grad_sync"] = verify_grad_sync(
        args.exe,
        args.dataset,
        out_dir,
        args.arch,
        batch_size=16,
        backend="gemm",
        ddp_prefix=ddp_prefix,
        ddp_thread_flag=ddp_thread_flag,
    )
    summary["tail_coverage"] = verify_tail_modes(
        args.exe,
        args.dataset,
        out_dir,
        args.arch,
        batch_size=args.batch_size,
        backend=args.backend,
        ddp_prefix=ddp_prefix,
        ddp_thread_flag=ddp_thread_flag,
    )
    summary["broadcast_buffers_ab"] = verify_broadcast_buffers_ab(
        args.exe,
        args.dataset,
        out_dir,
        args.arch,
        batch_size=args.batch_size,
        backend=args.backend,
        ddp_prefix=ddp_prefix,
        ddp_thread_flag=ddp_thread_flag,
    )
    summary["speedup"] = verify_speedup(
        args.exe,
        args.dataset,
        out_dir,
        args.arch,
        batch_size=args.batch_size,
        epochs=args.speedup_epochs,
        backend=args.backend,
        ddp_prefix=ddp_prefix,
        ddp_thread_flag=ddp_thread_flag,
    )
    summary["ddp_resume"] = verify_ddp_resume(
        args.exe,
        args.dataset,
        out_dir,
        args.arch,
        batch_size=16,
        backend="gemm",
        ddp_prefix=ddp_prefix,
        ddp_thread_flag=ddp_thread_flag,
    )

    report_path = out_dir / "ddp_verification_summary.json"
    report_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    all_ok = (
        summary["grad_sync"]["pass"]
        and all(v["ok"] for v in summary["tail_coverage"].values())
        and summary["broadcast_buffers_ab"]["true"]["bn_buffer_max_abs_r0_vs_r1"]
        <= 1e-5
        and summary["speedup"]["pass"]
        and summary["ddp_resume"]["pass"]
    )
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
