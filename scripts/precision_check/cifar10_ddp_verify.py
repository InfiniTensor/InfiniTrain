#!/usr/bin/env python3
"""Verify 2-GPU DDP gradient sync, data sharding, and distributed checkpoints."""

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from cifar10_model_parity import (
    MODEL_CONFIG_PATH,
    comparison,
    flatten_state,
    make_model,
    read_state_dict,
    write_state_dict,
)

EPOCH_RE = re.compile(
    r"epoch\s+(\d+)/(\d+)\s+\|\s+step\s+(\d+)\s+\|\s+lr\s+([0-9.]+)\s+\|\s+"
    r"train loss\s+([0-9.]+)\s+\|\s+([0-9.]+)\s+samples/s\s+\|\s+([0-9.]+)\s+s"
    r"\s+\|\s+peak mem\s+(\d+)\s+MB\s+\(reserved\s+(\d+)\s+MB\)"
)
EVAL_RE = re.compile(
    r"eval epoch\s+(\d+)/(\d+)\s+\|\s+test loss\s+([0-9.]+)\s+\|\s+test acc\s+([0-9.]+)"
)
EVAL_ONLY_RE = re.compile(r"test loss\s+([0-9.]+)\s+\|\s+test accuracy\s+([0-9.]+)")


def run_cmd(cmd, cwd=None, env=None):
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    result = subprocess.run(
        cmd,
        cwd=cwd,
        env=merged_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={result.returncode}): {' '.join(cmd)}\n"
            f"{result.stdout[-4000:]}"
        )
    return result.stdout


def launch_ddp(infini_run, nproc, exe, args, workdir, rdzv_id):
    cmd = [
        str(infini_run),
        "--nnodes=1",
        f"--nproc_per_node={nproc}",
        "--rdzv_endpoint=127.0.0.1:29500",
        f"--rdzv_id={rdzv_id}",
        str(exe),
        *args,
    ]
    return run_cmd(cmd, cwd=workdir)


def compare_state_dicts(actual, expected):
    if actual.keys() != expected.keys():
        raise ValueError(
            f"State-dict keys mismatch: missing={sorted(expected.keys() - actual.keys())[:5]}, "
            f"extra={sorted(actual.keys() - expected.keys())[:5]}"
        )
    all_stats = comparison(flatten_state(actual), flatten_state(expected))
    bn_keys = [
        k for k in actual if "running_" in k or k.endswith("num_batches_tracked")
    ]
    bn_max = 0.0
    if bn_keys:
        bn_a = np.concatenate(
            [np.asarray(actual[k]).reshape(-1) for k in sorted(bn_keys)]
        )
        bn_b = np.concatenate(
            [np.asarray(expected[k]).reshape(-1) for k in sorted(bn_keys)]
        )
        bn_max = float(
            np.max(np.abs(bn_a.astype(np.float64) - bn_b.astype(np.float64)))
        )
    bit_identical = all(np.array_equal(actual[k], expected[k]) for k in actual)
    return {
        "keys": len(actual),
        "bn_keys": len(bn_keys),
        "max_abs": all_stats["max_abs"],
        "mean_abs": all_stats["mean_abs"],
        "relative_l2": all_stats["relative_l2"],
        "bn_max_abs": bn_max,
        "bit_identical": bit_identical,
    }


def verify_gradient_sync(build_dir, out_dir, model_name, batch_size, nproc, seed=42):
    infini_run = build_dir / "infini_run"
    pcheck = build_dir / "cifar10_precision_check"
    work = out_dir / f"grad_sync_{model_name}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    torch.manual_seed(seed)
    model = make_model(model_name).to(dtype=torch.float32)
    weights_path = work / "initial_weights.bin"
    write_state_dict(weights_path, model.state_dict())

    gen = torch.Generator().manual_seed(seed + 17)
    images_a = torch.randn(batch_size, 3, 32, 32, generator=gen, dtype=torch.float32)
    labels_a = torch.randint(0, 10, (batch_size,), generator=gen, dtype=torch.int64)
    images_b = torch.randn(batch_size, 3, 32, 32, generator=gen, dtype=torch.float32)
    labels_b = torch.randint(0, 10, (batch_size,), generator=gen, dtype=torch.int64)

    input_a = work / "input_a.bin"
    labels_a_path = work / "labels_a.bin"
    input_b = work / "input_b.bin"
    labels_b_path = work / "labels_b.bin"
    input_ab = work / "input_ab.bin"
    labels_ab_path = work / "labels_ab.bin"

    images_a.numpy().tofile(input_a)
    labels_a.numpy().tofile(labels_a_path)
    images_b.numpy().tofile(input_b)
    labels_b.numpy().tofile(labels_b_path)
    torch.cat([images_a, images_b], dim=0).numpy().tofile(input_ab)
    torch.cat([labels_a, labels_b], dim=0).numpy().tofile(labels_ab_path)

    # 1. Single-GPU on batch A and batch B.
    single_a_dir = work / "single_a"
    single_b_dir = work / "single_b"
    run_cmd(
        [
            str(pcheck),
            f"--model={model_name}",
            "--device=cuda",
            f"--weights={weights_path}",
            f"--input={input_a}",
            f"--labels={labels_a_path}",
            f"--output={single_a_dir}",
            f"--batch_size={batch_size}",
            "--height=32",
            "--width=32",
            "--num_steps=1",
        ]
    )
    run_cmd(
        [
            str(pcheck),
            f"--model={model_name}",
            "--device=cuda",
            f"--weights={weights_path}",
            f"--input={input_b}",
            f"--labels={labels_b_path}",
            f"--output={single_b_dir}",
            f"--batch_size={batch_size}",
            "--height=32",
            "--width=32",
            "--num_steps=1",
        ]
    )

    # 2. 2-GPU DDP on the same input batch A (exact competition criterion).
    ddp_same_dir = work / "ddp_same"
    launch_ddp(
        infini_run,
        nproc,
        pcheck,
        [
            f"--model={model_name}",
            "--device=cuda",
            f"--weights={weights_path}",
            f"--input={input_a}",
            f"--labels={labels_a_path}",
            f"--output={ddp_same_dir}",
            f"--batch_size={batch_size}",
            "--height=32",
            "--width=32",
            "--num_steps=1",
            "--shard_input=false",
        ],
        workdir=work,
        rdzv_id=f"grad_same_{model_name}",
    )

    # 3. 2-GPU DDP on sharded input [A | B] -> must equal 0.5 * (g_A + g_B).
    ddp_shard_dir = work / "ddp_shard"
    launch_ddp(
        infini_run,
        nproc,
        pcheck,
        [
            f"--model={model_name}",
            "--device=cuda",
            f"--weights={weights_path}",
            f"--input={input_ab}",
            f"--labels={labels_ab_path}",
            f"--output={ddp_shard_dir}",
            f"--batch_size={batch_size}",
            "--height=32",
            "--width=32",
            "--num_steps=1",
            "--shard_input=true",
        ],
        workdir=work,
        rdzv_id=f"grad_shard_{model_name}",
    )

    g_a = read_state_dict(single_a_dir / "gradients.bin")
    g_b = read_state_dict(single_b_dir / "gradients.bin")
    g_avg = {
        k: ((g_a[k].astype(np.float64) + g_b[k].astype(np.float64)) * 0.5).astype(
            np.float32
        )
        for k in g_a
    }

    g_same_r0 = read_state_dict(ddp_same_dir / "rank_0" / "gradients.bin")
    g_same_r1 = read_state_dict(ddp_same_dir / "rank_1" / "gradients.bin")
    p_same_r0 = read_state_dict(ddp_same_dir / "rank_0" / "parameters_after_step.bin")
    p_same_r1 = read_state_dict(ddp_same_dir / "rank_1" / "parameters_after_step.bin")
    p_single_a = read_state_dict(single_a_dir / "parameters_after_step.bin")

    g_shard_r0 = read_state_dict(ddp_shard_dir / "rank_0" / "gradients.bin")
    g_shard_r1 = read_state_dict(ddp_shard_dir / "rank_1" / "gradients.bin")

    same_vs_single = compare_state_dicts(g_same_r0, g_a)
    same_r0_vs_r1 = compare_state_dicts(g_same_r0, g_same_r1)
    same_params_vs_single = compare_state_dicts(p_same_r0, p_single_a)
    same_params_r0_vs_r1 = compare_state_dicts(p_same_r0, p_same_r1)
    shard_vs_avg = compare_state_dicts(g_shard_r0, g_avg)
    shard_r0_vs_r1 = compare_state_dicts(g_shard_r0, g_shard_r1)

    passed = (
        same_vs_single["max_abs"] <= 1e-5
        and same_r0_vs_r1["max_abs"] <= 1e-6
        and same_params_vs_single["max_abs"] <= 1e-5
        and same_params_r0_vs_r1["max_abs"] <= 1e-6
        and shard_vs_avg["max_abs"] <= 1e-5
        and shard_r0_vs_r1["max_abs"] <= 1e-6
    )
    return {
        "model": model_name,
        "batch_size": batch_size,
        "nproc": nproc,
        "same_input_ddp_vs_single_grad": same_vs_single,
        "same_input_rank0_vs_rank1_grad": same_r0_vs_r1,
        "same_input_ddp_vs_single_params_after_step": same_params_vs_single,
        "same_input_rank0_vs_rank1_params_after_step": same_params_r0_vs_r1,
        "sharded_input_ddp_vs_mean_single_grad": shard_vs_avg,
        "sharded_input_rank0_vs_rank1_grad": shard_r0_vs_r1,
        "passed": passed,
    }


def verify_sharding_and_checkpoint(
    build_dir, dataset_dir, out_dir, model_name, per_rank_bs, nproc, dtype
):
    infini_run = build_dir / "infini_run"
    cifar10_exe = build_dir / "cifar10"
    work = out_dir / f"ddp_ckpt_{model_name}_bs{per_rank_bs}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    cont_ckpt = work / "continuous"
    res_ckpt = work / "resumed"
    idx_prefix = work / "indices" / "ep0"

    cont_log = launch_ddp(
        infini_run,
        nproc,
        cifar10_exe,
        [
            f"--dataset={dataset_dir}",
            "--device=cuda",
            f"--model={model_name}",
            f"--bs={per_rank_bs}",
            f"--dtype={dtype}",
            "--num_epoch=4",
            "--seed=0",
            f"--save={cont_ckpt}",
            f"--dump_indices={idx_prefix}",
        ],
        workdir=work,
        rdzv_id=f"ddp_cont_{model_name}",
    )
    (work / "continuous.log").write_text(cont_log)

    # Check sharding coverage and disjointness across ranks.
    rank_sets = []
    rank_counts = {}
    for r in range(nproc):
        idx_file = Path(f"{idx_prefix}_rank_{r}.txt")
        vals = [
            int(line.strip())
            for line in idx_file.read_text().splitlines()
            if line.strip()
        ]
        rank_counts[f"rank_{r}"] = len(vals)
        rank_sets.append(set(vals))
    union_set = set().union(*rank_sets)
    inter_size = sum(len(s) for s in rank_sets) - len(union_set)
    expected_full = set(range(50000))
    sharding_result = {
        "rank_sample_counts": rank_counts,
        "union_count": len(union_set),
        "overlap_count": inter_size,
        "covers_exact_0_to_49999": union_set == expected_full
        and inter_size == 0
        and all(count == 25000 for count in rank_counts.values()),
    }

    # Evaluate epoch_002 checkpoint on single GPU (cross-topology load check).
    eval_only_log = run_cmd(
        [
            str(cifar10_exe),
            f"--dataset={dataset_dir}",
            "--device=cuda",
            f"--model={model_name}",
            f"--bs={per_rank_bs}",
            f"--dtype={dtype}",
            f"--load={cont_ckpt / 'epoch_002'}",
            "--eval_only",
        ],
        cwd=work,
    )
    (work / "eval_only_single_gpu.log").write_text(eval_only_log)

    # Resume 2-GPU DDP from epoch_002 through epoch 3.
    res_log = launch_ddp(
        infini_run,
        nproc,
        cifar10_exe,
        [
            f"--dataset={dataset_dir}",
            "--device=cuda",
            f"--model={model_name}",
            f"--bs={per_rank_bs}",
            f"--dtype={dtype}",
            "--num_epoch=4",
            "--seed=0",
            f"--load={cont_ckpt / 'epoch_002'}",
            f"--save={res_ckpt}",
        ],
        workdir=work,
        rdzv_id=f"ddp_res_{model_name}",
    )
    (work / "resumed.log").write_text(res_log)

    ckpt_diffs = {}
    for ep in ("epoch_003", "epoch_004"):
        c_dir = cont_ckpt / ep
        r_dir = res_ckpt / ep
        m_diff = compare_state_dicts(
            read_state_dict(r_dir / "rank_000000" / "model.ckpt"),
            read_state_dict(c_dir / "rank_000000" / "model.ckpt"),
        )
        o_diff = compare_state_dicts(
            read_state_dict(r_dir / "rank_000000" / "optimizer.ckpt"),
            read_state_dict(c_dir / "rank_000000" / "optimizer.ckpt"),
        )
        lr_match = (r_dir / "lr_scheduler.ckpt").read_bytes() == (
            c_dir / "lr_scheduler.ckpt"
        ).read_bytes()
        rng_match = all(
            (r_dir / f"rng_state_rank_{r:06d}.dat").read_bytes()
            == (c_dir / f"rng_state_rank_{r:06d}.dat").read_bytes()
            for r in range(nproc)
        )
        ts_match = (r_dir / "trainer_state.json").read_text() == (
            c_dir / "trainer_state.json"
        ).read_text()
        scaler_match = dtype != "fp16" or (
            (r_dir / "grad_scaler.dat").read_bytes()
            == (c_dir / "grad_scaler.dat").read_bytes()
        )
        ckpt_diffs[ep] = {
            "scaler_state_match": scaler_match,
            "model_ckpt": m_diff,
            "optimizer_ckpt": o_diff,
            "lr_scheduler_bit_identical": lr_match,
            "rng_state_all_ranks_bit_identical": rng_match,
            "trainer_state_exact_match": ts_match,
        }

    eval_only_match = EVAL_ONLY_RE.search(eval_only_log)
    cont_evals = EVAL_RE.findall(cont_log)
    res_evals = EVAL_RE.findall(res_log)
    cont_epochs = EPOCH_RE.findall(cont_log)
    res_epochs = EPOCH_RE.findall(res_log)

    # --eval_only prints six significant digits, training prints six decimals.
    eval_matches = bool(
        eval_only_match
        and [int(row[0]) for row in cont_evals] == [0, 1, 2, 3]
        and res_evals == cont_evals[2:]
        and abs(float(eval_only_match.group(1)) - float(cont_evals[1][2])) <= 1e-5
        and float(eval_only_match.group(2)) == float(cont_evals[1][3])
    )
    passed = (
        eval_matches
        and sharding_result["covers_exact_0_to_49999"]
        and all(
            d["model_ckpt"]["bit_identical"]
            and d["optimizer_ckpt"]["bit_identical"]
            and d["lr_scheduler_bit_identical"]
            and d["rng_state_all_ranks_bit_identical"]
            and d["trainer_state_exact_match"]
            and d["scaler_state_match"]
            for d in ckpt_diffs.values()
        )
    )
    return {
        "model": model_name,
        "dtype": dtype,
        "per_rank_bs": per_rank_bs,
        "global_bs": per_rank_bs * nproc,
        "sharding": sharding_result,
        "eval_matches_continuous": eval_matches,
        "eval_only_single_gpu_ep2": (
            {
                "test_loss": float(eval_only_match.group(1)),
                "test_acc": float(eval_only_match.group(2)),
            }
            if eval_only_match
            else None
        ),
        "continuous_epochs": [
            {
                "epoch": int(m[0]),
                "step": int(m[2]),
                "lr": float(m[3]),
                "train_loss": float(m[4]),
                "samples_per_sec": float(m[5]),
                "seconds": float(m[6]),
                "peak_mem_mb": int(m[7]),
            }
            for m in cont_epochs
        ],
        "continuous_evals": [
            {"epoch": int(m[0]), "test_loss": float(m[2]), "test_acc": float(m[3])}
            for m in cont_evals
        ],
        "resumed_epochs": [
            {
                "epoch": int(m[0]),
                "step": int(m[2]),
                "lr": float(m[3]),
                "train_loss": float(m[4]),
                "samples_per_sec": float(m[5]),
                "seconds": float(m[6]),
                "peak_mem_mb": int(m[7]),
            }
            for m in res_epochs
        ],
        "resumed_evals": [
            {"epoch": int(m[0]), "test_loss": float(m[2]), "test_acc": float(m[3])}
            for m in res_evals
        ],
        "checkpoint_diffs": ckpt_diffs,
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--nproc", type=int, choices=[2], default=2)
    parser.add_argument("--grad-bs", type=int, default=16)
    parser.add_argument("--ckpt-per-rank-bs", type=int, default=64)
    parser.add_argument(
        "--ckpt-dtype", choices=["fp32", "bf16", "fp16"], default="fp32"
    )
    args = parser.parse_args()
    if args.grad_bs < 2:
        parser.error(
            "MobileNetV2 at 32x32 requires --grad-bs >= 2 for training BatchNorm"
        )

    build_dir = Path(args.build_dir).resolve()
    dataset_dir = Path(args.dataset).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {"gradient_sync": {}, "sharding_and_checkpoint": {}}
    weights = MODEL_CONFIG_PATH.parent / "weights"
    weights.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=weights, prefix="ddp-") as scratch:
        for model_name in ("resnet18", "mobilenetv2"):
            summary["gradient_sync"][model_name] = verify_gradient_sync(
                build_dir, Path(scratch), model_name, args.grad_bs, args.nproc
            )
    summary["sharding_and_checkpoint"]["resnet18"] = verify_sharding_and_checkpoint(
        build_dir,
        dataset_dir,
        out_dir,
        "resnet18",
        args.ckpt_per_rank_bs,
        args.nproc,
        args.ckpt_dtype,
    )

    out_path = out_dir / "ddp_verify_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    all_ok = all(v["passed"] for v in summary["gradient_sync"].values()) and all(
        v["passed"] for v in summary["sharding_and_checkpoint"].values()
    )
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
