"""Automated 2-GPU DDP acceptance suite for InfiniTrain CIFAR-10 training.

Verifies multi-GPU DDP requirements via build/cuda/infini_run
(--nnodes=1 --nproc_per_node=2) and also exercises --nthread_per_process=2:
  1. Same-input gradient equivalence (ResNet-18 & MobileNetV2):
     1-GPU vs 2-GPU DDP post-allreduce gradients on identical weights & batch
     (elementwise max_abs <= 1e-5 for BOTH rank 0 and rank 1, plus exact BN
     buffer sync including int64 num_batches_tracked).
  1b. Disjoint-shard gradient equivalence (ResNet-18 & MobileNetV2):
     1-GPU on x[0:8] vs 2-GPU DDP where rank 0 gets x[0:4] and rank 1 gets
     x[4:8] in eval mode (elementwise max_abs <= 1e-5 and r0 == r1), proving
     allreduce genuinely communicates and averages distinct rank gradients.
  2. Disjoint full-coverage data sharding (no drop_last):
     len(r0) == 25000, len(r1) == 25000, r0 & r1 == empty, r0 | r1 == 0..49999.
  3. 2-GPU DDP checkpoint save/load & resume continuity:
     10 steps continuous vs 5 steps -> save -> load -> 5 steps on 2 GPUs;
     loaded params & BN buffers match elementwise (0.0 / <= 1e-6) on both ranks
     with --broadcast_buffers=false, and resumed step losses & final weights
     match continuously.
  4. 2-GPU DDP training smoke & convergence (ResNet-18 & MobileNetV2):
     1 full epoch (391 steps = 390*64 + 40 tail batch per rank) + 10,000-sample
     sharded test evaluation through ddp->module(); verifies loss decrease and
     clean multi-rank execution.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (
    compute_dict_error_stats,
    infini_run_cmd,
    pick_free_gpus,
    populate_nontrivial_bn_stats,
    run_subprocess,
)
from export_weights import load_state_dict_bin, save_state_dict_bin
from pytorch_models import DEFAULT_CONFIG_PATH, build_model

STEP_LOSS_RE = re.compile(
    r"epoch\s+\d+/\d+\s+\|\s+step\s+(\d+)\s+\|\s+lr\s+[\d.]+\s+\|\s+"
    r"train loss\s+([\d.]+)\s+\|\s+[\d.]+\s+ms/step"
)
EPOCH_SUMMARY_RE = re.compile(
    r"epoch\s+(\d+)/(\d+)\s+\|\s+step\s+(\d+)\s+\|\s+lr\s+([\d.]+)\s+\|\s+"
    r"train loss\s+([\d.]+)\s+\|\s+test loss\s+([\d.]+)\s+\|\s+"
    r"test acc\s+([\d.]+)%\s+\((\d+)/(\d+)\)\s+\|\s+epoch\s+([\d.]+)\s+ms\s+\|\s+"
    r"([\d.]+)\s+samples/s\s+\|\s+peak mem used/res:\s+(\d+)/(\d+)\s+MB"
)

GRAD_MAX_ABS_THRESH = 1e-5
CKPT_LOAD_MAX_ABS_THRESH = 1e-6
RESUME_LOSS_MAX_ABS_THRESH = 1e-5
RESUME_STATE_MAX_ABS_THRESH = 1e-5


@dataclass
class CheckResult:
    name: str
    passed: bool
    summary: str


def run_cmd(
    cmd: list[str],
    *,
    cuda_visible_devices: str,
    cwd: Path,
    timeout_s: int = 600,
) -> subprocess.CompletedProcess[str]:
    return run_subprocess(
        cmd,
        cwd=cwd,
        env_overrides={"CUDA_VISIBLE_DEVICES": cuda_visible_devices},
        timeout_s=timeout_s,
        stderr_tail_chars=3000,
    )


def _compare_1gpu_vs_2gpu_dumps(
    *,
    check_name: str,
    dump_1gpu: Path,
    dump_2gpu: Path,
    baseline_tag: str,
    expected_bn_count: int | None = None,
) -> CheckResult:
    grads_1 = load_state_dict_bin(dump_1gpu / "grads.bin")
    state_1 = load_state_dict_bin(dump_1gpu / "state_after_step.bin")
    grads_r0 = load_state_dict_bin(dump_2gpu / "rank_0" / "grads.bin")
    grads_r1 = load_state_dict_bin(dump_2gpu / "rank_1" / "grads.bin")
    state_r0 = load_state_dict_bin(dump_2gpu / "rank_0" / "state_after_step.bin")
    state_r1 = load_state_dict_bin(dump_2gpu / "rank_1" / "state_after_step.bin")

    grad_keys = sorted(grads_1.keys())
    if set(grads_r0.keys()) != set(grad_keys) or set(grads_r1.keys()) != set(grad_keys):
        return CheckResult(
            check_name,
            False,
            f"Gradient key mismatch between {baseline_tag} and 2-GPU ranks",
        )

    r0_g = compute_dict_error_stats(grads_r0, grads_1, grad_keys)
    r1_g = compute_dict_error_stats(grads_r1, grads_1, grad_keys)
    r01_g = compute_dict_error_stats(grads_r0, grads_r1, grad_keys)

    float_state_keys = sorted(k for k, v in state_1.items() if v.is_floating_point())
    s0 = compute_dict_error_stats(state_r0, state_1, float_state_keys)
    s1 = compute_dict_error_stats(state_r1, state_1, float_state_keys)
    s01 = compute_dict_error_stats(state_r0, state_r1, float_state_keys)

    passed = (
        r0_g.max_abs <= GRAD_MAX_ABS_THRESH
        and r1_g.max_abs <= GRAD_MAX_ABS_THRESH
        and r01_g.max_abs <= 1e-6
        and s0.max_abs <= GRAD_MAX_ABS_THRESH
        and s1.max_abs <= GRAD_MAX_ABS_THRESH
        and s01.max_abs <= 1e-6
    )
    extra = ""
    if expected_bn_count is not None:
        int_state_keys = sorted(
            k for k, v in state_1.items() if not v.is_floating_point()
        )
        int_ok = all(
            state_r0[k].dtype == torch.int64
            and state_r1[k].dtype == torch.int64
            and int(state_r0[k].item()) == int(state_1[k].item())
            and int(state_r1[k].item()) == int(state_1[k].item())
            and int(state_r1[k].item()) == expected_bn_count
            for k in int_state_keys
        )
        passed = passed and int_ok
        extra = f", int64_bn_count_ok={int_ok}"

    summary = (
        f"r0_vs_{baseline_tag} grad max_abs={r0_g.max_abs:.3e} "
        f"(mean={r0_g.mean_abs:.3e}, relL2={r0_g.rel_l2:.3e}), "
        f"r1_vs_{baseline_tag} grad max_abs={r1_g.max_abs:.3e} "
        f"(mean={r1_g.mean_abs:.3e}, relL2={r1_g.rel_l2:.3e}), "
        f"r0_vs_r1={r01_g.max_abs:.3e}, "
        f"post_step state max_abs=(r0:{s0.max_abs:.3e}, r1:{s1.max_abs:.3e}, "
        f"r0_vs_r1:{s01.max_abs:.3e}){extra}"
    )
    return CheckResult(check_name, passed, summary)


def check_same_input_grad_equivalence(
    *,
    cifar10_bin: Path,
    infini_run_bin: Path,
    model_name: str,
    gpus: str,
    work_dir: Path,
    threaded: bool = False,
    batch_size: int = 8,
    seed: int = 42,
) -> CheckResult:
    mode_tag = "threaded2" if threaded else "infini_run2"
    case_dir = work_dir / f"grad_equiv_{model_name}_{mode_tag}"
    case_dir.mkdir(parents=True, exist_ok=True)
    gpu0 = gpus.split(",")[0]

    torch.manual_seed(seed)
    pt_model = build_model(model_name, config_path=DEFAULT_CONFIG_PATH)
    populate_nontrivial_bn_stats(pt_model, seed)

    weights_path = case_dir / "init_weights.bin"
    input_path = case_dir / "input.bin"
    target_path = case_dir / "target.bin"
    save_state_dict_bin(weights_path, pt_model.state_dict())

    gen = torch.Generator().manual_seed(seed + 17)
    x = torch.randn(batch_size, 3, 32, 32, generator=gen)
    y = torch.randint(0, 10, (batch_size,), dtype=torch.int64, generator=gen)
    save_state_dict_bin(input_path, {"input": x})
    save_state_dict_bin(target_path, {"target": y})

    dump_1gpu = case_dir / "dump_1gpu"
    dump_2gpu = case_dir / "dump_2gpu"

    common_flags = [
        f"--model={model_name}",
        f"--model_config={DEFAULT_CONFIG_PATH}",
        "--device=cuda",
        "--lr=0.1",
        "--momentum=0.9",
        "--weight_decay=5e-4",
        f"--init_weights={weights_path}",
        f"--align_input={input_path}",
        f"--align_target={target_path}",
        "--align_steps=1",
    ]

    # 1-GPU baseline.
    run_cmd(
        [str(cifar10_bin)] + common_flags + [f"--align_dump_dir={dump_1gpu}"],
        cuda_visible_devices=gpu0,
        cwd=case_dir,
    )

    # 2-GPU DDP run (multi-process via infini_run or multi-threaded).
    ddp_flags = common_flags + [f"--align_dump_dir={dump_2gpu}"]
    if threaded:
        ddp_cmd = [str(cifar10_bin), "--nthread_per_process=2"] + ddp_flags
    else:
        ddp_cmd = infini_run_cmd(infini_run_bin, cifar10_bin, 2, ddp_flags)
    run_cmd(ddp_cmd, cuda_visible_devices=gpus, cwd=case_dir)

    return _compare_1gpu_vs_2gpu_dumps(
        check_name=f"grad_equiv/{model_name}/{mode_tag}",
        dump_1gpu=dump_1gpu,
        dump_2gpu=dump_2gpu,
        baseline_tag="1gpu",
        expected_bn_count=8,
    )


def check_disjoint_shard_grad_equivalence(
    *,
    cifar10_bin: Path,
    infini_run_bin: Path,
    model_name: str,
    gpus: str,
    work_dir: Path,
    seed: int = 1337,
) -> CheckResult:
    """Verifies genuine cross-rank allreduce averaging on disjoint shards.

    In eval mode (fixed BN running stats), the mean gradient of x[0:8] on 1 GPU
    equals the average of rank-0's x[0:4] gradient and rank-1's x[4:8] gradient.
    A no-op or misrouted allreduce cannot pass this check.
    """
    case_dir = work_dir / f"disjoint_grad_equiv_{model_name}"
    case_dir.mkdir(parents=True, exist_ok=True)
    gpu0 = gpus.split(",")[0]

    torch.manual_seed(seed)
    pt_model = build_model(model_name, config_path=DEFAULT_CONFIG_PATH)
    populate_nontrivial_bn_stats(pt_model, seed)

    weights_path = case_dir / "init_weights.bin"
    save_state_dict_bin(weights_path, pt_model.state_dict())

    gen = torch.Generator().manual_seed(seed + 29)
    x_full = torch.randn(8, 3, 32, 32, generator=gen)
    y_full = torch.randint(0, 10, (8,), dtype=torch.int64, generator=gen)

    in_full_path = case_dir / "input_full.bin"
    tgt_full_path = case_dir / "target_full.bin"
    save_state_dict_bin(in_full_path, {"input": x_full})
    save_state_dict_bin(tgt_full_path, {"target": y_full})

    in_shard_path = case_dir / "input_sharded.bin"
    tgt_shard_path = case_dir / "target_sharded.bin"
    save_state_dict_bin(
        in_shard_path,
        {
            "input_rank0": x_full[:4].contiguous(),
            "input_rank1": x_full[4:].contiguous(),
        },
    )
    save_state_dict_bin(
        tgt_shard_path,
        {
            "target_rank0": y_full[:4].contiguous(),
            "target_rank1": y_full[4:].contiguous(),
        },
    )

    dump_1gpu = case_dir / "dump_1gpu_full"
    dump_2gpu = case_dir / "dump_2gpu_sharded"
    common_flags = [
        f"--model={model_name}",
        f"--model_config={DEFAULT_CONFIG_PATH}",
        "--device=cuda",
        "--lr=0.1",
        "--momentum=0.9",
        "--weight_decay=5e-4",
        f"--init_weights={weights_path}",
        "--align_steps=1",
        "--align_eval_mode=true",
    ]

    # 1-GPU baseline on full batch x[0:8].
    run_cmd(
        [str(cifar10_bin)]
        + common_flags
        + [
            f"--align_input={in_full_path}",
            f"--align_target={tgt_full_path}",
            f"--align_dump_dir={dump_1gpu}",
        ],
        cuda_visible_devices=gpu0,
        cwd=case_dir,
    )

    # 2-GPU DDP where rank 0 gets x[0:4] and rank 1 gets x[4:8].
    run_cmd(
        infini_run_cmd(
            infini_run_bin,
            cifar10_bin,
            2,
            common_flags
            + [
                f"--align_input={in_shard_path}",
                f"--align_target={tgt_shard_path}",
                f"--align_dump_dir={dump_2gpu}",
            ],
        ),
        cuda_visible_devices=gpus,
        cwd=case_dir,
    )

    return _compare_1gpu_vs_2gpu_dumps(
        check_name=f"disjoint_grad_equiv/{model_name}/infini_run2",
        dump_1gpu=dump_1gpu,
        dump_2gpu=dump_2gpu,
        baseline_tag="1gpu_full",
    )


def check_data_sharding(
    *,
    cifar10_bin: Path,
    infini_run_bin: Path,
    dataset_dir: Path,
    gpus: str,
    work_dir: Path,
) -> CheckResult:
    case_dir = work_dir / "sharding"
    idx_dir = case_dir / "indices"
    case_dir.mkdir(parents=True, exist_ok=True)

    run_cmd(
        infini_run_cmd(
            infini_run_bin,
            cifar10_bin,
            2,
            [
                "--model=resnet18",
                f"--model_config={DEFAULT_CONFIG_PATH}",
                f"--dataset={dataset_dir}",
                "--device=cuda",
                "--batch_size=64",
                "--epochs=1",
                "--max_steps=2",
                "--eval_every=0",
                "--log_interval=0",
                f"--dump_indices_dir={idx_dir}",
            ],
        ),
        cuda_visible_devices=gpus,
        cwd=case_dir,
    )

    f0 = idx_dir / "rank_0_epoch_0.txt"
    f1 = idx_dir / "rank_1_epoch_0.txt"
    if not f0.exists() or not f1.exists():
        return CheckResult(
            "data_sharding/50000_no_drop_last",
            False,
            f"Missing index dump files: {f0.exists()=}, {f1.exists()=}",
        )

    r0 = [int(line) for line in f0.read_text(encoding="utf-8").splitlines() if line]
    r1 = [int(line) for line in f1.read_text(encoding="utf-8").splitlines() if line]
    s0 = set(r0)
    s1 = set(r1)
    overlap = s0 & s1
    union = s0 | s1
    expected_full = set(range(50000))
    shuffled = r0 != list(range(25000))

    passed = (
        len(r0) == 25000
        and len(r1) == 25000
        and len(s0) == 25000
        and len(s1) == 25000
        and len(overlap) == 0
        and union == expected_full
        and shuffled
    )
    summary = (
        f"len(r0)={len(r0)}, len(r1)={len(r1)}, |r0 & r1|={len(overlap)}, "
        f"|r0 | r1|={len(union)}, exact_0_to_49999={union == expected_full}, "
        f"shuffled={shuffled}"
    )
    return CheckResult("data_sharding/50000_no_drop_last", passed, summary)


def parse_step_losses(stderr: str) -> dict[int, float]:
    losses: dict[int, float] = {}
    for m in STEP_LOSS_RE.finditer(stderr):
        losses[int(m.group(1))] = float(m.group(2))
    return losses


def _run_ddp_10_vs_5plus5_resume(
    *,
    check_name: str,
    case_subdir: str,
    cifar10_bin: Path,
    infini_run_bin: Path,
    dataset_dir: Path,
    gpus: str,
    work_dir: Path,
    extra_flags: list[str] | None = None,
    probe_step5_load: bool = False,
    check_grad_scaler: bool = False,
) -> CheckResult:
    case_dir = work_dir / case_subdir
    case_dir.mkdir(parents=True, exist_ok=True)

    ckpt_cont = case_dir / "ckpt_cont_10"
    ckpt_step5 = case_dir / "ckpt_step_5"
    ckpt_resumed = case_dir / "ckpt_resumed_10"

    base_flags = [
        "--model=resnet18",
        f"--model_config={DEFAULT_CONFIG_PATH}",
        f"--dataset={dataset_dir}",
        "--device=cuda",
        *(extra_flags or []),
        "--batch_size=64",
        "--epochs=1",
        "--lr=0.1",
        "--momentum=0.9",
        "--weight_decay=5e-4",
        "--lr_decay_style=cosine",
        "--lr_decay_iters=100",
        "--augment=true",
        "--shuffle=true",
        "--seed=42",
        "--eval_every=0",
        "--log_interval=1",
    ]
    base_ddp = infini_run_cmd(infini_run_bin, cifar10_bin, 2, base_flags)

    # 1. Continuous 10-step run on 2 GPUs.
    proc_cont = run_cmd(
        base_ddp + ["--max_steps=10", f"--save={ckpt_cont}"],
        cuda_visible_devices=gpus,
        cwd=case_dir,
    )
    cont_losses = parse_step_losses(proc_cont.stderr)

    # 2. Split run: 5 steps -> save -> load -> 5 steps on 2 GPUs.
    proc_part1 = run_cmd(
        base_ddp + ["--max_steps=5", f"--save={ckpt_step5}"],
        cuda_visible_devices=gpus,
        cwd=case_dir,
    )
    part1_losses = parse_step_losses(proc_part1.stderr)

    load_ok = True
    load_summary = ""
    if probe_step5_load:
        # Probe exact loaded params + BN buffers on BOTH ranks before step 6.
        # Pass --broadcast_buffers=false so rank 1's restored BN buffers are
        # checked directly rather than overwritten from rank 0 before dumping.
        probe_x_path = case_dir / "probe_x.bin"
        probe_dump = case_dir / "probe_load_dump"
        gen = torch.Generator().manual_seed(777)
        save_state_dict_bin(
            probe_x_path, {"input": torch.randn(2, 3, 32, 32, generator=gen)}
        )
        run_cmd(
            infini_run_cmd(
                infini_run_bin,
                cifar10_bin,
                2,
                [
                    "--model=resnet18",
                    f"--model_config={DEFAULT_CONFIG_PATH}",
                    "--device=cuda",
                    f"--load={ckpt_step5}",
                    f"--align_input={probe_x_path}",
                    f"--align_dump_dir={probe_dump}",
                    "--align_eval_mode=true",
                    "--broadcast_buffers=false",
                ],
            ),
            cuda_visible_devices=gpus,
            cwd=case_dir,
        )

        saved_step5 = load_state_dict_bin(ckpt_step5 / "rank_000000" / "model.ckpt")
        loaded_r0 = load_state_dict_bin(probe_dump / "rank_0" / "state_after_step.bin")
        loaded_r1 = load_state_dict_bin(probe_dump / "rank_1" / "state_after_step.bin")
        probe_float_keys = sorted(
            k for k, v in saved_step5.items() if v.is_floating_point()
        )
        probe_int_keys = sorted(
            k for k, v in saved_step5.items() if not v.is_floating_point()
        )
        load_r0_max = compute_dict_error_stats(
            loaded_r0, saved_step5, probe_float_keys
        ).max_abs
        load_r1_max = compute_dict_error_stats(
            loaded_r1, saved_step5, probe_float_keys
        ).max_abs
        load_int_ok = all(
            loaded_r0[k].dtype == torch.int64
            and loaded_r1[k].dtype == torch.int64
            and int(loaded_r0[k].item()) == int(saved_step5[k].item())
            and int(loaded_r1[k].item()) == int(saved_step5[k].item())
            and int(saved_step5[k].item()) == 5
            for k in probe_int_keys
        )
        load_ok = (
            load_r0_max <= CKPT_LOAD_MAX_ABS_THRESH
            and load_r1_max <= CKPT_LOAD_MAX_ABS_THRESH
            and load_int_ok
        )
        load_summary = (
            f"load_vs_saved max_abs=(r0:{load_r0_max:.3e}, r1:{load_r1_max:.3e}, "
            f"int64_ok={load_int_ok}), "
        )

    # 3. Resume steps 6..10 on 2 GPUs.
    proc_part2 = run_cmd(
        base_ddp + [f"--load={ckpt_step5}", "--max_steps=10", f"--save={ckpt_resumed}"],
        cuda_visible_devices=gpus,
        cwd=case_dir,
    )
    part2_losses = parse_step_losses(proc_part2.stderr)
    resumed_losses = {**part1_losses, **part2_losses}

    if set(cont_losses.keys()) != set(range(1, 11)) or set(
        resumed_losses.keys()
    ) != set(range(1, 11)):
        return CheckResult(
            check_name,
            False,
            f"Missing step losses: cont={sorted(cont_losses.keys())}, "
            f"resumed={sorted(resumed_losses.keys())}",
        )

    max_loss_diff = max(abs(cont_losses[s] - resumed_losses[s]) for s in range(1, 11))

    final_cont = load_state_dict_bin(ckpt_cont / "rank_000000" / "model.ckpt")
    final_resumed = load_state_dict_bin(ckpt_resumed / "rank_000000" / "model.ckpt")
    float_keys = sorted(k for k, v in final_cont.items() if v.is_floating_point())
    int_keys = sorted(k for k, v in final_cont.items() if not v.is_floating_point())
    final_state_max = compute_dict_error_stats(
        final_resumed, final_cont, float_keys
    ).max_abs
    final_int_ok = all(
        int(final_resumed[k].item()) == int(final_cont[k].item()) == 10
        for k in int_keys
    )

    state_resumed = json.loads(
        (ckpt_resumed / "trainer_state.json").read_text(encoding="utf-8")
    )
    meta_ok = (
        state_resumed.get("global_step") == 10
        and state_resumed.get("consumed_train_samples") == 1280
        and state_resumed.get("ddp_size") == 2
        and bool(state_resumed.get("rng_state"))
    )

    extra_ok = True
    extra_summary = f"int64_ok={final_int_ok}, meta_ok={meta_ok}"
    if check_grad_scaler:
        state_cont = json.loads(
            (ckpt_cont / "trainer_state.json").read_text(encoding="utf-8")
        )
        state_step5 = json.loads(
            (ckpt_step5 / "trainer_state.json").read_text(encoding="utf-8")
        )
        scaler_ok = (
            state_step5.get("has_grad_scaler_state") == 1
            and state_cont.get("has_grad_scaler_state") == 1
            and state_resumed.get("has_grad_scaler_state") == 1
            and state_cont.get("grad_scaler_scale")
            == state_resumed.get("grad_scaler_scale")
            and state_cont.get("grad_scaler_growth_tracker")
            == state_resumed.get("grad_scaler_growth_tracker")
            and state_cont.get("grad_scaler_skipped_steps")
            == state_resumed.get("grad_scaler_skipped_steps")
            and state_step5.get("grad_scaler_scale") != 65536.0
        )
        extra_ok = scaler_ok
        extra_summary = (
            f"step5_scale={state_step5.get('grad_scaler_scale')}, "
            f"final_scale={state_resumed.get('grad_scaler_scale')} "
            f"(tracker={state_resumed.get('grad_scaler_growth_tracker')}, "
            f"skipped={state_resumed.get('grad_scaler_skipped_steps')}), "
            f"scaler_ok={scaler_ok}, int64_ok={final_int_ok}, meta_ok={meta_ok}"
        )

    passed = (
        load_ok
        and max_loss_diff <= RESUME_LOSS_MAX_ABS_THRESH
        and final_state_max <= RESUME_STATE_MAX_ABS_THRESH
        and final_int_ok
        and meta_ok
        and extra_ok
    )
    summary = (
        f"{load_summary}"
        f"step1..10 loss max_abs={max_loss_diff:.3e} "
        f"(step5={resumed_losses[5]:.6f}, step6={resumed_losses[6]:.6f} vs cont {cont_losses[6]:.6f}), "
        f"final_state max_abs={final_state_max:.3e}, {extra_summary}"
    )
    return CheckResult(check_name, passed, summary)


def check_ddp_checkpoint_resume(
    *,
    cifar10_bin: Path,
    infini_run_bin: Path,
    dataset_dir: Path,
    gpus: str,
    work_dir: Path,
) -> CheckResult:
    return _run_ddp_10_vs_5plus5_resume(
        check_name="ddp_checkpoint_resume/10_vs_5plus5",
        case_subdir="ckpt_resume_2gpu",
        cifar10_bin=cifar10_bin,
        infini_run_bin=infini_run_bin,
        dataset_dir=dataset_dir,
        gpus=gpus,
        work_dir=work_dir,
        probe_step5_load=True,
    )


def check_ddp_training_smoke(
    *,
    cifar10_bin: Path,
    infini_run_bin: Path,
    dataset_dir: Path,
    model_name: str,
    gpus: str,
    work_dir: Path,
) -> CheckResult:
    case_dir = work_dir / f"train_smoke_{model_name}"
    case_dir.mkdir(parents=True, exist_ok=True)

    proc = run_cmd(
        infini_run_cmd(
            infini_run_bin,
            cifar10_bin,
            2,
            [
                f"--model={model_name}",
                f"--model_config={DEFAULT_CONFIG_PATH}",
                f"--dataset={dataset_dir}",
                "--device=cuda",
                "--batch_size=64",
                "--epochs=1",
                "--lr=0.1",
                "--momentum=0.9",
                "--weight_decay=5e-4",
                "--lr_decay_style=cosine",
                "--augment=true",
                "--shuffle=true",
                "--seed=42",
                "--eval_every=1",
                "--log_interval=100",
            ],
        ),
        cuda_visible_devices=gpus,
        cwd=case_dir,
    )

    step_losses = parse_step_losses(proc.stderr)
    m = EPOCH_SUMMARY_RE.search(proc.stderr)
    if m is None or 1 not in step_losses:
        return CheckResult(
            f"ddp_train_smoke/{model_name}",
            False,
            f"Failed to parse epoch summary from stderr:\n{proc.stderr[-1500:]}",
        )

    step_count = int(m.group(3))
    avg_train_loss = float(m.group(5))
    test_loss = float(m.group(6))
    test_acc = float(m.group(7))
    eval_correct = int(m.group(8))
    eval_total = int(m.group(9))
    epoch_ms = float(m.group(10))
    throughput = float(m.group(11))
    peak_used = int(m.group(12))
    peak_res = int(m.group(13))
    step1_loss = step_losses[1]

    passed = (
        step_count == 391
        and eval_total == 10000
        and math.isfinite(avg_train_loss)
        and math.isfinite(test_loss)
        and avg_train_loss < step1_loss
        and test_acc > 15.0
    )
    summary = (
        f"steps={step_count}, step1_loss={step1_loss:.4f} -> avg_train_loss={avg_train_loss:.4f}, "
        f"test_loss={test_loss:.4f}, test_acc={test_acc:.2f}% ({eval_correct}/{eval_total}), "
        f"epoch={epoch_ms/1e3:.2f}s, {throughput:.1f} samples/s, "
        f"peak_mem={peak_used}/{peak_res} MB"
    )
    return CheckResult(f"ddp_train_smoke/{model_name}", passed, summary)


def check_ddp_amp_rank_sync(
    *,
    cifar10_bin: Path,
    infini_run_bin: Path,
    model_name: str,
    dtype: str,
    gpus: str,
    work_dir: Path,
    steps: int = 4,
    batch_size: int = 8,
    seed: int = 42,
) -> CheckResult:
    """Verifies bit-identical rank-0/rank-1 weights and losses across multi-step AMP DDP.

    For float16, runs with GradScaler enabled (default init_scale=65536) after
    FinalizeModelGrads so both ranks execute identical unscale/step decisions.
    """
    case_dir = work_dir / f"amp_ddp_{model_name}_{dtype}"
    case_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    pt_model = build_model(model_name, config_path=DEFAULT_CONFIG_PATH)
    weights_path = case_dir / "init_weights.bin"
    save_state_dict_bin(weights_path, pt_model.state_dict())

    gen = torch.Generator().manual_seed(seed + 101)
    inputs_dict: dict[str, torch.Tensor] = {}
    targets_dict: dict[str, torch.Tensor] = {}
    for s in range(steps):
        inputs_dict[f"input_{s}"] = torch.randn(batch_size, 3, 32, 32, generator=gen)
        targets_dict[f"target_{s}"] = torch.randint(
            0, 10, (batch_size,), dtype=torch.int64, generator=gen
        )
    input_path = case_dir / "inputs.bin"
    target_path = case_dir / "targets.bin"
    save_state_dict_bin(input_path, inputs_dict)
    save_state_dict_bin(target_path, targets_dict)

    dump_dir = case_dir / "dump_2gpu"
    flags = [
        f"--model={model_name}",
        f"--model_config={DEFAULT_CONFIG_PATH}",
        "--device=cuda",
        f"--dtype={dtype}",
        "--lr=0.1",
        "--momentum=0.9",
        "--weight_decay=5e-4",
        f"--init_weights={weights_path}",
        f"--align_input={input_path}",
        f"--align_target={target_path}",
        f"--align_steps={steps}",
        f"--align_dump_dir={dump_dir}",
    ]
    run_cmd(
        infini_run_cmd(infini_run_bin, cifar10_bin, 2, flags),
        cuda_visible_devices=gpus,
        cwd=case_dir,
    )

    state_r0 = load_state_dict_bin(dump_dir / "rank_0" / "state_after_step.bin")
    state_r1 = load_state_dict_bin(dump_dir / "rank_1" / "state_after_step.bin")
    losses_r0 = load_state_dict_bin(dump_dir / "rank_0" / "losses.bin")["losses"]
    losses_r1 = load_state_dict_bin(dump_dir / "rank_1" / "losses.bin")["losses"]

    float_keys = sorted(k for k, v in state_r0.items() if v.is_floating_point())
    int_keys = sorted(k for k, v in state_r0.items() if not v.is_floating_point())
    stats = compute_dict_error_stats(state_r0, state_r1, float_keys)
    all_finite = bool(
        torch.isfinite(losses_r0).all().item()
        and torch.isfinite(losses_r1).all().item()
        and all(torch.isfinite(state_r0[k]).all().item() for k in float_keys)
    )
    int_ok = all(int(state_r0[k].item()) == int(state_r1[k].item()) for k in int_keys)
    loss_diff = float((losses_r0 - losses_r1).abs().max().item())

    passed = all_finite and int_ok and stats.max_abs == 0.0 and loss_diff == 0.0
    summary = (
        f"steps={steps}, r0_vs_r1 state max_abs={stats.max_abs:.3e}, "
        f"loss_diff={loss_diff:.3e}, finite={all_finite}, int64_ok={int_ok}"
    )
    return CheckResult(f"ddp_amp_sync/{model_name}/{dtype}", passed, summary)


def check_ddp_amp_fp16_resume(
    *,
    cifar10_bin: Path,
    infini_run_bin: Path,
    dataset_dir: Path,
    gpus: str,
    work_dir: Path,
) -> CheckResult:
    """Verifies exact 2-GPU DDP FP16 + GradScaler 10-step vs 5+5 resume continuity.

    Uses --growth_interval=3 so GradScaler changes scale before step 5 and again
    after resuming, ensuring GradScaler state (scale, growth_tracker,
    skipped_steps) is checkpointed and restored identically.
    """
    return _run_ddp_10_vs_5plus5_resume(
        check_name="ddp_amp_fp16_resume/10_vs_5plus5",
        case_subdir="ckpt_resume_2gpu_fp16",
        cifar10_bin=cifar10_bin,
        infini_run_bin=infini_run_bin,
        dataset_dir=dataset_dir,
        gpus=gpus,
        work_dir=work_dir,
        extra_flags=[
            "--dtype=float16",
            "--grad_scaler=true",
            "--init_scale=65536.0",
            "--growth_interval=3",
        ],
        check_grad_scaler=True,
    )


def main() -> int:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description="Automated 2-GPU DDP acceptance suite for CIFAR-10."
    )
    parser.add_argument(
        "--cifar10-bin",
        type=Path,
        default=repo_root / "build" / "cuda" / "cifar10",
    )
    parser.add_argument(
        "--infini-run-bin",
        type=Path,
        default=repo_root / "build" / "cuda" / "infini_run",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=repo_root / "data" / "cifar10" / "cifar-10-batches-bin",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="",
        help="Comma-separated 2 GPU indices for CUDA_VISIBLE_DEVICES (auto-selected if empty)",
    )
    parser.add_argument(
        "--skip-train-smoke",
        action="store_true",
        help="Skip 1-epoch ResNet-18/MobileNetV2 training smoke tests",
    )
    parser.add_argument(
        "--check-amp",
        action="store_true",
        help="Also verify 2-GPU DDP BF16 & FP16 (GradScaler) bit-identical rank sync",
    )
    parser.add_argument(
        "--keep-tmp",
        action="store_true",
        help="Keep temporary workspace directory for inspection",
    )
    args = parser.parse_args()

    args.cifar10_bin = args.cifar10_bin.resolve()
    args.infini_run_bin = args.infini_run_bin.resolve()
    args.dataset = args.dataset.resolve()

    if not args.cifar10_bin.exists():
        raise FileNotFoundError(f"Missing cifar10 binary: {args.cifar10_bin}")
    if not args.infini_run_bin.exists():
        raise FileNotFoundError(f"Missing infini_run binary: {args.infini_run_bin}")
    if not args.dataset.exists():
        raise FileNotFoundError(f"Missing CIFAR-10 dataset directory: {args.dataset}")

    gpus = args.gpus if args.gpus else pick_free_gpus(2, strict=True)
    if len([g for g in gpus.split(",") if g.strip()]) != 2:
        raise ValueError(f"--gpus must specify exactly 2 GPU indices, got '{gpus}'")

    print("=== InfiniTrain CIFAR-10 2-GPU DDP Acceptance Suite ===")
    print(f"CUDA_VISIBLE_DEVICES={gpus}")
    print(f"cifar10:    {args.cifar10_bin}")
    print(f"infini_run: {args.infini_run_bin}")
    print(f"dataset:    {args.dataset}")
    print()

    work_dir = Path(tempfile.mkdtemp(prefix="infinitrain_ddp_verify_"))
    results: list[CheckResult] = []
    try:
        # 1. Same-input gradient equivalence (ResNet-18 & MobileNetV2 via infini_run,
        #    plus ResNet-18 via --nthread_per_process=2).
        for model_name in ("resnet18", "mobilenet_v2"):
            res = check_same_input_grad_equivalence(
                cifar10_bin=args.cifar10_bin,
                infini_run_bin=args.infini_run_bin,
                model_name=model_name,
                gpus=gpus,
                work_dir=work_dir,
                threaded=False,
            )
            results.append(res)
            print(f"[{'PASS' if res.passed else 'FAIL'}] {res.name}: {res.summary}")

        res_threaded = check_same_input_grad_equivalence(
            cifar10_bin=args.cifar10_bin,
            infini_run_bin=args.infini_run_bin,
            model_name="resnet18",
            gpus=gpus,
            work_dir=work_dir,
            threaded=True,
        )
        results.append(res_threaded)
        print(
            f"[{'PASS' if res_threaded.passed else 'FAIL'}] "
            f"{res_threaded.name}: {res_threaded.summary}"
        )

        # 1b. Disjoint-shard gradient equivalence (proves cross-rank allreduce
        #     actually averages distinct rank-0 x[0:4] & rank-1 x[4:8] grads).
        for model_name in ("resnet18", "mobilenet_v2"):
            res_disjoint = check_disjoint_shard_grad_equivalence(
                cifar10_bin=args.cifar10_bin,
                infini_run_bin=args.infini_run_bin,
                model_name=model_name,
                gpus=gpus,
                work_dir=work_dir,
            )
            results.append(res_disjoint)
            print(
                f"[{'PASS' if res_disjoint.passed else 'FAIL'}] "
                f"{res_disjoint.name}: {res_disjoint.summary}"
            )

        # 2. Disjoint full-coverage data sharding (50,000 samples, no drop_last).
        res_shard = check_data_sharding(
            cifar10_bin=args.cifar10_bin,
            infini_run_bin=args.infini_run_bin,
            dataset_dir=args.dataset,
            gpus=gpus,
            work_dir=work_dir,
        )
        results.append(res_shard)
        print(
            f"[{'PASS' if res_shard.passed else 'FAIL'}] "
            f"{res_shard.name}: {res_shard.summary}"
        )

        # 3. 2-GPU DDP checkpoint save/load & resume continuity.
        res_ckpt = check_ddp_checkpoint_resume(
            cifar10_bin=args.cifar10_bin,
            infini_run_bin=args.infini_run_bin,
            dataset_dir=args.dataset,
            gpus=gpus,
            work_dir=work_dir,
        )
        results.append(res_ckpt)
        print(
            f"[{'PASS' if res_ckpt.passed else 'FAIL'}] "
            f"{res_ckpt.name}: {res_ckpt.summary}"
        )

        # 4. 2-GPU DDP full-epoch training smoke & loss convergence.
        if not args.skip_train_smoke:
            for model_name in ("resnet18", "mobilenet_v2"):
                res_smoke = check_ddp_training_smoke(
                    cifar10_bin=args.cifar10_bin,
                    infini_run_bin=args.infini_run_bin,
                    dataset_dir=args.dataset,
                    model_name=model_name,
                    gpus=gpus,
                    work_dir=work_dir,
                )
                results.append(res_smoke)
                print(
                    f"[{'PASS' if res_smoke.passed else 'FAIL'}] "
                    f"{res_smoke.name}: {res_smoke.summary}"
                )

        # 5. Optional 2-GPU DDP AMP (BF16 & FP16 with GradScaler) sync checks.
        if args.check_amp:
            for model_name in ("resnet18", "mobilenet_v2"):
                for dtype in ("bfloat16", "float16"):
                    res_amp = check_ddp_amp_rank_sync(
                        cifar10_bin=args.cifar10_bin,
                        infini_run_bin=args.infini_run_bin,
                        model_name=model_name,
                        dtype=dtype,
                        gpus=gpus,
                        work_dir=work_dir,
                    )
                    results.append(res_amp)
                    print(
                        f"[{'PASS' if res_amp.passed else 'FAIL'}] "
                        f"{res_amp.name}: {res_amp.summary}"
                    )
            res_fp16_resume = check_ddp_amp_fp16_resume(
                cifar10_bin=args.cifar10_bin,
                infini_run_bin=args.infini_run_bin,
                dataset_dir=args.dataset,
                gpus=gpus,
                work_dir=work_dir,
            )
            results.append(res_fp16_resume)
            print(
                f"[{'PASS' if res_fp16_resume.passed else 'FAIL'}] "
                f"{res_fp16_resume.name}: {res_fp16_resume.summary}"
            )
    finally:
        if not args.keep_tmp:
            shutil.rmtree(work_dir, ignore_errors=True)
        else:
            print(f"\nKept temporary workspace: {work_dir}")

    num_passed = sum(1 for r in results if r.passed)
    print(f"\n=== Summary: {num_passed}/{len(results)} checks PASSED ===")
    return 0 if num_passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
