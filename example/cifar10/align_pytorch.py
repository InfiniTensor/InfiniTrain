#!/usr/bin/env python3
"""Official PyTorch <-> InfiniTrain numerical alignment, matrix verification,
checkpoint resume continuity, DDP validation, and PyTorch reference benchmark.
Reads shared architecture config from `example/cifar10/model_config.json`.
"""

import argparse
import json
import os
import platform
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models

MAGIC = b"ITWT"
VERSION = 1

DTYPE_TO_CODE = {
    torch.float32: 0,
    torch.float64: 1,
    torch.bfloat16: 2,
    torch.float16: 3,
    torch.int64: 4,
    torch.uint8: 5,
    torch.int32: 6,
}
CODE_TO_DTYPE = {v: k for k, v in DTYPE_TO_CODE.items()}

CONFIG_PATH = Path(__file__).resolve().parent / "model_config.json"


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_itwt(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    keys = sorted(tensors.keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", VERSION, len(keys)))
        for k in keys:
            t = tensors[k].detach().cpu().contiguous()
            if t.dtype not in DTYPE_TO_CODE:
                t = t.to(torch.float32)
            code = DTYPE_TO_CODE[t.dtype]
            dims = list(t.shape)
            if t.dtype in (torch.bfloat16, torch.float16):
                raw = t.view(torch.uint16).numpy().tobytes()
            else:
                raw = t.numpy().tobytes()
            kb = k.encode("utf-8")
            f.write(struct.pack("<I", len(kb)))
            f.write(kb)
            f.write(struct.pack("<II", code, len(dims)))
            if dims:
                f.write(struct.pack(f"<{len(dims)}q", *dims))
            f.write(struct.pack("<Q", len(raw)))
            f.write(raw)


def load_itwt(path: Path) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != MAGIC:
            raise ValueError(f"Invalid ITWT magic {magic!r} in {path}")
        ver, count = struct.unpack("<II", f.read(8))
        if ver != VERSION:
            raise ValueError(f"Unsupported ITWT version {ver} in {path}")
        for _ in range(count):
            (name_len,) = struct.unpack("<I", f.read(4))
            key = f.read(name_len).decode("utf-8")
            code, ndim = struct.unpack("<II", f.read(8))
            dims = (
                list(struct.unpack(f"<{ndim}q", f.read(8 * ndim))) if ndim > 0 else []
            )
            (num_bytes,) = struct.unpack("<Q", f.read(8))
            raw = f.read(num_bytes)
            dtype = CODE_TO_DTYPE[code]
            if dtype in (torch.bfloat16, torch.float16):
                arr = np.frombuffer(raw, dtype=np.uint16).copy()
                t = torch.from_numpy(arr).view(dtype).reshape(dims)
            elif dtype == torch.float32:
                t = torch.from_numpy(
                    np.frombuffer(raw, dtype=np.float32).copy()
                ).reshape(dims)
            elif dtype == torch.float64:
                t = torch.from_numpy(
                    np.frombuffer(raw, dtype=np.float64).copy()
                ).reshape(dims)
            elif dtype == torch.int64:
                t = torch.from_numpy(np.frombuffer(raw, dtype=np.int64).copy()).reshape(
                    dims
                )
            elif dtype == torch.uint8:
                t = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()).reshape(
                    dims
                )
            elif dtype == torch.int32:
                t = torch.from_numpy(np.frombuffer(raw, dtype=np.int32).copy()).reshape(
                    dims
                )
            else:
                raise ValueError(f"Unsupported dtype code {code}")
            result[key] = t
    return result


def build_model(arch: str, stem: str, cfg: dict, dropout: float = 0.0) -> nn.Module:
    num_classes = int(cfg["dataset"]["num_classes"])
    if arch == "resnet18":
        m = models.resnet18(weights=None, num_classes=num_classes)
        sc = cfg["resnet18"]["stems"][stem]
        if sc["conv1_kernel"] != 7 or sc["conv1_stride"] != 2:
            m.conv1 = nn.Conv2d(
                3,
                64,
                kernel_size=int(sc["conv1_kernel"]),
                stride=int(sc["conv1_stride"]),
                padding=int(sc["conv1_padding"]),
                bias=False,
            )
        if not sc["use_maxpool"]:
            m.maxpool = nn.Identity()
        return m
    if arch == "mobilenet_v2":
        sc = cfg["mobilenet_v2"]["stems"][stem]
        setting = [list(x) for x in sc["inverted_residual_setting"]]
        m = models.mobilenet_v2(
            weights=None,
            num_classes=num_classes,
            width_mult=float(cfg["mobilenet_v2"]["width_mult"]),
            inverted_residual_setting=setting,
            dropout=dropout,
        )
        first_s = int(sc["first_conv_stride"])
        m.features[0][0].stride = (first_s, first_s)
        return m
    raise ValueError(f"Unsupported arch: {arch}")


def load_cifar_batches(
    data_dir: Path,
    batch_size: int,
    num_steps: int,
    image_size: int,
    normalize: bool,
    cfg: dict,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    rec_bytes = 3073
    total = batch_size * num_steps
    with open(data_dir / "data_batch_1.bin", "rb") as f:
        buf = f.read(total * rec_bytes)
    if len(buf) < total * rec_bytes:
        raise RuntimeError(f"Insufficient CIFAR-10 data in {data_dir}")
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(total, rec_bytes)
    labels = torch.from_numpy(arr[:, 0].astype(np.int64).copy())
    imgs = arr[:, 1:].reshape(total, 3, 32, 32).astype(np.float32) / 255.0
    if normalize:
        mean = np.array(cfg["dataset"]["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
        std = np.array(cfg["dataset"]["std"], dtype=np.float32).reshape(1, 3, 1, 1)
        imgs = (imgs - mean) / std
    imgs_t = torch.from_numpy(imgs.copy())
    if image_size != 32:
        imgs_t = nn.functional.interpolate(
            imgs_t, size=(image_size, image_size), mode="bilinear", align_corners=False
        )
    batches = []
    for s in range(num_steps):
        lo = s * batch_size
        hi = (s + 1) * batch_size
        batches.append((imgs_t[lo:hi].contiguous(), labels[lo:hi].contiguous()))
    return batches


def compute_error_stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    diff = (af - bf).abs()
    l2_err = float(torch.linalg.vector_norm(af - bf).item())
    l2_ref = float(torch.linalg.vector_norm(bf).item())
    rel_l2 = l2_err / (l2_ref + 1e-12)
    if diff.numel() == 0:
        return {
            "max_abs": 0.0,
            "mean_abs": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "rel_l2": 0.0,
        }
    arr = diff.numpy()
    return {
        "max_abs": float(arr.max()),
        "mean_abs": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "rel_l2": rel_l2,
    }


def aggregate_map_stats(
    ref_map: dict[str, torch.Tensor],
    cpp_map: dict[str, torch.Tensor],
    keys: list[str],
) -> tuple[dict, str, list[str]]:
    missing = []
    worst_key = ""
    worst_abs = -1.0
    worst_rel_l2 = -1.0
    worst_rel_l2_nonzero = -1.0
    worst_rel_key_nonzero = ""
    all_diffs = []
    sq_err_sum = 0.0
    sq_ref_sum = 0.0

    for k in keys:
        if k not in cpp_map:
            missing.append(k)
            continue
        r = ref_map[k]
        c = cpp_map[k]
        if list(r.shape) != list(c.shape):
            if r.numel() == 1 and c.numel() == 1:
                c = c.reshape(r.shape)
            else:
                raise ValueError(
                    f"Shape mismatch for {k}: ref={list(r.shape)} cpp={list(c.shape)}"
                )
        if r.dtype in (torch.int64, torch.int32, torch.uint8):
            diff_int = int((r.to(torch.int64) - c.to(torch.int64)).abs().max().item())
            if diff_int > worst_abs:
                worst_abs = float(diff_int)
                worst_key = k
            continue
        st = compute_error_stats(c, r)
        if st["max_abs"] > worst_abs:
            worst_abs = st["max_abs"]
            worst_key = k
        if st["rel_l2"] > worst_rel_l2:
            worst_rel_l2 = st["rel_l2"]
        ref_norm = float(r.float().norm().item())
        if ref_norm >= 1e-4 and st["rel_l2"] > worst_rel_l2_nonzero:
            worst_rel_l2_nonzero = st["rel_l2"]
            worst_rel_key_nonzero = k
        d = (c.float() - r.float()).abs().reshape(-1)
        all_diffs.append(d)
        sq_err_sum += float(((c.float() - r.float()) ** 2).sum().item())
        sq_ref_sum += float((r.float() ** 2).sum().item())

    if all_diffs:
        cat = torch.cat(all_diffs).numpy()
        summary = {
            "count": len(keys),
            "max_abs": float(cat.max()),
            "mean_abs": float(cat.mean()),
            "p50": float(np.percentile(cat, 50)),
            "p95": float(np.percentile(cat, 95)),
            "p99": float(np.percentile(cat, 99)),
            "max_tensor_rel_l2": max(0.0, worst_rel_l2),
            "max_tensor_rel_l2_nonzero": max(0.0, worst_rel_l2_nonzero),
            "worst_rel_key_nonzero": worst_rel_key_nonzero,
            "global_rel_l2": float(np.sqrt(sq_err_sum) / (np.sqrt(sq_ref_sum) + 1e-12)),
        }
    else:
        summary = {
            "count": len(keys),
            "max_abs": max(0.0, worst_abs),
            "mean_abs": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max_tensor_rel_l2": 0.0,
            "max_tensor_rel_l2_nonzero": 0.0,
            "worst_rel_key_nonzero": "",
            "global_rel_l2": 0.0,
        }
    return summary, worst_key, missing


def cmd_prepare(args: argparse.Namespace) -> None:
    # Enforce strict IEEE FP32 (disable TF32) during numerical alignment so
    # PyTorch CUDA reference matches true FP32 instead of 19-bit TF32.
    if args.dtype == "float32" and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    cfg = load_config()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(args.arch, args.stem, cfg, dropout=args.dropout).to(device)
    if args.eval_mode:
        model.eval()
    else:
        model.train()

    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    save_itwt(out_dir / "init_pytorch.bin", init_sd)

    batches = load_cifar_batches(
        Path(args.data_dir),
        args.batch_size,
        args.num_steps,
        args.image_size,
        args.normalize,
        cfg,
    )
    batch_map = {}
    for idx, (bx, by) in enumerate(batches):
        batch_map[f"batch_x_{idx}"] = bx
        batch_map[f"batch_y_{idx}"] = by
    batch_map["batch_x"] = batches[0][0]
    batch_map["batch_y"] = batches[0][1]
    save_itwt(out_dir / "batches.bin", batch_map)

    opt = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    step_losses = []
    step0_grads = {}
    step0_updated = {}
    step0_extra = {}

    for step_idx, (bx, by) in enumerate(batches):
        x = bx.to(device)
        y = by.to(device)
        opt.zero_grad()

        if args.dtype == "bfloat16":
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                logits = model(x)
                loss = criterion(logits.float(), y)
        else:
            logits = model(x)
            loss = criterion(logits, y)

        step_losses.append(float(loss.item()))

        if not args.eval_mode:
            loss.backward()
            if step_idx == 0:
                for name, p in model.named_parameters():
                    if p.grad is not None:
                        step0_grads[name] = p.grad.detach().cpu().clone()
            opt.step()

        if step_idx == 0:
            step0_updated = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            step0_extra = {
                "batch_x": bx,
                "batch_y": by,
                "logits": logits.detach().float().cpu(),
                "loss": loss.detach().float().cpu().reshape(1),
            }

    save_itwt(out_dir / "ref_grads.bin", step0_grads)
    save_itwt(out_dir / "ref_updated.bin", step0_updated)
    save_itwt(out_dir / "ref_extra.bin", step0_extra)
    with open(out_dir / "ref_step_losses.txt", "w", encoding="utf-8") as f:
        for i, lv in enumerate(step_losses):
            f.write(f"{i} {lv:.9f}\n")
    print(
        f"[prepare] {args.arch} {args.device} {args.dtype} bs={args.batch_size} res={args.image_size} steps={args.num_steps} step0_loss={step_losses[0]:.6f}"
    )


def evaluate_alignment(
    ref_dir: Path,
    cpp_dir: Path,
    device_name: str,
    dtype: str,
    eval_mode: bool = False,
) -> tuple[bool, dict]:
    ref_extra = load_itwt(ref_dir / "ref_extra.bin")
    cpp_extra = load_itwt(cpp_dir / "extra.bin")
    ref_grads = load_itwt(ref_dir / "ref_grads.bin")
    cpp_grads = load_itwt(cpp_dir / "grads.bin")
    ref_updated = load_itwt(ref_dir / "ref_updated.bin")
    cpp_updated = load_itwt(cpp_dir / "updated_state.bin")

    report = {}
    ok = True

    # 1. Forward logits
    logits_st = compute_error_stats(cpp_extra["logits"], ref_extra["logits"])
    report["logits"] = logits_st
    if dtype == "float32":
        if device_name == "cpu":
            logits_ok = logits_st["max_abs"] <= 1e-4
        else:
            logits_ok = logits_st["max_abs"] <= 1e-3 and logits_st["rel_l2"] <= 1e-4
    else:
        logits_ok = logits_st["max_abs"] <= 5e-2 and logits_st["rel_l2"] <= 5e-2
    ok &= logits_ok

    # 2. Loss
    loss_st = compute_error_stats(cpp_extra["loss"], ref_extra["loss"])
    report["loss"] = loss_st
    loss_tol = 1e-5 if dtype == "float32" else 2e-2
    loss_ok = loss_st["max_abs"] <= loss_tol
    ok &= loss_ok

    # 3. BN running stats
    bn_keys = [
        k
        for k in ref_updated.keys()
        if "running_mean" in k or "running_var" in k or "num_batches_tracked" in k
    ]
    bn_st, bn_worst, bn_missing = aggregate_map_stats(ref_updated, cpp_updated, bn_keys)
    report["bn_running_stats"] = {**bn_st, "worst_key": bn_worst, "missing": bn_missing}
    bn_tol = 1e-5 if dtype == "float32" else 2e-2
    bn_ok = (len(bn_missing) == 0) and (bn_st["max_abs"] <= bn_tol)
    ok &= bn_ok

    if not eval_mode:
        # 4. Grads
        grad_keys = sorted(ref_grads.keys())
        grad_st, grad_worst, grad_missing = aggregate_map_stats(
            ref_grads, cpp_grads, grad_keys
        )
        report["param_grads"] = {
            **grad_st,
            "worst_key": grad_worst,
            "missing": grad_missing,
        }
        if dtype == "float32":
            grad_tol = 1e-4 if device_name == "cpu" else 1e-3
        else:
            grad_tol = 5e-2
        grad_ok = (len(grad_missing) == 0) and (grad_st["global_rel_l2"] <= grad_tol)
        ok &= grad_ok

        # 5. Updated weights after 1 SGD step
        param_keys = [k for k in sorted(ref_updated.keys()) if k not in bn_keys]
        param_st, param_worst, param_missing = aggregate_map_stats(
            ref_updated, cpp_updated, param_keys
        )
        report["updated_params"] = {
            **param_st,
            "worst_key": param_worst,
            "missing": param_missing,
        }
        param_tol = 1e-5 if dtype == "float32" else 2e-2
        param_ok = (len(param_missing) == 0) and (param_st["max_abs"] <= param_tol)
        ok &= param_ok

        # 6. Multi-step loss trend
        ref_losses_path = ref_dir / "ref_step_losses.txt"
        cpp_losses_path = cpp_dir / "step_losses.txt"
        if ref_losses_path.is_file() and cpp_losses_path.is_file():
            r_vals = [
                float(line.split()[1])
                for line in ref_losses_path.read_text().splitlines()
                if line.strip()
            ]
            c_vals = [
                float(line.split()[1])
                for line in cpp_losses_path.read_text().splitlines()
                if line.strip()
            ]
            n = min(len(r_vals), len(c_vals))
            rel_diffs = [
                abs(c_vals[i] - r_vals[i]) / (abs(r_vals[i]) + 1e-12) for i in range(n)
            ]
            max_step_rel = max(rel_diffs) if rel_diffs else 0.0
            report["multi_step_loss"] = {
                "steps": n,
                "ref_losses": r_vals[:n],
                "cpp_losses": c_vals[:n],
                "max_rel_diff": max_step_rel,
            }
            step_tol = 1e-2 if dtype == "float32" else 5e-2
            ok &= max_step_rel <= step_tol

    report["passed"] = bool(ok)
    return ok, report


def cmd_compare(args: argparse.Namespace) -> None:
    ok, rep = evaluate_alignment(
        Path(args.ref_dir),
        Path(args.cpp_dir),
        args.device,
        args.dtype,
        args.eval_mode,
    )
    print(json.dumps(rep, indent=2))
    if not ok:
        sys.exit(1)


def run_cmd(cmd: list[str]) -> None:
    print("[exec]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def cmd_verify_matrix(args: argparse.Namespace) -> None:
    build_dir = Path(args.build_dir)
    data_dir = Path(args.data_dir)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    script = str(Path(__file__).resolve())

    devices = args.devices.split(",")
    cases = [
        # (arch, stem, bs, res, steps, eval_mode, dtype)
        ("resnet18", "cifar", 1, 32, 1, False, "float32"),
        ("resnet18", "cifar", 8, 32, 5, False, "float32"),
        ("resnet18", "cifar", 8, 64, 1, False, "float32"),
        ("resnet18", "cifar", 8, 32, 1, True, "float32"),
        ("mobilenet_v2", "cifar", 1, 32, 1, False, "float32"),
        ("mobilenet_v2", "cifar", 8, 32, 5, False, "float32"),
        ("mobilenet_v2", "cifar", 8, 64, 1, False, "float32"),
        ("mobilenet_v2", "cifar", 8, 32, 1, True, "float32"),
    ]
    if "cuda" in devices:
        cases.extend(
            [
                ("resnet18", "cifar", 128, 32, 1, False, "float32"),
                ("mobilenet_v2", "cifar", 128, 32, 1, False, "float32"),
                ("resnet18", "cifar", 8, 32, 1, False, "bfloat16"),
                ("mobilenet_v2", "cifar", 8, 32, 1, False, "bfloat16"),
            ]
        )

    summary = {}
    all_passed = True

    for dev in devices:
        for arch, stem, bs, res, steps, eval_mode, dtype in cases:
            if dev == "cpu" and (bs >= 128 or dtype == "bfloat16"):
                continue
            tag = f"{arch}_{dev}_{dtype}_bs{bs}_r{res}_{'eval' if eval_mode else f'train{steps}'}"
            cdir = out_root / tag
            rdir = cdir / "ref"
            pdir = cdir / "cpp"
            rdir.mkdir(parents=True, exist_ok=True)
            pdir.mkdir(parents=True, exist_ok=True)

            prep_cmd = [
                py,
                script,
                "prepare",
                "--arch",
                arch,
                "--stem",
                stem,
                "--data_dir",
                str(data_dir),
                "--out_dir",
                str(rdir),
                "--device",
                dev,
                "--dtype",
                dtype,
                "--batch_size",
                str(bs),
                "--image_size",
                str(res),
                "--num_steps",
                str(steps),
                "--lr",
                "0.01",
                "--momentum",
                "0.9",
                "--weight_decay",
                "5e-4",
                "--dropout",
                "0.0",
            ]
            if eval_mode:
                prep_cmd.append("--eval_mode")
            run_cmd(prep_cmd)

            exe = str(build_dir / arch)
            cpp_cmd = [
                exe,
                f"--load_batch={rdir / 'batches.bin'}",
                f"--device={dev}",
                f"--dtype={dtype}",
                f"--stem={stem}",
                f"--image_size={res}",
                f"--batch_size={bs}",
                f"--num_iteration={steps}",
                "--lr=0.01",
                "--lr_decay_style=constant",
                "--momentum=0.9",
                "--weight_decay=5e-4",
                "--dropout=0.0",
                f"--load_weights={rdir / 'init_pytorch.bin'}",
                f"--save_step_dir={pdir}",
                "--log_interval=1",
            ]
            if eval_mode:
                cpp_cmd.append("--eval_mode_step=true")
            run_cmd(cpp_cmd)

            ok, rep = evaluate_alignment(rdir, pdir, dev, dtype, eval_mode)
            summary[tag] = rep
            all_passed &= ok
            print(f"[matrix] {tag}: {'PASS' if ok else 'FAIL'}", flush=True)

    # Checkpoint resume continuity verification on primary device
    ckpt_dev = "cuda" if "cuda" in devices else "cpu"
    ckpt_root = out_root / f"ckpt_resume_{ckpt_dev}"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    exe_r18 = str(build_dir / "resnet18")
    run_cmd(
        [
            exe_r18,
            f"--data_dir={data_dir}",
            f"--device={ckpt_dev}",
            "--dtype=float32",
            "--stem=cifar",
            "--batch_size=16",
            "--num_iteration=6",
            "--lr=0.05",
            "--lr_decay_style=cosine",
            "--lr_decay_iters=6",
            "--momentum=0.9",
            "--weight_decay=5e-4",
            "--seed=123",
            f"--save_step_dir={ckpt_root / 'full_run'}",
            f"--save_weights={ckpt_root / 'full_final.bin'}",
            "--log_interval=1",
        ]
    )
    run_cmd(
        [
            exe_r18,
            f"--data_dir={data_dir}",
            f"--device={ckpt_dev}",
            "--dtype=float32",
            "--stem=cifar",
            "--batch_size=16",
            "--num_iteration=3",
            "--lr=0.05",
            "--lr_decay_style=cosine",
            "--lr_decay_iters=6",
            "--momentum=0.9",
            "--weight_decay=5e-4",
            "--seed=123",
            f"--save_step_dir={ckpt_root / 'part1'}",
            f"--save_checkpoint={ckpt_root / 'ckpt_step3'}",
            "--log_interval=1",
        ]
    )
    run_cmd(
        [
            exe_r18,
            f"--data_dir={data_dir}",
            f"--device={ckpt_dev}",
            "--dtype=float32",
            "--stem=cifar",
            "--batch_size=16",
            "--num_iteration=6",
            "--lr=0.05",
            "--lr_decay_style=cosine",
            "--lr_decay_iters=6",
            "--momentum=0.9",
            "--weight_decay=5e-4",
            "--seed=123",
            f"--resume_checkpoint={ckpt_root / 'ckpt_step3'}",
            f"--save_step_dir={ckpt_root / 'part2'}",
            f"--save_weights={ckpt_root / 'resumed_final.bin'}",
            "--log_interval=1",
        ]
    )
    full_w = load_itwt(ckpt_root / "full_final.bin")
    res_w = load_itwt(ckpt_root / "resumed_final.bin")
    ckpt_st, ckpt_worst, ckpt_missing = aggregate_map_stats(
        full_w, res_w, sorted(full_w.keys())
    )
    ckpt_ok = (len(ckpt_missing) == 0) and (ckpt_st["max_abs"] <= 1e-5)
    summary["checkpoint_resume_continuity"] = {
        **ckpt_st,
        "worst_key": ckpt_worst,
        "passed": ckpt_ok,
    }
    all_passed &= ckpt_ok
    print(
        f"[matrix] checkpoint_resume_continuity: {'PASS' if ckpt_ok else 'FAIL'} max_abs={ckpt_st['max_abs']:.3e}"
    )

    (out_root / "matrix_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    if not all_passed:
        print("[matrix] ONE OR MORE CHECKS FAILED")
        sys.exit(1)
    print("[matrix] ALL OFFICIAL MATRIX CHECKS PASSED")


def cmd_benchmark_pytorch(args: argparse.Namespace) -> None:
    cfg = load_config()
    device = torch.device(args.device)
    bs_list = [int(x) for x in args.batch_sizes.split(",")]
    results = {
        "system": {
            "device": args.device,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "N/A",
            "cpu": platform.processor() or platform.machine(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cudnn_version": (
                torch.backends.cudnn.version() if device.type == "cuda" else None
            ),
            "torch_num_threads": torch.get_num_threads(),
            "warmup_steps": args.warmup,
            "measure_steps": args.steps,
            "dtype": args.dtype,
            "image_size": args.image_size,
        },
        "benchmarks": [],
    }
    criterion = nn.CrossEntropyLoss()

    for arch in args.archs.split(","):
        for bs in bs_list:
            model = build_model(
                arch, args.stem, cfg, dropout=0.2 if arch == "mobilenet_v2" else 0.0
            ).to(device)
            model.train()
            opt = torch.optim.SGD(
                model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4
            )
            x = torch.randn(bs, 3, args.image_size, args.image_size, device=device)
            y = torch.randint(0, 10, (bs,), device=device)

            def one_step():
                opt.zero_grad(set_to_none=True)
                if args.dtype == "bfloat16":
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        out = model(x)
                        loss = criterion(out.float(), y)
                else:
                    out = model(x)
                    loss = criterion(out, y)
                loss.backward()
                opt.step()

            for _ in range(args.warmup):
                one_step()
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

            t0 = time.perf_counter()
            for _ in range(args.steps):
                one_step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            step_ms = (elapsed / args.steps) * 1000.0
            img_s = (bs * args.steps) / elapsed
            peak_mb = (
                torch.cuda.max_memory_allocated() / (1024 * 1024)
                if device.type == "cuda"
                else 0.0
            )
            entry = {
                "arch": arch,
                "batch_size": bs,
                "step_ms": round(step_ms, 3),
                "throughput_img_s": round(img_s, 1),
                "peak_vram_mb": round(peak_mb, 1),
            }
            results["benchmarks"].append(entry)
            print(
                f"[pytorch-bench] {arch} bs={bs} {args.dtype}: {step_ms:.2f} ms/step | {img_s:.1f} img/s | peak={peak_mb:.1f} MB"
            )

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="InfiniTrain CIFAR-10 PyTorch Alignment & Benchmark Tool"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--arch", choices=["resnet18", "mobilenet_v2"], required=True)
    p_prep.add_argument("--stem", choices=["cifar", "imagenet"], default="cifar")
    p_prep.add_argument("--data_dir", required=True)
    p_prep.add_argument("--out_dir", required=True)
    p_prep.add_argument("--device", default="cuda")
    p_prep.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    p_prep.add_argument("--batch_size", type=int, default=8)
    p_prep.add_argument("--image_size", type=int, default=32)
    p_prep.add_argument("--num_steps", type=int, default=1)
    p_prep.add_argument("--lr", type=float, default=0.01)
    p_prep.add_argument("--momentum", type=float, default=0.9)
    p_prep.add_argument("--weight_decay", type=float, default=5e-4)
    p_prep.add_argument("--dropout", type=float, default=0.0)
    p_prep.add_argument("--normalize", action="store_true")
    p_prep.add_argument("--eval_mode", action="store_true")
    p_prep.add_argument("--seed", type=int, default=42)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--ref_dir", required=True)
    p_cmp.add_argument("--cpp_dir", required=True)
    p_cmp.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p_cmp.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    p_cmp.add_argument("--eval_mode", action="store_true")

    p_mat = sub.add_parser("verify_matrix")
    p_mat.add_argument("--build_dir", required=True)
    p_mat.add_argument("--data_dir", required=True)
    p_mat.add_argument("--out_dir", required=True)
    p_mat.add_argument("--devices", default="cpu,cuda")

    p_bench = sub.add_parser("benchmark_pytorch")
    p_bench.add_argument("--archs", default="resnet18,mobilenet_v2")
    p_bench.add_argument("--stem", choices=["cifar", "imagenet"], default="cifar")
    p_bench.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p_bench.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    p_bench.add_argument("--image_size", type=int, default=32)
    p_bench.add_argument("--batch_sizes", default="32,64,128,256")
    p_bench.add_argument("--warmup", type=int, default=10)
    p_bench.add_argument("--steps", type=int, default=50)
    p_bench.add_argument("--out_json", default="")

    args = parser.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "compare":
        cmd_compare(args)
    elif args.cmd == "verify_matrix":
        cmd_verify_matrix(args)
    elif args.cmd == "benchmark_pytorch":
        cmd_benchmark_pytorch(args)


if __name__ == "__main__":
    main()
