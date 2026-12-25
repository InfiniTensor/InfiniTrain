"""Compare deterministic CIFAR-10 training with cold starts at steps 2, 4 and 8."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import shutil

REQUIRED_FILES = {
    "metadata.json",
    "trainer_state.json",
    "lr_scheduler.ckpt",
    "rng_state_rank_000000.ckpt",
    "rank_000000/model.ckpt",
    "rank_000000/optimizer.ckpt",
}


_GLOG_HEADER_SPLIT_RE = re.compile(
    r"(?=[IWEF](?:\d{4}|\d{8})\s+\d{2}:\d{2}:\d{2}\.\d+\s+\d+\s+\S+:\d+\]\s)"
)
_CKPT_LOAD_INFO_FULL_RE = re.compile(
    r"\[CKPT\] (?:Loaded metadata\.json: \d+ tensor shards"
    r"|Aggregated \d+ tensor shards from rank manifests)[ \t]*"
)


def has_checkpoint_save_log(lines):
    """Return True for any checkpoint write line, ignoring exact load INFO lines."""
    for line in lines:
        for record in _GLOG_HEADER_SPLIT_RE.split(line):
            idx = record.find("[CKPT]")
            while idx != -1:
                next_idx = record.find("[CKPT]", idx + 6)
                chunk = record[idx:] if next_idx == -1 else record[idx:next_idx]
                if not _CKPT_LOAD_INFO_FULL_RE.fullmatch(chunk):
                    return True
                idx = next_idx
    return False


def parse_training(lines, resume=0):
    """Compare the resumed suffix using logged precision, excluding timing."""
    records = {"STEP": [], "EPOCH": []}
    for line in lines:
        for kind, rows in records.items():
            prefix = f"[{kind}] "
            if prefix not in line:
                continue
            fields = dict(
                token.split("=", 1)
                for token in line.split(prefix, 1)[1].split()
                if "=" in token
            )
            keys = ["lr", "train_loss"]
            if kind == "EPOCH":
                keys += ["test_loss", "test_accuracy"]
            values = {k: float(fields[k]) for k in keys}
            if not all(math.isfinite(v) for v in values.values()):
                raise ValueError(f"Nonfinite {kind} metric: {line}")
            step = int(fields["step"])
            epoch = (step + 3) // 4
            expected = str(epoch) if kind == "STEP" else f"{epoch}/2"
            if fields["epoch"] != expected:
                raise ValueError(f"Invalid epoch: {line}")
            if kind == "EPOCH":
                # A resumed partial epoch averages only its remaining batches.
                del values["train_loss"]
            rows.append({"step": step, **values})
    for kind, stride in (("STEP", 1), ("EPOCH", 4)):
        actual = [row["step"] for row in records[kind]]
        expected = [i for i in range(stride, 9, stride) if i > resume]
        if actual != expected:
            raise ValueError(f"{kind} steps {actual} != {expected}")
    return records


def checkpoint_hashes(target, world=1):
    files = {
        p.relative_to(target).as_posix(): p
        for p in target.rglob("*")
        if p.is_file() and p.stat().st_size > 0
    }
    required = REQUIRED_FILES | {
        f"rng_state_rank_{rank:06d}.ckpt" for rank in range(world)
    }
    missing = required.difference(files)
    if missing:
        raise ValueError(f"Missing or empty checkpoint files: {sorted(missing)}")
    state = json.loads(files["trainer_state.json"].read_text())
    expected = {
        "ddp_size": world,
        "global_step": 8,
        "step_in_epoch": 4,
        "epoch": 1,
        "consumed_train_samples": 30 * world,
        "base_seed": 2026,
    }
    if any(state.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Wrong final trainer state: {state}")
    return {
        key: hashlib.sha256(files[key].read_bytes()).hexdigest()
        for key in sorted(files)
    }


def run(
    exe,
    device,
    model,
    data,
    out,
    schedule="epoch",
    launcher=None,
    check_wrong_world=False,
):
    if launcher and device != "cuda":
        raise ValueError("Two-process checkpoint test requires CUDA")
    if check_wrong_world and (launcher or device != "cpu"):
        raise ValueError("Use a single CPU process for the mismatched topology probe")
    world = 2 if launcher else 1
    # Use exactly 15 training samples per rank, including a final batch of 3.
    size = 3 * world * 3073
    out.mkdir(parents=True, exist_ok=False)
    small = out / "subset"
    small.mkdir()
    for name in ["test_batch.bin"] + [f"data_batch_{i}.bin" for i in range(1, 6)]:
        with (data / name).open("rb") as f:
            chunk = f.read(size)
        if len(chunk) != size:
            raise ValueError(name)
        (small / name).write_bytes(chunk)

    def train(name, step=None, wrong_world=False):
        command = [
            str(exe),
            "--mode=train",
            f"--device={device}",
            f"--model={model}",
            f"--data_dir={small}",
            "--seed=2026",
            "--augment=true",
            f"--cosine_per_step={str(schedule == 'step').lower()}",
            "--batch_size=4",
            "--epochs=2",
            "--save_every=2",
            "--log_every=1",
            f"--save_dir={out/name}",
        ]
        if launcher:
            command = [
                str(launcher),
                "--nproc_per_node=2",
                *command,
                "--conv_backend=cudnn",
            ]
        if step:
            source = out / "full" / f"step_{step:06}"
            if wrong_world:
                source = shutil.copytree(source, out / "mismatched_topology")
                path = source / "trainer_state.json"
                state = json.loads(path.read_text())
                state["ddp_size"] = 2
                path.write_text(json.dumps(state, indent=2) + "\n")
            command.append(f"--resume_from={source}")
        run_env = dict(os.environ)
        if not run_env.get("INFINITRAIN_DETERMINISTIC"):
            run_env["INFINITRAIN_DETERMINISTIC"] = "1"
        with (out / (name + ".log")).open("w") as log:
            result = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=run_env,
                check=not wrong_world,
            )
        lines = (out / (name + ".log")).read_text().splitlines()
        if wrong_world:
            rejected = any(
                "Resume requires the original data parallel size" in s for s in lines
            )
            if (
                result.returncode == 0
                or not rejected
                or any("[RESUME]" in s for s in lines)
            ):
                raise ValueError(
                    "Expected explicit rejection of changed data parallel size"
                )
            return result.returncode
        records = parse_training(lines, step or 0)
        if step and sum("[RESUME]" in line for line in lines) != 1:
            raise ValueError(f"Missing or repeated resume in {name}")
        if step == 8:
            if has_checkpoint_save_log(lines) or any((out / name).glob("step_*")):
                raise ValueError("Completed run wrote an extra checkpoint")
            return {}, records
        return checkpoint_hashes(out / name / "step_000008", world), records

    full, reference = train("full")
    comparison = {}
    trace_errors = {}
    for step in (2, 4, 8):
        other, records = train(f"from{step}", step)
        trace_errors[str(step)] = [
            kind
            for kind, rows in reference.items()
            if records[kind] != [r for r in rows if r["step"] > step]
        ]
        if step != 8:
            comparison[str(step)] = [
                key
                for key in sorted(set(full) | set(other))
                if full.get(key) != other.get(key)
            ]
    report = {
        "device": device,
        "world_size": world,
        "model": model,
        "schedule": schedule,
        "final_sha256": full,
        "mismatched_files": comparison,
        "logged_reference": reference,
        "mismatched_traces": trace_errors,
    }
    if check_wrong_world:
        report["wrong_world_rejection_exit"] = train("wrong_world", 8, wrong_world=True)
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(model, device, schedule, comparison, trace_errors)
    return not any(comparison.values()) and not any(trace_errors.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--model", choices=["resnet18", "mobilenetv2"], required=True)
    p.add_argument("--data", type=Path, default=Path("data/cifar10"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--schedule", choices=["epoch", "step"], default="epoch")
    p.add_argument("--launcher", type=Path, help="Use infini_run for a 2-GPU test.")
    p.add_argument(
        "--check-wrong-world",
        action="store_true",
        help="CPU only: test rejection of a copy with changed data parallel size.",
    )
    a = p.parse_args()
    raise SystemExit(
        0
        if run(
            a.exe.resolve(),
            a.device,
            a.model,
            a.data,
            a.out,
            a.schedule,
            a.launcher.resolve() if a.launcher else None,
            a.check_wrong_world,
        )
        else 1
    )
