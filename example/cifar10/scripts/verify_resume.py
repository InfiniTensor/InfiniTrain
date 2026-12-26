"""Replay the CUDA CIFAR-10 training recipe across a tail and a shuffle."""

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import median

import state_dict
from train_precision import (
    TUNING,
    TUNING_PEER,
    check,
    check_state,
    save_tuning,
    sha256,
    training_event,
)


def run_case(args, root, model, amp):
    # Reuse both captured input slots within one epoch before the tail.
    # Keep the original distributed test shape for the two-rank audit.
    batches = [128] * (4 if args.world == 1 else 2) + [80]

    def train(
        name,
        resume=None,
        stop=0,
        *,
        tuning=None,
        loss_scale=None,
        reject=None,
        serialized=False,
        graph=True,
        save_every=0,
    ):
        cmd = [
            str(args.binary),
            "--mode=train",
            "--device=cuda",
            f"--data={args.data}",
            f"--model={model}",
            f"--world={args.world}",
            f"--amp={amp}",
            f"--cuda_graph={int(graph)}",
            "--batch=128",
            f"--train_limit={sum(batches)}",
            f"--save_every={save_every}",
            "--test_limit=641",
            "--epochs=2",
            "--seed=42",
            "--lr=0.01",
            f"--stop_after={stop}",
            f"--checkpoint={root / name}",
            f"--indices={root / name}",
        ]
        if serialized:
            cmd.append("--ddp_bucket_mib=0")
        if resume:
            cmd.append(f"--resume={root / resume}")
        if tuning:
            cmd.append(f"--cuda_tuning={tuning}")
        if loss_scale is not None:
            cmd.append(f"--loss_scale={loss_scale}")
        start = time.perf_counter()
        result = subprocess.run(
            cmd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if reject else None,
            check=not reject,
            timeout=180,
        )
        elapsed = time.perf_counter() - start
        if reject:
            check(
                result.returncode and reject in result.stderr,
                f"{name}: expected rejection for {reject}",
            )
            return
        rows = [json.loads(s) for s in result.stdout.splitlines() if s.startswith("{")]
        events = [training_event(row) for row in rows]
        ranks = [
            (root / f"{name}.rank{rank}.csv").read_text().splitlines()[1:]
            for rank in range(args.world)
        ]
        # Both batch sizes are even. Preserve order across a mid-epoch split.
        check(all(len(r) == len(ranks[0]) for r in ranks), "unequal rank lengths")
        indices = list(zip(*ranks))
        return events, indices, elapsed

    # Independent launches can tune different kernels. Start both branches
    # from the same saved state, including the full and tail graph choices.
    start, si, _ = train("start", stop=1)
    full, fi, _ = train("full", "start")
    part, pi, tm = train("part", "start", 2)
    end, ei, _ = train("end", "part")
    check(full == part + end, f"{model}/{amp} event mismatch")
    check(fi == pi + ei and fi, "sample sequence mismatch")
    steps = [r for r in start + full if r["event"] == "step"]
    check([r["samples"] for r in steps] == batches * 2, "missing batches")
    check(
        [r["step"] for r in steps] == list(range(1, 2 * len(batches) + 1)),
        "unexpected step",
    )
    check(sum(r["event"] == "eval" for r in full) == 2, "missing evaluation")
    lhs, rhs = state_dict.read(root / "full"), state_dict.read(root / "end")
    check_state(lhs, rhs, f"{model}/{amp}")
    count = len(lhs)
    del lhs, rhs
    result = dict(
        model=model,
        world=args.world,
        amp=amp,
        state_tensors=count,
        exact_state=True,
        exact_indices=True,
        exact_events=True,
        events=start + full,
    )
    if args.world == 1:
        # The serial eager step has no speculative replay, asynchronous
        # input slots or early SGD. Compare from the same saved algorithms.
        for mode, flags in (
            ("eager", {"graph": False}),
            ("flushed", {"save_every": 1}),
        ):
            events, order, _ = train(mode, "start", **flags)
            check(events == full and order == fi, f"{model}/{amp} {mode} diverged")
            check_state(
                state_dict.read(root / "full"), state_dict.read(root / mode), mode
            )
            result[f"exact_{mode}_pipeline"] = True
    else:
        baseline, shards, _ = train("serial", "start", serialized=True)
        check(baseline == full and shards == fi, f"{model}/{amp} overlap diverged")
        check_state(
            state_dict.read(root / "full"), state_dict.read(root / "serial"), "overlap"
        )
        result["exact_serial_reduction"] = True
    if amp != "fp32":
        train("bad", "start", 2, loss_scale=5, reject="saved AMP mode")
        state = state_dict.read(root / "start")
        path = root / "tuning.bin"
        save_tuning(path, state)
        fresh, sequence, _ = train("fresh", tuning=path)
        check(fresh == start + full and sequence == si + fi, "fresh training diverged")
        reference, actual = state_dict.read(root / "full"), state_dict.read(
            root / "fresh"
        )
        check(
            reference.keys() == actual.keys()
            and all(reference[k].tobytes() == actual[k].tobytes() for k in reference),
            f"{model}/{amp}: fresh training state mismatch",
        )
        del reference, actual
        result["exact_fresh_replay"] = True
        train("conflict", "start", 2, tuning=path, reject="requires a fresh")
        broken = state_dict.read(path)
        broken[TUNING][0] = -1  # Incompatible cache schema
        state_dict.write(root / "mismatch.bin", broken)
        train(
            "mismatch",
            tuning=root / "mismatch.bin",
            reject="incompatible CUDA tuning file",
        )
        result["tuning_bytes"] = state.pop(TUNING).nbytes
        check(result["tuning_bytes"] > 64, "missing tuning records")
        if args.world == 2:
            result["peer_tuning_bytes"] = state.pop(TUNING_PEER).nbytes
            check(result["peer_tuning_bytes"] > 64, "missing rank 1 tuning records")
            broken = state_dict.read(path)
            broken[TUNING_PEER][0] = -1
            state_dict.write(root / "peer.bin", broken)
            train(
                "peer", tuning=root / "peer.bin", reject="incompatible CUDA tuning file"
            )
            # A bad hint for one rank must not strand its peer in NCCL.
            damaged = state_dict.read(root / "start")
            hints = damaged[TUNING_PEER]
            for name, tensor in (
                ("shape", hints.reshape(1, -1)),
                ("dtype", hints.astype("float64")),
            ):
                damaged[TUNING_PEER] = tensor
                file = name + ".bin"
                state_dict.write(root / file, damaged)
                events, idx, _ = train("resume-" + name, file, 2)
                check(
                    idx == pi and len(events) == len(part),
                    f"malformed {name}: resume cursor",
                )
                train(
                    "reject-" + name,
                    tuning=root / file,
                    reject="incompatible CUDA tuning file",
                )
            result["malformed_peer_ignored_on_resume"] = ["shape", "dtype"]
            result["malformed_peer_rejected_on_import"] = ["shape", "dtype"]
        # Absence of an algorithm cache is independent of precision.
        state_dict.write(root / "retune.bin", state)
        state.pop("trainer.precision")
        state_dict.write(root / "legacy", state)
        train("unknown-amp", "legacy", 2, reject="saved AMP mode")
        del state
        times = {"saved": [tm], "retune": []}
        for i in range(args.repeat):
            for op in (["retune", "saved"] if i % 2 == 0 else ["saved", "retune"]):
                if op == "saved" and i == 0:
                    continue
                src = "start" if op == "saved" else "retune.bin"
                events, idx, wall = train(f"{op}-{i}", src, 2)
                check(idx == pi and len(events) == len(part), "restore cursor")
                if op == "saved":
                    check(events == part, "repeated restore diverged")
                times[op].append(wall)
        result["one_step_process_seconds"] = times
        result["median_seconds"] = {k: median(v) for k, v in times.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/cifar-10-batches-bin"))
    parser.add_argument(
        "--repeat", type=int, default=1, help="launches per resume timing"
    )
    parser.add_argument("--world", type=int, choices=(1, 2), default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    os.environ.update(
        NVIDIA_TF32_OVERRIDE="0",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    root = Path(__file__).resolve().parents[1] / "weights"
    root.mkdir(exist_ok=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    results = dict(sha256=sha256(args.binary), rows=[])
    for model in ("resnet18", "mobilenetv2"):
        for amp in ("fp32", "bf16", "fp16"):
            with tempfile.TemporaryDirectory(dir=root) as folder:
                row = run_case(args, Path(folder), model, amp)
            print(
                model,
                amp,
                row["state_tensors"],
                row.get("median_seconds", {}),
                flush=True,
            )
            results["rows"].append(row)
            args.output.write_text(
                json.dumps(results, indent=2, allow_nan=False) + "\n"
            )


if __name__ == "__main__":
    main()
