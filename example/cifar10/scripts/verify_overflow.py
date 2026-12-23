"""Check that failed optimizer steps cannot replace a valid CIFAR checkpoint."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import state_dict
from train_precision import check, sha256


def invalid_constant(value):
    raise ValueError(f"invalid JSON number {value}")


def run_case(args, root, world, graph):
    path = root / f"state-{world}-{int(graph)}.bin"
    cmd = [
        str(args.binary.resolve()),
        "--mode=train",
        f"--device={args.device}",
        f"--data={args.data.resolve()}",
        f"--world={world}",
        f"--cuda_graph={int(graph)}",
        "--model=mobilenetv2",
        "--train_limit=16",
        "--test_limit=4",
        "--epochs=2",
        "--batch=4",
        "--save_every=1",
        f"--checkpoint={path}",
    ]

    def run(*extra, fails):
        proc = subprocess.run(
            [*cmd, *extra], text=True, capture_output=True, timeout=240
        )
        events = [
            json.loads(row, parse_constant=invalid_constant)
            for row in proc.stdout.splitlines()
            if row.strip().startswith("{")
        ]
        if fails:
            check(
                proc.returncode == 1 and "non-finite" in proc.stderr,
                f"expected numerical failure, got {proc.returncode} {proc.stderr[-800:]}",
            )
            check(not events, f"logged a failed step {events}")
        else:
            check(
                proc.returncode == 0 and len(events) == 1 and events[0]["step"] == 1,
                f"invalid initial step {events} {proc.stderr[-800:]}",
            )

    # Step one is finite. The next pass over these extreme weights overflows.
    run("--lr=1e30", "--stop_after=1", fails=False)
    state = state_dict.read(path)
    check(tuple(state["trainer.cursor"]) == (0, 4, 1, 0), "invalid cursor")
    check(all(np.isfinite(t).all() for t in state.values()), "invalid saved value")
    initial = sha256(path)
    run("--lr=1e30", "--stop_after=3", f"--resume={path}", fails=True)
    check(sha256(path) == initial, "last good checkpoint was replaced")
    if args.device == "cuda":
        # Forward is finite. Extreme static FP16 loss scaling poisons the
        # update itself. Check the non-flushing path in a pipelined graph too.
        for interval in (0, 1):
            run(
                "--amp=fp16",
                "--loss_scale=1e30",
                "--stop_after=3",
                f"--save_every={interval}",
                fails=True,
            )
            check(sha256(path) == initial, "AMP overflow replaced the checkpoint")
    print(
        json.dumps(
            dict(
                device=args.device,
                world=world,
                graph=graph,
                fields=len(state),
                checkpoint_sha256=initial,
                preserved=True,
                fp16_checked=args.device == "cuda",
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--data", type=Path, default=Path("data/cifar-10-batches-bin"))
    parser.add_argument("--single-gpu", action="store_true")
    args = parser.parse_args()
    if args.single_gpu and args.device != "cuda":
        parser.error("--single-gpu requires CUDA")
    with tempfile.TemporaryDirectory() as tmp:
        for world in ((1,) if args.single_gpu else (1, 2)):
            for graph in ((False, True) if args.device == "cuda" else (False,)):
                run_case(args, Path(tmp), world, graph)


if __name__ == "__main__":
    main()
