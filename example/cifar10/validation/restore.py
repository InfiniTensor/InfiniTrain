"""Check real-image, single-device restarts at an interior step, the tail and the epoch boundary."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from distributed import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--model", choices=["resnet18", "mobilenet_v2"], default="resnet18"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    options = [
        str(args.binary.resolve()),
        f"--dataset={args.dataset.resolve()}",
        f"--model={args.model}",
        f"--device={args.device}",
        "--limit_train=15",
        "--limit_test=4",
        "--batch_size=2",
        "--epochs=2",
        "--sample_log",
        "--log_every=1",
    ]

    def run(name, stop, resume=None):
        folder = args.output / name
        cmd = options + [f"--output={folder}", f"--stop_after_step={stop}"]
        if resume:
            cmd += [f"--resume={resume}", "--audit_resume"]
        env = dict(os.environ, OMP_NUM_THREADS="2", NVIDIA_TF32_OVERRIDE="0")
        with (args.output / (name + ".log")).open("w") as log:
            subprocess.run(
                cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )
        return folder

    straight = run("continuous", 9)

    def series(folder, filename):
        return (folder / filename).read_text().splitlines()

    def losses(folder):
        return [
            line
            for line in (args.output / (folder.name + ".log")).read_text().splitlines()
            if line.startswith("epoch=")
        ]

    results = {}
    for cut in [3, 7, 8]:
        prefix = run(f"first-{cut}", cut)
        saved = prefix / f"step-{cut}"
        continuation = run(f"after-{cut}", 9, saved)
        # The final single-sample tail is step 8. Step 9 belongs to epoch 2.
        if series(straight, "samples-rank-0.tsv") != (
            series(prefix, "samples-rank-0.tsv")
            + series(continuation, "samples-rank-0.tsv")
        ):
            raise ValueError(f"Sample stream differs at cut {cut}")
        if losses(straight) != losses(prefix) + losses(continuation):
            raise ValueError(f"Learning rates or step losses differ at cut {cut}")
        epoch_folder = prefix if cut == 8 else continuation
        reference, resumed = [
            json.loads(series(f, "epochs.jsonl")[0]) for f in (straight, epoch_folder)
        ]
        for key in (
            "train_loss",
            "test_loss",
            "test_accuracy",
            "measured_train_samples",
            "test_samples",
        ):
            if reference[key] != resumed[key]:
                raise ValueError(f"Epoch metric {key} differs at cut {cut}")
        results[f"cut_{cut}"] = {
            "reload": compare(
                saved / "rank_000000/model.ckpt",
                continuation / "reloaded-rank-0.bin",
                0,
            ),
            "continuation": {
                kind: compare(
                    straight / f"step-9/rank_000000/{kind}.ckpt",
                    continuation / f"step-9/rank_000000/{kind}.ckpt",
                    0,
                )
                for kind in ("model", "optimizer")
            },
            "steps": len(losses(straight)),
            "first_epoch_samples": resumed["measured_train_samples"],
        }
    (args.output / "restore.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
