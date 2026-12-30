"""Audit real CPU or CUDA checkpoints from the InfiniTrain repository root.

Print a compact JSON inventory. Never write model or checkpoint files.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path("example/cifar10/scripts").resolve()))
import state_dict

MODELS = ("resnet18", "mobilenetv2")
PRECISION = {"fp32": [0, 0, 1], "bf16": [0, 1, 1], "fp16": [1, 0, 128]}


def check(condition, field):
    if not condition:
        raise ValueError(str(field))


def check_tuning(hint, key):
    # Mirror the persisted schema in vision/tuning.cuh. Matching the signature
    # to the active runtime remains the responsibility of ImportVisionTuning.
    check(
        hint.dtype == np.dtype("<i8")
        and hint.ndim == 1
        and hint.size > 8
        and (hint.size - 8) % 16 == 0,
        (key, "tuning layout"),
    )
    signature = hint[:8]
    check(
        signature[0] == 1
        and signature[1] > 0
        and signature[2] >= 0
        and np.all(signature[3:] > 0),
        (key, "tuning signature"),
    )
    seen = set()
    for row in hint[8:].reshape(-1, 16):
        geometry = tuple(row[:13])
        rank, workspace, wide = row[13:]
        check(
            geometry[0] in (0, 1)
            and geometry not in seen
            and 0 <= rank < 32
            and workspace >= 0
            and wide in (0, 1),
            (key, "tuning selection"),
        )
        seen.add(geometry)


def inspect(p, row, phase, b, w, fields):
    m, a = row["model"], row["amp"]
    steps = 20 * math.ceil(50000 / b)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    check(digest == row["checkpoint_sha256"], (p, "digest"))
    check(
        (
            row["world"],
            row["batch"],
            row["steps"],
            row["seed"],
            row["augment"],
            row["reload_matches"],
        )
        == (w, b, steps, 42, True, True),
        (p, "run settings"),
    )
    state = state_dict.read(p)
    shape = {}
    for r in fields:
        if r["model"] != m:
            continue
        dims = () if r["shape"] == "scalar" else tuple(map(int, r["shape"].split("x")))
        shape[r["name"]] = (dims, np.dtype(r["dtype"]))
        if r["role"] == "parameter":
            shape["sgd.momentum." + r["name"]] = (dims, np.dtype("float32"))
    for k, (dims, dt) in shape.items():
        check(
            k in state and state[k].shape == dims and state[k].dtype == dt,
            (p, k, "layout"),
        )
    trainer = {
        "trainer.cursor": ("<i8", [20, 0, steps, 20]),
        "trainer.recipe": (
            "<i8",
            [1, 18 if m == "resnet18" else 2, 42, 20, b, 50000, 1, w],
        ),
        "trainer.hyper": ("<f4", [0.1, 0.9, 0.0005]),
        "trainer.precision": ("<f4", PRECISION[a]),
        "trainer.metrics": ("<f8", [0, 0]),
    }
    for key, (dtype, values) in trainer.items():
        expected = np.asarray(values, dtype=dtype)
        check(
            key in state
            and state[key].dtype == expected.dtype
            and np.array_equal(state[key], expected),
            (p, key),
        )
    algorithms = set()
    if a != "fp32":
        algorithms.add("trainer.cuda_tuning")
        if w == 2:
            algorithms.add("trainer.cuda_tuning.rank1")
    check(set(state) == set(trainer) | algorithms | set(shape), (p, "field names"))
    for key in algorithms:
        check_tuning(state[key], (p, key))
    for k, t in state.items():
        if t.dtype.kind == "f":
            check(np.isfinite(t).all(), (p, k, "finite"))
    counts = [
        int(t.item()) for k, t in state.items() if k.endswith("num_batches_tracked")
    ]
    check(
        len(counts) == (20 if m == "resnet18" else 52) and set(counts) == {steps},
        (p, "BN"),
    )
    return dict(
        phase=phase,
        model=m,
        amp=a,
        world=w,
        batch=b,
        steps=steps,
        bn_counters=len(counts),
        fields=len(state),
        sha256=digest,
        momentum_fields=sum(k.startswith("sgd.momentum.") for k in shape),
        tuning_fields=len(algorithms),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cpu", "train", "single", "weak"):
        p.add_argument("--" + k, type=Path)
    args = p.parse_args()
    gpu_dirs = (args.train, args.single, args.weak)
    if (args.cpu and any(gpu_dirs)) or (not args.cpu and not all(gpu_dirs)):
        p.error("Choose --cpu or the full set --train --single --weak")
    with (Path(__file__).resolve().parents[1] / "tables/state-fields.csv").open(
        encoding="utf-8-sig"
    ) as f:
        fields = list(csv.DictReader(f))
    entries = []
    if args.cpu:
        for model in MODELS:
            summary = json.loads((args.cpu / (model + ".json")).read_bytes())
            (run,) = summary["runs"]
            check(
                summary["device"] == "cpu"
                and summary["world"] == 1
                and run["model"] == model
                and run["amp"] == "fp32",
                (model, "CPU coverage"),
            )
            path = args.cpu / model / (model + "-fp32.ckpt")
            entries.append(inspect(path, run, "cpu", 128, 1, fields))
        print(json.dumps(entries, indent=1, allow_nan=False))
        return
    for name, root, b, w in (
        ("r5/train", args.train, 128, 2),
        ("r5/single", args.single, 128, 1),
        ("r7/weak", args.weak, 256, 2),
    ):
        summary = json.loads((root / "result.json").read_bytes())
        runs = summary["runs"]
        check(
            summary["device"] == "cuda"
            and summary["world"] == w
            and len(runs) == 6
            and {(r["model"], r["amp"]) for r in runs}
            == {(m, a) for m in MODELS for a in PRECISION},
            (root, "coverage"),
        )
        for r in runs:
            path = root / "logs" / f"{r['model']}-{r['amp']}.ckpt"
            entries.append(inspect(path, r, name, b, w, fields))
    print(json.dumps(entries, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
