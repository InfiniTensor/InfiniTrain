"""Export deterministic reference tensors or compare native runs and fresh-process restarts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from state_bin import read_bin, write_bin

BLOCKS = ("projection", "depthwise")
STEPS = 3


def generate(root, batch_size, height, width):
    import torch
    from torch import nn
    from models import BlockProbe

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest = {
        "torch": str(torch.__version__),
        "seed": 2917,
        "steps": STEPS,
        "nchw": [batch_size, 3, height, width],
        "files": {},
    }
    for name in BLOCKS:
        torch.manual_seed(manifest["seed"])
        model = BlockProbe(name)
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.025,
            momentum=0.9,
            weight_decay=0.0005,
            foreach=False,
        )
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        outputs = {}

        def hook(key):
            def capture(_layer, _inputs, tensor):
                outputs["activation." + key] = tensor.detach().numpy().copy()

            return capture

        for key, layer in model.named_modules():
            if isinstance(layer, (nn.Conv2d, nn.BatchNorm2d, nn.Linear)):
                layer.register_forward_hook(hook(key))

        def array(t):
            return t.detach().cpu().numpy()

        write_bin(
            folder / "initial.bin", {k: array(v) for k, v in model.state_dict().items()}
        )
        for step in range(STEPS):
            outputs.clear()
            x = torch.randn(batch_size, 3, height, width, requires_grad=True)
            y = (torch.arange(batch_size) + step) % 5
            write_bin(
                folder / f"batch{step}.bin", {"image": array(x), "label": array(y)}
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            outputs.update(
                {
                    "logits": array(logits),
                    "loss": array(loss),
                    "input_grad": array(x.grad),
                }
            )
            for key, param in model.named_parameters():
                outputs["grad." + key] = array(param.grad)
            optimizer.step()
            scheduler.step()
            outputs["next_lr"] = np.array(
                optimizer.param_groups[0]["lr"], dtype=np.float32
            )
            for key, param in model.named_parameters():
                outputs["momentum." + key] = array(
                    optimizer.state[param]["momentum_buffer"]
                )
            for key, value in model.state_dict().items():
                outputs["state." + key] = array(value)
            write_bin(folder / f"expected{step}.bin", outputs)

        # Eval must use and preserve running statistics; this also checks recursive mode.
        outputs.clear()
        model.eval()
        with torch.no_grad():
            outputs["logits"] = array(model(x))
        for key, value in model.named_buffers():
            outputs["state." + key] = array(value)
        write_bin(folder / "eval.bin", outputs)
        for path in sorted(folder.glob("*.bin")):
            manifest["files"][path.relative_to(root).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf8"
    )


def compare(root, runs, report, device, full_model=None):
    rows = []
    if device not in {"cpu", "cuda"}:
        raise ValueError(device)
    cuda = device == "cuda"

    if not full_model:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf8"))
        for name, digest in manifest["files"].items():
            actual_hash = hashlib.sha256()
            with (root / name).open("rb") as source:
                for chunk in iter(lambda: source.read(1 << 20), b""):
                    actual_hash.update(chunk)
            if actual_hash.hexdigest() != digest:
                raise ValueError(f"Fixture hash mismatch: {name}")

    def check(expected, actual, name, mode, step, exact=False):
        expected = read_bin(expected)
        actual = read_bin(actual)
        if set(expected) != set(actual):
            raise ValueError(
                f"{name} {mode} step {step}: missing={set(expected)-set(actual)}, extra={set(actual)-set(expected)}"
            )
        for key, ref in sorted(expected.items()):
            observed = actual[key]
            if ref.shape != observed.shape or ref.dtype != observed.dtype:
                raise ValueError(
                    f"{key}: {ref.shape}/{ref.dtype} vs {observed.shape}/{observed.dtype}"
                )
            ref64, obs64 = ref.astype(np.float64), observed.astype(np.float64)
            diff = np.abs(ref64 - obs64)
            max_abs, mean_abs = float(diff.max()), float(diff.mean())
            p95, p99 = np.percentile(diff, (95, 99))
            rel_l2 = float(
                np.sqrt(np.sum(diff * diff)) / (np.sqrt(np.sum(ref64 * ref64)) + 1e-12)
            )
            abs_limit = rel_limit = None
            same_bytes = observed.tobytes() == ref.tobytes() if exact else None
            if exact or ref.dtype.kind in "iu":
                abs_limit = 0.0
            elif key.startswith(("grad.", "momentum.")) or key == "input_grad":
                rel_limit = 1e-3 if cuda else 1e-4
            elif key.startswith("activation.") or key == "logits":
                abs_limit = 1e-3 if cuda else 1e-4
                if cuda and key == "logits":
                    rel_limit = 1e-4
            else:
                abs_limit = 1e-5
            passed = (
                np.isfinite(max_abs)
                and np.isfinite(rel_l2)
                and (not exact or same_bytes)
                and (abs_limit is None or max_abs <= abs_limit)
                and (rel_limit is None or rel_l2 <= rel_limit)
            )
            rows.append(
                dict(
                    block=name,
                    case=mode,
                    step=step,
                    tensor=key,
                    max_abs=max_abs,
                    mean_abs=mean_abs,
                    p95=p95,
                    p99=p99,
                    relative_l2=rel_l2,
                    abs_limit=abs_limit,
                    rel_limit=rel_limit,
                    same_bytes=same_bytes,
                    passed=bool(passed),
                )
            )

    if full_model:
        check(
            root / "expected.bin",
            runs / "actual.bin",
            full_model,
            "torch_full_train",
            0,
        )
    for name in () if full_model else BLOCKS:
        gold = root / name
        actual = runs / name
        for step in range(STEPS):
            check(
                gold / f"expected{step}.bin",
                actual / "continuous" / f"step{step}.bin",
                name,
                "torch",
                step,
            )
            check(
                actual / "continuous" / f"step{step}.bin",
                actual / "split" / f"step{step}.bin",
                name,
                "restart",
                step,
                exact=True,
            )
        check(
            actual / "split" / "save.bin",
            actual / "split" / "load.bin",
            name,
            "checkpoint_reload",
            2,
            exact=True,
        )
        check(
            gold / "eval.bin", actual / "continuous" / "eval.bin", name, "torch_eval", 3
        )
        check(
            actual / "continuous" / "eval.bin",
            actual / "split" / "eval.bin",
            name,
            "restart_eval",
            3,
            exact=True,
        )

    report.mkdir(parents=True, exist_ok=True)
    with (report / "errors.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    failed = [r for r in rows if not r["passed"]]
    summary = dict(
        device=device,
        tensors_checked=len(rows),
        failures=len(failed),
        first_failure=failed[0] if failed else None,
    )
    (report / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(summary))
    return not failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    gen = subs.add_parser("generate")
    gen.add_argument("fixtures", type=Path)
    gen.add_argument("--batch-size", type=int, default=4)
    gen.add_argument("--height", type=int, default=7)
    gen.add_argument("--width", type=int, default=6)
    diff = subs.add_parser("compare")
    diff.add_argument("fixtures", type=Path)
    diff.add_argument("runs", type=Path)
    diff.add_argument("report", type=Path)
    diff.add_argument("--device", choices=["cpu", "cuda"], required=True)
    diff.add_argument("--full-model", choices=["resnet18", "mobilenet_v2"])
    args = parser.parse_args()
    if args.action == "generate":
        if min(args.batch_size, args.height, args.width) < 1:
            parser.error("All input dimensions must be positive.")
        generate(args.fixtures, args.batch_size, args.height, args.width)
    elif not compare(
        args.fixtures, args.runs, args.report, args.device, args.full_model
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
