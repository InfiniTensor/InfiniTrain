"""Compare native and PyTorch training logs and an optional matched resident benchmark."""

import argparse
import json
from pathlib import Path
import re


def json_line(log):
    for line in reversed(log.read_text(encoding="utf8").splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise ValueError(f"No JSON record in {log}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "reference", type=Path, help="Torch train --audit-batches output directory"
    )
    p.add_argument(
        "native", type=Path, help="Native run --sample_log=true output directory"
    )
    p.add_argument(
        "native_log", type=Path, help="Native standard output with --log_every=1"
    )
    p.add_argument("report", type=Path)
    p.add_argument("--torch-benchmark", type=Path)
    p.add_argument("--native-benchmark", type=Path)
    args = p.parse_args()
    ref = json.loads((args.reference / "run.json").read_text(encoding="utf8"))
    batches = json.loads((args.reference / "batches.json").read_text(encoding="utf8"))
    native = json_line(args.native / "epochs.jsonl")
    ids = {}
    for line in (
        (args.native / "samples-rank-0.tsv").read_text(encoding="utf8").splitlines()
    ):
        epoch, step, sample = map(int, line.split())
        ids.setdefault((epoch, step), []).append(sample)
    samples = re.compile(r"epoch=(\d+) step=(\d+) lr=(\S+) local_train_loss=(\S+)")
    trace = {}
    for line in args.native_log.read_text(encoding="utf8").splitlines():
        match = samples.search(line)
        if match:
            epoch, step = int(match[1]) - 1, int(match[2]) - 1
            if (epoch, step) in trace:
                raise ValueError(f"Duplicate step entry {match[2]}")
            trace[epoch, step] = float(match[3]), float(match[4])
    if len(trace) != len(batches) or len(ids) != len(batches):
        raise ValueError("Need one native step and sample-ID group per PyTorch batch.")
    checks = []
    for global_step, batch in enumerate(batches):
        key = (batch["epoch"], global_step)
        lr, loss = trace[key]
        checks.append(
            dict(
                epoch=key[0],
                step=global_step,
                ids_match=ids[key] == batch["ids"],
                native_lr=lr,
                torch_lr=batch["lr"],
                native_loss=loss,
                torch_loss=batch["loss"],
                loss_relative_error=abs(loss - batch["loss"])
                / (abs(batch["loss"]) + 1e-12),
            )
        )
    last = ref["last"]
    if (
        ref["arguments"]["model"] != native["model"]
        or ref["device"] != native["device"]
    ):
        raise ValueError("Expected matching model and device.")
    same_counts = (
        native["test_samples"] == last["test_samples"]
        and native["measured_train_samples"] == last["train_samples"]
    )
    passed = same_counts and all(
        c["ids_match"]
        and abs(c["native_lr"] - c["torch_lr"]) <= 1e-6
        and c["loss_relative_error"] <= 0.01
        for c in checks
    )
    result = dict(
        model=native["model"],
        backend=native["device"],
        match_sample_counts=same_counts,
        last_train_samples=last["train_samples"],
        last_test_samples=last["test_samples"],
        steps=checks,
        test_accuracy_native=native["test_accuracy"],
        test_accuracy_reference=last["test_accuracy"],
        test_loss_native=native["test_loss"],
        test_loss_reference=last["test_loss"],
        passed=passed,
    )
    if bool(args.torch_benchmark) != bool(args.native_benchmark):
        p.error("Supply both benchmark logs together.")
    if args.torch_benchmark:
        torch_bench = json.loads(args.torch_benchmark.read_text(encoding="utf8"))
        native_bench = json_line(args.native_benchmark)
        config = torch_bench["arguments"]
        if (
            config["model"],
            torch_bench["device"],
            config["batch_size"],
            config["steps"],
            config["warmup"],
        ) != (
            native_bench["model"],
            native_bench["device"],
            native_bench["global_batch"],
            native_bench["steps"],
            native_bench["warmup"],
        ):
            raise ValueError("Mismatched resident benchmark configuration.")
        if (
            native_bench["world"] != 1
            or torch_bench["input_source"] != "CIFAR first batch, unaugmented"
        ):
            raise ValueError(
                "This comparison expects single-device CIFAR resident training steps."
            )
        result["resident"] = dict(
            batch_size=config["batch_size"],
            warmup=config["warmup"],
            measured_steps=config["steps"],
            native_samples_per_s=native_bench["samples_per_s"],
            torch_samples_per_s=torch_bench["samples_per_second"],
            native_to_torch=native_bench["samples_per_s"]
            / torch_bench["samples_per_second"],
            native_median_ms=native_bench["median_ms"],
            torch_median_ms=torch_bench["median_ms"],
            native_p95_ms=native_bench["p95_ms"],
            torch_p95_ms=torch_bench["p95_ms"],
        )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(f"{args.report}: {len(checks)} steps, passed={passed}", flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
