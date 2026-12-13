"""Compare two fresh InfiniTrain CPU GPT-2 runs with a shared PyTorch reference."""

import argparse
import csv
import filecmp
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

VOCAB, LENGTH, BATCH = 64, 32, 2
HEADS, WIDTH, LAYERS = 4, 64, 2
TOLERANCES = {
    "loss": (1e-6, 1e-5),
    "grad_norm": (1e-7, 1e-4),
    "first_grad": (1e-6, 1e-4),
    "final": (1e-6, 1e-4),
}


def run_infinitrain(binary, root, steps, lr, mode):
    output = root / f"force{mode}"
    output.mkdir()
    log = output / "driver.log"
    with (
        (root / "tokens.bin").open("rb") as tokens,
        (output / "metrics.csv").open("wb") as metrics,
        log.open("wb") as diagnostics,
    ):
        result = subprocess.run(
            [binary, output, str(steps), str(lr)],
            env=dict(os.environ, INFINI_TRAIN_FORCE_CONTIGUOUS=str(mode)),
            stdin=tokens,
            stdout=metrics,
            stderr=diagnostics,
        )
    if result.returncode:
        raise RuntimeError(f"Driver exited with {result.returncode}; see {log}")
    if f"force={mode} copies=" not in log.read_text():
        raise RuntimeError(f"Mode not confirmed in {log}")
    return output


def forward(tokens, weights, mask):
    def norm(hidden, name):
        return functional.layer_norm(
            hidden, (WIDTH,), weights[name + ".weight"], weights[name + ".bias"], 1e-5
        )

    def linear(hidden, name):
        return functional.linear(
            hidden, weights[name + ".weight"], weights[name + ".bias"]
        )

    hidden = functional.embedding(tokens, weights["wte.weight"]) + weights["wpe.weight"]
    for layer in range(LAYERS):
        prefix = f"h.{layer}."
        qkv = linear(norm(hidden, prefix + "ln_1"), prefix + "attn.c_attn")
        query, key, value = (
            part.reshape(BATCH, LENGTH, HEADS, WIDTH // HEADS).transpose(1, 2)
            for part in qkv.chunk(3, dim=-1)
        )
        scores = (query @ key.transpose(-2, -1)) * (WIDTH // HEADS) ** -0.5
        attention = scores.masked_fill(mask, -torch.inf).softmax(dim=-1) @ value
        joined = attention.transpose(1, 2).reshape(BATCH, LENGTH, WIDTH)
        hidden = hidden + linear(joined, prefix + "attn.c_proj")
        expanded = linear(norm(hidden, prefix + "ln_2"), prefix + "mlp.c_fc")
        activated = functional.gelu(expanded, approximate="tanh")
        hidden = hidden + linear(activated, prefix + "mlp.c_proj")
    return functional.linear(norm(hidden, "ln_f"), weights["wte.weight"])


def snapshot(directory):
    arrays = {file.stem: np.load(file) for file in sorted(directory.glob("*.npy"))}
    if len(arrays) != 28 or any(array.dtype != np.float32 for array in arrays.values()):
        raise ValueError(f"Expected 28 FP32 tensors in {directory}")
    return arrays


def run_reference(output, initial, sequences, lr, trajectory=None):
    """With a trajectory, restart each stateless SGD step at the C++ weights."""
    torch.set_num_threads(1)
    weights = {
        name: torch.nn.Parameter(torch.from_numpy(data.copy()))
        for name, data in initial.items()
    }
    optimizer = torch.optim.SGD(weights.values(), lr=lr, foreach=False)
    mask = torch.ones(LENGTH, LENGTH, dtype=torch.bool).triu(1)
    (output / "first_grad").mkdir(parents=True)
    (output / "final").mkdir()
    update_errors = []
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "loss", *weights])
        for step, batch in enumerate(torch.from_numpy(sequences), 1):
            optimizer.zero_grad(set_to_none=True)
            logits = forward(batch[:, :-1], weights, mask)
            loss = functional.cross_entropy(
                logits.view(-1, VOCAB), batch[:, 1:].reshape(-1)
            )
            loss.backward()
            norms = []
            for name, param in weights.items():
                if param.grad is None or param.grad.dtype != torch.float32:
                    raise RuntimeError(f"Missing FP32 gradient: {name}, step {step}")
                norms.append(param.grad.double().norm().item())
                if step == 1:
                    np.save(output / "first_grad" / name, param.grad.numpy())
            writer.writerow([step, loss.item(), *norms])
            optimizer.step()
            if trajectory is not None:
                target = torch.from_numpy(trajectory[step - 1].copy())
                updated = torch.nn.utils.parameters_to_vector(weights.values()).detach()
                update_errors.append((updated - target).abs().max().item())
                if step < len(sequences):
                    torch.nn.utils.vector_to_parameters(target, weights.values())
    for name, param in weights.items():
        np.save(output / "final" / name, param.detach().numpy())
    return update_errors


def read_run(directory, steps, initial):
    with (directory / "metrics.csv").open(newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        metrics = np.array(list(reader), dtype=np.float64)
    if (
        header != ["step", "loss", *initial]
        or metrics.shape != (steps, len(header))
        or not np.array_equal(metrics[:, 0], np.arange(1, steps + 1))
    ):
        raise ValueError(f"Invalid step or parameter coverage in {directory}")
    run = {
        "loss": {"loss": metrics[:, 1]},
        "grad_norm": dict(zip(initial, metrics[:, 2:].T)),
    }
    for kind in ("first_grad", "final"):
        data = snapshot(directory / kind)
        if data.keys() != initial.keys() or any(
            data[name].shape != initial[name].shape for name in initial
        ):
            raise ValueError(f"Tensor mismatch in {directory / kind}")
        run[kind] = data
    return run


def compare(actual, reference, kind, steps):
    atol, rtol = TOLERANCES[kind]
    result = {"violations": 0, "first_failed_step": None}
    total_squared_error = total_squared_ref = 0.0
    for name, expected in reference.items():
        observed = actual[name].astype(np.float64)
        expected = expected.astype(np.float64)
        if not np.isfinite(observed).all() or not np.isfinite(expected).all():
            raise ValueError(f"Non-finite values in {kind}/{name}")
        absolute = np.abs(observed - expected)
        magnitude = np.abs(expected)
        relative = np.divide(
            absolute,
            magnitude,
            out=np.where(absolute == 0, 0.0, np.inf),
            where=magnitude != 0,
        )
        total_squared_error += np.sum(absolute**2)
        total_squared_ref += np.sum(expected**2)
        failed = np.flatnonzero(absolute > atol + rtol * magnitude)
        fixed_step = {"first_grad": 1, "final": steps}.get(kind)
        if failed.size:
            first = fixed_step or int(failed[0]) + 1
            result["first_failed_step"] = min(
                result["first_failed_step"] or first, first
            )
            result["violations"] += int(failed.size)
        for key, errors in (("max_abs", absolute), ("max_rel", relative)):
            index = np.unravel_index(errors.argmax(), errors.shape)
            error = float(errors[index])
            if key not in result or error > float(result[key]["error"]):
                result[key] = {
                    "error": error if np.isfinite(error) else "inf",
                    "name": name,
                    "step": fixed_step or int(index[0]) + 1,
                    "index": list(map(int, index)) if fixed_step else None,
                    "actual": float(observed[index]),
                    "reference": float(expected[index]),
                }
    if total_squared_ref:
        result["rel_l2"] = np.sqrt(total_squared_error / total_squared_ref)
    else:
        result["rel_l2"] = "inf" if total_squared_error else 0.0
    return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="See scripts/gpt2_cpu_parity.md for build instructions and tolerances.",
    )
    parser.add_argument(
        "--binary", required=True, type=Path, help="Path to the gpt2_cpu_parity driver"
    )
    parser.add_argument("--output", required=True, type=Path, help="New run directory")
    parser.add_argument("--steps", type=int, default=200, help="Number of SGD updates")
    parser.add_argument(
        "--lr",
        type=float,
        default=1 / 64,
        help="SGD learning rate (try 0.03125 for the accumulation-order stress test)",
    )
    args = parser.parse_args()
    if args.steps < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("--steps and --lr must be finite and positive")
    binary = args.binary.resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        parser.error(f"Build the gpt2_cpu_parity executable first: {binary}")
    root = args.output
    try:
        root.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"Refusing to reuse {root}; choose a new --output directory")
    rng = np.random.default_rng(59)
    starts = rng.integers(VOCAB, size=(args.steps, BATCH, 1))
    sequences = rng.permutation(VOCAB)[(starts + np.arange(LENGTH + 1)) % VOCAB]
    sequences = sequences.astype(np.int64)
    sequences.tofile(root / "tokens.bin")
    force0, force1 = (
        run_infinitrain(binary, root, args.steps, args.lr, mode) for mode in (0, 1)
    )
    initial = snapshot(force0 / "initial")
    other = snapshot(force1 / "initial")
    if initial.keys() != other.keys() or any(
        not np.array_equal(data, other[name]) or not np.isfinite(data).all()
        for name, data in initial.items()
    ):
        raise ValueError("Initial weights must be finite and identical in both modes")
    count = sum(data.size for data in initial.values())
    same_states = filecmp.cmp(
        force0 / "weights.npy", force1 / "weights.npy", shallow=False
    )
    trajectories = {}
    for directory in (force0, force1):
        states = np.load(directory / "weights.npy", mmap_mode="r")
        if (
            states.shape != (args.steps, count)
            or states.dtype != np.float32
            or not np.isfinite(states).all()
        ):
            raise ValueError(f"Invalid parameter trajectory in {directory}")
        trajectories[directory.name] = states
    reference, swapped, replay = root / "torch", root / "swapped", root / "replay"
    run_reference(reference, initial, sequences, args.lr)
    run_reference(swapped, initial, sequences[:, ::-1].copy(), args.lr)
    update_errors = run_reference(
        replay, initial, sequences, args.lr, trajectories["force0"]
    )
    runs = {
        directory.name: read_run(directory, args.steps, initial)
        for directory in (force0, force1, reference, swapped, replay)
    }
    for name, states in trajectories.items():
        final = np.concatenate(
            [array.ravel() for array in runs[name]["final"].values()]
        )
        if not np.array_equal(states[-1], final):
            raise ValueError(f"Trajectory does not match final parameters in {name}")
    summary = {
        "steps": args.steps,
        "lr": args.lr,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "parameters": count,
        "force_states_byte_identical": same_states,
        "replay_update_max_abs": max(update_errors),
        "replay_update_worst_step": int(np.argmax(update_errors)) + 1,
        "tokens_sha256": hashlib.sha256(sequences.tobytes()).hexdigest(),
        "initial_sha256": hashlib.sha256(
            b"".join(data.tobytes() for data in initial.values())
        ).hexdigest(),
        "atol_rtol": TOLERANCES,
        "comparisons": {},
    }
    passed = same_states and max(update_errors) <= TOLERANCES["final"][0]
    for left, right in (
        ("force0", "torch"),
        ("force1", "torch"),
        ("force1", "force0"),
        ("force0", "replay"),
        ("swapped", "torch"),
    ):
        label = f"{left}_vs_{right}"
        results = summary["comparisons"][label] = {}
        for kind in TOLERANCES:
            stats = compare(runs[left][kind], runs[right][kind], kind, args.steps)
            results[kind] = stats
            if left != "swapped":
                passed &= stats["violations"] == 0
            print(
                label,
                kind,
                "max_rel",
                stats["max_rel"]["error"],
                "first_failed_step",
                stats["first_failed_step"],
            )
    summary["passed"] = passed
    report = root / "summary.json"
    report.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if not passed:
        raise SystemExit(f"Parity check failed; see {report}")
    print(f"Parity check passed; see {report}")


if __name__ == "__main__":
    main()
