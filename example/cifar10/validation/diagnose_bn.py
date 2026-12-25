"""Attribute the six-channel expansion-BN gradient error on the fixed CPU probe."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import torch

from models import BlockProbe
from state_bin import read_bin, write_bin

KEY = "grad.block.conv.0.1.weight"
AXES = (0, 2, 3)


def tensor(array):
    return torch.from_numpy(array.copy())


def array(t):
    return t.detach().cpu().numpy().copy()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(actual, ref):
    delta = np.asarray(actual, dtype=np.float64) - ref.astype(np.float64)
    return float(
        np.linalg.norm(delta) / (np.linalg.norm(ref.astype(np.float64)) + 1e-12)
    )


def products(inputs, upstream, normalized_fp32=False):
    dtype = np.float32 if normalized_fp32 else np.float64
    x = inputs["x"].astype(dtype)
    mean = inputs["mean"].astype(dtype)[None, :, None, None]
    invstd = inputs["invstd"].astype(dtype)[None, :, None, None]
    normalized = ((x - mean) * invstd).astype(np.float64)
    return normalized * upstream.astype(np.float64)


def fixed_torch_backward(inputs):
    # Hold both saved statistics fixed. The weight gradient is independent of gamma.
    _, dw, _ = torch.ops.aten.native_batch_norm_backward.default(
        tensor(inputs["dy"]),
        tensor(inputs["x"]),
        torch.ones_like(tensor(inputs["mean"])),
        None,
        None,
        tensor(inputs["mean"]),
        tensor(inputs["invstd"]),
        True,
        1e-5,
        [False, True, False],
    )
    return array(dw)


def capture(layer, args, output):
    # NativeBatchNormBackward stores the statistics from this exact forward.
    node = output.grad_fn
    trace = {
        "x": array(args[0]),
        "mean": array(node._saved_result1),
        "invstd": array(node._saved_result2),
    }

    def save_upstream(dy):
        trace["dy"] = array(dy)

    output.register_hook(save_upstream)
    layer.trace = trace


def run(fixtures, native_path, output):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((fixtures.parent / "manifest.json").read_text())
    paths = [fixtures / "initial.bin"]
    for step in range(3):
        paths.extend([fixtures / f"batch{step}.bin", fixtures / f"expected{step}.bin"])
    hashes = {p.name: digest(p) for p in paths}
    for name, value in hashes.items():
        if manifest["files"][f"depthwise/{name}"] != value:
            raise ValueError(f"Fixture hash mismatch: {name}")
    model = BlockProbe("depthwise")
    model.load_state_dict({k: tensor(v) for k, v in read_bin(paths[0]).items()})
    bn = model.block.conv[0][1]
    bn.register_forward_hook(capture)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.025, momentum=0.9, weight_decay=0.0005, foreach=False
    )
    schedule = torch.optim.lr_scheduler.StepLR(optimizer, 2, 0.5)
    channel_rows, results = [], []
    for step in range(3):
        native_file = native_path / f"bn{step}.bin"
        n = read_bin(native_file)
        hashes[f"native/{native_file.name}"] = digest(native_file)
        batch = read_bin(fixtures / f"batch{step}.bin")
        x, y = tensor(batch["image"]), tensor(batch["label"])
        # A separate double forward/backward starts from the same *current* FP32
        # parameters as the reference at each step, without changing its trajectory.
        double_model = BlockProbe("depthwise").double()
        double_model.load_state_dict(model.state_dict())
        torch.nn.functional.cross_entropy(double_model(x.double()), y).backward()
        oracle = array(double_model.block.conv[0][1].weight.grad)
        # Counterfactual for the small denominator: reduce only the next
        # depthwise BN epsilon, which breaks positive scale invariance.
        double_model.zero_grad(set_to_none=True)
        double_model.block.conv[1][1].eps = 1e-12
        torch.nn.functional.cross_entropy(double_model(x.double()), y).backward()
        tiny_eps_norm = np.linalg.norm(array(double_model.block.conv[0][1].weight.grad))
        optimizer.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(model(x.requires_grad_()), y).backward()
        t = bn.trace
        t["dgamma"] = array(bn.weight.grad)
        trace_path = output / f"torch-bn{step}.bin"
        write_bin(trace_path, t)
        hashes[trace_path.name] = digest(trace_path)
        archived = read_bin(fixtures / f"expected{step}.bin")[KEY]
        n_fp64 = products(n, n["dy"]).sum(axis=AXES)
        t_products = products(t, t["dy"])
        t_fp64 = t_products.sum(axis=AXES)
        # Swap dy first, then x + saved statistics. These differences telescope.
        n_x_t_dy = products(n, t["dy"]).sum(axis=AXES)
        common_torch = fixed_torch_backward(n)
        t_replay = fixed_torch_backward(t)
        n_replay = (
            products(n, n["dy"], normalized_fp32=True).sum(axis=AXES).astype(np.float32)
        )
        if not np.array_equal(n_replay, n["dgamma"]):
            raise ValueError(
                "Native trace is incompatible with the CPU FP32 normalization / FP64 sum."
            )
        if not np.array_equal(t_replay, t["dgamma"]):
            raise ValueError(
                "PyTorch backward did not reproduce this trace on the current CPU."
            )
        baseline = n["dgamma"].astype(np.float64) - t["dgamma"]
        components = {
            "native_minus_fp64": n["dgamma"] - n_fp64,
            "upstream_effect": n_fp64 - n_x_t_dy,
            "input_and_stats_effect": n_x_t_dy - t_fp64,
            "fp64_minus_torch": t_fp64 - t["dgamma"],
        }
        np.testing.assert_allclose(
            sum(components.values()), baseline, atol=3e-18, rtol=0
        )
        for channel in range(oracle.size):
            channel_rows.append(
                dict(
                    step=step,
                    channel=channel,
                    native=n["dgamma"][channel],
                    torch=t["dgamma"][channel],
                    fixture=archived[channel],
                    fp64_native_inputs=n_fp64[channel],
                    fp64_torch_inputs=t_fp64[channel],
                    fp64_native_x_torch_dy=n_x_t_dy[channel],
                    torch_native_inputs=common_torch[channel],
                    fp64_network=oracle[channel],
                    absolute_terms_over_abs_sum=np.abs(t_products[:, channel]).sum()
                    / max(abs(t_fp64[channel]), 1e-30),
                    **{key: vec[channel] for key, vec in components.items()},
                )
            )
        abs_error = np.abs(baseline)
        results.append(
            dict(
                step=step,
                fixture_torch_byte_equal=bool(np.array_equal(archived, t["dgamma"])),
                native_vs_fixture=relative(n["dgamma"], archived),
                native_vs_torch=relative(n["dgamma"], t["dgamma"]),
                reference_norm=float(np.linalg.norm(t["dgamma"].astype(np.float64))),
                delta_norm=float(np.linalg.norm(baseline)),
                max_abs=float(abs_error.max()),
                mean_abs=float(abs_error.mean()),
                p95=float(np.percentile(abs_error, 95)),
                p99=float(np.percentile(abs_error, 99)),
                native_vs_torch_identical_inputs=relative(n["dgamma"], common_torch),
                torch_kernel_native_inputs_vs_torch=relative(common_torch, t["dgamma"]),
                native_vs_fp64_network=relative(n["dgamma"], oracle),
                torch_vs_fp64_network=relative(t["dgamma"], oracle),
                fp64_network_norm=float(np.linalg.norm(oracle)),
                fp64_network_next_bn_eps_1e_12_norm=float(tiny_eps_norm),
                component_l2={
                    key: float(np.linalg.norm(vec)) for key, vec in components.items()
                },
            )
        )
        optimizer.step()
        schedule.step()
    with (output / "channels.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=channel_rows[0])
        writer.writeheader()
        writer.writerows(channel_rows)
    report = dict(
        torch=str(torch.__version__),
        platform=platform.platform(),
        threads=torch.get_num_threads(),
        input_sha256=hashes,
        steps=results,
    )
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path, help="weights/probes/depthwise")
    parser.add_argument(
        "native",
        type=Path,
        help="CPU output of cifar10_validate depthwise ... trace_bn",
    )
    parser.add_argument(
        "output", type=Path, help="new directory for attribution and replay hashes"
    )
    args = parser.parse_args()
    run(args.fixtures, args.native, args.output)
