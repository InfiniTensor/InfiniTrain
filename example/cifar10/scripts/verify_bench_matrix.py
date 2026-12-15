"""Check shared-input benchmark pairs after timing and before pipeline PASS."""

import argparse
import json
from pathlib import Path

from benchmark_pytorch import _tensor_pair_sha256
from export_pytorch_ref import compute_state_dict_sha256
from model_configs import load_infinitrain_state_dict
from run_paired_bench import _validated_metric


def verify_pair(pt, it, bundle):
    if pt["framework"] != "pytorch" or it["framework"] != "infinitrain":
        raise ValueError("Expected PyTorch followed by InfiniTrain")
    for field in (
        "device",
        "model",
        "dtype",
        "batch_size",
        "image_size",
        "world_size",
        "seed",
        "input_mode",
        "warmup_steps",
        "bench_steps",
        "grad_scaler",
        "allow_tf32",
    ):
        if pt[field] != it[field]:
            raise ValueError(f"Benchmark mismatch: {field}")
    for row in (pt, it):
        _validated_metric(row, "images_per_sec")
        _validated_metric(row, "ms_per_step")
        if row["finite_ok"] is not True or "last_loss" not in row:
            raise ValueError("Missing benchmark loss or invalid run")
    if it["shared_bundle"] is not True or pt["param_updated"] is not True:
        raise ValueError("Missing shared bundle or parameter update")
    inputs = load_infinitrain_state_dict(bundle / "inputs.bin")
    digest = _tensor_pair_sha256(inputs["step_0.input"], inputs["step_0.target"])
    if digest != pt["input_sha256"]:
        raise ValueError(f"Input hash mismatch: {bundle}")
    weights = load_infinitrain_state_dict(bundle / "init_weights.bin")
    if compute_state_dict_sha256(weights) != pt["init_weights_sha256"]:
        raise ValueError(f"Weight hash mismatch: {bundle}")


def verify_matrix(root, device, warmup, steps):
    paths = [root / f"bench_{device}.jsonl"]
    if device == "cuda":
        paths.append(root / "bench_cuda_tf32.jsonl")
    seen = set()
    for path in paths:
        records = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
        if not records or len(records) % 2:
            raise ValueError(f"Incomplete benchmark pairs: {path}")
        for pt, it in zip(records[::2], records[1::2]):
            if (pt["device"], pt["warmup_steps"], pt["bench_steps"]) != (
                device,
                warmup,
                steps,
            ):
                raise ValueError(f"Unexpected device or timing: {path}")
            name = f"{pt['model']}_{pt['dtype']}_bs{pt['batch_size']}_tf32{int(pt['allow_tf32'])}"
            if name in seen:
                raise ValueError(f"Duplicate benchmark: {name}")
            verify_pair(pt, it, root / "bench_inputs" / name)
            seen.add(name)
    expected = set()
    for model in ("resnet18", "mobilenetv2"):
        expected.update(f"{model}_float32_bs{bs}_tf320" for bs in (32, 64, 128, 256))
        if device == "cuda":
            expected.add(f"{model}_float32_bs128_tf321")
            expected.update(
                f"{model}_{dt}_bs128_tf320" for dt in ("bfloat16", "float16")
            )
    if seen != expected:
        raise ValueError(f"Unexpected or missing benchmarks: {sorted(expected ^ seen)}")
    print(f"Verified {len(seen)} benchmark pairs and shared bundles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("device", choices=["cpu", "cuda"])
    parser.add_argument("warmup", type=int)
    parser.add_argument("steps", type=int)
    args = parser.parse_args()
    verify_matrix(args.root, args.device, args.warmup, args.steps)
