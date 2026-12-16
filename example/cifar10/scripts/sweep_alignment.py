"""Rebuild independent CPU and CUDA references and check the same model inputs."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

from export_pytorch_ref import export_model_alignment
from verify_alignment import summarize_records, verify_model_alignment


def cases():
    for model in ("resnet18", "mobilenetv2"):
        for size in (32, 64):
            for batch in (1, 8, 128):
                yield model, 42, batch, size
        for seed in range(43, 52):
            for batch in (1, 8):
                yield model, seed, batch, 32


def check(binary, root, device, model, seed, batch, size):
    tag = f"{seed}_{model}_{device}_bs{batch}_img{size}"
    torch.use_deterministic_algorithms(device == "cuda")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        ref, actual = Path(tmp) / "ref", Path(tmp) / "actual"
        meta = export_model_alignment(
            model, device, batch, size, 5, 0.1, 0.9, 0.0005, seed, ref
        )
        with (root / f"{tag}.log").open("w") as log:
            subprocess.run(
                [
                    binary,
                    "--mode=align",
                    f"--model={model}",
                    f"--device={device}",
                    f"--align_ref_dir={ref}",
                    f"--align_out_dir={actual}",
                    "--align_steps=5",
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        passed, records, steps = verify_model_alignment(ref, actual, device)
        summary = summarize_records(records, steps)
        if len(steps) != 5 or passed != summary["strict_passed"]:
            raise ValueError(f"Incomplete or inconsistent verification for {tag}")
        result = {
            "strict_passed": passed,
            "summary": summary,
            "reference": meta,
            "records": [asdict(record) for record in records],
            "multi_step": steps,
        }
        (root / f"{tag}.json").write_text(json.dumps(result, allow_nan=False, indent=2))
        print(tag, "PASS" if passed else "FAIL", flush=True)
        return passed, (meta["init_weights_sha256"], meta["inputs_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["INFINI_ALLOW_TF32"] = "0"
    binary = args.binary.resolve(strict=True)
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    pairs = []
    for case in cases():
        cpu_ok, cpu_hashes = check(binary, root, "cpu", *case)
        gpu_ok, gpu_hashes = check(binary, root, "cuda", *case)
        if cpu_hashes != gpu_hashes:
            raise ValueError(f"CPU/CUDA initial state or input mismatch for {case}")
        pairs.append(cpu_ok and gpu_ok)
    if hashlib.sha256(binary.read_bytes()).hexdigest() != digest:
        raise RuntimeError("Binary changed during verification")
    result = {
        "binary_sha256": digest,
        "cpu_threads": torch.get_num_threads(),
        "total_pairs": len(pairs),
        "strict_pairs": sum(pairs),
        "passed": bool(pairs) and all(pairs),
    }
    (root / "summary.json").write_text(json.dumps(result, indent=2))
    print(result)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
