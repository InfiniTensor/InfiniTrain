"""Compare CPU PyTorch to itself with oneDNN enabled and disabled.

This control cannot replace a reference or produce an InfiniTrain verdict.
"""

import argparse
import json
import tempfile
from pathlib import Path

import torch

from export_pytorch_ref import export_model_alignment
from verify_alignment import summarize_records, verify_model_alignment


def compare_backend(ref: Path) -> dict:
    meta = json.loads((ref / "ref_meta.json").read_text())
    if meta["device"] != "cpu" or meta["torch_version"] != torch.__version__:
        raise ValueError("Expected a CPU reference from this PyTorch version")
    if not torch.backends.mkldnn.is_available():
        raise RuntimeError("This control requires oneDNN support")
    report = {
        "diagnostic_only": True,
        "reference": ref.name,
        "torch_version": torch.__version__,
        "threads": torch.get_num_threads(),
    }
    for enabled in (True, False):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with torch.backends.mkldnn.flags(enabled=enabled):
                actual = export_model_alignment(
                    meta["model"],
                    "cpu",
                    meta["batch_size"],
                    meta["image_size"],
                    meta["num_steps"],
                    meta["lr"],
                    meta["momentum"],
                    meta["weight_decay"],
                    meta["seed"],
                    path,
                )
            for key in (
                "inputs_sha256",
                "init_weights_sha256",
                "deterministic_algorithms",
            ):
                if actual[key] != meta[key]:
                    raise ValueError(f"Control mismatch: {key}")
            (path / "ref_meta.json").rename(path / "actual_meta.json")
            (path / "ref_step0.bin").rename(path / "actual_step0.bin")
            _, records, steps = verify_model_alignment(ref, path, "cpu")
            if enabled:
                if any(r.max_abs != 0 for r in records) or any(
                    s["abs_diff"] != 0 for s in steps
                ):
                    raise ValueError(
                        "Cannot reproduce the default CPU reference exactly"
                    )
                report["baseline_reproduced"] = True
            else:
                report["onednn_disabled"] = summarize_records(records, steps)
                report["multi_step"] = steps
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ref_dirs", nargs="+", type=Path)
    args = parser.parse_args()
    for directory in args.ref_dirs:
        print(json.dumps(compare_backend(directory), allow_nan=False), flush=True)
