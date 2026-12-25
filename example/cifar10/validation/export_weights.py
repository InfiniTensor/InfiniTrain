"""Convert a PyTorch state dict to/from InfiniTrain with verified tensor identity."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from state_bin import read_bin, write_bin


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    if path.suffix == ".bin":
        return read_bin(path)
    if path.suffix == ".safetensors":
        from safetensors.numpy import load_file

        return load_file(path)
    if path.suffix in (".pt", ".pth"):
        import torch

        state = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if not isinstance(state, dict) or not all(
            isinstance(name, str) and isinstance(value, torch.Tensor)
            for name, value in state.items()
        ):
            raise ValueError("Expected a tensor-only PyTorch state dict")
        return {name: value.detach().numpy() for name, value in state.items()}
    raise ValueError(f"Unsupported input format: {path.suffix}")


def write(path, state):
    if path.suffix == ".bin":
        write_bin(path, state)
    elif path.suffix == ".safetensors":
        from safetensors.numpy import save_file

        save_file(state, path)
    else:
        raise ValueError(f"Unsupported output format: {path.suffix}")


def describe(state):
    return {
        name: {
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "sha256": hashlib.sha256(value.tobytes(order="C")).hexdigest(),
        }
        for name, value in sorted(state.items())
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--model", required=True, choices=["resnet18", "mobilenet_v2"])
    parser.add_argument(
        "--key-map", type=Path, help="JSON mapping of source to target names"
    )
    args = parser.parse_args()
    output = args.destination
    manifest = output.with_suffix(output.suffix + ".json")
    if output.exists() or manifest.exists():
        parser.error("Choose a new output path")
    source = read(args.source)
    mapping = (
        json.loads(args.key_map.read_text(encoding="utf-8")) if args.key_map else {}
    )
    if not isinstance(mapping, dict) or not all(
        name in source and isinstance(target, str) and target
        for name, target in mapping.items()
    ):
        parser.error("Key map requires existing source names and nonempty target names")
    if not source:
        parser.error("Source state dict is empty")
    names = {name: mapping.get(name, name) for name in source}
    if len(set(names.values())) != len(names):
        parser.error("Key map would overwrite a tensor")
    state = {
        names[name]: np.asarray(value, order="C") for name, value in source.items()
    }
    expected = describe(state)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        result = Path(work) / output.name
        write(result, state)
        if describe(read(result)) != expected:
            raise ValueError("Export round trip failed to preserve tensor identity")
        metadata = {
            "model": args.model,
            "source_sha256": sha(args.source),
            "output_sha256": sha(result),
            "key_map": names,
            "tensors": expected,
        }
        meta = Path(work) / manifest.name
        meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        # Exclusive creation protects other conversions using the same output name.
        with output.open("xb") as stream, result.open("rb") as payload:
            shutil.copyfileobj(payload, stream)
        with manifest.open("x", encoding="utf-8") as stream:
            stream.write(meta.read_text(encoding="utf-8"))
    print(f"Verified {len(state)} tensors, including model buffers: {output}")


if __name__ == "__main__":
    main()
