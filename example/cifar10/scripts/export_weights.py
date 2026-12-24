"""Export and load PyTorch state dicts in InfiniTrain's native .bin format.

Mirrors Checkpoint::SaveStateDict / LoadStateDict in
infini_train/src/checkpoint/checkpoint.cc and DataType enum values in
infini_train/include/datatype.h.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from pytorch_models import DEFAULT_CONFIG_PATH, build_model

CKPT_MAGIC = 0x54504B43  # "CKPT"
CKPT_VERSION = 1

# Exact enum values from infini_train/include/datatype.h (DataType : int8_t).
TORCH_TO_INFINI_DTYPE: dict[torch.dtype, int] = {
    torch.bool: 0,
    torch.uint8: 1,
    torch.int8: 2,
    torch.int16: 4,
    torch.int32: 6,
    torch.int64: 8,
    torch.bfloat16: 9,
    torch.float16: 10,
    torch.float32: 11,
    torch.float64: 12,
}

INFINI_TO_TORCH_DTYPE: dict[int, torch.dtype] = {
    v: k for k, v in TORCH_TO_INFINI_DTYPE.items()
}

INFINI_TO_NUMPY_DTYPE: dict[int, np.dtype] = {
    0: np.dtype(np.bool_),
    1: np.dtype(np.uint8),
    2: np.dtype(np.int8),
    4: np.dtype(np.int16),
    6: np.dtype(np.int32),
    8: np.dtype(np.int64),
    10: np.dtype(np.float16),
    11: np.dtype(np.float32),
    12: np.dtype(np.float64),
}


def save_state_dict_bin(
    path: str | Path, state_dict: Mapping[str, torch.Tensor]
) -> None:
    """Writes a mapping of name -> tensor to InfiniTrain's Checkpoint .bin format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items = list(state_dict.items())

    with out_path.open("wb") as f:
        f.write(struct.pack("<III", CKPT_MAGIC, CKPT_VERSION, len(items)))
        for name, tensor in items:
            name_bytes = name.encode("utf-8")
            f.write(struct.pack("<I", len(name_bytes)))
            f.write(name_bytes)

            t = tensor.detach().cpu().contiguous()
            if t.dtype not in TORCH_TO_INFINI_DTYPE:
                raise ValueError(f"Unsupported dtype {t.dtype} for tensor '{name}'")
            dtype_code = TORCH_TO_INFINI_DTYPE[t.dtype]
            f.write(struct.pack("<b", dtype_code))

            dims = list(t.shape)
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<q", int(d)))

            if t.dtype == torch.bfloat16:
                raw = t.view(torch.uint16).numpy().tobytes()
            else:
                raw = t.numpy().tobytes()
            f.write(struct.pack("<Q", len(raw)))
            f.write(raw)


def _read_exact(f, n: int, desc: str, path: Path) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise ValueError(
            f"Truncated {desc} in {path} (expected {n} bytes, got {len(data)})"
        )
    return data


def load_state_dict_bin(path: str | Path) -> dict[str, torch.Tensor]:
    """Reads an InfiniTrain Checkpoint .bin state dict file into CPU PyTorch tensors."""
    in_path = Path(path)
    result: dict[str, torch.Tensor] = {}

    with in_path.open("rb") as f:
        header = _read_exact(f, 12, "checkpoint header", in_path)
        magic, version, count = struct.unpack("<III", header)
        if magic != CKPT_MAGIC:
            raise ValueError(f"Invalid magic 0x{magic:08x} in {in_path}")
        if version != CKPT_VERSION:
            raise ValueError(f"Unsupported version {version} in {in_path}")

        for _ in range(count):
            (name_len,) = struct.unpack(
                "<I", _read_exact(f, 4, "tensor name length", in_path)
            )
            name = _read_exact(f, name_len, "tensor name", in_path).decode("utf-8")
            (dtype_code,) = struct.unpack(
                "<b", _read_exact(f, 1, f"dtype for '{name}'", in_path)
            )
            if dtype_code not in INFINI_TO_TORCH_DTYPE:
                raise ValueError(
                    f"Unsupported InfiniTrain dtype code {dtype_code} for '{name}'"
                )
            (ndim,) = struct.unpack(
                "<I", _read_exact(f, 4, f"ndim for '{name}'", in_path)
            )
            dims = (
                list(
                    struct.unpack(
                        f"<{ndim}q",
                        _read_exact(f, 8 * ndim, f"dims for '{name}'", in_path),
                    )
                )
                if ndim > 0
                else []
            )
            (byte_size,) = struct.unpack(
                "<Q", _read_exact(f, 8, f"byte_size for '{name}'", in_path)
            )
            raw = _read_exact(f, byte_size, f"payload for '{name}'", in_path)

            if dtype_code == 9:  # kBFLOAT16
                arr = np.frombuffer(raw, dtype=np.uint16).copy()
                tensor = torch.from_numpy(arr).view(torch.bfloat16).reshape(dims)
            else:
                np_dtype = INFINI_TO_NUMPY_DTYPE[dtype_code]
                arr = np.frombuffer(raw, dtype=np_dtype).copy()
                tensor = torch.from_numpy(arr).reshape(dims)
            result[name] = tensor

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export PyTorch CIFAR-10 model weights to InfiniTrain .bin format."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["resnet18", "mobilenet_v2"],
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to shared model_config.json",
    )
    parser.add_argument(
        "--width_mult",
        type=float,
        default=None,
        help="Optional MobileNetV2 width multiplier override",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .bin path (default: example/cifar10/weights/<model>.bin)",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    model = build_model(args.model, config_path=args.config, width_mult=args.width_mult)
    output_path = (
        args.output
        if args.output is not None
        else Path(__file__).resolve().parent.parent / "weights" / f"{args.model}.bin"
    )
    save_state_dict_bin(output_path, model.state_dict())
    print(
        f"Exported {args.model} ({len(model.state_dict())} tensors, "
        f"{sum(p.numel() for p in model.parameters())} params) -> {output_path}"
    )


if __name__ == "__main__":
    main()
