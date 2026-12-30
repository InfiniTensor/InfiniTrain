"""Binary CKPT StateDict I/O matching InfiniTrain Checkpoint::SaveStateDictFile."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict

import numpy as np
import torch

CKPT_MAGIC = 0x54504B43  # "CKPT"
CKPT_VERSION = 1

# Must stay in sync with enum class DataType in infini_train/include/datatype.h.
DTYPE_TO_CODE = {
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

CODE_TO_NUMPY = {
    0: np.bool_,
    1: np.uint8,
    2: np.int8,
    3: np.uint16,
    4: np.int16,
    5: np.uint32,
    6: np.int32,
    7: np.uint64,
    8: np.int64,
    10: np.float16,
    11: np.float32,
    12: np.float64,
}


def _tensor_to_bytes(tensor: torch.Tensor) -> tuple[int, bytes]:
    cpu_t = tensor.detach().cpu().contiguous()
    if cpu_t.dtype not in DTYPE_TO_CODE:
        raise ValueError(f"Unsupported torch dtype for CKPT export: {cpu_t.dtype}")
    code = DTYPE_TO_CODE[cpu_t.dtype]
    if cpu_t.dtype == torch.bfloat16:
        raw = cpu_t.view(torch.uint16).numpy().tobytes()
    else:
        raw = cpu_t.numpy().tobytes()
    return code, raw


def save_ckpt_state_dict(path: str | Path, state_dict: Dict[str, torch.Tensor]) -> None:
    """Write a PyTorch state_dict into InfiniTrain CKPT binary format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<III", CKPT_MAGIC, CKPT_VERSION, len(state_dict)))
        for name, tensor in state_dict.items():
            name_bytes = name.encode("utf-8")
            code, raw = _tensor_to_bytes(tensor)
            dims = list(tensor.shape)
            f.write(struct.pack("<I", len(name_bytes)))
            f.write(name_bytes)
            f.write(struct.pack("<bI", code, len(dims)))
            for d in dims:
                f.write(struct.pack("<q", int(d)))
            f.write(struct.pack("<Q", len(raw)))
            f.write(raw)


def load_ckpt_state_dict(path: str | Path) -> Dict[str, torch.Tensor]:
    """Read an InfiniTrain CKPT binary state_dict into PyTorch CPU tensors."""
    in_path = Path(path)
    result: Dict[str, torch.Tensor] = {}
    with in_path.open("rb") as f:
        magic, version, count = struct.unpack("<III", f.read(12))
        if magic != CKPT_MAGIC:
            raise ValueError(f"Invalid CKPT magic {hex(magic)} in {in_path}")
        if version != CKPT_VERSION:
            raise ValueError(f"Unsupported CKPT version {version} in {in_path}")
        for _ in range(count):
            (name_len,) = struct.unpack("<I", f.read(4))
            name = f.read(name_len).decode("utf-8")
            code, ndim = struct.unpack("<bI", f.read(5))
            dims = list(struct.unpack(f"<{ndim}q", f.read(8 * ndim))) if ndim else []
            (num_bytes,) = struct.unpack("<Q", f.read(8))
            raw = f.read(num_bytes)
            if code == 9:  # kBFLOAT16
                arr = np.frombuffer(raw, dtype=np.uint16).copy()
                tensor = torch.from_numpy(arr).view(torch.bfloat16).reshape(dims)
            else:
                np_dtype = CODE_TO_NUMPY[code]
                arr = np.frombuffer(raw, dtype=np_dtype).copy()
                tensor = torch.from_numpy(arr).reshape(dims)
            result[name] = tensor
    return result
