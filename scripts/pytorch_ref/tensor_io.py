#!/usr/bin/env python3
"""Zero-dependency `.itbin` (`.bin`) & `.safetensors` I/O for InfiniTrain <-> PyTorch alignment.

Supports BOTH:
  1. `.itbin` / `.bin` single-tensor binary format (`MAGIC = b"ITBN"`, ~35-line C++17 reader/writer)
  2. `.safetensors` multi-tensor archive format (official spec Section 六 recommends `.safetensors` or `.bin`
     stored under `example/cifar10/weights/`, implemented here in pure Python with ZERO extra pip deps!)

Binary Layout (`.itbin`, little-endian on disk)
===============================================
Offset  Size        Type          Description
------  ----------  ------------  ----------------------------------------------------
0       4 bytes     char[4]       Magic bytes: ASCII "ITBN" (0x49, 0x54, 0x42, 0x4E)
4       4 bytes     uint32        Format version = 1
8       4 bytes     uint32        Data type enum code (see DTypeCode below)
12      4 bytes     uint32        Number of dimensions `ndim` (0 for scalar tensor)
16      8 * ndim    int64[ndim]   Shape array (empty when ndim == 0 -> numel == 1)
16+8*N  numel*bpe   uint8[...]    Raw little-endian C-contiguous (row-major) data

DTypeCode Mapping
-----------------
  0 : float32   (4 bytes, IEEE-754 binary32)   | safetensors: "F32"
  1 : float16   (2 bytes, IEEE-754 binary16)   | safetensors: "F16"
  2 : bfloat16  (2 bytes, brain-float16 bits)  | safetensors: "BF16"
  3 : float64   (8 bytes, IEEE-754 binary64)   | safetensors: "F64"
  4 : int32     (4 bytes, signed int32)        | safetensors: "I32"
  5 : int64     (8 bytes, signed int64)        | safetensors: "I64"
  6 : uint8     (1 byte,  unsigned int8)       | safetensors: "U8"
  7 : bool      (1 byte,  0 or 1)              | safetensors: "BOOL"

Minimal Zero-Dependency C++17 Reader/Writer (`itbin_io.hpp`, ~35 lines)
=======================================================================
```cpp
#pragma once
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace itbin {
enum DType : uint32_t {
    kFloat32 = 0, kFloat16 = 1, kBFloat16 = 2, kFloat64 = 3,
    kInt32 = 4,   kInt64 = 5,   kUInt8 = 6,    kBool = 7
};
inline size_t ByteSize(uint32_t dt) {
    static constexpr size_t kSizes[] = {4, 2, 2, 8, 4, 8, 1, 1};
    if (dt > 7) throw std::runtime_error("Unsupported .itbin dtype");
    return kSizes[dt];
}
struct RawTensor {
    uint32_t dtype = kFloat32;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
    template <typename T> const T* data() const { return reinterpret_cast<const T*>(bytes.data()); }
    template <typename T> T* data() { return reinterpret_cast<T*>(bytes.data()); }
};
inline RawTensor Load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open .itbin: " + path);
    char magic[4]; uint32_t ver = 0, dt = 0, ndim = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&dt), 4);
    f.read(reinterpret_cast<char*>(&ndim), 4);
    if (!f || std::memcmp(magic, "ITBN", 4) != 0 || ver != 1)
        throw std::runtime_error("Invalid .itbin header: " + path);
    RawTensor t{dt, std::vector<int64_t>(ndim), {}};
    if (ndim > 0) f.read(reinterpret_cast<char*>(t.shape.data()), ndim * sizeof(int64_t));
    size_t numel = 1;
    for (int64_t d : t.shape) numel *= static_cast<size_t>(d);
    t.bytes.resize(numel * ByteSize(dt));
    if (!t.bytes.empty()) f.read(reinterpret_cast<char*>(t.bytes.data()), t.bytes.size());
    if (!f) throw std::runtime_error("Truncated .itbin payload: " + path);
    return t;
}
inline void Save(const std::string& path, const void* data, uint32_t dt,
                 const std::vector<int64_t>& shape) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Cannot write .itbin: " + path);
    uint32_t ver = 1, ndim = static_cast<uint32_t>(shape.size());
    f.write("ITBN", 4);
    f.write(reinterpret_cast<const char*>(&ver), 4);
    f.write(reinterpret_cast<const char*>(&dt), 4);
    f.write(reinterpret_cast<const char*>(&ndim), 4);
    if (ndim > 0) f.write(reinterpret_cast<const char*>(shape.data()), ndim * sizeof(int64_t));
    size_t numel = 1;
    for (int64_t d : shape) numel *= static_cast<size_t>(d);
    size_t nbytes = numel * ByteSize(dt);
    if (nbytes > 0) f.write(reinterpret_cast<const char*>(data), nbytes);
    if (!f) throw std::runtime_error("Failed writing .itbin: " + path);
}
}  // namespace itbin
```
"""

from __future__ import annotations

import argparse
from enum import IntEnum
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
from typing import Any, Dict, Mapping, Sequence, Tuple, Union

import numpy as np

try:
    import torch  # type: ignore
except ImportError:
    torch = None  # type: ignore


MAGIC = b"ITBN"
FORMAT_VERSION = 1
HEADER_STRUCT = struct.Struct("<4sIII")  # magic, version, dtype, ndim
SAFETENSORS_LEN_STRUCT = struct.Struct("<Q")


class DTypeCode(IntEnum):
    FLOAT32 = 0
    FLOAT16 = 1
    BFLOAT16 = 2
    FLOAT64 = 3
    INT32 = 4
    INT64 = 5
    UINT8 = 6
    BOOL = 7


_DTYPE_TO_NUMPY: Dict[DTypeCode, np.dtype] = {
    DTypeCode.FLOAT32: np.dtype("<f4"),
    DTypeCode.FLOAT16: np.dtype("<f2"),
    DTypeCode.BFLOAT16: np.dtype("<u2"),  # raw bf16 bit pattern when loaded in NumPy
    DTypeCode.FLOAT64: np.dtype("<f8"),
    DTypeCode.INT32: np.dtype("<i4"),
    DTypeCode.INT64: np.dtype("<i8"),
    DTypeCode.UINT8: np.dtype("|u1"),
    DTypeCode.BOOL: np.dtype("|b1"),
}

_NUMPY_KIND_SIZE_TO_CODE: Dict[Tuple[str, int], DTypeCode] = {
    ("f", 4): DTypeCode.FLOAT32,
    ("f", 2): DTypeCode.FLOAT16,
    ("f", 8): DTypeCode.FLOAT64,
    ("i", 4): DTypeCode.INT32,
    ("i", 8): DTypeCode.INT64,
    ("u", 1): DTypeCode.UINT8,
    ("b", 1): DTypeCode.BOOL,
}

DTYPE_NAMES: Dict[DTypeCode, str] = {
    DTypeCode.FLOAT32: "float32",
    DTypeCode.FLOAT16: "float16",
    DTypeCode.BFLOAT16: "bfloat16",
    DTypeCode.FLOAT64: "float64",
    DTypeCode.INT32: "int32",
    DTypeCode.INT64: "int64",
    DTypeCode.UINT8: "uint8",
    DTypeCode.BOOL: "bool",
}

_CODE_TO_SAFETENSORS_DTYPE: Dict[DTypeCode, str] = {
    DTypeCode.FLOAT32: "F32",
    DTypeCode.FLOAT16: "F16",
    DTypeCode.BFLOAT16: "BF16",
    DTypeCode.FLOAT64: "F64",
    DTypeCode.INT32: "I32",
    DTypeCode.INT64: "I64",
    DTypeCode.UINT8: "U8",
    DTypeCode.BOOL: "BOOL",
}

_SAFETENSORS_DTYPE_TO_CODE: Dict[str, DTypeCode] = {
    v: k for k, v in _CODE_TO_SAFETENSORS_DTYPE.items()
}


def bf16_uint16_to_fp32(raw_u16: np.ndarray) -> np.ndarray:
    """Convert raw uint16 BFloat16 bit patterns to IEEE-754 float32 in pure NumPy."""
    u32 = raw_u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def fp32_to_bf16_uint16(arr_f32: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even conversion from float32 to raw uint16 BFloat16 bits."""
    f32 = np.asarray(arr_f32, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = np.isnan(f32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = ((u32 + rounding_bias) >> 16).astype(np.uint16)
    if np.any(is_nan):
        rounded = np.where(is_nan, np.uint16(0x7FC0), rounded)
    return rounded


def _is_torch_tensor(obj: Any) -> bool:
    return torch is not None and isinstance(obj, torch.Tensor)


def _tensor_to_raw_parts(
    tensor: Any,
    *,
    dtype_override: DTypeCode | None = None,
) -> Tuple[DTypeCode, Tuple[int, ...], bytes]:
    """Normalize a torch.Tensor, np.ndarray, or Python scalar into (dtype, shape, raw_bytes)."""
    if _is_torch_tensor(tensor):
        t = tensor.detach().cpu().contiguous()
        shape = tuple(int(d) for d in t.shape)
        torch_map = {
            torch.float32: DTypeCode.FLOAT32,
            torch.float16: DTypeCode.FLOAT16,
            torch.bfloat16: DTypeCode.BFLOAT16,
            torch.float64: DTypeCode.FLOAT64,
            torch.int32: DTypeCode.INT32,
            torch.int64: DTypeCode.INT64,
            torch.uint8: DTypeCode.UINT8,
            torch.bool: DTypeCode.BOOL,
        }
        if t.dtype not in torch_map:
            raise TypeError(f"Unsupported torch.dtype for .itbin: {t.dtype}")
        code = dtype_override if dtype_override is not None else torch_map[t.dtype]
        if t.dtype == torch.bfloat16:
            arr = t.view(torch.uint16).numpy().astype("<u2", copy=False)
        else:
            np_dt = _DTYPE_TO_NUMPY[code]
            arr = np.ascontiguousarray(t.numpy(), dtype=np_dt)
        return code, shape, arr.tobytes(order="C")

    if isinstance(tensor, (float, int, bool, np.number)):
        arr = np.asarray(tensor)
    elif isinstance(tensor, np.ndarray):
        arr = tensor
    else:
        arr = np.asarray(tensor)

    shape = tuple(int(d) for d in arr.shape)
    if dtype_override == DTypeCode.BFLOAT16:
        if arr.dtype == np.uint16:
            bf16_arr = np.ascontiguousarray(arr, dtype="<u2")
        else:
            bf16_arr = np.ascontiguousarray(fp32_to_bf16_uint16(arr), dtype="<u2")
        return DTypeCode.BFLOAT16, shape, bf16_arr.tobytes(order="C")

    if dtype_override is not None:
        code = DTypeCode(dtype_override)
    else:
        key = (arr.dtype.kind, arr.dtype.itemsize)
        if key not in _NUMPY_KIND_SIZE_TO_CODE:
            raise TypeError(
                f"Unsupported numpy dtype for .itbin: {arr.dtype} (kind={arr.dtype.kind}, size={arr.dtype.itemsize})"
            )
        code = _NUMPY_KIND_SIZE_TO_CODE[key]

    np_dt = _DTYPE_TO_NUMPY[code]
    contig = np.ascontiguousarray(arr, dtype=np_dt)
    return code, shape, contig.tobytes(order="C")


def _raw_parts_to_array_or_torch(
    code: DTypeCode,
    shape: Tuple[int, ...],
    buf: bytes,
    offset: int,
    *,
    as_torch: bool = False,
    bf16_as_fp32_in_numpy: bool = True,
) -> Any:
    np_dt = _DTYPE_TO_NUMPY[code]
    numel = math.prod(shape) if len(shape) > 0 else 1
    arr = (
        np.frombuffer(buf, dtype=np_dt, count=numel, offset=offset)
        .copy()
        .reshape(shape)
    )
    if as_torch:
        if torch is None:
            raise RuntimeError("as_torch=True requires PyTorch to be installed.")
        if code == DTypeCode.BFLOAT16:
            return torch.from_numpy(arr.view(np.uint16)).view(torch.bfloat16).clone()
        native_arr = arr.astype(arr.dtype.newbyteorder("="), copy=False)
        return torch.from_numpy(native_arr).clone()
    if code == DTypeCode.BFLOAT16 and bf16_as_fp32_in_numpy:
        return bf16_uint16_to_fp32(arr)
    return arr.astype(arr.dtype.newbyteorder("="), copy=False)


def save_itbin(
    path: Union[str, Path],
    tensor: Any,
    *,
    dtype_override: DTypeCode | None = None,
) -> Dict[str, Any]:
    """Save a tensor (`torch.Tensor`, `np.ndarray`, or scalar) to `.itbin` (or `.bin`) format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    code, shape, payload = _tensor_to_raw_parts(tensor, dtype_override=dtype_override)
    for dim in shape:
        if dim < 0:
            raise ValueError(f"Negative tensor dimension not allowed: {shape}")
    numel = math.prod(shape) if len(shape) > 0 else 1
    expected_bytes = numel * _DTYPE_TO_NUMPY[code].itemsize
    if len(payload) != expected_bytes:
        raise AssertionError(
            f"Internal .itbin payload length mismatch: got {len(payload)}, expected {expected_bytes}"
        )

    header = HEADER_STRUCT.pack(MAGIC, FORMAT_VERSION, int(code), len(shape))
    shape_bytes = struct.pack(f"<{len(shape)}q", *shape) if shape else b""
    with out_path.open("wb") as f:
        f.write(header)
        if shape_bytes:
            f.write(shape_bytes)
        if payload:
            f.write(payload)

    return {
        "file": out_path.name,
        "dtype": DTYPE_NAMES[code],
        "dtype_code": int(code),
        "shape": list(shape),
        "numel": int(numel),
        "nbytes": int(len(header) + len(shape_bytes) + len(payload)),
    }


def read_itbin_header(path: Union[str, Path]) -> Dict[str, Any]:
    """Read only the `.itbin` header without loading tensor payload into memory."""
    in_path = Path(path)
    with in_path.open("rb") as f:
        raw_hdr = f.read(HEADER_STRUCT.size)
        if len(raw_hdr) != HEADER_STRUCT.size:
            raise ValueError(f"Truncated .itbin header in {in_path}")
        magic, version, dtype_val, ndim = HEADER_STRUCT.unpack(raw_hdr)
        if magic != MAGIC:
            raise ValueError(f"Invalid .itbin magic {magic!r} in {in_path}")
        if version != FORMAT_VERSION:
            raise ValueError(f"Unsupported .itbin version {version} in {in_path}")
        try:
            code = DTypeCode(dtype_val)
        except ValueError as exc:
            raise ValueError(
                f"Unsupported .itbin dtype code {dtype_val} in {in_path}"
            ) from exc

        shape: Tuple[int, ...] = ()
        if ndim > 0:
            shape_raw = f.read(8 * ndim)
            if len(shape_raw) != 8 * ndim:
                raise ValueError(f"Truncated .itbin shape array in {in_path}")
            shape = struct.unpack(f"<{ndim}q", shape_raw)

    numel = math.prod(shape) if ndim > 0 else 1
    return {
        "dtype": DTYPE_NAMES[code],
        "dtype_code": int(code),
        "ndim": int(ndim),
        "shape": list(shape),
        "numel": int(numel),
        "payload_bytes": int(numel * _DTYPE_TO_NUMPY[code].itemsize),
    }


def load_itbin(
    path: Union[str, Path],
    *,
    as_torch: bool = False,
    bf16_as_fp32_in_numpy: bool = True,
) -> Any:
    """Load an `.itbin` file as `np.ndarray` (default) or `torch.Tensor` (`as_torch=True`)."""
    in_path = Path(path)
    data = in_path.read_bytes()
    if len(data) < HEADER_STRUCT.size:
        raise ValueError(f"File too small to be .itbin: {in_path} ({len(data)} bytes)")

    magic, version, dtype_val, ndim = HEADER_STRUCT.unpack_from(data, 0)
    if magic != MAGIC:
        raise ValueError(f"Invalid .itbin magic {magic!r} in {in_path}")
    if version != FORMAT_VERSION:
        raise ValueError(f"Unsupported .itbin version {version} in {in_path}")
    try:
        code = DTypeCode(dtype_val)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported .itbin dtype code {dtype_val} in {in_path}"
        ) from exc

    offset = HEADER_STRUCT.size
    shape_bytes_len = 8 * ndim
    if len(data) < offset + shape_bytes_len:
        raise ValueError(f"Truncated .itbin shape metadata in {in_path}")
    shape = struct.unpack_from(f"<{ndim}q", data, offset) if ndim > 0 else ()
    for dim in shape:
        if dim < 0:
            raise ValueError(f"Negative dimension in .itbin {in_path}: {shape}")
    offset += shape_bytes_len

    np_dt = _DTYPE_TO_NUMPY[code]
    numel = math.prod(shape) if ndim > 0 else 1
    expected_payload = numel * np_dt.itemsize
    actual_payload = len(data) - offset
    if actual_payload != expected_payload:
        raise ValueError(
            f"Payload byte count mismatch in {in_path}: got {actual_payload}, expected {expected_payload} "
            f"for shape={shape}, dtype={DTYPE_NAMES[code]}"
        )

    return _raw_parts_to_array_or_torch(
        code,
        shape,
        data,
        offset,
        as_torch=as_torch,
        bf16_as_fp32_in_numpy=bf16_as_fp32_in_numpy,
    )


def save_safetensors(
    path: Union[str, Path],
    tensors: Mapping[str, Any],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Zero-dependency writer for standard HuggingFace `.safetensors` files (per spec Section 六)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header_obj: Dict[str, Any] = {}
    if metadata:
        # Safetensors specification requires __metadata__ values to be strings
        header_obj["__metadata__"] = {
            str(k): (v if isinstance(v, str) else json.dumps(v))
            for k, v in metadata.items()
        }

    payloads = []
    cursor = 0
    for key in sorted(tensors.keys()):
        code, shape, raw = _tensor_to_raw_parts(tensors[key])
        end = cursor + len(raw)
        header_obj[key] = {
            "dtype": _CODE_TO_SAFETENSORS_DTYPE[code],
            "shape": list(shape),
            "data_offsets": [cursor, end],
        }
        payloads.append(raw)
        cursor = end

    header_json = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment with spaces per safetensors convention
    pad_len = (8 - (len(header_json) % 8)) % 8
    if pad_len:
        header_json += b" " * pad_len

    with out_path.open("wb") as f:
        f.write(SAFETENSORS_LEN_STRUCT.pack(len(header_json)))
        f.write(header_json)
        for chunk in payloads:
            if chunk:
                f.write(chunk)
    return out_path


def load_safetensors(
    path: Union[str, Path],
    *,
    as_torch: bool = False,
    bf16_as_fp32_in_numpy: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Zero-dependency reader for standard `.safetensors` files."""
    in_path = Path(path)
    data = in_path.read_bytes()
    if len(data) < 8:
        raise ValueError(f"Invalid .safetensors file (too short): {in_path}")
    (hdr_len,) = SAFETENSORS_LEN_STRUCT.unpack_from(data, 0)
    hdr_end = 8 + hdr_len
    if len(data) < hdr_end:
        raise ValueError(f"Truncated .safetensors header in {in_path}")
    header_obj = json.loads(data[8:hdr_end].decode("utf-8"))
    meta: Dict[str, str] = dict(header_obj.pop("__metadata__", {}) or {})

    tensors: Dict[str, Any] = {}
    for key, info in header_obj.items():
        st_dt = info["dtype"]
        if st_dt not in _SAFETENSORS_DTYPE_TO_CODE:
            raise ValueError(f"Unsupported safetensors dtype {st_dt!r} for key {key!r}")
        code = _SAFETENSORS_DTYPE_TO_CODE[st_dt]
        shape = tuple(int(d) for d in info["shape"])
        begin, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        expected = (math.prod(shape) if len(shape) > 0 else 1) * _DTYPE_TO_NUMPY[
            code
        ].itemsize
        if end - begin != expected or hdr_end + end > len(data):
            raise ValueError(
                f"Invalid data_offsets {[begin, end]} for key {key!r} in {in_path}"
            )
        tensors[key] = _raw_parts_to_array_or_torch(
            code,
            shape,
            data,
            hdr_end + begin,
            as_torch=as_torch,
            bf16_as_fp32_in_numpy=bf16_as_fp32_in_numpy,
        )
    return tensors, meta


def sanitize_tensor_filename(name: str, ext: str = ".itbin") -> str:
    """Map logical tensor key (e.g. `layer1.0.conv1.weight`) to safe filename."""
    safe = name.strip().replace("/", "__").replace("\\", "__").replace(":", "_")
    if not safe.endswith(ext):
        safe = f"{safe}{ext}"
    return safe


def save_itbin_bundle(
    directory: Union[str, Path],
    tensors: Mapping[str, Any],
    *,
    extra_metadata: Mapping[str, Any] | None = None,
    also_save_safetensors: bool = False,
    ext: str = ".bin",
) -> Path:
    """Save named tensors into `directory` as ITBN files + `manifest.json` (+ optional `bundle.safetensors`).

    Per-tensor files use the ITBN layout. They get the `.bin` extension by default, since the official
    spec (Section 六) says alignment data should be `.safetensors` or `.bin`. Readers (Python
    `load_itbin_bundle`, C++ `cifar10::LoadItbinBundle`) look up file names in `manifest.json`, so the
    extension doesn't matter to them. `bundle.safetensors` duplicates every tensor, so it is opt-in to
    halve disk use.
    """
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: Dict[str, Any] = {}
    for key, val in tensors.items():
        fname = sanitize_tensor_filename(key, ext)
        meta = save_itbin(out_dir / fname, val)
        entries[key] = meta

    if also_save_safetensors:
        save_safetensors(
            out_dir / "bundle.safetensors", tensors, metadata=extra_metadata
        )

    manifest = {
        "format": "itbin_bundle_v1",
        "safetensors_file": "bundle.safetensors" if also_save_safetensors else None,
        "metadata": dict(extra_metadata or {}),
        "tensors": entries,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest_path


def load_itbin_bundle(
    path_or_dir: Union[str, Path],
    *,
    as_torch: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load a bundle from `.itbin` directory, `manifest.json`, OR a `.safetensors` file directly."""
    p = Path(path_or_dir)
    if p.is_file() and p.suffix == ".safetensors":
        return load_safetensors(p, as_torch=as_torch)

    in_dir = p
    manifest_path = in_dir / "manifest.json"
    tensors: Dict[str, Any] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, info in manifest.get("tensors", {}).items():
            tensors[key] = load_itbin(in_dir / info["file"], as_torch=as_torch)
        return tensors, manifest.get("metadata", {})

    if (in_dir / "bundle.safetensors").is_file() and not any(in_dir.glob("*.itbin")):
        return load_safetensors(in_dir / "bundle.safetensors", as_torch=as_torch)

    for fp in sorted(list(in_dir.glob("*.itbin")) + list(in_dir.glob("*.bin"))):
        tensors[fp.stem] = load_itbin(fp, as_torch=as_torch)
    return tensors, {}


CPP_HEADER_SNIPPET = """\
#pragma once
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace itbin {
enum DType : uint32_t {
    kFloat32 = 0, kFloat16 = 1, kBFloat16 = 2, kFloat64 = 3,
    kInt32 = 4,   kInt64 = 5,   kUInt8 = 6,    kBool = 7
};
inline size_t ByteSize(uint32_t dt) {
    static constexpr size_t kSizes[] = {4, 2, 2, 8, 4, 8, 1, 1};
    if (dt > 7) throw std::runtime_error("Unsupported .itbin dtype");
    return kSizes[dt];
}
struct RawTensor {
    uint32_t dtype = kFloat32;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
    template <typename T> const T* data() const { return reinterpret_cast<const T*>(bytes.data()); }
    template <typename T> T* data() { return reinterpret_cast<T*>(bytes.data()); }
};
inline RawTensor Load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open .itbin: " + path);
    char magic[4]; uint32_t ver = 0, dt = 0, ndim = 0;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&ver), 4);
    f.read(reinterpret_cast<char*>(&dt), 4);
    f.read(reinterpret_cast<char*>(&ndim), 4);
    if (!f || std::memcmp(magic, "ITBN", 4) != 0 || ver != 1)
        throw std::runtime_error("Invalid .itbin header: " + path);
    RawTensor t{dt, std::vector<int64_t>(ndim), {}};
    if (ndim > 0) f.read(reinterpret_cast<char*>(t.shape.data()), ndim * sizeof(int64_t));
    size_t numel = 1;
    for (int64_t d : t.shape) numel *= static_cast<size_t>(d);
    t.bytes.resize(numel * ByteSize(dt));
    if (!t.bytes.empty()) f.read(reinterpret_cast<char*>(t.bytes.data()), t.bytes.size());
    if (!f) throw std::runtime_error("Truncated .itbin payload: " + path);
    return t;
}
inline void Save(const std::string& path, const void* data, uint32_t dt,
                 const std::vector<int64_t>& shape) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Cannot write .itbin: " + path);
    uint32_t ver = 1, ndim = static_cast<uint32_t>(shape.size());
    f.write("ITBN", 4);
    f.write(reinterpret_cast<const char*>(&ver), 4);
    f.write(reinterpret_cast<const char*>(&dt), 4);
    f.write(reinterpret_cast<const char*>(&ndim), 4);
    if (ndim > 0) f.write(reinterpret_cast<const char*>(shape.data()), ndim * sizeof(int64_t));
    size_t numel = 1;
    for (int64_t d : shape) numel *= static_cast<size_t>(d);
    size_t nbytes = numel * ByteSize(dt);
    if (nbytes > 0) f.write(reinterpret_cast<const char*>(data), nbytes);
    if (!f) throw std::runtime_error("Failed writing .itbin: " + path);
}
}  // namespace itbin
"""


def run_self_test() -> None:
    """Deterministic unit tests covering `.itbin`, `.safetensors`, all dtypes, scalars, and errors."""
    rng = np.random.default_rng(2026)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        cases: Sequence[Tuple[str, np.ndarray, DTypeCode | None]] = [
            ("scalar_loss", np.array(2.3025851, dtype=np.float32), None),
            ("nchw_fp32", rng.standard_normal((2, 3, 8, 8), dtype=np.float32), None),
            (
                "fp16_weights",
                rng.standard_normal((16, 3, 3, 3)).astype(np.float16),
                None,
            ),
            (
                "bf16_act",
                np.array([-3.5, 0.0, 1.25, 42.0], dtype=np.float32),
                DTypeCode.BFLOAT16,
            ),
            ("fp64_stats", rng.standard_normal((64,), dtype=np.float64), None),
            ("int32_idx", np.arange(12, dtype=np.int32).reshape(3, 4), None),
            ("int64_labels", np.array([0, 9, 3, 7, 1], dtype=np.int64), None),
            ("uint8_rng", np.array([0, 127, 255], dtype=np.uint8), None),
            (
                "bool_mask",
                np.array([[True, False], [False, True]], dtype=np.bool_),
                None,
            ),
            ("empty_dim", np.zeros((0, 4), dtype=np.float32), None),
        ]

        for name, arr, override in cases:
            fpath = tmp_dir / f"{name}.itbin"
            meta = save_itbin(fpath, arr, dtype_override=override)
            hdr = read_itbin_header(fpath)
            assert hdr["shape"] == list(arr.shape), f"Shape mismatch for {name}"
            assert hdr["dtype_code"] == meta["dtype_code"], f"DType mismatch for {name}"
            loaded = load_itbin(fpath)
            assert loaded.shape == arr.shape, f"Loaded shape mismatch for {name}"
            if override == DTypeCode.BFLOAT16:
                np.testing.assert_allclose(loaded, arr, rtol=1e-2, atol=1e-2)
            else:
                np.testing.assert_array_equal(loaded, arr)

        # Bundle + .safetensors dual round-trip test
        bundle_dir = tmp_dir / "bundle"
        orig_dict = {
            "conv1.weight": rng.standard_normal((8, 3, 3, 3), dtype=np.float32),
            "labels": np.array([1, 5, 9], dtype=np.int64),
            "loss": np.array(1.2345, dtype=np.float32),
        }
        save_itbin_bundle(
            bundle_dir,
            orig_dict,
            extra_metadata={"step": 1, "model": "resnet18"},
            also_save_safetensors=True,
        )
        assert (
            bundle_dir / "conv1.weight.bin"
        ).is_file(), "default bundle extension must be .bin"
        loaded_bundle, loaded_meta = load_itbin_bundle(bundle_dir)
        assert loaded_meta["model"] == "resnet18"
        assert set(loaded_bundle.keys()) == set(orig_dict.keys())
        st_loaded, st_meta = load_safetensors(bundle_dir / "bundle.safetensors")
        assert st_meta["model"] == "resnet18"
        for k in orig_dict:
            np.testing.assert_array_equal(st_loaded[k], orig_dict[k])

        # Corrupt magic rejection test
        bad_path = tmp_dir / "bad.itbin"
        bad_path.write_bytes(b"NOPE" + b"\x00" * 12)
        try:
            load_itbin(bad_path)
            raise AssertionError("Expected ValueError on corrupt magic")
        except ValueError:
            pass

    print(
        "[PASS] tensor_io.py self-test passed (.itbin + .safetensors, all dtypes, scalars, bundles)."
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect or test .itbin / .safetensors tensor files."
    )
    parser.add_argument(
        "--self-test", action="store_true", help="Run built-in unit tests."
    )
    parser.add_argument(
        "--emit-cpp-header",
        action="store_true",
        help="Print C++17 itbin_io.hpp snippet.",
    )
    parser.add_argument(
        "--inspect",
        type=Path,
        help="Inspect header and summary stats of a tensor file.",
    )
    args = parser.parse_args(argv)

    if args.emit_cpp_header:
        print(CPP_HEADER_SNIPPET)
        return 0
    if args.self_test:
        run_self_test()
        return 0
    if args.inspect is not None:
        if args.inspect.suffix == ".safetensors":
            tensors, meta = load_safetensors(args.inspect)
            info = {
                "metadata": meta,
                "tensors": {
                    k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                    for k, v in tensors.items()
                },
            }
            print(json.dumps(info, indent=2))
            return 0
        hdr = read_itbin_header(args.inspect)
        arr = load_itbin(args.inspect)
        summary: Dict[str, Any] = dict(hdr)
        if arr.size > 0 and np.issubdtype(arr.dtype, np.number):
            f64 = arr.astype(np.float64)
            summary.update(
                {
                    "min": float(np.min(f64)),
                    "max": float(np.max(f64)),
                    "mean": float(np.mean(f64)),
                    "l2_norm": float(np.linalg.norm(f64)),
                }
            )
        print(json.dumps(summary, indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
