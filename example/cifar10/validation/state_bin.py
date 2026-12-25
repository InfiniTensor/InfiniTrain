"""Interop with InfiniTrain Checkpoint::Save/LoadStateDictFile (v1)."""

import math
import struct

import numpy as np

DTYPES = {1: np.dtype("u1"), 8: np.dtype("<i8"), 11: np.dtype("<f4")}
MAGIC = 0x54504B43


def write_bin(path, tensors):
    with path.open("wb") as stream:
        stream.write(struct.pack("<III", MAGIC, 1, len(tensors)))
        for name, value in sorted(tensors.items()):
            a = np.asarray(value)
            tag = next((k for k, v in DTYPES.items() if a.dtype == v), None)
            if tag is None:
                raise ValueError(f"Unsupported {name} dtype {a.dtype}")
            key = name.encode("utf8")
            stream.write(struct.pack("<I", len(key)) + key)
            stream.write(struct.pack("<bI", tag, a.ndim))
            stream.write(struct.pack(f"<{a.ndim}qQ", *a.shape, a.nbytes))
            stream.write(a.tobytes(order="C"))


def read_bin(path):
    tensors = {}
    with path.open("rb") as stream:

        def unpack(fmt):
            return struct.unpack(fmt, stream.read(struct.calcsize(fmt)))

        magic, version, count = unpack("<III")
        if (magic, version) != (MAGIC, 1):
            raise ValueError(f"Unsupported state-dict header in {path}")
        for _ in range(count):
            (length,) = unpack("<I")
            name = stream.read(length).decode()
            tag, rank = unpack("<bI")
            if name in tensors or tag not in DTYPES or rank > 16:
                raise ValueError(f"Invalid entry {name} in {path}")
            shape = unpack(f"<{rank}q")
            (size,) = unpack("<Q")
            if (
                min(shape, default=0) < 0
                or size != math.prod(shape) * DTYPES[tag].itemsize
            ):
                raise ValueError(f"Invalid shape / byte count for {name}")
            tensors[name] = np.frombuffer(stream.read(size), dtype=DTYPES[tag]).reshape(
                shape
            )
        if stream.read(1):
            raise ValueError(f"Unexpected data after final tensor in {path}")
    return tensors
