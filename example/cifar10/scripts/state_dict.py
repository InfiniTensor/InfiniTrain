"""Read and write InfiniTrain CKPT v1 state dictionaries for CPU interoperability."""

import struct
from pathlib import Path
import numpy as np

DTYPES = {
    1: np.dtype("u1"),
    6: np.dtype("<i4"),
    8: np.dtype("<i8"),
    11: np.dtype("<f4"),
    12: np.dtype("<f8"),
}
MAGIC = 0x54504B43


def read(path):
    with Path(path).open("rb") as f:

        def unpack(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

        magic, version, count = unpack("III")
        if (magic, version) != (MAGIC, 1):
            raise ValueError("Unsupported InfiniTrain checkpoint")
        result = {}
        for _ in range(count):
            name = f.read(unpack("I")[0]).decode()
            tag, ndim = unpack("bI")
            shape = unpack("q" * ndim)
            size = unpack("Q")[0]
            dtype = DTYPES[tag]
            if (
                any(i < 0 for i in shape)
                or size != int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
                or name in result
            ):
                raise ValueError(f"Invalid tensor record {name}")
            value = np.fromfile(f, dtype=dtype, count=size // dtype.itemsize)
            result[name] = value.reshape(shape)
        if f.read(1):
            raise ValueError("Trailing checkpoint bytes")
        return result


def write(path, state):
    tags = {v: k for k, v in DTYPES.items()}
    with Path(path).open("wb") as f:
        f.write(struct.pack("<III", MAGIC, 1, len(state)))
        for name, value in state.items():
            if hasattr(value, "detach"):
                value = value.detach().cpu().numpy()
            value = np.asarray(value)
            key = name.encode()
            f.write(struct.pack("<I", len(key)) + key)
            f.write(struct.pack("<bI", tags[value.dtype], value.ndim))
            f.write(struct.pack("<" + "q" * value.ndim, *value.shape))
            f.write(struct.pack("<Q", value.nbytes))
            value.tofile(f)
