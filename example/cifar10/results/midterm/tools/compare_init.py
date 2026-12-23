"""Verify equality of all named CKPT v1 records, ignoring only the serialization order."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

TYPES = {
    1: ("uint8", 1),
    6: ("int32", 4),
    8: ("int64", 8),
    11: ("float32", 4),
    12: ("float64", 8),
}


def read(path):
    raw = path.read_bytes()
    pos = 0

    def take(n):
        nonlocal pos
        if n > len(raw) - pos:
            raise ValueError("short CKPT record")
        pos += n
        return raw[pos - n : pos]

    def get(fmt):
        return struct.unpack("<" + fmt, take(struct.calcsize("<" + fmt)))

    magic, version, count = get("III")
    if magic != 0x54504B43 or version != 1:
        raise ValueError(path)
    fields = {}
    for index in range(count):
        key = take(get("I")[0]).decode()
        tag, dims = get("bI")
        if dims > 16 or key in fields:
            raise ValueError((path, key))
        dtype, width = TYPES[tag]
        shape = get("q" * dims)
        (size,) = get("Q")
        if math.prod(shape) * width != size or any(n < 0 for n in shape):
            raise ValueError((key, shape))
        fields[key] = (dtype, shape, take(size))
    if pos != len(raw):
        raise ValueError("trailing data")
    return hashlib.sha256(raw).hexdigest(), fields


def check(left, right):
    h, a = read(left)
    k, b = read(right)
    if a.keys() != b.keys():
        raise ValueError(f"missing keys: {a.keys() ^ b.keys()}")
    order = {name: i for i, name in enumerate(b)}
    records = []
    for i, (name, item) in enumerate(a.items()):
        if item != b[name]:
            raise ValueError("content mismatch: " + name)
        dtype, shape, content = item
        records.append(
            dict(
                name=name,
                dtype=dtype,
                shape=list(shape),
                bytes=len(content),
                left_index=i,
                right_index=order[name],
                payload_sha256=hashlib.sha256(content).hexdigest(),
            )
        )
    return dict(
        left_sha256=h,
        right_sha256=k,
        fields=records,
        order_equal=list(a) == list(b),
        payloads_equal=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left", type=Path, help="folder containing the first binary files")
    p.add_argument("right", type=Path, help="second folder")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = {}
    for name in ("resnet18", "mobilenetv2"):
        data[name] = check(args.left / (name + ".bin"), args.right / (name + ".bin"))
        print(
            name,
            len(data[name]["fields"]),
            "byte-identical records, same order:",
            data[name]["order_equal"],
        )
    with args.output.open("x") as stream:
        json.dump(data, stream, indent=1)
        stream.write("\n")


if __name__ == "__main__":
    main()
