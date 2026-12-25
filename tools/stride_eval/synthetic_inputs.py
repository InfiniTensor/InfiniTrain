"""Generate deterministic GPT-2/Llama3 weights, tokens and LoRA inputs.
Use only a schema exported by the trusted, local baseline executable.
"""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def create(dst):
    dst.mkdir(exist_ok=False, parents=True)
    n, d, h, t, v = 4, 384, 12, 128, 4096
    seed = 20261225
    rng = np.random.default_rng(seed)
    sizes = {}
    weights = dst / "synthetic.llmc"
    tokens = dst / "tokens.bin"
    with weights.open("xb") as f:
        f.write(struct.pack("<8I", 20240326, 3, t, v, n, h, d, v).ljust(1024, b"\0"))

        def write(name, count, constant=None):
            sizes[name] = count
            for off in range(0, count, 1048576):
                m = min(count - off, 1048576)
                if constant is None:
                    a = rng.standard_normal(m, dtype=np.float32) * np.float32(0.02)
                else:
                    a = np.full(m, constant, dtype=np.float32)
                a.astype("<f4").tofile(f)

        write("embedding", v * d)
        write("position", t * d)
        write("norm1.weight", n * d, 1)
        write("norm1.bias", n * d, 0)
        write("qkv.weight", n * 3 * d * d)
        write("qkv.bias", n * 3 * d, 0)
        write("attention.weight", n * d * d)
        write("attention.bias", n * d, 0)
        write("norm2.weight", n * d, 1)
        write("norm2.bias", n * d, 0)
        write("mlp1.weight", n * 4 * d * d)
        write("mlp1.bias", n * 4 * d, 0)
        write("mlp2.weight", n * 4 * d * d)
        write("mlp2.bias", n * d, 0)
        write("final.weight", d, 1)
        write("final.bias", d, 0)
    count = 65536
    with tokens.open("xb") as f:
        f.write(struct.pack("<iii", 20240520, 1, count).ljust(1024, b"\0"))
        rng.integers(0, v, size=count, dtype=np.uint16).astype("<u2").tofile(f)
    if (
        weights.stat().st_size != 1024 + 4 * sum(sizes.values())
        or tokens.stat().st_size != 1024 + 2 * count
    ):
        raise RuntimeError("length mismatch")
    info = dict(
        synthetic=True,
        seed=seed,
        numpy=np.__version__,
        model="gpt2",
        layers=n,
        width=d,
        heads=h,
        context=t,
        vocab=v,
        sizes=sizes,
        parameters=sum(sizes.values()),
        sha256={p.name: digest(p) for p in [weights, tokens]},
    )
    (dst / "fixture.json").write_text(json.dumps(info, indent=2) + "\n")
    print("Generated GPT-2 layout with", info["parameters"], "FP32 parameters.")


def adapter(path, export, model):
    # Read only dimensions and names from the exported adapter for this model.
    # Replace every array with deterministic, non-zero, independent FP32 values.
    seed = 20261227 if model == "llama3" else 20261226
    rng = np.random.default_rng(seed)
    names = {}
    with export.open("rb") as fp:
        magic, ver, count = struct.unpack("<3I", fp.read(12))
        if (magic, ver, count) != (0x4C4F5241, 1, 24):
            raise ValueError(("unexpected LoRA format", hex(magic), ver, count))
        for _ in range(count):
            (n,) = struct.unpack("<I", fp.read(4))
            k = fp.read(n).decode()
            (nd,) = struct.unpack("<I", fp.read(4))
            if nd != 2 or k in names or not k.endswith(("lora_A", "lora_B")):
                raise ValueError(k)
            a, b = struct.unpack("<2q", fp.read(16))
            if 8 not in (a, b) or not 0 < a * b <= 8 * 1536:
                raise ValueError((a, b))
            names[k] = [a, b]
            if len(fp.read(a * b * 4)) != a * b * 4:
                raise ValueError("short tensor")
        if fp.read(1):
            raise ValueError("trailing data")
    expected = {
        f"transformer.h.{layer}.{op}.lora_{suffix}": shape
        for layer in range(4)
        for op, width in [("attn.c_attn", 192), ("attn.c_proj", 128), ("mlp.c_fc", 768)]
        for suffix, shape in [("A", [8, 128]), ("B", [width, 8])]
    }
    if model == "llama3" and names != expected:
        raise ValueError("unexpected layer names or sizes")
    p = path / "lora.bin"
    with p.open("xb") as f:
        f.write(struct.pack("<3I", magic, ver, count))
        for key, (a, b) in sorted(names.items()):
            name = key.encode()
            f.write(struct.pack("<I", len(name)) + name + struct.pack("<Iqq", 2, a, b))
            (rng.standard_normal(a * b, dtype=np.float32) * np.float32(0.005)).astype(
                "<f4"
            ).tofile(f)
    info = dict(seed=seed, synthetic=True, tensors=names, sha256=digest(p))
    (path / "adapter.json").write_text(json.dumps(info, indent=2) + "\n")
    print("Synthetic adapter", len(names), "tensors", info["sha256"])


if __name__ == "__main__":
    from runner_fixture import fixture

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=("gpt2", "llama3"))
    cli.add_argument("output", type=Path)
    cli.add_argument("--adapter-schema", type=Path)
    args = cli.parse_args()
    if args.adapter_schema:
        adapter(args.output, args.adapter_schema, args.model)
    elif args.model == "gpt2":
        create(args.output)
    else:
        fixture(args.output)
