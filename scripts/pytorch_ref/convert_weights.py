"""Exchange complete FP32 CIFAR-10 weights with InfiniTrain's CKPT v1 files.

This converts model parameters and BN running statistics only. InfiniTrain
uses fixed BN momentum and has no num_batches_tracked buffer. When exporting
to PyTorch, supply the number of batches seen by each BN explicitly.
"""

import argparse
from pathlib import Path
import struct
import sys

import torch

if __package__:
    from .models_ref import build_model
else:
    from models_ref import build_model


# infini_train/src/checkpoint/checkpoint.cc and include/datatype.h
MAGIC = b"CKPT"
VERSION = 1
FLOAT32 = 11
COUNTER = ".num_batches_tracked"


def unpack(file, fmt):
    fmt = "<" + fmt
    data = file.read(struct.calcsize(fmt))
    if len(data) != struct.calcsize(fmt):
        raise ValueError("Truncated checkpoint header")
    return struct.unpack(fmt, data)


def validate(name, value, expected):
    if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
        raise ValueError(f"{name}: expected a dense tensor")
    if value.shape != expected.shape or value.dtype != expected.dtype:
        raise ValueError(f"{name}: invalid shape or dtype")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name}: nonfinite value")
    if name.endswith((".running_var", COUNTER)) and (value < 0).any():
        raise ValueError(f"{name}: negative variance or counter")


def read_native(file, template, batches):
    if batches < 0:
        raise ValueError("Expected a nonnegative BatchNorm batch count")
    result = {
        k: torch.full_like(t, batches)
        for k, t in template.items()
        if k.endswith(COUNTER)
    }
    magic, version, count = unpack(file, "4sII")
    if (magic, version, count) != (MAGIC, VERSION, len(template) - len(result)):
        raise ValueError("Invalid CKPT header or model tensor count")
    for _ in range(count):
        (size,) = unpack(file, "I")
        if not 0 < size <= 1024:
            raise ValueError("Invalid tensor key length")
        name = file.read(size).decode("utf-8")
        if name not in template or name in result:
            raise ValueError(f"Unexpected or duplicate key: {name}")
        expected = template[name]
        dtype, rank = unpack(file, "bI")
        if dtype != FLOAT32 or rank != expected.ndim:
            raise ValueError(f"{name}: expected FP32 and rank {expected.ndim}")
        shape = unpack(file, "q" * rank)
        (nbytes,) = unpack(file, "Q")
        if shape != tuple(expected.shape) or nbytes != expected.numel() * 4:
            raise ValueError(f"{name}: invalid dimensions or byte count")
        data = bytearray(file.read(nbytes))
        if len(data) != nbytes:
            raise ValueError(f"{name}: truncated tensor")
        value = torch.frombuffer(data, dtype=torch.float32).reshape(shape)
        validate(name, value, expected)
        result[name] = value
    if file.read(1):
        raise ValueError("Unexpected trailing checkpoint data")
    return result


def write_native(file, state, template):
    if state.keys() != template.keys():
        raise ValueError(f"Model keys differ: {sorted(state.keys() ^ template.keys())}")
    for name, value in state.items():
        validate(name, value, template[name])
    keys = sorted(k for k in state if not k.endswith(COUNTER))
    file.write(struct.pack("<4sII", MAGIC, VERSION, len(keys)))
    for name in keys:
        key = name.encode("utf-8")
        tensor = state[name].detach().cpu().contiguous()
        data = tensor.numpy().tobytes()
        file.write(struct.pack("<I", len(key)) + key)
        file.write(struct.pack("<bI", FLOAT32, tensor.ndim))
        file.write(struct.pack("<" + "q" * tensor.ndim + "Q", *tensor.shape, len(data)))
        file.write(data)


def convert(model, source, dest, direction, batches=None):
    if sys.byteorder != "little":
        raise RuntimeError("Only little-endian FP32 CKPT is supported")
    template = build_model(model).state_dict()
    if direction == "to-torch":
        if batches is None:
            raise ValueError("Set --batches to the BN batch count")
        with source.open("rb") as f:
            state = read_native(f, template, batches)
    elif direction == "to-native":
        state = torch.load(source, map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            raise ValueError("Expected a PyTorch state_dict")
    else:
        raise ValueError(direction)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as out:
        try:
            if direction == "to-torch":
                torch.save(state, out)
            else:
                write_native(out, state, template)
        except BaseException:
            out.close()
            dest.unlink()
            raise
    counters = sum(k.endswith(COUNTER) for k in template)
    print(
        f"{model}: {len(template) - counters} FP32 tensors, {counters} BN counters, {direction} -> {dest}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direction", choices=["to-torch", "to-native"])
    parser.add_argument("--model", choices=["resnet18", "mobilenetv2"], required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--batches", type=int, help="BN updates per layer (to-torch only)"
    )
    args = parser.parse_args()
    convert(args.model, args.input, args.output, args.direction, args.batches)
