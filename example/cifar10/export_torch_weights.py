#!/usr/bin/env python3
"""Export CIFAR-10 PyTorch model weights as an InfiniTrain ``.bin`` state dict.

The binary layout matches ``Checkpoint::SaveStateDictFile``. All tensors are
stored as contiguous little-endian FP32, with PyTorch parameter names preserved.
BatchNorm's ``num_batches_tracked`` is intentionally omitted: InfiniTrain's
BatchNorm2d tracks running mean/variance but does not expose that counter.

Examples:
  python3 example/cifar10/export_torch_weights.py --model resnet18
  python3 example/cifar10/export_torch_weights.py --model mobilenetv2 \
      --input checkpoint.pth --output example/cifar10/weights/mobilenetv2.bin
  ./build/cuda-test/cifar10 --model=resnet18 --weights=example/cifar10/weights/resnet18.bin
"""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import torch

from align_torch_networks import MobileNetV2, ResNet18

CKPT_MAGIC = 0x54504B43  # CKPT, matching infini_train/src/checkpoint/checkpoint.cc
CKPT_VERSION = 1
DTYPE_FLOAT32 = 11  # DataType::kFLOAT32


def load_state_dict(path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
    if not isinstance(payload, dict):
        raise TypeError("input checkpoint must contain a state_dict mapping")
    # Accept DataParallel/DDP checkpoints without changing the model namespace.
    if payload and all(key.startswith("module.") for key in payload):
        payload = {key[len("module.") :]: value for key, value in payload.items()}
    return payload


def serialize_state_dict(state_dict):
    tensors = []
    for name in sorted(state_dict):
        if name.endswith(".num_batches_tracked") or name == "num_batches_tracked":
            continue
        value = state_dict[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"state entry {name!r} is not a tensor")
        if value.layout != torch.strided:
            raise TypeError(f"state entry {name!r} is not a dense tensor")
        value = value.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if not value.isfinite().all():
            raise ValueError(f"state entry {name!r} contains NaN or infinity")
        encoded_name = name.encode("utf-8")
        raw = value.numpy().astype("<f4", copy=False).tobytes(order="C")
        tensors.append((encoded_name, tuple(value.shape), raw))

    output = bytearray(struct.pack("<III", CKPT_MAGIC, CKPT_VERSION, len(tensors)))
    for encoded_name, shape, raw in tensors:
        output += struct.pack("<I", len(encoded_name))
        output += encoded_name
        output += struct.pack("<bI", DTYPE_FLOAT32, len(shape))
        for dim in shape:
            output += struct.pack("<q", dim)
        output += struct.pack("<Q", len(raw))
        output += raw
    return bytes(output), len(tensors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("resnet18", "mobilenetv2"), required=True)
    parser.add_argument(
        "--input", type=Path, help="optional PyTorch state-dict checkpoint"
    )
    parser.add_argument(
        "--output", type=Path, help="output .bin (default: weights/<model>.bin)"
    )
    parser.add_argument(
        "--save-torch-state",
        type=Path,
        help="also save the exact PyTorch state_dict used for this export",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="seed for a fresh reference model"
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    model = ResNet18() if args.model == "resnet18" else MobileNetV2()
    if args.input:
        model.load_state_dict(load_state_dict(args.input), strict=True)
    model.cpu().float().eval()

    state = model.state_dict()
    if args.save_torch_state:
        args.save_torch_state.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, args.save_torch_state)
    # Enforce the format and the CIFAR model contract before writing anything.
    if any(
        t.dtype != torch.float32
        for k, t in state.items()
        if not k.endswith("num_batches_tracked")
    ):
        raise ValueError("only FP32 model state dictionaries are supported")
    output, count = serialize_state_dict(state)
    target = args.output or Path(__file__).parent / "weights" / f"{args.model}.bin"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(output)
    digest = hashlib.sha256(output).hexdigest()
    manifest = {
        "format": "InfiniTrain Checkpoint::SaveStateDictFile",
        "version": CKPT_VERSION,
        "model": args.model,
        "source": str(args.input) if args.input else "seeded PyTorch initialization",
        "dtype": "float32",
        "tensor_count": count,
        "bytes": len(output),
        "sha256": digest,
        "omitted_torch_buffers": ["num_batches_tracked"],
    }
    target.with_suffix(target.suffix + ".json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(target), **manifest}, ensure_ascii=False))


if __name__ == "__main__":
    main()
