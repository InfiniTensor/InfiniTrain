"""Export PyTorch CIFAR-10 ResNet-18 / MobileNetV2 weights to InfiniTrain CKPT v1 .bin.

Supports either seeding a freshly initialized PyTorch model or converting an
existing PyTorch state_dict checkpoint (.pt/.pth) into the binary format
consumed by ``cifar10_resnet18 --load_model=<path>``.
"""

import argparse
import hashlib
from pathlib import Path
import struct
import sys

import torch

from torch_parity import MobileNetV2, ResNet18, read_checkpoint

CKPT_MAGIC = b"CKPT"
CKPT_VERSION = 1
DTYPE_CODES = {
    torch.uint8: 1,
    torch.float32: 11,
}


def write_checkpoint(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    if sys.byteorder != "little":
        raise ValueError("This exporter expects a little-endian host")
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered_names = sorted(tensors)
    with path.open("wb") as stream:
        stream.write(struct.pack("<4sII", CKPT_MAGIC, CKPT_VERSION, len(ordered_names)))
        for name in ordered_names:
            tensor = tensors[name].detach().cpu().contiguous()
            if tensor.dtype not in DTYPE_CODES:
                raise ValueError(f"Unsupported dtype {tensor.dtype} for tensor {name}")
            encoded = name.encode("utf-8")
            raw = tensor.numpy().tobytes(order="C")
            stream.write(struct.pack("<I", len(encoded)))
            stream.write(encoded)
            stream.write(struct.pack("<bI", DTYPE_CODES[tensor.dtype], tensor.ndim))
            if tensor.ndim:
                stream.write(struct.pack(f"<{tensor.ndim}q", *tensor.shape))
            stream.write(struct.pack("<Q", len(raw)))
            stream.write(raw)


def export_model_state(
    model_name: str,
    seed: int,
    torch_ckpt: Path | None,
) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    model = ResNet18() if model_name == "resnet18" else MobileNetV2()
    if torch_ckpt is not None:
        loaded = torch.load(torch_ckpt, map_location="cpu", weights_only=True)
        if isinstance(loaded, dict) and "state_dict" in loaded:
            loaded = loaded["state_dict"]
        model.load_state_dict(loaded, strict=True)
    return {
        name: tensor.detach().cpu().to(torch.float32).contiguous()
        for name, tensor in model.state_dict().items()
        if not name.endswith(".num_batches_tracked")
    }


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("resnet18", "mobilenet_v2"), default="resnet18"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--torch-checkpoint",
        type=Path,
        default=None,
        help="Optional PyTorch .pt/.pth state_dict to convert instead of fresh init",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination .bin path (default: example/cifar10/weights/<model>.bin)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Read back the exported file and verify exact tensor equality",
    )
    args = parser.parse_args()

    output = args.output
    if output is None:
        output = Path(__file__).parent / "weights" / f"{args.model}.bin"

    tensors = export_model_state(args.model, args.seed, args.torch_checkpoint)
    write_checkpoint(output, tensors)

    if args.verify:
        roundtrip = read_checkpoint(output)
        if roundtrip.keys() != tensors.keys():
            raise ValueError(
                f"Exported keys differ: {roundtrip.keys() ^ tensors.keys()}"
            )
        for name, expected in tensors.items():
            if not torch.equal(roundtrip[name], expected):
                raise ValueError(f"Round-trip mismatch in tensor {name}")

    print(
        f"Exported {args.model} ({len(tensors)} tensors, "
        f"{output.stat().st_size} bytes, sha256={sha256_file(output)}) -> {output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
