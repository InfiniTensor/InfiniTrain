"""Download CIFAR-10 via torchvision and convert to the InfiniTrain binary format.

Output layout: int64 N, then N*3072 uint8 pixels (CHW), then N uint8 labels.
Usage: python3 prepare_cifar10.py --output cifar10_train.bin
"""

import argparse

import numpy as np
from torchvision import datasets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="cifar10_train.bin")
    parser.add_argument("--root", default="/tmp/cifar10")
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument(
        "--offline", action="store_true", help="use files already present in --root"
    )
    args = parser.parse_args()

    train = datasets.CIFAR10(
        root=args.root, train=args.split == "train", download=not args.offline
    )
    # torchvision exposes HWC; the training dataset expects CIFAR's CHW layout.
    images = np.asarray(train.data, dtype=np.uint8).reshape(-1, 32, 32, 3)
    images = images.transpose(0, 3, 1, 2).reshape(-1, 3072)
    labels = np.asarray(train.targets, dtype=np.uint8)
    with open(args.output, "wb") as f:
        f.write(np.array([len(labels)], dtype=np.int64).tobytes())
        f.write(images.tobytes())
        f.write(labels.tobytes())
    print(f"wrote {len(labels)} samples to {args.output}")


if __name__ == "__main__":
    main()
