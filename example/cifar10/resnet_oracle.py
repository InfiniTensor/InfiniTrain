"""Export the initial CIFAR-10 weights for the C++ training examples."""

import argparse
from pathlib import Path

import torch

from torch_baseline import model_for


def export(root, name):
    torch.manual_seed(5090)
    model = model_for(name, "cpu", torch.contiguous_format)
    root.mkdir(parents=True, exist_ok=True)
    for key, value in model.state_dict().items():
        key = key.replace(".downsample.0.", ".projection.").replace(
            ".downsample.1.", ".projection_bn."
        )
        value.detach().contiguous().numpy().tofile(root / ("init." + key))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["export"])
    parser.add_argument("root", type=Path)
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument(
        "--model", choices=["resnet18", "mobilenet_v2"], default="resnet18"
    )
    a = parser.parse_args()
    export(a.root, a.model)
