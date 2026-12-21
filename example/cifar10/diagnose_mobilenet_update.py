"""Recompute the four historical MobileNetV2 first-update outliers."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from torch_baseline import model_for


KEYS = (
    "features.0.0",
    "features.1.conv.0.0",
    "features.2.conv.1.0",
    "features.3.conv.1.0",
)


def tensor(path, shape):
    return torch.from_numpy(np.fromfile(path, np.float32).reshape(shape))


def error(actual, reference):
    delta = (actual.double() - reference.double()).abs()
    return dict(
        max_abs=delta.max().item(),
        relative_l2=(delta.norm() / (reference.double().norm() + 1e-12)).item(),
        worst=int(delta.flatten().argmax()),
    )


def compare(initial, trace, actual, replay):
    torch.set_num_threads(2)
    torch.backends.mkldnn.enabled = False
    model = model_for("mobilenet_v2", "cpu", torch.contiguous_format)
    for name in KEYS:
        conv = model.get_submodule(name)
        key = name + ".weight"
        weight = tensor(initial / ("init." + key), conv.weight.shape)
        suffix = trace / (name + ".0")
        shape = (2, conv.in_channels, 32, 32)
        x = tensor(str(suffix) + ".x", shape)
        dy = tensor(
            str(suffix) + ".dy",
            (2, conv.out_channels, 32 // conv.stride[0], 32 // conv.stride[1]),
        )
        actual_grad = tensor(actual / ("1.grad." + key), weight.shape)
        trace_grad = tensor(trace / ("grad." + key), weight.shape)
        actual_update = tensor(actual / ("1.state." + key), weight.shape)
        replay_update = tensor(replay / ("1.state." + key), weight.shape)
        replay_grad = tensor(replay / ("1.grad." + key), weight.shape)
        local_grad = torch.nn.grad.conv2d_weight(
            x.double(),
            weight.shape,
            dy.double(),
            conv.stride,
            conv.padding,
            conv.dilation,
            conv.groups,
        )
        # The first update starts with an empty momentum buffer.
        local_update = weight.double() - np.float32(0.1).item() * (
            trace_grad.double() + np.float32(5e-4).item() * weight.double()
        )
        print(
            json.dumps(
                dict(
                    key=key,
                    trace_matches_training=torch.equal(trace_grad, actual_grad),
                    local_gradient=error(trace_grad, local_grad),
                    local_update=error(actual_update, local_update),
                    replay_gradient=error(actual_grad, replay_grad),
                    replay_update=error(actual_update, replay_update),
                )
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("initial", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("actual", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    compare(args.initial, args.trace, args.actual, args.replay)
