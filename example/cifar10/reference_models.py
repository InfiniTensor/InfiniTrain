"""PyTorch references and InfiniTrain CKPT v1 tensor interchange for CIFAR-10.

ResNet-18 uses the torchvision BasicBlock layout, with a 3x3 stride-1 stem,
no stem max pool, four [2, 2, 2, 2] stages and a 10-class classifier.
MobileNetV2 uses width 1.0 and torchvision's stage strides, but its 3x3 stem
has stride 1; for a 32x32 input its feature resolutions are 32, 16, 8, 4,
and 2. Its classifier omits Dropout on both sides because InfiniTrain has no
matching Dropout layer; classifier.1 is still the 10-class Linear layer.

Names match the C++ model's torchvision-style StateDict keys, such as
layer2.0.downsample.0.weight and features.2.conv.0.0.weight. BatchNorm uses
fixed momentum 0.1, eps 1e-5, and stores running_mean, running_var and the
int64 scalar num_batches_tracked. Load files with
model.load_state_dict(read_state_dict(path), strict=True).

MakeModel(name, seed) initializes C++ deterministically. PyTorch's initializer
uses its own RNG, so share a saved state_dict when comparing numerical results;
equal seeds alone do not imply identical tensors across the two runtimes.

CKPT v1 uses native-endian C++ integers and tensor payloads. This implementation
supports little-endian hosts and all non-complex torch dtypes represented by
InfiniTrain's DataType enum; no dtype is silently cast or filtered. Tensors are
written as dense, contiguous CPU data, preserving shape (including scalars).
"""

import math
import struct
import sys
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn
from torchvision import models


def make_model(name):
    """Build a CIFAR-10 PyTorch reference with 10 outputs on CPU.

    Set torch.manual_seed before calling if reproducible PyTorch weights are
    desired. Use a common checkpoint, rather than a seed, for C++/Python parity.
    """
    if name == "resnet18":
        model = models.resnet18(num_classes=10)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
        model.maxpool = nn.Identity()
        return model
    if name == "mobilenet_v2":
        model = models.mobilenet_v2(num_classes=10, width_mult=1.0)
        model.features[0][0] = nn.Conv2d(
            3, 32, kernel_size=3, stride=1, padding=1, bias=False
        )
        nn.init.kaiming_normal_(
            model.features[0][0].weight, mode="fan_out", nonlinearity="relu"
        )
        model.classifier[0] = nn.Identity()
        return model
    raise ValueError(f"unknown CIFAR-10 model: {name!r}")


# DataType's serialized integer values, from infini_train/include/datatype.h.
_DTYPES = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.uint16,
    torch.int16,
    torch.uint32,
    torch.int32,
    torch.uint64,
    torch.int64,
    torch.bfloat16,
    torch.float16,
    torch.float32,
    torch.float64,
)
_DTYPE_CODES = {dtype: code for code, dtype in enumerate(_DTYPES)}
_MAGIC = 0x54504B43
_VERSION = 1


def _little_endian_host():
    if sys.byteorder != "little":
        raise RuntimeError("InfiniTrain CKPT interchange requires a little-endian host")


def _read_exact(stream, size):
    result = stream.read(size)
    if len(result) != size:
        raise ValueError("truncated InfiniTrain state-dict file")
    return result


def _read_value(stream, format_string):
    parser = struct.Struct("<" + format_string)
    return parser.unpack(_read_exact(stream, parser.size))[0]


def write_state_dict(path, tensors: Mapping[str, torch.Tensor]):
    """Write tensors in Checkpoint::SaveStateDictFile-compatible CKPT v1.

    Mapping values must be dense torch tensors of supported types. Data are
    copied to CPU without changing dtype; noncontiguous inputs are materialized.
    """
    _little_endian_host()
    with Path(path).open("wb") as stream:
        stream.write(struct.pack("<III", _MAGIC, _VERSION, len(tensors)))
        for name, value in sorted(tensors.items()):
            if not isinstance(name, str) or not isinstance(value, torch.Tensor):
                raise TypeError("state-dict entries must map strings to tensors")
            if value.layout != torch.strided or value.dtype not in _DTYPE_CODES:
                raise TypeError(f"unsupported tensor layout or dtype for {name!r}")
            encoded_name = name.encode("utf-8")
            data = value.detach().to("cpu").contiguous()
            payload = data.reshape(-1).view(torch.uint8).numpy().tobytes()
            stream.write(struct.pack("<I", len(encoded_name)))
            stream.write(encoded_name)
            stream.write(struct.pack("<bI", _DTYPE_CODES[data.dtype], data.ndim))
            for dim in data.shape:
                stream.write(struct.pack("<q", dim))
            stream.write(struct.pack("<Q", len(payload)))
            stream.write(payload)


def read_state_dict(path):
    """Read a CKPT v1 file into a dict of independent CPU torch tensors."""
    _little_endian_host()
    with Path(path).open("rb") as stream:
        magic, version, count = struct.unpack("<III", _read_exact(stream, 12))
        if (magic, version) != (_MAGIC, _VERSION):
            raise ValueError("invalid or unsupported InfiniTrain checkpoint")
        tensors = {}
        for _ in range(count):
            name_size = _read_value(stream, "I")
            name = _read_exact(stream, name_size).decode("utf-8")
            code = _read_value(stream, "b")
            if not 0 <= code < len(_DTYPES):
                raise ValueError(f"unsupported InfiniTrain dtype code: {code}")
            dtype = _DTYPES[code]
            ndim = _read_value(stream, "I")
            shape = tuple(_read_value(stream, "q") for _ in range(ndim))
            if any(dim < 0 for dim in shape):
                raise ValueError(f"negative dimension for {name!r}")
            num_bytes = _read_value(stream, "Q")
            expected = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
            if num_bytes != expected:
                raise ValueError(f"tensor size mismatch for {name!r}")
            payload = _read_exact(stream, num_bytes)
            if name in tensors:
                raise ValueError(f"duplicate tensor name {name!r}")
            if num_bytes:
                tensor = torch.frombuffer(bytearray(payload), dtype=dtype).clone()
                tensors[name] = tensor.reshape(shape)
            else:
                tensors[name] = torch.empty(shape, dtype=dtype)
        if stream.read(1):
            raise ValueError("trailing data in InfiniTrain state-dict file")
        return tensors
