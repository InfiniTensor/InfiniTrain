#!/usr/bin/env python3
"""Generate PyTorch reference .bin files for the three C++ alignment programs.

Covered programs (target names confirmed in CMakeLists.txt:243-256):
  * conv2d_test <- example/conv2d_test/main.cc
  * pool_test   <- example/conv2d_test/pool_test.cc
  * bn_test     <- example/conv2d_test/bn_test.cc

==========================================================================
格式约定（可从 C++ 源码确定 / 不可从 C++ 源码确定）
==========================================================================
【可从源码确定】
  * example/conv2d_test/main.cc:45-54、bn_test.cc:21-28、pool_test.cc:28-37
    的 LoadBin 均为：按 std::ios::binary 读整个文件，
    bytes / sizeof(float) 个元素，std::memcpy 到 kFLOAT32 Tensor。
    => 无文件头、无 shape、无 dtype 字段、无 magic；纯 float32 裸数组。
  * 元素顺序：MakeTensor / MakeT 按 dims 构造 Tensor，再顺序 memcpy，
    故为 NCHW / 行主序（C-order）连续排布，与 numpy 默认顺序一致。
  * 字节序：C++ 直接 memcpy 主机原生 float，x86 为小端。
    本脚本显式使用 numpy dtype "<f4" 写出，保证小端 float32。
  * 文件名与目录名：见 main.cc:36-43, 97-151；bn_test.cc:59-64, 73-113；
    pool_test.cc:71-141。均为 <ref_dir>/<case_name>/<tensor_name>.bin。
  * 误差判据：main.cc:76、bn_test.cc:44、pool_test.cc:56 均为
    rel_l2 = ||a-b||_2 / (||b||_2 + 1e-12)，且另要求 max_abs <= 1e-4。
  * Conv2d 反向约定：main.cc:126-128 loss = output.sum()，即
    grad_output 全 1；激活/池化反向同样全 1（pool_test.cc:79, 96, 115, 135）。
  * BN 反向约定：bn_test.cc:101-103 读取 grad_output.bin 作为上游梯度。
  * BN 参数：bn_test.cc:56 eps=1e-5, momentum=0.1, C=4, H=W=8, N=2/8。
    其 running stats 更新公式（infini_train/src/kernels/cpu/
    batchnorm2d.cc:138-147）为
      rm = (1-m)*rm + m*batch_mean
      rv = (1-m)*rv + m*unbiased_var (Bessel 修正, M/(M-1))
    与 PyTorch BatchNorm2d 默认行为一致；训练归一化用有偏方差，
    eval 归一化/反向用 running_mean/running_var（同文件 :160-166, :250-255），
    也与 PyTorch eval 路径一致。

【不可从 C++ 源码完全确定 —— 需人工核对，详见 FORMAT.md】
  * 【需与 C++ 端核对】main.cc:4 注释提到 "<ref_dir> contains per-case
    subdirs + cases.json"，但 main.cc:85-162 从未读取 cases.json（只读
    argv[1]），其 JSON schema 完全无法确定。本脚本输出一份**信息性**
    cases.json（用例配置清单），不声称被 C++ 端使用。
  * 【需与 C++ 端核对】参考数据的随机数种子、分布、初始权重取值
    （gamma/beta/running_mean/running_var）在 C++ 端无任何约定：
    C++ 只是从 .bin 读入这些值。本脚本采用固定种子 + 标准正态，
    见下方 RANDOM_CONVENTION；只要 C++ 读入同一批 .bin 即为一致，
    但若 C++ 端另有生成器约定需核对。
  * 【需与 C++ 端核对】MaxPool2d 反向在最大值并列时的梯度分配策略；
    本脚本用连续随机数避免并列（pool_test.cc:105-121 用 k=3,s=2,p=1）。
  * 【需与 C++ 端核对】eval 用例的 updated_running_{mean,var}.bin 不被
    bn_test.cc:91-99 读取（仅 training 分支读）；本脚本仍写出，值为原值。

RANDOM_CONVENTION: torch CPU generator，seed = CRC32("<base-seed>:<case-name>:<slot>")
的确定性派生；所有张量为 float32、连续、小端写出。完整说明见同目录 FORMAT.md。
"""

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# 必须与 example/conv2d_test/main.cc:36-43 kCases 完全一致（顺序也不变）。
CASES = [
    {
        "name": "std_3x3_s1_p1",
        "in_ch": 3,
        "out_ch": 4,
        "k": 3,
        "s": 1,
        "p": 1,
        "groups": 1,
        "bias": 1,
        "N": 2,
        "H": 8,
        "W": 8,
    },
    {
        "name": "std_3x3_s2_p1",
        "in_ch": 3,
        "out_ch": 4,
        "k": 3,
        "s": 2,
        "p": 1,
        "groups": 1,
        "bias": 1,
        "N": 2,
        "H": 9,
        "W": 9,
    },
    {
        "name": "pointwise_1x1",
        "in_ch": 8,
        "out_ch": 16,
        "k": 1,
        "s": 1,
        "p": 0,
        "groups": 1,
        "bias": 1,
        "N": 2,
        "H": 8,
        "W": 8,
    },
    {
        "name": "depthwise_3x3",
        "in_ch": 4,
        "out_ch": 4,
        "k": 3,
        "s": 1,
        "p": 1,
        "groups": 4,
        "bias": 1,
        "N": 2,
        "H": 8,
        "W": 8,
    },
    {
        "name": "nobias_3x3",
        "in_ch": 3,
        "out_ch": 5,
        "k": 3,
        "s": 1,
        "p": 1,
        "groups": 1,
        "bias": 0,
        "N": 3,
        "H": 7,
        "W": 7,
    },
    {
        "name": "groups2_3x3",
        "in_ch": 4,
        "out_ch": 8,
        "k": 3,
        "s": 1,
        "p": 1,
        "groups": 2,
        "bias": 1,
        "N": 2,
        "H": 8,
        "W": 8,
    },
]

# 必须与 example/conv2d_test/bn_test.cc:59-64 完全一致。
BN_CASES = [
    {"name": "train_batch2_c4_hw8", "training": True, "N": 2},
    {"name": "train_batch8_c4_hw8", "training": True, "N": 8},
    {"name": "eval_batch2_c4_hw8", "training": False, "N": 2},
    {"name": "eval_batch8_c4_hw8", "training": False, "N": 8},
]
BN_EPS = 1e-5
BN_MOMENTUM = 0.1
BN_C = 4
BN_H = 8
BN_W = 8

# 必须与 example/conv2d_test/pool_test.cc:71-141 完全一致。
POOL_CASES = [
    {"name": "relu_basic", "op": "relu", "dims": (2, 4, 8, 8)},
    {"name": "relu6_basic", "op": "relu6", "dims": (2, 4, 8, 8)},
    {"name": "maxpool2d_3x3_s2_p1", "op": "maxpool", "dims": (2, 4, 9, 9)},
    {"name": "adaptiveavgpool2d_out1", "op": "adaptiveavgpool", "dims": (2, 4, 8, 8)},
]

DEFAULT_OUT_DIR = (
    Path(__file__).resolve().parents[2] / "example" / "cifar10" / "weights"
)


def gen(base_seed: int, *parts: str) -> torch.Generator:
    """Derive a deterministic CPU generator from the seed and name parts."""
    key = ":".join([str(base_seed), *parts])
    g = torch.Generator(device="cpu")
    g.manual_seed(zlib.crc32(key.encode("utf-8")))
    return g


def randn(shape, g: torch.Generator, scale: float = 1.0) -> torch.Tensor:
    """Standard-normal float32 tensor multiplied by a fixed scale."""
    return torch.randn(shape, generator=g, dtype=torch.float32) * scale


def write_bin(path: Path, tensor: torch.Tensor) -> None:
    """Write a raw, headerless, little-endian float32 C-order array."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = tensor.detach().cpu().numpy()
    arr = np.ascontiguousarray(arr, dtype="<f4")
    path.write_bytes(arr.tobytes())


def dump_case(out_dir: Path, case: dict, base_seed: int) -> None:
    """One Conv2d forward/backward case (main.cc:92-155)."""
    d = out_dir / case["name"]
    d.mkdir(parents=True, exist_ok=True)
    g_input = gen(base_seed, case["name"], "input")
    g_weight = gen(base_seed, case["name"], "weight")
    g_bias = gen(base_seed, case["name"], "bias")

    in_per_g = case["in_ch"] // case["groups"]
    x = randn((case["N"], case["in_ch"], case["H"], case["W"]), g_input, 0.5)
    w = randn((case["out_ch"], in_per_g, case["k"], case["k"]), g_weight, 0.3)
    b = randn((case["out_ch"],), g_bias, 0.1) if case["bias"] else None
    x.requires_grad_(True)
    w.requires_grad_(True)
    if b is not None:
        b.requires_grad_(True)

    out = F.conv2d(x, w, b, stride=case["s"], padding=case["p"], groups=case["groups"])
    # main.cc:126: loss = output.sum() => grad_output = ones
    out.backward(torch.ones_like(out))

    write_bin(d / "input.bin", x)
    write_bin(d / "weight.bin", w)
    if b is not None:
        write_bin(d / "bias.bin", b)
    write_bin(d / "output.bin", out)
    write_bin(d / "grad_input.bin", x.grad)
    write_bin(d / "grad_weight.bin", w.grad)
    if b is not None:
        write_bin(d / "grad_bias.bin", b.grad)
    print(f"[conv2d] {case['name']:<20} out={tuple(out.shape)}")


def dump_bn_case(out_dir: Path, case: dict, base_seed: int) -> None:
    """One BatchNorm2d train/eval case (bn_test.cc:67-114)."""
    d = out_dir / case["name"]
    d.mkdir(parents=True, exist_ok=True)
    n = case["N"]
    shape = (n, BN_C, BN_H, BN_W)
    g_in = gen(base_seed, case["name"], "input")
    g_p = gen(base_seed, case["name"], "params")
    g_buf = gen(base_seed, case["name"], "buffers")
    g_go = gen(base_seed, case["name"], "grad_output")

    x = randn(shape, g_in, 0.7).requires_grad_(True)
    gamma = (0.5 + 0.5 * torch.rand((BN_C,), generator=g_p)).requires_grad_(True)
    beta = randn((BN_C,), g_p, 0.1).requires_grad_(True)
    running_mean = randn((BN_C,), g_buf, 0.2)
    running_var = 0.5 + 0.5 * torch.rand((BN_C,), generator=g_buf)
    # bn_test.cc:101-103: 上游梯度来自 grad_output.bin（随机、非退化）
    grad_output = randn(shape, g_go, 0.6)

    orig_rm = running_mean.clone()
    orig_rv = running_var.clone()
    out = F.batch_norm(
        x, running_mean, running_var, gamma, beta, case["training"], BN_MOMENTUM, BN_EPS
    )
    out.backward(grad_output)

    write_bin(d / "input.bin", x)
    write_bin(d / "weight.bin", gamma)
    write_bin(d / "bias.bin", beta)
    write_bin(d / "running_mean.bin", orig_rm)
    write_bin(d / "running_var.bin", orig_rv)
    write_bin(d / "output.bin", out)
    write_bin(d / "grad_output.bin", grad_output)
    write_bin(d / "grad_input.bin", x.grad)
    write_bin(d / "grad_weight.bin", gamma.grad)
    write_bin(d / "grad_bias.bin", beta.grad)
    # bn_test.cc:91-99 只在 training 分支读取这两个文件。
    write_bin(d / "updated_running_mean.bin", running_mean)
    write_bin(d / "updated_running_var.bin", running_var)
    print(f"[batchnorm] {case['name']:<24} training={case['training']}")


def dump_pool_case(out_dir: Path, case: dict, base_seed: int) -> None:
    """One activation/pooling forward/backward case (pool_test.cc:71-141)."""
    d = out_dir / case["name"]
    d.mkdir(parents=True, exist_ok=True)
    g = gen(base_seed, case["name"], "input")
    x = randn(case["dims"], g, 1.0).requires_grad_(True)

    op = case["op"]
    if op == "relu":
        out = F.relu(x)
    elif op == "relu6":
        out = F.relu6(x)
    elif op == "maxpool":
        # pool_test.cc:109-111: kH=kW=3, stride=2, padding=1
        out = F.max_pool2d(x, kernel_size=3, stride=2, padding=1)
    elif op == "adaptiveavgpool":
        # pool_test.cc:129-130: output_size=1
        out = F.adaptive_avg_pool2d(x, output_size=1)
    else:
        raise ValueError(f"unknown op: {op}")

    out.backward(torch.ones_like(out))
    write_bin(d / "input.bin", x)
    write_bin(d / "output.bin", out)
    write_bin(d / "grad_input.bin", x.grad)
    print(f"[pool] {case['name']:<26} out={tuple(out.shape)}")


def write_cases_json(out_dir: Path) -> None:
    """Informational case list; main.cc never reads it (see FORMAT.md)."""
    payload = {
        "note": "Informational only. example/conv2d_test/main.cc:4 mentions "
        "cases.json but never reads it. Schema needs C++ confirmation.",
        "conv2d_cases": CASES,
        "batchnorm_cases": BN_CASES,
        "pool_cases": POOL_CASES,
        "bn_eps": BN_EPS,
        "bn_momentum": BN_MOMENTUM,
        "bn_c": BN_C,
        "bn_hw": [BN_H, BN_W],
    }
    (out_dir / "cases.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dump PyTorch .bin references for example/conv2d_test/*.cc"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Reference directory (default: example/cifar10/weights/)",
    )
    parser.add_argument(
        "--seed", type=int, default=1234, help="Base seed for deterministic data"
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for case in CASES:
        dump_case(out_dir, case, args.seed)
    for case in BN_CASES:
        dump_bn_case(out_dir, case, args.seed)
    for case in POOL_CASES:
        dump_pool_case(out_dir, case, args.seed)
    write_cases_json(out_dir)
    print(
        f"\nDone: {len(CASES)} conv2d + {len(BN_CASES)} BN + "
        f"{len(POOL_CASES)} pool cases -> {out_dir}"
    )
    print("See FORMAT.md for the binary layout and the items needing C++ review.")


if __name__ == "__main__":
    main()
