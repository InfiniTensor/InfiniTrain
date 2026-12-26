"""Generate deterministic C++ references for stride tests with CPU PyTorch.

By default, generate in memory and print a summary. Use --emit-cpp to update
the checked-in C++ header or --output PATH to write it elsewhere.
"""

from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path
import struct
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

CASES: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = {
    "unary": ((3, 6), (1,), (1,)),
    "broadcast": ((1, 2), (1, 3), (2, 3)),
    "expand": ((1, 1, 4), (1, 2, 3), (1,)),
    "matmul": ((2, 3, 4), (2, 3, 6), (1,)),
    "linear": ((2, 3, 4), (3, 5), (5,)),
    "layernorm": ((2, 3, 4), (3,), (3,)),
    "rmsnorm": ((2, 3, 4), (3,), (1,)),
    "attention_rope": ((2, 4, 3), (4,), (4,)),
    "matmul_expanded_batches": ((1, 3, 4), (2, 4, 5), (1,)),
    "matmul_permuted_batches": ((2, 3, 4, 5), (2, 3, 4, 6), (1,)),
    "linear_non_affine": ((2, 3, 4), (5, 4), (5,)),
    "layernorm_strided_parameters": ((2, 3, 4), (6,), (6,)),
}


def format_float_cpp(value: float) -> str:
    packed = struct.pack("<f", value)
    f32 = struct.unpack("<f", packed)[0]
    if f32 == 0.0:
        sign = struct.unpack("<I", packed)[0] >> 31
        return "-0.f" if sign else "0"
    for digits in range(1, 10):
        text = format(f32, f".{digits}g")
        if struct.pack("<f", float(text)) == packed:
            if "." not in text and "e" not in text and "E" not in text:
                return text
            if text.startswith("0."):
                text = text[1:]
            elif text.startswith("-0."):
                text = "-" + text[2:]
            return f"{text}f"
    text = format(f32, ".9g")
    if "." not in text and "e" not in text and "E" not in text:
        return f"{text}.f"
    return f"{text}f"


def evaluate(
    name: str, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    import torch

    if name == "training":
        h = torch.nn.functional.linear(x.transpose(1, 2), w.t(), b)
        # Emulate CUDA's FP32 normalization arithmetic in this CPU fixture.
        # Cast each result back to the activation dtype at the op boundary.
        stat = h.square().mean(-1, keepdim=True) + 1e-5
        rms = h * stat.float().rsqrt().to(h.dtype)
        rotated = torch.cat((-rms[..., 2:], rms[..., :2]), dim=-1)
        z = rms + rotated * 0.2
        q = torch.nn.functional.layer_norm(z.float(), (4,)).to(h.dtype)
        return h + torch.softmax(q @ q.transpose(-1, -2) * 0.5, dim=-1) @ q
    if name == "unary":
        t = x[:, 1::2].transpose(0, 1)
        return torch.sin(t).tanh() * torch.cos(t)
    if name == "broadcast":
        return x.transpose(0, 1) * w + b
    if name == "expand":
        return (x.expand(2, 3, 4).permute(2, 0, 1) + w).square()
    if name == "matmul":
        return x.transpose(1, 2) @ w[:, :, ::2]
    if name == "matmul_expanded_batches":
        return x.expand(2, 3, 4) @ w
    if name == "matmul_permuted_batches":
        return x.permute(1, 0, 3, 2) @ w.permute(1, 0, 2, 3)
    if name == "linear":
        return torch.nn.functional.linear(x.transpose(1, 2), w.t(), b)
    if name == "linear_non_affine":
        return torch.nn.functional.linear(x.transpose(0, 1), w, b)
    if name == "layernorm":
        return torch.nn.functional.layer_norm(
            x.transpose(1, 2),
            (3,),
            w,
            b,
            1e-5,
        )
    if name == "layernorm_strided_parameters":
        return torch.nn.functional.layer_norm(
            x.transpose(1, 2), (3,), w[::2], b[1::2], 1e-5
        )
    if name == "rmsnorm":
        t = x.transpose(1, 2)
        return t * (t.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * w
    if name == "attention_rope":
        t = x.transpose(1, 2)
        rotated = torch.cat((-t[..., 2:], t[..., :2]), dim=-1)
        q = t * w + rotated * b
        return torch.softmax(q @ q.transpose(-1, -2) * 0.5, dim=-1) @ q
    raise ValueError(f"Unknown case: {name}")


def format_slice(shape: tuple[int, ...], offset: int, count: int) -> str:
    padded = list(shape) + [0] * (4 - len(shape))
    dims_str = ", ".join(str(d) for d in padded)
    return f"{{{len(shape)}, {{{dims_str}}}, {offset}, {count}}}"


def format_case(name: str, *fields: str | int | bool) -> str:
    parts = [f'"{name}"']
    for field in fields:
        if isinstance(field, bool):
            parts.append("true" if field else "false")
        else:
            parts.append(str(field))
    return "    {" + ",\n     ".join(parts) + "}"


def emit_cpp(seed: int) -> str:
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_default_device("cpu")
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(seed)

    values: list[str] = []

    def append_tensor(
        tensor: torch.Tensor,
    ) -> tuple[tuple[int, ...], int, int]:
        flat = tensor.detach().float().cpu().contiguous().flatten().tolist()
        offset = len(values)
        values.extend(format_float_cpp(v) for v in flat)
        return tuple(tensor.shape), offset, len(flat)

    def append_slice(tensor: torch.Tensor) -> str:
        return format_slice(*append_tensor(tensor))

    def append_offset(tensor: torch.Tensor) -> int:
        return append_tensor(tensor)[1]

    def forward_backward_case(name: str, tensors: list[torch.Tensor]) -> str:
        y = evaluate(name, *tensors)
        y.square().sum().backward()
        slices = [append_slice(t) for t in (*tensors, y)]
        grad_offsets = []
        for t in tensors:
            grad = torch.zeros_like(t) if t.grad is None else t.grad
            grad_offsets.append(append_offset(grad))
        # Keep zero placeholders so the reference value offsets stay stable.
        has_grad = [t.grad is not None for t in tensors]
        return format_case(name, *slices, *grad_offsets, *has_grad)

    case_entries: list[str] = []
    for name, shapes in CASES.items():
        tensors = [torch.randn(s, requires_grad=True) for s in shapes]
        case_entries.append(forward_backward_case(name, tensors))

    def training_reference(name: str, initial: list[torch.Tensor]) -> str:
        tensors = [t.clone().requires_grad_() for t in initial]
        init_x, init_w, init_b = map(append_slice, tensors)
        steps = 8
        rate = 0.001
        step_entries: list[str] = []
        for _ in range(steps):
            y = evaluate("training", *tensors)
            y_shape, y_off, y_count = append_tensor(y)
            y.square().sum().backward()
            offsets = [y_off]
            with torch.no_grad():
                for tensor in tensors:
                    assert tensor.grad is not None
                    offsets.append(append_offset(tensor.grad))
                    if tensor.dtype == torch.bfloat16:
                        # CUDA SGD uses add_(grad, alpha=-rate). A separate
                        # BF16 multiply would round before the subtraction.
                        update = torch.add(
                            tensor.float(), tensor.grad.float(), alpha=-rate
                        )
                        tensor.copy_(update)
                    else:
                        tensor -= rate * tensor.grad
                    tensor.grad = None
            step_entries.append("{" + ", ".join(map(str, offsets)) + "}")
        final_x, final_w, final_b = map(append_offset, tensors)
        y_spec = format_slice(y_shape, 0, y_count)
        return (
            f"constexpr TrainingSpec {name} = {{\n"
            f"    {steps},\n"
            f"    {format_float_cpp(rate)},\n"
            f"    {init_x},\n"
            f"    {init_w},\n"
            f"    {init_b},\n"
            f"    {y_spec},\n"
            "    {" + ",\n     ".join(step_entries) + "},\n"
            f"    {final_x},\n"
            f"    {final_w},\n"
            f"    {final_b},\n"
            "};\n\n"
        )

    train_shapes = ((2, 4, 3), (4, 4), (4,))
    initial = [torch.randn(s) for s in train_shapes]
    training = training_reference("kTrainingReference", initial)

    # Keep all new draws after the original FP32 cases and training sequence.
    bf16_entries: list[str] = []
    for name, shapes in CASES.items():
        tensors = [
            torch.randn(s).to(torch.bfloat16).detach().requires_grad_(True)
            for s in shapes
        ]
        bf16_entries.append(forward_backward_case(name, tensors))

    # Put signed zeros and both pairs of ties in the selected columns.
    base = torch.randn(3, 6)
    base[:2, 1::2] = torch.tensor(
        [
            [-0.0, 1.0 + 1.0 / 256.0, 1.0 + 1.0 / 2048.0],
            [0.0, 1.0 + 3.0 / 256.0, 1.0 + 3.0 / 2048.0],
        ]
    )
    base[2, 1] = 2.0**-20
    base[2, 3] = -1.0 - 1.0 / 256.0
    view = base[:, 1::2].transpose(0, 1)
    cast_base = append_slice(base)
    cast_view = append_slice(view)
    cast_offsets = [
        append_offset(view.to(torch.bfloat16).float()),
        append_offset(view.to(torch.float16).float()),
    ]
    for dtype in (torch.bfloat16, torch.float16):
        narrow = base.to(dtype)
        narrow_view = narrow[:, 1::2].transpose(0, 1)
        cast_offsets.append(append_offset(narrow.float()))
        cast_offsets.append(append_offset(narrow_view.float()))

    dtypes = (("fp32", torch.float32), ("bf16", torch.bfloat16))
    fill_entries: list[str] = []
    for name, dtype in dtypes:
        is_bf16 = dtype == torch.bfloat16
        fill_value = -2.25 if is_bf16 else -2.375
        initial_base = torch.randn(3, 5).to(dtype)
        initial_base[0, 0] = -0.0  # Outside the view, preserved bitwise.
        working = initial_base.clone()
        v = working[:, 1:5:2].transpose(0, 1)
        v.fill_(fill_value)
        fill_entries.append(
            format_case(
                name,
                is_bf16,
                format_float_cpp(fill_value),
                append_slice(initial_base),
                append_slice(v),
                append_offset(working),
            )
        )

    dim = 4
    eps = 1e-6  # Match infini_train::nn::RMSNorm even for BF16.
    rms_entries: list[str] = []
    for transpose_input in (False, True):
        shape = (2, dim, 3) if transpose_input else (2, 3, dim)
        layout = "transposed" if transpose_input else "contiguous"
        for name, dtype in dtypes:
            x_base = torch.randn(shape).to(dtype).requires_grad_(True)
            x_in = x_base.transpose(1, 2) if transpose_input else x_base
            w_init = torch.randn(dim).to(dtype)
            mod = torch.nn.RMSNorm(dim, eps=eps, dtype=dtype)
            with torch.no_grad():
                mod.weight.copy_(w_init)
            y = mod(x_in)
            y.square().sum().backward()
            assert x_base.grad is not None
            assert mod.weight.grad is not None
            rms_entries.append(
                format_case(
                    f"{name}_{layout}",
                    dtype == torch.bfloat16,
                    transpose_input,
                    dim,
                    format_float_cpp(eps),
                    append_slice(x_base),
                    append_slice(mod.weight),
                    append_slice(y),
                    append_offset(x_base.grad),
                    append_offset(mod.weight.grad),
                )
            )

    # Reuse the same FP32 draws so both training references start from
    # identical parameters up to the explicit BF16 conversion.
    bf16_training = training_reference(
        "kBf16TrainingReference", [t.to(torch.bfloat16) for t in initial]
    )

    rows: list[str] = []
    line = "  "
    for idx, lit in enumerate(values):
        sep = "," if idx + 1 < len(values) else ""
        token = f"{lit}{sep}"
        if len(line) + len(token) > 80:
            rows.append(line)
            line = "  " + token
        else:
            line += token
    if line.strip():
        rows.append(line)

    torch_version = torch.__version__
    return (
        "// Generated by scripts/generate_stride_reference.py --emit-cpp "
        f"(PyTorch {torch_version}, seed={seed}).\n"
        "#pragma once\n\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n\n"
        "namespace infini_train::pytorch_reference {\n\n"
        f'constexpr const char *kPyTorchVersion = "{torch_version}";\n'
        f"constexpr int kReferenceSeed = {seed};\n\n"
        "struct TensorSlice {\n"
        "  size_t rank;\n"
        "  int64_t dims[4];\n"
        "  size_t offset;\n"
        "  size_t count;\n"
        "};\n\n"
        "struct ForwardBackwardCase {\n"
        "  const char *name;\n"
        "  TensorSlice x;\n"
        "  TensorSlice w;\n"
        "  TensorSlice b;\n"
        "  TensorSlice y;\n"
        "  size_t gx_offset;\n"
        "  size_t gw_offset;\n"
        "  size_t gb_offset;\n"
        "  bool has_grad_x;\n"
        "  bool has_grad_w;\n"
        "  bool has_grad_b;\n"
        "};\n\n"
        "struct TrainingStepOffsets {\n"
        "  size_t y;\n"
        "  size_t gx;\n"
        "  size_t gw;\n"
        "  size_t gb;\n"
        "};\n\n"
        "struct TrainingSpec {\n"
        "  size_t steps;\n"
        "  float rate;\n"
        "  TensorSlice initial_x;\n"
        "  TensorSlice initial_w;\n"
        "  TensorSlice initial_b;\n"
        "  TensorSlice y_shape;\n"
        "  TrainingStepOffsets step_offsets[8];\n"
        "  size_t final_x;\n"
        "  size_t final_w;\n"
        "  size_t final_b;\n"
        "};\n\n"
        "struct CastReferenceSpec {\n"
        "  TensorSlice base;\n"
        "  TensorSlice view;\n"
        "  size_t bf16_roundtrip_offset;\n"
        "  size_t fp16_roundtrip_offset;\n"
        "  size_t narrow_bf16_base_offset;\n"
        "  size_t narrow_bf16_view_to_fp32_offset;\n"
        "  size_t narrow_fp16_base_offset;\n"
        "  size_t narrow_fp16_view_to_fp32_offset;\n"
        "};\n\n"
        "struct FillReferenceCase {\n"
        "  const char *name;\n"
        "  bool is_bf16;\n"
        "  float fill_value;\n"
        "  TensorSlice initial_base;\n"
        "  TensorSlice filled_view;\n"
        "  size_t expected_base_offset;\n"
        "};\n\n"
        "struct RmsNormModuleCase {\n"
        "  const char *name;\n"
        "  bool is_bf16;\n"
        "  bool transpose_input;\n"
        "  int64_t dim;\n"
        "  float eps;\n"
        "  TensorSlice x_base;\n"
        "  TensorSlice weight;\n"
        "  TensorSlice y;\n"
        "  size_t gx_base_offset;\n"
        "  size_t gw_offset;\n"
        "};\n\n"
        "// clang-format off\n"
        "constexpr float kReferenceValues[] = {\n" + "\n".join(rows) + "\n};\n"
        "// clang-format on\n\n"
        "constexpr ForwardBackwardCase kForwardBackwardCases[] = {\n"
        + ",\n".join(case_entries)
        + ",\n};\n\n"
        + training
        + bf16_training
        + "constexpr ForwardBackwardCase kBf16ReferenceCases[] = {\n"
        + ",\n".join(bf16_entries)
        + ",\n};\n\n"
        "constexpr CastReferenceSpec kCastReference = {\n"
        f"    {cast_base},\n"
        f"    {cast_view},\n"
        "    " + ",\n    ".join(map(str, cast_offsets)) + ",\n};\n\n"
        "constexpr FillReferenceCase kFillCases[] = {\n"
        + ",\n".join(fill_entries)
        + ",\n};\n\n"
        "constexpr RmsNormModuleCase kRmsNormModuleCases[] = {\n"
        + ",\n".join(rms_entries)
        + ",\n};\n\n"
        "}  // namespace infini_train::pytorch_reference\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed",
        type=int,
        default=20261201,
        help="Deterministic PyTorch RNG seed",
    )
    parser.add_argument(
        "--emit-cpp",
        action="store_true",
        help="Write the C++ reference header, optionally at --output PATH",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Write the C++ header to this path, with or without --emit-cpp",
    )
    args = parser.parse_args()
    content = emit_cpp(args.seed)
    summary = (
        f"PyTorch {version('torch')}, seed={args.seed}, "
        f"cases={len(CASES)}, bytes={len(content.encode('utf-8'))}"
    )
    if not args.emit_cpp and args.output is None:
        print(f"{summary} (dry-run)")
        return
    if args.output is None:
        args.output = (
            Path(__file__).resolve().parents[1]
            / "tests/tensor/parity/stride_pytorch_reference.inc"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf-8")
    print(f"{summary}: {args.output}")


if __name__ == "__main__":
    main()
