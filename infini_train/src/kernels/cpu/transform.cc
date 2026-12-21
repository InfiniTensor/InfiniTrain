#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"
#include "infini_train/src/kernels/cpu/layout_traversal.h"

namespace infini_train::kernels::cpu {

namespace {

std::shared_ptr<Tensor> Triangular(const Tensor &input, int64_t diagonal,
                                   bool lower) {
  CHECK_EQ(input.Dims().size(), 2);
  auto output =
      std::make_shared<Tensor>(input.Dims(), input.Dtype(), input.GetDevice());
  const auto bytes = kDataTypeToSize.at(input.Dtype());
  const auto *src = static_cast<const std::byte *>(input.DataPtr());
  auto *dst = static_cast<std::byte *>(output->DataPtr());
  const int64_t cols = input.Dims()[1];
  for (int64_t i = 0; i < static_cast<int64_t>(input.NumElements()); ++i) {
    const int64_t delta = i % cols - i / cols;
    if (lower ? delta <= diagonal : delta >= diagonal) {
      std::memcpy(dst + i * bytes, src + i * bytes, bytes);
    } else {
      std::memset(dst + i * bytes, 0, bytes);
    }
  }
  return output;
}

}  // namespace

std::shared_ptr<Tensor> TrilForward(const std::shared_ptr<Tensor> &input,
                                    int64_t diagonal) {
  return Triangular(*input, diagonal, true);
}

std::shared_ptr<Tensor> TrilBackward(const std::shared_ptr<Tensor> &grad_output,
                                     int64_t diagonal) {
  return TrilForward(grad_output, diagonal);
}

std::shared_ptr<Tensor> TriuForward(const std::shared_ptr<Tensor> &input,
                                    int64_t diagonal) {
  return Triangular(*input, diagonal, false);
}

std::shared_ptr<Tensor> TriuBackward(const std::shared_ptr<Tensor> &grad_output,
                                     int64_t diagonal) {
  return TriuForward(grad_output, diagonal);
}

std::shared_ptr<Tensor> TransposeForward(const std::shared_ptr<Tensor> &input,
                                         int64_t dim0, int64_t dim1) {
  dim0 = dim0 < 0 ? dim0 + input->Dims().size() : dim0;
  dim1 = dim1 < 0 ? dim1 + input->Dims().size() : dim1;
  CHECK(dim0 >= 0 && dim0 < input->Dims().size() && dim1 >= 0 &&
        dim1 < input->Dims().size());

  auto out_dims = input->Dims();
  std::swap(out_dims[dim0], out_dims[dim1]);

  auto output =
      std::make_shared<Tensor>(out_dims, input->Dtype(), input->GetDevice());

  if (output->NumElements() == 0) return output;

  const auto bytes = kDataTypeToSize.at(input->Dtype());
  const auto *src = static_cast<const uint8_t *>(input->DataPtr());
  auto *dst = static_cast<uint8_t *>(output->DataPtr());
  auto strides = input->Strides();
  std::swap(strides[dim0], strides[dim1]);
  layout::ForEachOffset(out_dims, strides, [&](size_t index, size_t offset) {
    std::memcpy(dst + index * bytes, src + offset * bytes, bytes);
  });
  return output;
}

std::shared_ptr<Tensor> TransposeBackward(
    const std::shared_ptr<Tensor> &grad_output, int64_t dim0, int64_t dim1) {
  return TransposeForward(grad_output, dim1, dim0);
}

namespace {
std::shared_ptr<Tensor> ApplyMask(const std::shared_ptr<Tensor> &input,
                                  const std::shared_ptr<Tensor> &mask,
                                  float value) {
  const auto &dims = input->Dims();
  const auto &mask_dims = mask->Dims();
  const bool lead =
      layout::DecideMaskMode(dims, mask_dims) == layout::MaskMode::kLead;
  const size_t start = lead ? 0 : dims.size() - mask_dims.size();
  const auto dtype = input->Dtype();
  auto output = std::make_shared<Tensor>(dims, dtype, input->GetDevice());
  if (output->NumElements() == 0) return output;
  const auto cast_mask =
      mask->Dtype() == dtype ? mask : std::make_shared<Tensor>(mask->To(dtype));
  const bool dense =
      input->IsContiguous() && cast_mask->IsContiguous() &&
      std::equal(mask_dims.begin(), mask_dims.end(), dims.begin() + start);
  const int64_t count = output->NumElements();
  const int64_t period =
      lead ? count / mask->NumElements() : mask->NumElements();
  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES>(
      dtype,
      [&]<typename T>() {
        const auto *src = static_cast<const T *>(input->DataPtr());
        const auto *mk = static_cast<const T *>(cast_mask->DataPtr());
        auto *dst = static_cast<T *>(output->DataPtr());
        auto masked = [&](int64_t m) {
          return std::abs(common::cpu::Cast<double>(mk[m]) - 1.0) < 1e-5;
        };
        const T fill = common::cpu::Cast<T>(value);
        if (dense) {
          for (int64_t i = 0; i < count; ++i)
            dst[i] = masked(lead ? i / period : i % period) ? fill : src[i];
          return;
        }
        std::vector<int64_t> mask_strides(dims.size());
        for (size_t d = 0; d < mask_dims.size(); ++d)
          if (mask_dims[d] != 1)
            mask_strides[start + d] = cast_mask->Strides()[d];
        const int64_t in_step = dims.empty() ? 0 : input->Strides().back();
        const int64_t mask_step = dims.empty() ? 0 : mask_strides.back();
        layout::ForEachRow(dims, [&](size_t row, size_t width) {
          const int64_t in_base = input->ElementOffset(row);
          const int64_t mask_base = layout::Offset(row, dims, mask_strides);
          for (size_t j = 0; j < width; ++j) {
            dst[row + j] = masked(mask_base + j * mask_step)
                               ? fill
                               : src[in_base + j * in_step];
          }
        });
      },
      "CPU Mask");
  return output;
}
}  // namespace

std::shared_ptr<Tensor> MaskForward(const std::shared_ptr<Tensor> &input,
                                    const std::shared_ptr<Tensor> &mask,
                                    float value) {
  return ApplyMask(input, mask, value);
}

std::shared_ptr<Tensor> MaskBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &mask) {
  return ApplyMask(grad_output, mask, 0.0f);
}

std::shared_ptr<Tensor> RepeatInterleaveForward(
    const std::shared_ptr<Tensor> &input, int64_t repeat, int64_t dim) {
  CHECK_GT(repeat, 0);
  CHECK_GE(dim, 0);
  CHECK_LT(dim, input->Dims().size());

  const auto &input_dims = input->Dims();
  const int64_t dim_size = input_dims[dim];
  CHECK_LE(dim_size, std::numeric_limits<int64_t>::max() / repeat);

  std::vector<int64_t> output_dims = input_dims;
  output_dims[dim] = dim_size * repeat;
  auto output =
      std::make_shared<Tensor>(output_dims, input->Dtype(), input->GetDevice());

  if (output->NumElements() == 0) return output;

  const auto inner =
      std::accumulate(input_dims.begin() + dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());
  const size_t elem_size = kDataTypeToSize.at(input->Dtype());
  const auto *input_ptr = static_cast<const std::byte *>(input->DataPtr());
  auto *output_ptr = static_cast<std::byte *>(output->DataPtr());

  const auto row_bytes = inner * elem_size;
  const auto rows = input->NumElements() / inner;
  for (size_t row = 0; row < rows; ++row) {
    for (int64_t r = 0; r < repeat; ++r) {
      std::memcpy(output_ptr + (row * repeat + r) * row_bytes,
                  input_ptr + row * row_bytes, row_bytes);
    }
  }
  return output;
}

std::shared_ptr<Tensor> RepeatInterleaveBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t dim) {
  CHECK_GE(dim, 0);
  CHECK_LT(dim, input_dims.size());

  const auto &grad_dims = grad_output->Dims();
  CHECK_EQ(grad_dims.size(), input_dims.size());
  for (size_t i = 0; i < input_dims.size(); ++i) {
    if (i != static_cast<size_t>(dim)) CHECK_EQ(grad_dims[i], input_dims[i]);
  }
  const int64_t dim_size = input_dims[dim];
  if (!dim_size) CHECK_EQ(grad_dims[dim], 0);
  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  if (grad_input->NumElements() == 0) return grad_input;

  const int64_t repeat = grad_dims[dim] / dim_size;
  CHECK_EQ(grad_dims[dim], dim_size * repeat);
  const auto inner =
      std::accumulate(input_dims.begin() + dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());
  const auto rows = grad_input->NumElements() / inner;
  core::cpu::DispatchCpuFunc<INFINI_ALL_NUMERIC_TYPES, INFINI_LOGICAL_TYPES>(
      grad_output->Dtype(),
      [&]<typename T>() {
        using Acc = std::conditional_t<
            std::is_integral_v<T>, uint64_t,
            std::conditional_t<std::is_same_v<T, double>, double, float>>;
        const auto *src = static_cast<const T *>(grad_output->DataPtr());
        auto *dst = static_cast<T *>(grad_input->DataPtr());
        for (size_t i = 0; i < rows; ++i) {
          for (int64_t j = 0; j < inner; ++j) {
            Acc sum = 0;
            for (int64_t r = 0; r < repeat; ++r) {
              sum += common::cpu::Cast<Acc>(src[(i * repeat + r) * inner + j]);
            }
            dst[i * inner + j] = common::cpu::Cast<T>(sum);
          }
        }
      },
      "CPU RepeatInterleaveBackward");
  return grad_input;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_TRANSFORM_KERNEL(kernel_name)         \
  REGISTER_KERNEL_WITH_CAPABILITIES(                       \
      infini_train::Device::DeviceType::kCPU, kernel_name, \
      infini_train::kernels::cpu::kernel_name, false, false)

REGISTER_CPU_TRANSFORM_KERNEL(TrilForward)
REGISTER_CPU_TRANSFORM_KERNEL(TrilBackward)
REGISTER_CPU_TRANSFORM_KERNEL(TriuForward)
REGISTER_CPU_TRANSFORM_KERNEL(TriuBackward)
REGISTER_CPU_TRANSFORM_KERNEL(TransposeForward)
REGISTER_CPU_TRANSFORM_KERNEL(TransposeBackward)
REGISTER_KERNEL_WITH_CAPABILITIES(infini_train::Device::DeviceType::kCPU,
                                  MaskForward,
                                  infini_train::kernels::cpu::MaskForward, true,
                                  false)
REGISTER_KERNEL_WITH_CAPABILITIES(infini_train::Device::DeviceType::kCPU,
                                  MaskBackward,
                                  infini_train::kernels::cpu::MaskBackward,
                                  true, false)
REGISTER_CPU_TRANSFORM_KERNEL(RepeatInterleaveForward)
REGISTER_CPU_TRANSFORM_KERNEL(RepeatInterleaveBackward)

#undef REGISTER_CPU_TRANSFORM_KERNEL
