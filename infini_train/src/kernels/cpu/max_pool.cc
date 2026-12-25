#include <stdint.h>

#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
std::vector<std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input,
    const std::vector<int64_t> &output_dims, int64_t kernel, int64_t stride,
    int64_t padding, bool save) {
  const auto &dims = input->Dims();
  const auto *data = static_cast<const float *>(input->DataPtr());
  auto output = std::make_shared<Tensor>(output_dims, DataType::kFLOAT32);
  auto indices =
      save ? std::make_shared<Tensor>(output_dims, DataType::kINT64) : nullptr;
  auto *values = static_cast<float *>(output->DataPtr());
  auto *indices_data =
      indices ? static_cast<int64_t *>(indices->DataPtr()) : nullptr;
  int64_t output_idx = 0;
  for (int64_t plane = 0; plane < dims[0] * dims[1]; ++plane) {
    for (int64_t row = 0; row < output_dims[2]; ++row) {
      for (int64_t col = 0; col < output_dims[3]; ++col) {
        float best = -std::numeric_limits<float>::infinity();
        int64_t best_index = -1;
        for (int64_t kernel_row = 0; kernel_row < kernel; ++kernel_row) {
          const auto input_row = row * stride + kernel_row - padding;
          if (input_row < 0 || input_row >= dims[2]) {
            continue;
          }
          for (int64_t kernel_col = 0; kernel_col < kernel; ++kernel_col) {
            const auto input_col = col * stride + kernel_col - padding;
            if (input_col < 0 || input_col >= dims[3]) {
              continue;
            }
            const auto index =
                (plane * dims[2] + input_row) * dims[3] + input_col;
            const float value = data[index];
            if (best_index < 0 || value > best || std::isnan(value)) {
              best = value;
              best_index = index;
            }
          }
        }
        values[output_idx] = best;
        if (indices_data) {
          indices_data[output_idx] = best_index;
        }
        ++output_idx;
      }
    }
  }
  return {output, indices};
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims) {
  auto gradient = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  gradient->Fill(0.0f);
  auto *dx = static_cast<float *>(gradient->DataPtr());
  const auto *upstream = static_cast<const float *>(grad_output->DataPtr());
  const auto *chosen = static_cast<const int64_t *>(indices->DataPtr());
  for (size_t index = 0; index < grad_output->NumElements(); ++index) {
    if (chosen[index] >= 0) {
      dx[chosen[index]] += upstream[index];
    }
  }
  return gradient;
}
}  // namespace
}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, MaxPool2dForward,
                infini_train::kernels::cpu::MaxPool2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, MaxPool2dBackward,
                infini_train::kernels::cpu::MaxPool2dBackward)
