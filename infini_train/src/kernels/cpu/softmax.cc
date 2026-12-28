#include <stddef.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {

int64_t ComputeStridedOffset(int64_t flat_idx, const std::vector<int64_t> &dims,
                             const std::vector<int64_t> &strides) {
  int64_t offset = 0;
  int64_t rem = flat_idx;
  for (int i = static_cast<int>(dims.size()) - 1; i >= 0; --i) {
    const int64_t coord = rem % dims[i];
    rem /= dims[i];
    offset += coord * strides[i];
  }
  return offset;
}

}  // namespace

std::shared_ptr<Tensor> SoftmaxForward(const std::shared_ptr<Tensor> &input,
                                       int64_t dim) {
  const auto &dims = input->Dims();
  dim = dim < 0 ? static_cast<int64_t>(dims.size()) + dim : dim;
  auto output =
      std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());

  const float *input_data = static_cast<const float *>(input->DataPtr());
  float *output_data = static_cast<float *>(output->DataPtr());

  int64_t outer = 1;
  int64_t axis = dims[dim];
  int64_t inner = 1;

  for (int64_t i = 0; i < dim; ++i) {
    outer *= dims[i];
  }
  for (size_t i = static_cast<size_t>(dim) + 1; i < dims.size(); ++i) {
    inner *= dims[i];
  }
  if (outer == 0 || axis == 0 || inner == 0) {
    return output;
  }

  if (input->IsContiguous()) {
    for (int64_t o = 0; o < outer; ++o) {
      for (int64_t i = 0; i < inner; ++i) {
        const int64_t offset = o * axis * inner + i;

        // find max value in the axis dimension
        float max_val = input_data[offset];
        for (int64_t j = 1; j < axis; ++j) {
          max_val = std::max(max_val, input_data[offset + j * inner]);
        }

        // compute sum_exp
        float sum_exp = 0.0f;
        for (int64_t j = 0; j < axis; ++j) {
          output_data[offset + j * inner] =
              std::exp(input_data[offset + j * inner] - max_val);
          sum_exp += output_data[offset + j * inner];
        }

        // normalize
        for (int64_t j = 0; j < axis; ++j) {
          output_data[offset + j * inner] /= sum_exp;
        }
      }
    }
    return output;
  }

  // Strided path: coalesce non-axis dimensions into a single flat slice index.
  std::vector<int64_t> non_axis_dims;
  std::vector<int64_t> non_axis_strides;
  non_axis_dims.reserve(dims.size() - 1);
  non_axis_strides.reserve(dims.size() - 1);
  const auto &in_strides = input->Strides();
  for (size_t d = 0; d < dims.size(); ++d) {
    if (static_cast<int64_t>(d) != dim) {
      non_axis_dims.push_back(dims[d]);
      non_axis_strides.push_back(in_strides[d]);
    }
  }
  const auto coalesced = CoalesceDimensions(non_axis_dims, {non_axis_strides});
  const int64_t axis_stride = in_strides[dim];
  const int64_t total_slices = outer * inner;

  for (int64_t slice = 0; slice < total_slices; ++slice) {
    const int64_t o = slice / inner;
    const int64_t i = slice % inner;
    const int64_t out_base = o * axis * inner + i;
    const int64_t in_base =
        ComputeStridedOffset(slice, coalesced.dims, coalesced.strides_list[0]);

    float max_val = input_data[in_base];
    for (int64_t j = 1; j < axis; ++j) {
      max_val = std::max(max_val, input_data[in_base + j * axis_stride]);
    }

    float sum_exp = 0.0f;
    for (int64_t j = 0; j < axis; ++j) {
      const float exp_val =
          std::exp(input_data[in_base + j * axis_stride] - max_val);
      output_data[out_base + j * inner] = exp_val;
      sum_exp += exp_val;
    }

    for (int64_t j = 0; j < axis; ++j) {
      output_data[out_base + j * inner] /= sum_exp;
    }
  }
  return output;
}

std::shared_ptr<Tensor> SoftmaxBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &output, int64_t dim) {
  const auto &dims = output->Dims();
  dim = dim < 0 ? static_cast<int64_t>(dims.size()) + dim : dim;
  auto grad_input =
      std::make_shared<Tensor>(dims, output->Dtype(), output->GetDevice());
  const float *grad_output_data =
      static_cast<const float *>(grad_output->DataPtr());
  const float *output_data = static_cast<const float *>(output->DataPtr());
  float *grad_input_data = static_cast<float *>(grad_input->DataPtr());

  int64_t outer = 1;
  int64_t inner = 1;
  int64_t axis = dims[dim];

  for (int64_t i = 0; i < dim; ++i) {
    outer *= dims[i];
  }
  for (size_t i = static_cast<size_t>(dim) + 1; i < dims.size(); ++i) {
    inner *= dims[i];
  }
  if (outer == 0 || axis == 0 || inner == 0) {
    return grad_input;
  }

  if (grad_output->IsContiguous() && output->IsContiguous()) {
    for (int64_t o = 0; o < outer; ++o) {
      for (int64_t i = 0; i < inner; ++i) {
        const int64_t offset = o * axis * inner + i;

        // dot product: y * dy
        float dot = 0.0f;
        for (int64_t j = 0; j < axis; ++j) {
          dot += output_data[offset + j * inner] *
                 grad_output_data[offset + j * inner];
        }
        for (int64_t j = 0; j < axis; ++j) {
          grad_input_data[offset + j * inner] =
              output_data[offset + j * inner] *
              (grad_output_data[offset + j * inner] - dot);
        }
      }
    }
    return grad_input;
  }

  std::vector<int64_t> non_axis_dims;
  std::vector<int64_t> go_non_axis_strides;
  std::vector<int64_t> out_non_axis_strides;
  non_axis_dims.reserve(dims.size() - 1);
  go_non_axis_strides.reserve(dims.size() - 1);
  out_non_axis_strides.reserve(dims.size() - 1);
  const auto &go_strides = grad_output->Strides();
  const auto &out_strides = output->Strides();
  for (size_t d = 0; d < dims.size(); ++d) {
    if (static_cast<int64_t>(d) != dim) {
      non_axis_dims.push_back(dims[d]);
      go_non_axis_strides.push_back(go_strides[d]);
      out_non_axis_strides.push_back(out_strides[d]);
    }
  }
  const auto coalesced = CoalesceDimensions(
      non_axis_dims, {go_non_axis_strides, out_non_axis_strides});
  const int64_t go_axis_stride = go_strides[dim];
  const int64_t out_axis_stride = out_strides[dim];
  const int64_t total_slices = outer * inner;

  for (int64_t slice = 0; slice < total_slices; ++slice) {
    const int64_t o = slice / inner;
    const int64_t i = slice % inner;
    const int64_t gi_base = o * axis * inner + i;
    const int64_t go_base =
        ComputeStridedOffset(slice, coalesced.dims, coalesced.strides_list[0]);
    const int64_t out_base =
        ComputeStridedOffset(slice, coalesced.dims, coalesced.strides_list[1]);

    float dot = 0.0f;
    for (int64_t j = 0; j < axis; ++j) {
      dot += output_data[out_base + j * out_axis_stride] *
             grad_output_data[go_base + j * go_axis_stride];
    }
    for (int64_t j = 0; j < axis; ++j) {
      const float y = output_data[out_base + j * out_axis_stride];
      const float dy = grad_output_data[go_base + j * go_axis_stride];
      grad_input_data[gi_base + j * inner] = y * (dy - dot);
    }
  }
  return grad_input;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_SOFTMAX_KERNEL(kernel_name)                       \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_SOFTMAX_KERNEL(SoftmaxForward)
REGISTER_CPU_SOFTMAX_KERNEL(SoftmaxBackward)

#undef REGISTER_CPU_SOFTMAX_KERNEL
