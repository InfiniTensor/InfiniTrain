#include <stdint.h>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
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

std::vector<int64_t> ExtractNonReducedStrides(
    const std::shared_ptr<Tensor> &tensor, int64_t actual_dim, bool keep_dim) {
  const auto &strides = tensor->Strides();
  if (!keep_dim) {
    return strides;
  }
  std::vector<int64_t> out;
  out.reserve(strides.size() - 1);
  for (size_t d = 0; d < strides.size(); ++d) {
    if (static_cast<int64_t>(d) != actual_dim) {
      out.push_back(strides[d]);
    }
  }
  return out;
}

}  // namespace

std::shared_ptr<Tensor> ReduceOpForward(
    const std::shared_ptr<Tensor> &input, const int64_t dim,
    const bool keep_dim,
    const std::function<float(const float *, int64_t, int64_t)> &reduce_fn) {
  const auto &input_dims = input->Dims();
  int64_t actual_dim =
      dim < 0 ? dim + static_cast<int64_t>(input_dims.size()) : dim;
  CHECK_GE(actual_dim, 0);
  CHECK_LT(actual_dim, static_cast<int64_t>(input_dims.size()));

  std::vector<int64_t> output_dims = input_dims;
  if (keep_dim) {
    output_dims[actual_dim] = 1;
  } else {
    output_dims.erase(output_dims.begin() + actual_dim);
  }

  auto output = std::make_shared<Tensor>(output_dims, DataType::kFLOAT32);

  int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim,
                      int64_t{1}, std::multiplies<int64_t>());
  int64_t H = input_dims[actual_dim];
  int64_t W =
      std::accumulate(input_dims.begin() + actual_dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());

  if (N * W == 0) {
    return output;
  }

  const float *input_ptr = static_cast<const float *>(input->DataPtr());
  float *output_ptr = static_cast<float *>(output->DataPtr());

  if (input->IsContiguous()) {
    for (int64_t n = 0; n < N; ++n) {
      for (int64_t w = 0; w < W; ++w) {
        const float *segment = &input_ptr[(n * H) * W + w];
        output_ptr[n * W + w] = reduce_fn(segment, H, W);
      }
    }
    return output;
  }

  std::vector<int64_t> non_red_dims;
  std::vector<int64_t> non_red_strides;
  non_red_dims.reserve(input_dims.size() - 1);
  non_red_strides.reserve(input_dims.size() - 1);
  const auto &in_strides = input->Strides();
  for (size_t d = 0; d < input_dims.size(); ++d) {
    if (static_cast<int64_t>(d) != actual_dim) {
      non_red_dims.push_back(input_dims[d]);
      non_red_strides.push_back(in_strides[d]);
    }
  }
  const auto coalesced = CoalesceDimensions(non_red_dims, {non_red_strides});
  const int64_t h_stride = in_strides[actual_dim];
  const int64_t total_out = N * W;

  for (int64_t idx = 0; idx < total_out; ++idx) {
    const int64_t base =
        ComputeStridedOffset(idx, coalesced.dims, coalesced.strides_list[0]);
    output_ptr[idx] = reduce_fn(input_ptr + base, H, h_stride);
  }

  return output;
}

std::shared_ptr<Tensor> ReduceOpBackwardMask(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &reduced,
    const std::vector<int64_t> &input_dims, const int64_t dim,
    const bool keep_dim, const std::function<bool(float, float)> &mask_fn) {
  (void)mask_fn;
  int64_t actual_dim =
      dim < 0 ? dim + static_cast<int64_t>(input_dims.size()) : dim;
  CHECK_GE(actual_dim, 0);
  CHECK_LT(actual_dim, static_cast<int64_t>(input_dims.size()));

  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);

  int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim,
                      int64_t{1}, std::multiplies<int64_t>());
  int64_t H = input_dims[actual_dim];
  int64_t W =
      std::accumulate(input_dims.begin() + actual_dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());

  if (N * H * W == 0) {
    return grad_input;
  }

  const float *input_ptr = static_cast<const float *>(input->DataPtr());
  const float *grad_output_ptr =
      static_cast<const float *>(grad_output->DataPtr());
  const float *reduced_ptr = static_cast<const float *>(reduced->DataPtr());
  float *grad_input_ptr = static_cast<float *>(grad_input->DataPtr());

  if (input->IsContiguous() && grad_output->IsContiguous() &&
      reduced->IsContiguous()) {
    for (int64_t n = 0; n < N; ++n) {
      for (int64_t w = 0; w < W; ++w) {
        int64_t reduced_idx = n * W + w;
        float target = reduced_ptr[reduced_idx];

        for (int64_t h = 0; h < H; ++h) {
          int64_t input_idx = (n * H + h) * W + w;
          float value = input_ptr[input_idx];
          grad_input_ptr[input_idx] =
              (value == target) ? grad_output_ptr[reduced_idx] : 0.0f;
        }
      }
    }
    return grad_input;
  }

  std::vector<int64_t> non_red_dims;
  std::vector<int64_t> in_non_red_strides;
  non_red_dims.reserve(input_dims.size() - 1);
  in_non_red_strides.reserve(input_dims.size() - 1);
  const auto &in_strides = input->Strides();
  for (size_t d = 0; d < input_dims.size(); ++d) {
    if (static_cast<int64_t>(d) != actual_dim) {
      non_red_dims.push_back(input_dims[d]);
      in_non_red_strides.push_back(in_strides[d]);
    }
  }
  const auto go_non_red_strides =
      ExtractNonReducedStrides(grad_output, actual_dim, keep_dim);
  const auto red_non_red_strides =
      ExtractNonReducedStrides(reduced, actual_dim, keep_dim);
  const auto coalesced = CoalesceDimensions(
      non_red_dims,
      {in_non_red_strides, go_non_red_strides, red_non_red_strides});
  const int64_t in_h_stride = in_strides[actual_dim];

  for (int64_t n = 0; n < N; ++n) {
    for (int64_t w = 0; w < W; ++w) {
      const int64_t reduced_idx = n * W + w;
      const int64_t in_base = ComputeStridedOffset(reduced_idx, coalesced.dims,
                                                   coalesced.strides_list[0]);
      const int64_t go_off = ComputeStridedOffset(reduced_idx, coalesced.dims,
                                                  coalesced.strides_list[1]);
      const int64_t red_off = ComputeStridedOffset(reduced_idx, coalesced.dims,
                                                   coalesced.strides_list[2]);
      const float target = reduced_ptr[red_off];
      const float go_val = grad_output_ptr[go_off];

      for (int64_t h = 0; h < H; ++h) {
        const int64_t out_idx = (n * H + h) * W + w;
        const float value = input_ptr[in_base + h * in_h_stride];
        grad_input_ptr[out_idx] = (value == target) ? go_val : 0.0f;
      }
    }
  }

  return grad_input;
}

std::shared_ptr<Tensor> ReduceOpBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, const int64_t dim,
    const bool keep_dim, const std::function<float(float, int64_t)> &scale_fn) {
  int64_t actual_dim =
      dim < 0 ? dim + static_cast<int64_t>(input_dims.size()) : dim;
  CHECK_GE(actual_dim, 0);
  CHECK_LT(actual_dim, static_cast<int64_t>(input_dims.size()));

  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);

  int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim,
                      int64_t{1}, std::multiplies<int64_t>());
  int64_t H = input_dims[actual_dim];
  int64_t W =
      std::accumulate(input_dims.begin() + actual_dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());

  if (N * H * W == 0) {
    return grad_input;
  }

  const float *grad_output_ptr =
      static_cast<const float *>(grad_output->DataPtr());
  float *grad_input_ptr = static_cast<float *>(grad_input->DataPtr());

  if (grad_output->IsContiguous()) {
    for (int64_t n = 0; n < N; ++n) {
      for (int64_t h = 0; h < H; ++h) {
        for (int64_t w = 0; w < W; ++w) {
          int64_t output_idx = n * W + w;
          int64_t input_idx = (n * H + h) * W + w;
          grad_input_ptr[input_idx] = scale_fn(grad_output_ptr[output_idx], H);
        }
      }
    }
    return grad_input;
  }

  std::vector<int64_t> non_red_dims;
  non_red_dims.reserve(input_dims.size() - 1);
  for (size_t d = 0; d < input_dims.size(); ++d) {
    if (static_cast<int64_t>(d) != actual_dim) {
      non_red_dims.push_back(input_dims[d]);
    }
  }
  const auto go_non_red_strides =
      ExtractNonReducedStrides(grad_output, actual_dim, keep_dim);
  const auto coalesced = CoalesceDimensions(non_red_dims, {go_non_red_strides});

  for (int64_t n = 0; n < N; ++n) {
    for (int64_t w = 0; w < W; ++w) {
      const int64_t output_idx = n * W + w;
      const int64_t go_off = ComputeStridedOffset(output_idx, coalesced.dims,
                                                  coalesced.strides_list[0]);
      const float scaled = scale_fn(grad_output_ptr[go_off], H);
      for (int64_t h = 0; h < H; ++h) {
        grad_input_ptr[(n * H + h) * W + w] = scaled;
      }
    }
  }

  return grad_input;
}

std::shared_ptr<Tensor> MeanForward(const std::shared_ptr<Tensor> &input,
                                    const int64_t dim, const bool keep_dim) {
  return ReduceOpForward(input, dim, keep_dim,
                         [](const float *data, int64_t len, int64_t stride) {
                           float sum = 0.0f;
                           for (int64_t i = 0; i < len; ++i) {
                             sum += data[i * stride];
                           }
                           return sum / static_cast<float>(len);
                         });
}

std::shared_ptr<Tensor> MeanBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::vector<int64_t> &input_dims,
                                     const int64_t dim, const bool keep_dim) {
  return ReduceOpBackward(
      grad_output, input_dims, dim, keep_dim,
      [](float grad, int64_t len) { return grad / static_cast<float>(len); });
}

std::shared_ptr<Tensor> SumForward(const std::shared_ptr<Tensor> &input,
                                   const int64_t dim, const bool keep_dim) {
  return ReduceOpForward(input, dim, keep_dim,
                         [](const float *data, int64_t len, int64_t stride) {
                           float sum = 0.0f;
                           for (int64_t i = 0; i < len; ++i) {
                             sum += data[i * stride];
                           }
                           return sum;
                         });
}

std::shared_ptr<Tensor> SumBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::vector<int64_t> &input_dims,
                                    const int64_t dim, const bool keep_dim) {
  return ReduceOpBackward(grad_output, input_dims, dim, keep_dim,
                          [](float grad, int64_t) { return grad; });
}

std::shared_ptr<Tensor> MaxForward(const std::shared_ptr<Tensor> &input,
                                   const int64_t dim, const bool keep_dim) {
  return ReduceOpForward(
      input, dim, keep_dim, [](const float *data, int64_t len, int64_t stride) {
        float max_val = -std::numeric_limits<float>::infinity();
        for (int64_t i = 0; i < len; ++i) {
          max_val = std::max(max_val, data[i * stride]);
        }
        return max_val;
      });
}

std::shared_ptr<Tensor> MaxBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input,
                                    const std::shared_ptr<Tensor> &reduced,
                                    const int64_t dim, bool keep_dim) {
  return ReduceOpBackwardMask(
      input, grad_output, reduced, input->Dims(), dim, keep_dim,
      [](float val, float current) { return val > current; });
}

std::shared_ptr<Tensor> MinForward(const std::shared_ptr<Tensor> &input,
                                   const int64_t dim, const bool keep_dim) {
  return ReduceOpForward(
      input, dim, keep_dim, [](const float *data, int64_t len, int64_t stride) {
        float min_val = std::numeric_limits<float>::infinity();
        for (int64_t i = 0; i < len; ++i) {
          min_val = std::min(min_val, data[i * stride]);
        }
        return min_val;
      });
}

std::shared_ptr<Tensor> MinBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input,
                                    const std::shared_ptr<Tensor> &reduced,
                                    const int64_t dim, bool keep_dim) {
  return ReduceOpBackwardMask(
      input, grad_output, reduced, input->Dims(), dim, keep_dim,
      [](float val, float current) { return val < current; });
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_REDUCTION_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_REDUCTION_KERNEL(MeanForward)
REGISTER_CPU_REDUCTION_KERNEL(MeanBackward)
REGISTER_CPU_REDUCTION_KERNEL(SumForward)
REGISTER_CPU_REDUCTION_KERNEL(SumBackward)
REGISTER_CPU_REDUCTION_KERNEL(MaxForward)
REGISTER_CPU_REDUCTION_KERNEL(MaxBackward)
REGISTER_CPU_REDUCTION_KERNEL(MinForward)
REGISTER_CPU_REDUCTION_KERNEL(MinBackward)

#undef REGISTER_CPU_REDUCTION_KERNEL
