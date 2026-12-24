#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_impl.h"

namespace infini_train::kernels::cpu {
std::shared_ptr<Tensor> ReduceOpForward(
    const std::shared_ptr<Tensor> &input, const int64_t dim,
    const bool keep_dim, const float init_val,
    const std::function<float(float, float)> &step_fn,
    const std::function<float(float, int64_t)> &finalize_fn) {
  const auto &input_dims = input->Dims();
  int64_t actual_dim = dim < 0 ? dim + input_dims.size() : dim;
  CHECK_GE(actual_dim, 0);
  CHECK_LT(actual_dim, input_dims.size());

  std::vector<int64_t> output_dims = input_dims;
  if (keep_dim) {
    output_dims[actual_dim] = 1;
  } else {
    output_dims.erase(output_dims.begin() + actual_dim);
  }

  auto output = std::make_shared<Tensor>(output_dims, DataType::kFLOAT32);

  int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim, 1,
                      std::multiplies<int64_t>());
  int64_t H = input_dims[actual_dim];
  int64_t W = std::accumulate(input_dims.begin() + actual_dim + 1,
                              input_dims.end(), 1, std::multiplies<int64_t>());

  const float *input_ptr = static_cast<const float *>(input->DataPtr());
  float *output_ptr = static_cast<float *>(output->DataPtr());

  if (input->IsContiguous()) {
    for (int64_t n = 0; n < N; ++n) {
      for (int64_t w = 0; w < W; ++w) {
        float acc = init_val;
        for (int64_t h = 0; h < H; ++h) {
          acc = step_fn(acc, input_ptr[(n * H + h) * W + w]);
        }
        output_ptr[n * W + w] = finalize_fn(acc, H);
      }
    }
  } else {
    const auto &in_strides = input->Strides();
    const auto contig_strides =
        TensorImpl::ComputeContiguousStrides(input_dims);
    const size_t ndim = input_dims.size();
    for (int64_t n = 0; n < N; ++n) {
      for (int64_t w = 0; w < W; ++w) {
        float acc = init_val;
        for (int64_t h = 0; h < H; ++h) {
          const int64_t in_off = common::cpu::LinearToStridedOffset(
              (n * H + h) * W + w, ndim, input_dims.data(),
              contig_strides.data(), in_strides.data());
          acc = step_fn(acc, input_ptr[in_off]);
        }
        output_ptr[n * W + w] = finalize_fn(acc, H);
      }
    }
  }

  return output;
}

std::shared_ptr<Tensor> ReduceOpBackwardMask(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &reduced,
    const std::vector<int64_t> &input_dims, const int64_t dim,
    const bool keep_dim, const std::function<bool(float, float)> &mask_fn) {
  std::vector<int64_t> grad_output_dims = grad_output->Dims();
  int64_t actual_dim = dim < 0 ? dim + input_dims.size() : dim;
  if (!keep_dim) {
    grad_output_dims.insert(grad_output_dims.begin() + actual_dim, 1);
  }

  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);

  int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim, 1,
                      std::multiplies<int64_t>());
  int64_t H = input_dims[actual_dim];
  int64_t W = std::accumulate(input_dims.begin() + actual_dim + 1,
                              input_dims.end(), 1, std::multiplies<int64_t>());

  const float *input_ptr = static_cast<const float *>(input->DataPtr());
  const float *grad_output_ptr =
      static_cast<const float *>(grad_output->DataPtr());
  const float *reduced_ptr = static_cast<const float *>(reduced->DataPtr());
  float *grad_input_ptr = static_cast<float *>(grad_input->DataPtr());

  const bool all_contiguous = input->IsContiguous() &&
                              grad_output->IsContiguous() &&
                              reduced->IsContiguous();
  if (all_contiguous) {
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
  } else {
    const auto &in_strides = input->Strides();
    const auto in_contig = TensorImpl::ComputeContiguousStrides(input_dims);
    const auto &red_dims = reduced->Dims();
    const auto &red_strides = reduced->Strides();
    const auto red_contig = TensorImpl::ComputeContiguousStrides(red_dims);
    const auto &g_dims = grad_output->Dims();
    const auto &g_strides = grad_output->Strides();
    const auto g_contig = TensorImpl::ComputeContiguousStrides(g_dims);
    for (int64_t n = 0; n < N; ++n) {
      for (int64_t w = 0; w < W; ++w) {
        const int64_t reduced_idx = n * W + w;
        const int64_t red_off = common::cpu::LinearToStridedOffset(
            reduced_idx, red_dims.size(), red_dims.data(), red_contig.data(),
            red_strides.data());
        const int64_t g_off = common::cpu::LinearToStridedOffset(
            reduced_idx, g_dims.size(), g_dims.data(), g_contig.data(),
            g_strides.data());
        float target = reduced_ptr[red_off];
        float g_val = grad_output_ptr[g_off];

        for (int64_t h = 0; h < H; ++h) {
          const int64_t input_idx = (n * H + h) * W + w;
          const int64_t in_off = common::cpu::LinearToStridedOffset(
              input_idx, input_dims.size(), input_dims.data(), in_contig.data(),
              in_strides.data());
          float value = input_ptr[in_off];
          grad_input_ptr[input_idx] = (value == target) ? g_val : 0.0f;
        }
      }
    }
  }

  return grad_input;
}

std::shared_ptr<Tensor> ReduceOpBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, const int64_t dim,
    const bool keep_dim, const std::function<float(float, int64_t)> &scale_fn) {
  int64_t actual_dim = dim < 0 ? dim + input_dims.size() : dim;
  CHECK_GE(actual_dim, 0);
  CHECK_LT(actual_dim, input_dims.size());

  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);

  int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim, 1,
                      std::multiplies<int64_t>());
  int64_t H = input_dims[actual_dim];
  int64_t W = std::accumulate(input_dims.begin() + actual_dim + 1,
                              input_dims.end(), 1, std::multiplies<int64_t>());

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
  } else {
    const auto &g_dims = grad_output->Dims();
    const auto &g_strides = grad_output->Strides();
    const auto g_contig = TensorImpl::ComputeContiguousStrides(g_dims);
    for (int64_t n = 0; n < N; ++n) {
      for (int64_t h = 0; h < H; ++h) {
        for (int64_t w = 0; w < W; ++w) {
          const int64_t output_idx = n * W + w;
          const int64_t g_off = common::cpu::LinearToStridedOffset(
              output_idx, g_dims.size(), g_dims.data(), g_contig.data(),
              g_strides.data());
          const int64_t input_idx = (n * H + h) * W + w;
          grad_input_ptr[input_idx] = scale_fn(grad_output_ptr[g_off], H);
        }
      }
    }
  }

  return grad_input;
}

std::shared_ptr<Tensor> MeanForward(const std::shared_ptr<Tensor> &input,
                                    const int64_t dim, const bool keep_dim) {
  return ReduceOpForward(
      input, dim, keep_dim, 0.0f, [](float acc, float x) { return acc + x; },
      [](float acc, int64_t len) { return acc / static_cast<float>(len); });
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
  return ReduceOpForward(
      input, dim, keep_dim, 0.0f, [](float acc, float x) { return acc + x; },
      [](float acc, int64_t) { return acc; });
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
      input, dim, keep_dim, -std::numeric_limits<float>::infinity(),
      [](float acc, float x) { return std::max(acc, x); },
      [](float acc, int64_t) { return acc; });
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
      input, dim, keep_dim, std::numeric_limits<float>::infinity(),
      [](float acc, float x) { return std::min(acc, x); },
      [](float acc, int64_t) { return acc; });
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
