#include <stdint.h>

#include <algorithm>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"
#include "infini_train/src/kernels/output.h"

namespace infini_train::kernels::cpu {
namespace {
template <typename T>
using Acc = std::conditional_t<(sizeof(T) < sizeof(float)), float, T>;

std::shared_ptr<Tensor> ReduceOpForward(const std::shared_ptr<Tensor> &input,
                                        const int64_t dim, const bool keep_dim,
                                        auto reduce_fn) {
  if (!IsFloatingPointDType(input->Dtype()))
    throw std::invalid_argument("CPU reduction requires floating input");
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

  auto output = std::make_shared<Tensor>(output_dims, input->Dtype());

  int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim,
                      int64_t{1}, std::multiplies<int64_t>());
  int64_t H = input_dims[actual_dim];
  int64_t W =
      std::accumulate(input_dims.begin() + actual_dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());

  const auto input_read = ReadDense(input.get());
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [&]<typename T>() {
        const auto *src = static_cast<const T *>(input_read.data);
        WriteOutput(*output, [&](void *ptr) {
          auto *dst = static_cast<T *>(ptr);
          for (int64_t n = 0; n < N; ++n) {
            for (int64_t w = 0; w < W; ++w) {
              dst[n * W + w] =
                  static_cast<T>(reduce_fn(src + n * H * W + w, H, W));
            }
          }
        });
      },
      "CPU ReductionForward");
  return output;
}

std::shared_ptr<Tensor> ReduceOpBackwardMask(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &reduced,
    const std::vector<int64_t> &input_dims, const int64_t dim,
    const bool /*keep_dim*/) {
  if (!IsFloatingPointDType(input->Dtype()) ||
      grad_output->Dtype() != input->Dtype() ||
      reduced->Dtype() != input->Dtype())
    throw std::invalid_argument(
        "CPU reduction needs matching floating point types");
  const int64_t actual_dim = dim < 0 ? dim + input_dims.size() : dim;
  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype());

  int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim,
                      int64_t{1}, std::multiplies<int64_t>());
  int64_t H = input_dims[actual_dim];
  int64_t W =
      std::accumulate(input_dims.begin() + actual_dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());

  const auto input_read = ReadDense(input.get());
  const auto grad_output_read = ReadDense(grad_output.get());
  const auto reduced_read = ReadDense(reduced.get());
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [&]<typename T>() {
        const auto *src = static_cast<const T *>(input_read.data);
        const auto *seed = static_cast<const T *>(grad_output_read.data);
        const auto *result = static_cast<const T *>(reduced_read.data);
        WriteOutput(*grad_input, [&](void *ptr) {
          auto *dst = static_cast<T *>(ptr);
          for (int64_t n = 0; n < N; ++n) {
            for (int64_t w = 0; w < W; ++w) {
              const auto reduced_idx = n * W + w;
              const auto target = static_cast<Acc<T>>(result[reduced_idx]);
              for (int64_t h = 0; h < H; ++h) {
                const auto idx = (n * H + h) * W + w;
                dst[idx] = static_cast<Acc<T>>(src[idx]) == target
                               ? seed[reduced_idx]
                               : T(0);
              }
            }
          }
        });
      },
      "CPU ReductionBackwardMask");
  return grad_input;
}

std::shared_ptr<Tensor> ReduceOpBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, const int64_t dim,
    const bool keep_dim, auto scale_fn) {
  if (!IsFloatingPointDType(grad_output->Dtype()))
    throw std::invalid_argument("CPU reduction requires floating input");
  int64_t actual_dim = dim < 0 ? dim + input_dims.size() : dim;
  CHECK_GE(actual_dim, 0);
  CHECK_LT(actual_dim, input_dims.size());

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype());

  int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim,
                      int64_t{1}, std::multiplies<int64_t>());
  int64_t H = input_dims[actual_dim];
  int64_t W =
      std::accumulate(input_dims.begin() + actual_dim + 1, input_dims.end(),
                      int64_t{1}, std::multiplies<int64_t>());

  const auto grad_output_read = ReadDense(grad_output.get());
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [&]<typename T>() {
        const auto *src = static_cast<const T *>(grad_output_read.data);
        WriteOutput(*grad_input, [&](void *ptr) {
          auto *dst = static_cast<T *>(ptr);
          for (int64_t n = 0; n < N; ++n) {
            for (int64_t h = 0; h < H; ++h) {
              for (int64_t w = 0; w < W; ++w) {
                const auto value = static_cast<Acc<T>>(src[n * W + w]);
                dst[(n * H + h) * W + w] = static_cast<T>(scale_fn(value, H));
              }
            }
          }
        });
      },
      "CPU ReductionBackward");
  return grad_input;
}

}  // namespace

std::shared_ptr<Tensor> MeanForward(const std::shared_ptr<Tensor> &input,
                                    const int64_t dim, const bool keep_dim) {
  return ReduceOpForward(
      input, dim, keep_dim,
      []<typename T>(const T *data, int64_t len, int64_t stride) {
        double sum = 0.0;
        for (int64_t i = 0; i < len; ++i) {
          sum += static_cast<Acc<T>>(data[i * stride]);
        }
        return sum / len;
      });
}

std::shared_ptr<Tensor> MeanBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::vector<int64_t> &input_dims,
                                     const int64_t dim, const bool keep_dim) {
  return ReduceOpBackward(grad_output, input_dims, dim, keep_dim,
                          [](auto grad, int64_t len) {
                            return grad / static_cast<decltype(grad)>(len);
                          });
}

std::shared_ptr<Tensor> SumForward(const std::shared_ptr<Tensor> &input,
                                   const int64_t dim, const bool keep_dim) {
  return ReduceOpForward(
      input, dim, keep_dim,
      []<typename T>(const T *data, int64_t len, int64_t stride) {
        Acc<T> sum = 0;
        for (int64_t i = 0; i < len; ++i) {
          sum += static_cast<Acc<T>>(data[i * stride]);
        }
        return sum;
      });
}

std::shared_ptr<Tensor> ExpandSumForward(const std::shared_ptr<Tensor> &input,
                                         const int64_t dim,
                                         const bool keep_dim) {
  return ReduceOpForward(
      input, dim, keep_dim,
      []<typename T>(const T *data, int64_t len, int64_t stride) {
        double sum = 0;
        for (int64_t i = 0; i < len; ++i)
          sum += static_cast<double>(data[i * stride]);
        return sum;
      });
}

std::shared_ptr<Tensor> SumBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::vector<int64_t> &input_dims,
                                    const int64_t dim, const bool keep_dim) {
  return ReduceOpBackward(grad_output, input_dims, dim, keep_dim,
                          [](auto grad, int64_t) { return grad; });
}

std::shared_ptr<Tensor> MaxForward(const std::shared_ptr<Tensor> &input,
                                   const int64_t dim, const bool keep_dim) {
  return ReduceOpForward(
      input, dim, keep_dim,
      []<typename T>(const T *data, int64_t len, int64_t stride) {
        Acc<T> max_val = -std::numeric_limits<float>::infinity();
        for (int64_t i = 0; i < len; ++i) {
          max_val = std::max(max_val, static_cast<Acc<T>>(data[i * stride]));
        }
        return max_val;
      });
}

std::shared_ptr<Tensor> MaxBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input,
                                    const std::shared_ptr<Tensor> &reduced,
                                    const int64_t dim, bool keep_dim) {
  return ReduceOpBackwardMask(input, grad_output, reduced, input->Dims(), dim,
                              keep_dim);
}

std::shared_ptr<Tensor> MinForward(const std::shared_ptr<Tensor> &input,
                                   const int64_t dim, const bool keep_dim) {
  return ReduceOpForward(
      input, dim, keep_dim,
      []<typename T>(const T *data, int64_t len, int64_t stride) {
        Acc<T> min_val = std::numeric_limits<float>::infinity();
        for (int64_t i = 0; i < len; ++i) {
          min_val = std::min(min_val, static_cast<Acc<T>>(data[i * stride]));
        }
        return min_val;
      });
}

std::shared_ptr<Tensor> MinBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input,
                                    const std::shared_ptr<Tensor> &reduced,
                                    const int64_t dim, bool keep_dim) {
  return ReduceOpBackwardMask(input, grad_output, reduced, input->Dims(), dim,
                              keep_dim);
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_REDUCTION_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_REDUCTION_KERNEL(MeanForward)
REGISTER_CPU_REDUCTION_KERNEL(MeanBackward)
REGISTER_CPU_REDUCTION_KERNEL(SumForward)
REGISTER_CPU_REDUCTION_KERNEL(ExpandSumForward)
REGISTER_CPU_REDUCTION_KERNEL(SumBackward)
REGISTER_CPU_REDUCTION_KERNEL(MaxForward)
REGISTER_CPU_REDUCTION_KERNEL(MaxBackward)
REGISTER_CPU_REDUCTION_KERNEL(MinForward)
REGISTER_CPU_REDUCTION_KERNEL(MinBackward)

#undef REGISTER_CPU_REDUCTION_KERNEL
