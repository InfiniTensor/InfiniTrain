#include <stdint.h>

#include <algorithm>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::kernels::cpu {
namespace {
struct ReductionShape {
  std::vector<int64_t> output_dims;
  int64_t outer = 1;
  int64_t length = 1;
  int64_t inner = 1;
};

ReductionShape GetReductionShape(const std::vector<int64_t> &dims, int64_t dim,
                                 bool keep_dim) {
  const auto axis = layout::WrapDim(dim, dims.size());
  ReductionShape shape{dims};
  if (dims.empty()) {
    return shape;  // A scalar has one value and retains its scalar shape.
  }
  const auto it = dims.begin() + axis;
  shape.outer = layout::NumElements({dims.begin(), it});
  shape.length = *it;
  shape.inner = layout::NumElements({it + 1, dims.end()});
  if (keep_dim) {
    shape.output_dims[axis] = 1;
  } else {
    shape.output_dims.erase(shape.output_dims.begin() + axis);
  }
  return shape;
}

std::shared_ptr<Tensor> ReduceOpForward(
    const std::shared_ptr<Tensor> &input, const int64_t dim,
    const bool keep_dim,
    const std::function<float(const float *, int64_t, int64_t)> &reduce_fn,
    std::optional<float> empty_value = std::nullopt) {
  CHECK(input->Dtype() == DataType::kFLOAT32);
  const auto [output_dims, N, H, W] =
      GetReductionShape(input->Dims(), dim, keep_dim);
  auto output = std::make_shared<Tensor>(output_dims, DataType::kFLOAT32);
  if (N == 0 || W == 0) {
    return output;
  }
  if (H == 0) {
    CHECK(empty_value.has_value())
        << "Max/Min reduction over empty dimension is undefined";
    output->Fill(*empty_value);
    return output;
  }

  const float *input_ptr = static_cast<const float *>(input->DataPtr());
  float *output_ptr = static_cast<float *>(output->DataPtr());

  for (int64_t n = 0; n < N; ++n) {
    for (int64_t w = 0; w < W; ++w) {
      const float *segment = &input_ptr[(n * H) * W + w];
      output_ptr[n * W + w] = reduce_fn(segment, H, W);
    }
  }

  return output;
}

std::shared_ptr<Tensor> ReduceOpBackwardMask(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &reduced, int64_t dim, bool keep_dim) {
  CHECK(input->Dtype() == DataType::kFLOAT32);
  CHECK(grad_output->Dtype() == DataType::kFLOAT32);
  CHECK(reduced->Dtype() == DataType::kFLOAT32);
  const auto &input_dims = input->Dims();
  const auto [output_dims, N, H, W] =
      GetReductionShape(input_dims, dim, keep_dim);
  CHECK(grad_output->Dims() == output_dims && reduced->Dims() == output_dims);
  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  if (grad_input->NumElements() == 0) {
    return grad_input;
  }

  const float *input_ptr = static_cast<const float *>(input->DataPtr());
  const float *grad_output_ptr =
      static_cast<const float *>(grad_output->DataPtr());
  const float *reduced_ptr = static_cast<const float *>(reduced->DataPtr());
  float *grad_input_ptr = static_cast<float *>(grad_input->DataPtr());

  for (int64_t n = 0; n < N; ++n) {
    for (int64_t w = 0; w < W; ++w) {
      int64_t reduced_idx = n * W + w;
      // Match the accelerator kernels: every tied extremum gets the gradient.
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

std::shared_ptr<Tensor> ReduceOpBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, const int64_t dim,
    const bool keep_dim, const std::function<float(float, int64_t)> &scale_fn) {
  CHECK(grad_output->Dtype() == DataType::kFLOAT32);
  const auto [output_dims, N, H, W] =
      GetReductionShape(input_dims, dim, keep_dim);
  CHECK(grad_output->Dims() == output_dims);
  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  if (grad_input->NumElements() == 0) {
    return grad_input;
  }

  const float *grad_output_ptr =
      static_cast<const float *>(grad_output->DataPtr());
  float *grad_input_ptr = static_cast<float *>(grad_input->DataPtr());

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

}  // namespace

std::shared_ptr<Tensor> MeanForward(const std::shared_ptr<Tensor> &input,
                                    const int64_t dim, const bool keep_dim) {
  return ReduceOpForward(
      input, dim, keep_dim,
      [](const float *data, int64_t len, int64_t stride) {
        float sum = 0.0f;
        for (int64_t i = 0; i < len; ++i) {
          sum += data[i * stride];
        }
        return sum / static_cast<float>(len);
      },
      std::numeric_limits<float>::quiet_NaN());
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
      input, dim, keep_dim,
      [](const float *data, int64_t len, int64_t stride) {
        float sum = 0.0f;
        for (int64_t i = 0; i < len; ++i) {
          sum += data[i * stride];
        }
        return sum;
      },
      0.0f);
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
  return ReduceOpBackwardMask(input, grad_output, reduced, dim, keep_dim);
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
  return ReduceOpBackwardMask(input, grad_output, reduced, dim, keep_dim);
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
