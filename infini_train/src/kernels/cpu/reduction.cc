#include <stdint.h>

#include <algorithm>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {

std::vector<int64_t> ExtractOuterStrides(const std::vector<int64_t> &strides,
                                         int64_t actual_dim, bool has_kept_dim) {
  std::vector<int64_t> out;
  out.reserve(strides.size());
  for (size_t i = 0; i < strides.size(); ++i) {
    if (has_kept_dim && static_cast<int64_t>(i) == actual_dim) {
      continue;
    }
    out.push_back(strides[i]);
  }
  return out;
}

}  // namespace

std::shared_ptr<Tensor> ReduceOpForward(
    const std::shared_ptr<Tensor> &input, const int64_t dim,
    const bool keep_dim,
    const std::function<float(const float *, int64_t, int64_t)> &reduce_fn) {
  const auto &input_dims = input->Dims();
  int64_t actual_dim = dim < 0 ? dim + input_dims.size() : dim;
  CHECK_GE(actual_dim, 0);
  CHECK_LT(actual_dim, static_cast<int64_t>(input_dims.size()));

  std::vector<int64_t> output_dims = input_dims;
  if (keep_dim) {
    output_dims[actual_dim] = 1;
  } else {
    output_dims.erase(output_dims.begin() + actual_dim);
  }

  auto output = std::make_shared<Tensor>(output_dims, DataType::kFLOAT32);

  const int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim, 1LL,
                      std::multiplies<int64_t>());
  const int64_t H = input_dims[actual_dim];
  const int64_t W =
      std::accumulate(input_dims.begin() + actual_dim + 1, input_dims.end(),
                      1LL, std::multiplies<int64_t>());
  const int64_t nw = N * W;
  if (nw == 0) {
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

  std::vector<int64_t> outer_dims;
  std::vector<int64_t> outer_strides;
  const auto &in_strides = input->Strides();
  const int64_t reduce_stride = in_strides[actual_dim];
  for (size_t i = 0; i < input_dims.size(); ++i) {
    if (static_cast<int64_t>(i) == actual_dim) {
      continue;
    }
    outer_dims.push_back(input_dims[i]);
    outer_strides.push_back(in_strides[i]);
  }
  const int ndim = static_cast<int>(outer_dims.size());
  std::vector<int64_t> coords(ndim, 0);
  int64_t base_off = 0;
  for (int64_t out_idx = 0; out_idx < nw; ++out_idx) {
    output_ptr[out_idx] = reduce_fn(input_ptr + base_off, H, reduce_stride);
    for (int d = ndim - 1; d >= 0; --d) {
      ++coords[d];
      base_off += outer_strides[d];
      if (coords[d] < outer_dims[d]) {
        break;
      }
      base_off -= coords[d] * outer_strides[d];
      coords[d] = 0;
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
  int64_t actual_dim = dim < 0 ? dim + input_dims.size() : dim;
  CHECK_GE(actual_dim, 0);
  CHECK_LT(actual_dim, static_cast<int64_t>(input_dims.size()));

  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);

  const int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim, 1LL,
                      std::multiplies<int64_t>());
  const int64_t H = input_dims[actual_dim];
  const int64_t W =
      std::accumulate(input_dims.begin() + actual_dim + 1, input_dims.end(),
                      1LL, std::multiplies<int64_t>());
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

  std::vector<int64_t> outer_dims;
  for (size_t i = 0; i < input_dims.size(); ++i) {
    if (static_cast<int64_t>(i) != actual_dim) {
      outer_dims.push_back(input_dims[i]);
    }
  }
  const auto in_outer_s =
      ExtractOuterStrides(input->Strides(), actual_dim, true);
  const int64_t in_reduce_s = input->Strides()[actual_dim];
  const auto go_outer_s =
      ExtractOuterStrides(grad_output->Strides(), actual_dim, keep_dim);
  const auto red_outer_s =
      ExtractOuterStrides(reduced->Strides(), actual_dim, keep_dim);

  const int ndim = static_cast<int>(outer_dims.size());
  std::vector<int64_t> coords(ndim, 0);
  int64_t in_base = 0, go_off = 0, red_off = 0;
  const int64_t nw = N * W;
  for (int64_t reduced_idx = 0; reduced_idx < nw; ++reduced_idx) {
    const int64_t n = reduced_idx / W;
    const int64_t w = reduced_idx % W;
    const float target = reduced_ptr[red_off];
    const float go_val = grad_output_ptr[go_off];
    for (int64_t h = 0; h < H; ++h) {
      const float value = input_ptr[in_base + h * in_reduce_s];
      grad_input_ptr[(n * H + h) * W + w] = (value == target) ? go_val : 0.0f;
    }
    for (int d = ndim - 1; d >= 0; --d) {
      ++coords[d];
      in_base += in_outer_s[d];
      go_off += go_outer_s[d];
      red_off += red_outer_s[d];
      if (coords[d] < outer_dims[d]) {
        break;
      }
      in_base -= coords[d] * in_outer_s[d];
      go_off -= coords[d] * go_outer_s[d];
      red_off -= coords[d] * red_outer_s[d];
      coords[d] = 0;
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
  CHECK_LT(actual_dim, static_cast<int64_t>(input_dims.size()));

  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);

  const int64_t N =
      std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim, 1LL,
                      std::multiplies<int64_t>());
  const int64_t H = input_dims[actual_dim];
  const int64_t W =
      std::accumulate(input_dims.begin() + actual_dim + 1, input_dims.end(),
                      1LL, std::multiplies<int64_t>());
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

  std::vector<int64_t> outer_dims;
  for (size_t i = 0; i < input_dims.size(); ++i) {
    if (static_cast<int64_t>(i) != actual_dim) {
      outer_dims.push_back(input_dims[i]);
    }
  }
  const auto go_outer_s =
      ExtractOuterStrides(grad_output->Strides(), actual_dim, keep_dim);
  const int ndim = static_cast<int>(outer_dims.size());
  std::vector<int64_t> coords(ndim, 0);
  int64_t go_off = 0;
  const int64_t nw = N * W;
  for (int64_t reduced_idx = 0; reduced_idx < nw; ++reduced_idx) {
    const int64_t n = reduced_idx / W;
    const int64_t w = reduced_idx % W;
    const float val = scale_fn(grad_output_ptr[go_off], H);
    for (int64_t h = 0; h < H; ++h) {
      grad_input_ptr[(n * H + h) * W + w] = val;
    }
    for (int d = ndim - 1; d >= 0; --d) {
      ++coords[d];
      go_off += go_outer_s[d];
      if (coords[d] < outer_dims[d]) {
        break;
      }
      go_off -= coords[d] * go_outer_s[d];
      coords[d] = 0;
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
