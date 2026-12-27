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
std::shared_ptr<Tensor> ReduceOpForward(
    const std::shared_ptr<Tensor> &input, const int64_t dim,
    const bool keep_dim,
    const std::function<float(const float *, int64_t, int64_t)> &reduce_fn) {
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

#ifdef USE_OMP
#pragma omp parallel for collapse(2) schedule(static) if (N * W >= 4096)
#endif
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

#ifdef USE_OMP
#pragma omp parallel for collapse(2) schedule(static) if (N * H * W >= 65536)
#endif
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

namespace {
// Reproduce PyTorch's CPU cascade sum for contiguous float reductions. It is
// used by AdaptiveAvgPool2d(1) (which PyTorch implements as mean({-1, -2})).
// PyTorch 2.16's CPU sum path reduces 8 float lanes per vector even on
// AVX-512 hosts (measured directly against torch.sum on Xeon 8358P; using a
// 16-lane model here leaves a 1-ULP mismatch for 4x4 GAP inputs).
int ReductionVecWidth() { return 8; }

struct Vec16 {
  float v[16] = {};
};

inline Vec16 &operator+=(Vec16 &a, const Vec16 &b) {
  for (int i = 0; i < 16; ++i) {
    a.v[i] += b.v[i];
  }
  return a;
}

struct VecLoadPolicy {
  int width;
  Vec16 load(const char *data, int64_t stride, int64_t index) const {
    Vec16 out;
    const float *ptr = reinterpret_cast<const float *>(data + index * stride);
    for (int i = 0; i < width; ++i) {
      out.v[i] = ptr[i];
    }
    return out;
  }
};

struct ScalarLoadPolicy {
  float load(const char *data, int64_t stride, int64_t index) const {
    return *reinterpret_cast<const float *>(data + index * stride);
  }
};

int64_t CeilLog2(int64_t size) {
  if (size <= 1) {
    return 0;
  }
  const auto value = static_cast<unsigned long long>(size - 1);
  return 64 - __builtin_clzll(value);
}

template <typename T, int nrows>
struct PartialRow {
  T data[nrows] = {};
  T &operator[](int64_t idx) { return data[idx]; }
  const T &operator[](int64_t idx) const { return data[idx]; }
};

template <typename T, int nrows, typename LoadPolicy>
PartialRow<T, nrows> MultiRowSum(const char *in_data, int64_t row_stride,
                                 int64_t col_stride, int64_t size,
                                 const LoadPolicy &load) {
  constexpr int64_t num_levels = 4;
  const int64_t level_power = std::max<int64_t>(4, CeilLog2(size) / num_levels);
  const int64_t level_step = int64_t{1} << level_power;
  const int64_t level_mask = level_step - 1;

  PartialRow<T, nrows> acc[num_levels] = {};
  int64_t i = 0;
  for (; i + level_step <= size;) {
    for (int64_t j = 0; j < level_step; ++j, ++i) {
      const char *sum_base = in_data + i * row_stride;
      for (int k = 0; k < nrows; ++k) {
        acc[0][k] += load.load(sum_base, col_stride, k);
      }
    }
    for (int64_t level = 1; level < num_levels; ++level) {
      for (int k = 0; k < nrows; ++k) {
        acc[level][k] += acc[level - 1][k];
        acc[level - 1][k] = T{};
      }
      const int64_t mask = level_mask << (level * level_power);
      if ((i & mask) != 0) {
        break;
      }
    }
  }
  for (; i < size; ++i) {
    const char *sum_base = in_data + i * row_stride;
    for (int k = 0; k < nrows; ++k) {
      acc[0][k] += load.load(sum_base, col_stride, k);
    }
  }
  for (int64_t level = 1; level < num_levels; ++level) {
    for (int k = 0; k < nrows; ++k) {
      acc[0][k] += acc[level][k];
    }
  }
  return acc[0];
}

float CascadedSumContiguous(const float *row, int64_t n) {
  const int width = ReductionVecWidth();
  const char *base = reinterpret_cast<const char *>(row);
  if (n >= width) {
    const int64_t vec_stride = static_cast<int64_t>(width) * sizeof(float);
    const int64_t scalar_stride = sizeof(float);
    const int64_t vec_numel = vec_stride / scalar_stride;
    const int64_t vec_size = n / vec_numel;
    constexpr int64_t ilp_factor = 4;
    const int64_t size_ilp = vec_size / ilp_factor;
    VecLoadPolicy load{width};
    auto partial_sums = MultiRowSum<Vec16, ilp_factor>(
        base, vec_stride * ilp_factor, vec_stride, size_ilp, load);
    int64_t i = size_ilp * ilp_factor;
    for (; i + 1 <= vec_size; i += 1) {
      partial_sums[0] += load.load(base, vec_stride, i);
    }
    for (int64_t k = 1; k < ilp_factor; ++k) {
      partial_sums[0] += partial_sums[k];
    }
    float final_acc = 0.0f;
    for (int64_t k = i * vec_numel; k < n; ++k) {
      final_acc += row[k];
    }
    for (int lane = 0; lane < width; ++lane) {
      final_acc += partial_sums[0].v[lane];
    }
    return final_acc;
  }

  constexpr int64_t ilp_factor = 4;
  const int64_t size_ilp = n / ilp_factor;
  ScalarLoadPolicy load;
  auto partial_sums = MultiRowSum<float, ilp_factor>(
      base, static_cast<int64_t>(sizeof(float)) * ilp_factor,
      static_cast<int64_t>(sizeof(float)), size_ilp, load);
  for (int64_t i = size_ilp * ilp_factor; i < n; ++i) {
    partial_sums[0] += load.load(base, static_cast<int64_t>(sizeof(float)), i);
  }
  for (int64_t k = 1; k < ilp_factor; ++k) {
    partial_sums[0] += partial_sums[k];
  }
  return partial_sums[0];
}
}  // namespace

std::shared_ptr<Tensor> MeanForward(const std::shared_ptr<Tensor> &input,
                                    const int64_t dim, const bool keep_dim) {
  const auto &input_dims = input->Dims();
  int64_t actual_dim = dim < 0 ? dim + input_dims.size() : dim;
  CHECK_GE(actual_dim, 0);
  CHECK_LT(actual_dim, static_cast<int64_t>(input_dims.size()));
  if (actual_dim == static_cast<int64_t>(input_dims.size()) - 1) {
    std::vector<int64_t> output_dims = input_dims;
    if (keep_dim) {
      output_dims[actual_dim] = 1;
    } else {
      output_dims.erase(output_dims.begin() + actual_dim);
    }
    auto output = std::make_shared<Tensor>(output_dims, DataType::kFLOAT32);
    int64_t outer =
        std::accumulate(input_dims.begin(), input_dims.begin() + actual_dim,
                        int64_t{1}, std::multiplies<int64_t>());
    const int64_t len = input_dims[actual_dim];
    const float *input_ptr = static_cast<const float *>(input->DataPtr());
    float *output_ptr = static_cast<float *>(output->DataPtr());
#ifdef USE_OMP
#pragma omp parallel for schedule(static) if (outer >= 4096)
#endif
    for (int64_t n = 0; n < outer; ++n) {
      const float *row = input_ptr + n * len;
      output_ptr[n] = CascadedSumContiguous(row, len) / static_cast<float>(len);
    }
    return output;
  }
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
