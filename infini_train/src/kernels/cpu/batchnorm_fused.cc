#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
using Ptr = std::shared_ptr<Tensor>;

Ptr EmptyLike(const Ptr &src) {
  return std::make_shared<Tensor>(src->Dims(), DataType::kFLOAT32,
                                  src->GetDevice());
}

float *Data(const Ptr &t) { return static_cast<float *>(t->DataPtr()); }
}  // namespace

// A channel owns its reductions and output slices. Accumulate statistics in
// double, then use FP32 for the saved state and the elementwise transform.
std::vector<Ptr> BatchNormFusedTraining(Ptr input, Ptr weight, Ptr bias,
                                        Ptr running_mean, Ptr running_var,
                                        float eps, float momentum) {
  auto output = EmptyLike(input);
  auto mean = EmptyLike(weight);
  auto inv = EmptyLike(weight);
  const auto &d = input->Dims();
  const auto plane = d[2] * d[3];
  const auto count = d[0] * plane;
  const float *x = Data(input);
  float *y = Data(output);
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t c = 0; c < d[1]; ++c) {
    double sum = 0;
    for (int64_t n = 0; n < d[0]; ++n) {
      const auto offset = (n * d[1] + c) * plane;
      for (int64_t j = 0; j < plane; ++j) {
        sum += x[offset + j];
      }
    }
    const float center = static_cast<float>(sum / count);
    double squares = 0;
    for (int64_t n = 0; n < d[0]; ++n) {
      const auto offset = (n * d[1] + c) * plane;
      for (int64_t j = 0; j < plane; ++j) {
        const float diff = x[offset + j] - center;
        squares += diff * diff;
      }
    }
    const float variance = static_cast<float>(squares / count);
    const float r = static_cast<float>(
        1.0 / std::sqrt(static_cast<double>(variance) + eps));
    Data(mean)[c] = center;
    Data(inv)[c] = r;
    Data(running_mean)[c] =
        (1 - momentum) * Data(running_mean)[c] + momentum * center;
    Data(running_var)[c] = (1 - momentum) * Data(running_var)[c] +
                           momentum * static_cast<float>(squares / (count - 1));
    // Subtract the mean before scaling so a large common offset cannot
    // cancel the normalized signal or bias in the affine transform.
    const float a = Data(weight)[c] * r;
    const float b = Data(bias)[c];
    for (int64_t n = 0; n < d[0]; ++n) {
      const auto offset = (n * d[1] + c) * plane;
      for (int64_t j = 0; j < plane; ++j) {
        y[offset + j] = (x[offset + j] - center) * a + b;
      }
    }
  }
  return {output, mean, inv};
}

std::vector<Ptr> BatchNormFusedBackward(Ptr input, Ptr weight, Ptr mean,
                                        Ptr inv, Ptr gradient, float /*eps*/) {
  auto dx = EmptyLike(input);
  auto dw = EmptyLike(weight);
  auto db = EmptyLike(weight);
  const auto &d = input->Dims();
  const auto plane = d[2] * d[3];
  const auto count = d[0] * plane;
  const float *x = Data(input);
  const float *dy = Data(gradient);
  float *out = Data(dx);
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t c = 0; c < d[1]; ++c) {
    const float center = Data(mean)[c], r = Data(inv)[c];
    double sum = 0, dot = 0;
    for (int64_t n = 0; n < d[0]; ++n) {
      const auto offset = (n * d[1] + c) * plane;
      for (int64_t j = 0; j < plane; ++j) {
        const auto i = offset + j;
        sum += dy[i];
        dot += dy[i] * (x[i] - center);
      }
    }
    Data(dw)[c] = static_cast<float>(dot * r);
    Data(db)[c] = static_cast<float>(sum);
    const float avg = static_cast<float>(sum / count);
    const float adjust = static_cast<float>(dot * r * r / count);
    const float gamma = Data(weight)[c];
    for (int64_t n = 0; n < d[0]; ++n) {
      const auto offset = (n * d[1] + c) * plane;
      for (int64_t j = 0; j < plane; ++j) {
        const auto i = offset + j;
        out[i] = (dy[i] - avg - (x[i] - center) * adjust) * r * gamma;
      }
    }
  }
  return {dx, dw, db};
}
}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, BatchNormFusedTraining,
                infini_train::kernels::cpu::BatchNormFusedTraining)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, BatchNormFusedBackward,
                infini_train::kernels::cpu::BatchNormFusedBackward)
