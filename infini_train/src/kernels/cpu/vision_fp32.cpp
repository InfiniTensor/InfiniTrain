#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/batchnorm2d.h"
#include "infini_train/src/kernels/cpu/vision_onednn.h"

#include <immintrin.h>
#include <sleef.h>

namespace infini_train::kernels::cpu::vision_dnn {
namespace {
float Fold(float *v) {
  for (int step = 4; step > 0; step /= 2)
    for (int j = 0; j < step; ++j) v[j] += v[j + step];
  return v[0];
}
void Update(std::shared_ptr<Tensor> param, std::shared_ptr<Tensor> gradient,
            std::shared_ptr<Tensor> velocity, bool first, float lr,
            float momentum, float decay) {
  auto p = static_cast<float *>(param->DataPtr());
  auto g = static_cast<const float *>(gradient->DataPtr());
  auto v = velocity ? static_cast<float *>(velocity->DataPtr()) : nullptr;
  CHECK_EQ(param->NumElements(), gradient->NumElements());
  for (int64_t i = 0; i < param->NumElements(); ++i) {
    float d = decay == 0 ? g[i] : std::fma(decay, p[i], g[i]);
    if (v) {
      if (!first) d = momentum * v[i] + d;
      v[i] = d;
    }
    p[i] = std::fma(-lr, d, p[i]);
  }
}
REGISTER_KERNEL(Device::DeviceType::kCPU, SGDFp32, Update)
}  // namespace

void Normalize(bn::ForwardArgs a, Device device) {
  auto s = a.shape;
  auto state = std::make_shared<Tensor>(std::vector<int64_t>{s.channels},
                                        DataType::kFLOAT32, device);
  auto saved = static_cast<float *>(state->DataPtr());
  *a.reserve = state;
  if (s.training) ++*a.batches;
  // Save x and mean for the batch dot product. Reconstructing x from
  // the affine result loses information when a scale is zero.
  std::copy_n(a.input, s.samples * s.channels, a.normalized);
#pragma omp parallel for
  for (int64_t c = 0; c < s.channels; ++c) {
    float mean = a.running_mean[c];
    float inv;
    if (s.training) {
      double total = 0;
      for (int64_t j = 0; j < s.samples; ++j)
        total += a.input[bn::Offset(s, c, j)];
      mean = total / s.samples;
      double squares = 0;
      for (int64_t j = 0; j < s.samples; ++j) {
        float v = a.input[bn::Offset(s, c, j)] - mean;
        squares += v * v;
      }
      float sum = squares;
      inv = 1.0 / std::sqrt(double(sum / s.samples) + a.variance_epsilon);
      a.running_mean[c] =
          a.momentum * mean + (1 - a.momentum) * a.running_mean[c];
      double unbiased = sum / (s.samples - 1);
      a.running_var[c] =
          a.momentum * unbiased + (1 - a.momentum) * a.running_var[c];
    } else
      inv = 1.f / std::sqrt(a.running_var[c] + a.eps);
    saved[c] = mean;
    a.invstd[c] = inv;
    float alpha = inv * a.weight[c];
    float beta = std::fma(-mean, alpha, a.bias[c]);
    for (int64_t j = 0; j < s.samples; ++j) {
      auto i = bn::Offset(s, c, j);
      a.output[i] = std::fma(a.input[i], alpha, beta);
    }
  }
}

void NormalizeGrad(bn::BackwardArgs a) {
  auto s = a.shape;
#pragma omp parallel for
  for (int64_t c = 0; c < s.channels; ++c) {
    float mean = static_cast<const float *>(a.reserve)[c], inv = a.invstd[c];
    double sum = 0, dot = 0;
    for (int64_t start = 0; start < s.samples; start += s.spatial) {
      float parts[8] = {}, products[8] = {};
      auto base = bn::Offset(s, c, start);
      for (int64_t j = 0; j < s.spatial; ++j) {
        auto i = base + j;
        parts[j % 8] += a.gradient[i];
        products[j % 8] =
            std::fma(a.normalized[i] - mean, a.gradient[i], products[j % 8]);
      }
      sum += Fold(parts);
      dot += Fold(products);
    }
    a.db[c] = sum;
    a.dw[c] = dot * inv;
    float k = float(dot) * inv * inv / s.samples;
    float avg = sum / s.samples;
    for (int64_t j = 0; j < s.samples; ++j) {
      auto i = bn::Offset(s, c, j);
      float v = a.gradient[i];
      if (s.training) v = std::fma(-(a.normalized[i] - mean), k, v - avg);
      a.dx[i] = v * inv * a.weight[c];
    }
  }
}

float MeanRow(const float *data, int64_t n) {
  float v[4][8] = {};
  auto end = n / 32 * 32;
  for (int64_t i = 0; i < end; ++i) v[i / 8 % 4][i % 8] += data[i];
  for (int64_t i = end; i < n / 8 * 8; ++i) v[0][i % 8] += data[i];
  float result = 0;
  for (int64_t i = n / 8 * 8; i < n; ++i) result += data[i];
  for (int i = 0; i < 8; ++i) result += v[0][i] + v[1][i] + v[2][i] + v[3][i];
  return result / n;
}
float SumColumn(const float *data, int64_t n, int64_t stride) {
  float sums[4] = {};
  for (int64_t start = 0; start < n; start += 64) {
    float block[4] = {};
    for (int64_t j = start; j < std::min(start + 64, n); ++j)
      block[j % 4] += data[j * stride];
    for (int i = 0; i < 4; ++i) sums[i] += block[i];
  }
  return sums[0] + sums[1] + sums[2] + sums[3];
}
void Probabilities(const float *row, float *prob, int classes, float maximum) {
  alignas(32) float logits[16] = {}, values[16] = {};
  for (int i = 0; i < classes; ++i) logits[i] = row[i] - maximum;
  for (int i = 0; i < classes; i += 8)
    _mm256_store_ps(values + i, Sleef_expf8_u10(_mm256_load_ps(logits + i)));
  float sum = 0;
  for (int i = 0; i < classes; ++i) sum += values[i];
  auto log_sum = Sleef_logf8_u10(_mm256_set1_ps(sum));
  for (int i = 0; i < classes; i += 8)
    _mm256_store_ps(values + i, Sleef_expf8_u10(_mm256_sub_ps(
                                    _mm256_load_ps(logits + i), log_sum)));
  std::copy_n(values, classes, prob);
}
}  // namespace infini_train::kernels::cpu::vision_dnn
