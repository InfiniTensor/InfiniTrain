#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#ifdef INFINI_USE_SLEEF_NEON
#include <arm_neon.h>
#include <sleef.h>
#elif defined(INFINI_USE_MKL_AVX2)
#include <immintrin.h>
#include <sleef.h>
#endif

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
#ifdef INFINI_USE_MKL_AVX2
constexpr int kLanes = 8;
// The reference sums sub-vector rows (including the 10-way classifier)
// in order before taking the vector logarithm.
constexpr int kReductionWidth = 16;
#else
constexpr int kLanes = 4;
constexpr int kReductionWidth = 4;
#endif
using RowChunk = std::array<float, kLanes>;

RowChunk Exp(RowChunk values) {
#ifdef INFINI_USE_SLEEF_NEON
  // Match the four-lane log-softmax math used by the ARM64 reference.
  // A one-ulp difference can dominate near-zero BN bias gradients.
  vst1q_f32(values.data(), Sleef_expf4_u10advsimd(vld1q_f32(values.data())));
#elif defined(INFINI_USE_MKL_AVX2)
  _mm256_storeu_ps(values.data(),
                   Sleef_expf8_u10avx2(_mm256_loadu_ps(values.data())));
#else
  for (auto &value : values) value = std::exp(value);
#endif
  return values;
}
float Log(float x) {
#ifdef INFINI_USE_SLEEF_NEON
  return vgetq_lane_f32(Sleef_logf4_u10advsimd(vdupq_n_f32(x)), 0);
#elif defined(INFINI_USE_MKL_AVX2)
  return _mm_cvtss_f32(
      _mm256_castps256_ps128(Sleef_logf8_u10avx2(_mm256_set1_ps(x))));
#else
  return std::log(x);
#endif
}
struct RowNormalizer {
  float maximum, log_sum;
};
RowNormalizer Normalize(const float *row, int width) {
  const float maximum = *std::max_element(row, row + width);
  std::array<float, kReductionWidth> sum{};
  for (int start = 0; start < width; start += kLanes) {
    RowChunk shifted{};
    int count = std::min(kLanes, width - start);
    for (int i = 0; i < count; ++i) shifted[i] = row[start + i] - maximum;
    auto terms = Exp(shifted);
    const int offset = start % kReductionWidth;
    if constexpr (kLanes < kReductionWidth) {
      if (width < kReductionWidth) {
        for (int i = 0; i < count; ++i) sum[0] += terms[i];
        continue;
      }
    }
    for (int i = 0; i < count; ++i) sum[offset + i] += terms[i];
  }
  for (int stride = kReductionWidth / 2; stride > 0; stride /= 2)
    for (int i = 0; i < stride; ++i) sum[i] += sum[i + stride];
  return {maximum, Log(sum[0])};
}
int64_t Label(const Tensor &target, int row, int width) {
  int64_t label = target.Dtype() == DataType::kINT64
                      ? static_cast<const int64_t *>(target.DataPtr())[row]
                      : static_cast<const uint8_t *>(target.DataPtr())[row];
  CHECK_GE(label, 0);
  CHECK_LT(label, width);
  return label;
}
int CheckBatch(const Tensor &input, const Tensor &target) {
  CHECK_GE(input.Dims().size(), 2);
  CHECK(input.Dtype() == DataType::kFLOAT32);
  CHECK(target.Dtype() == DataType::kINT64 ||
        target.Dtype() == DataType::kUINT8);
  int width = input.Dims().back();
  CHECK_GT(width, 0);
  CHECK_EQ(input.NumElements() / width, target.NumElements());
  return width;
}
}  // namespace
std::shared_ptr<Tensor> CrossEntropyForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &target) {
  const int width = CheckBatch(*input, *target), n = target->NumElements();
  const auto *row = static_cast<const float *>(input->DataPtr());
  double total = 0;
  for (int b = 0; b < n; ++b, row += width) {
    auto norm = Normalize(row, width);
    total -= ((row[Label(*target, b, width)] - norm.maximum) - norm.log_sum);
  }
  auto loss =
      std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32);
  *static_cast<float *>(loss->DataPtr()) = total / n;
  return loss;
}
std::shared_ptr<Tensor> CrossEntropyBackward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &target,
    const std::shared_ptr<Tensor> &grad_output) {
  const int width = CheckBatch(*input, *target), n = target->NumElements();
  CHECK(grad_output->Dims().empty());
  const float scale = *static_cast<const float *>(grad_output->DataPtr()) / n;
  const auto *row = static_cast<const float *>(input->DataPtr());
  auto grad = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  auto *dst = static_cast<float *>(grad->DataPtr());
  for (int b = 0; b < n; ++b, row += width, dst += width) {
    auto norm = Normalize(row, width);
    auto label = Label(*target, b, width);
    for (int start = 0; start < width; start += kLanes) {
      RowChunk logp{};
      int count = std::min(kLanes, width - start);
      for (int i = 0; i < count; ++i)
        logp[i] = (row[start + i] - norm.maximum) - norm.log_sum;
      auto probs = Exp(logp);
      for (int i = 0; i < count; ++i) {
        float target_grad = start + i == label ? -scale : 0.f;
        // Match log_softmax backward on non-power-of-two batches. The
        // x86 vector kernel fuses this operation while NEON rounds twice.
#ifdef INFINI_USE_MKL_AVX2
        dst[start + i] = std::fma(probs[i], scale, target_grad);
#else
        float scaled = probs[i] * scale;
        dst[start + i] = scaled + target_grad;
#endif
      }
    }
  }
  return grad;
}
REGISTER_KERNEL(Device::DeviceType::kCPU, CrossEntropyForward,
                CrossEntropyForward)
REGISTER_KERNEL(Device::DeviceType::kCPU, CrossEntropyBackward,
                CrossEntropyBackward)
}  // namespace infini_train::kernels::cpu
