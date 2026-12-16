#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <ostream>
#include <vector>

#ifdef USE_ONEDNN_VISION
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
int64_t TargetIndex(const Tensor &target, int64_t i, int64_t classes) {
  int64_t label = 0;
  if (target.Dtype() == DataType::kUINT8) {
    label = static_cast<const uint8_t *>(target.DataPtr())[i];
  } else if (target.Dtype() == DataType::kINT64) {
    label = static_cast<const int64_t *>(target.DataPtr())[i];
  } else {
    LOG(FATAL) << "Unsupported target data type: "
               << static_cast<int>(target.Dtype());
  }
  CHECK_GE(label, 0);
  CHECK_LT(label, classes);
  return label;
}

#ifdef USE_ONEDNN_VISION
// A short last vector is zero padded locally. No load or store crosses a row.
template <typename Consume>
void ExpShifted(const float *row, int64_t classes, float peak, float log_sum,
                Consume consume) {
  constexpr int64_t kWidth = 8;
  for (int64_t base = 0; base < classes; base += kWidth) {
    const int64_t count = std::min(kWidth, classes - base);
    float block[kWidth] = {};
    for (int64_t j = 0; j < count; ++j)
      block[j] = (row[base + j] - peak) - log_sum;
    _mm256_storeu_ps(block, Sleef_expf8_u10(_mm256_loadu_ps(block)));
    for (int64_t j = 0; j < count; ++j) consume(base + j, block[j]);
  }
}

float LogNormalizer(const float *row, int64_t classes, float peak) {
  float sum = 0.0f;
  ExpShifted(row, classes, peak, 0.0f, [&](int64_t, float x) { sum += x; });
  return _mm_cvtss_f32(
      _mm256_castps256_ps128(Sleef_logf8_u10(_mm256_set1_ps(sum))));
}
#endif
}  // namespace

std::shared_ptr<Tensor> CrossEntropyForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &target) {
  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2);
  const int64_t num_classes = input_dims.back();
  CHECK_GT(num_classes, 0);
  const int64_t bs = input->NumElements() / num_classes;
  CHECK_GT(bs, 0);
  CHECK_EQ(target->NumElements(), bs);

  auto output =
      std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32);
  const auto *logits = static_cast<const float *>(input->DataPtr());
  double total = 0.0;
  for (int64_t i = 0; i < bs; ++i) {
    const auto label = TargetIndex(*target, i, num_classes);
    const float *row = logits + i * num_classes;
    const float peak = *std::max_element(row, row + num_classes);
#ifdef USE_ONEDNN_VISION
    total += (static_cast<double>(peak) - row[label]) +
             LogNormalizer(row, num_classes, peak);
#else
    float sum_exp = 0.0f;
    for (int64_t j = 0; j < num_classes; ++j) {
      sum_exp += std::exp(static_cast<double>(row[j] - peak));
    }
    total += (static_cast<double>(peak) - row[label]) + std::log(sum_exp);
#endif
  }
  static_cast<float *>(output->DataPtr())[0] = static_cast<float>(total / bs);
  return {output};
}

std::shared_ptr<Tensor> CrossEntropyBackward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &target,
    const std::shared_ptr<Tensor> &grad_output) {
  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2);
  const int64_t num_classes = input_dims.back();
  CHECK_GT(num_classes, 0);
  const int64_t bs = input->NumElements() / num_classes;
  CHECK_GT(bs, 0);
  CHECK_EQ(target->NumElements(), bs);

  CHECK_EQ(grad_output->Dims().size(), 0);
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  const float upstream = static_cast<const float *>(grad_output->DataPtr())[0];
  for (int64_t i = 0; i < bs; ++i) {
    const auto label = TargetIndex(*target, i, num_classes);
    const auto *row =
        static_cast<const float *>(input->DataPtr()) + i * num_classes;
    auto *dx = static_cast<float *>(grad_input->DataPtr()) + i * num_classes;
    const float peak = *std::max_element(row, row + num_classes);
#ifdef USE_ONEDNN_VISION
    const float scale = upstream / bs;
    const float log_sum = LogNormalizer(row, num_classes, peak);
    ExpShifted(row, num_classes, peak, log_sum,
               [&](int64_t j, float prob) { dx[j] = prob * scale; });
    dx[label] -= scale;
#else
    float sum_exp = 0.0f;
    for (int64_t j = 0; j < num_classes; ++j) {
      sum_exp += std::exp(static_cast<double>(row[j] - peak));
    }
    for (int64_t j = 0; j < num_classes; ++j) {
      const float prob = std::exp(static_cast<double>(row[j] - peak)) / sum_exp;
      dx[j] = upstream * (prob - (j == label ? 1.0f : 0.0f)) / bs;
    }
#endif
  }
  return {grad_input};
}

void AccumulateClassificationStats(const std::shared_ptr<Tensor> &logits,
                                   const std::shared_ptr<Tensor> &target,
                                   const std::shared_ptr<Tensor> &loss,
                                   const std::shared_ptr<Tensor> &stats) {
  const auto &dims = logits->Dims();
  CHECK_EQ(dims.size(), 2U);
  const int64_t bs = dims[0];
  const int64_t num_classes = dims[1];
  CHECK_GT(num_classes, 0);
  CHECK_EQ(static_cast<int>(logits->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  CHECK_EQ(static_cast<int>(loss->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  CHECK_EQ(static_cast<int>(stats->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  CHECK_GE(stats->NumElements(), 2U);
  CHECK_EQ(target->NumElements(), bs);

  const float *logit_ptr = static_cast<const float *>(logits->DataPtr());
  int64_t correct = 0;
  for (int64_t i = 0; i < bs; ++i) {
    const float *row = logit_ptr + i * num_classes;
    int64_t pred = 0;
    float best = row[0];
    for (int64_t c = 1; c < num_classes; ++c) {
      if (row[c] > best) {
        best = row[c];
        pred = c;
      }
    }
    const auto label = TargetIndex(*target, i, num_classes);
    if (pred == label) {
      ++correct;
    }
  }
  float *stats_ptr = static_cast<float *>(stats->DataPtr());
  stats_ptr[0] +=
      static_cast<const float *>(loss->DataPtr())[0] * static_cast<float>(bs);
  stats_ptr[1] += static_cast<float>(correct);
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_CROSS_ENTROPY_KERNEL(kernel_name)                 \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_CROSS_ENTROPY_KERNEL(CrossEntropyForward)
REGISTER_CPU_CROSS_ENTROPY_KERNEL(CrossEntropyBackward)
REGISTER_CPU_CROSS_ENTROPY_KERNEL(AccumulateClassificationStats)

#undef REGISTER_CPU_CROSS_ENTROPY_KERNEL
