#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
constexpr float kNegativeInfinity = -std::numeric_limits<float>::infinity();

float Pow2i(int exponent) {
  const int bits = (exponent + 0x7f) << 23;
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

// PyTorch's CPU log_softmax kernel evaluates exp() through ATen's vectorized
// Sleef_expf16_u10 (u10), while log() uses std::log. Mirroring the Sleef u10
// polynomial keeps CrossEntropyLoss gradients bitwise aligned with PyTorch.
float SleefExpf(float d) {
  const float kRln2 =
      1.442695040888963407359924681001892137426645954152985934135449406931f;
  const float kL2u = 0.693145751953125f;
  const float kL2l = 1.428606765330187045e-06f;
  const int q = static_cast<int>(std::lrintf(d * kRln2));
  const float qf = static_cast<float>(q);
  float s = std::fmaf(qf, -kL2u, d);
  s = std::fmaf(qf, -kL2l, s);
  float u = 0.000198527617612853646278381f;
  u = std::fmaf(u, s, 0.00139304355252534151077271f);
  u = std::fmaf(u, s, 0.00833336077630519866943359f);
  u = std::fmaf(u, s, 0.0416664853692054748535156f);
  u = std::fmaf(u, s, 0.166666671633720397949219f);
  u = std::fmaf(u, s, 0.5f);
  u = 1.0f + std::fmaf(s * s, u, s);
  const int e1 = q >> 1;
  const int e2 = q - e1;
  u = (u * Pow2i(e1)) * Pow2i(e2);
  if (d < -104.0f) {
    u = 0.0f;
  }
  if (d > 100.0f) {
    return std::numeric_limits<float>::infinity();
  }
  return u;
}
}  // namespace

std::shared_ptr<Tensor> CrossEntropyForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &target) {
  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     1, std::multiplies<int64_t>{});
  const int num_classes = *input_dims.rbegin();

  auto output =
      std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32);
  // CrossEntropyLoss forwards to log_softmax followed by nll_loss. PyTorch's
  // CPU nll_loss mean reduction uses an 8-level cascade sum whose grouping
  // depends on batch_size; mirroring it keeps the scalar loss bitwise aligned.
  constexpr int64_t kCascadeLevels = 8;
  int64_t ceil_log2_bs = 0;
  for (int64_t v = bs - 1; v > 0; v >>= 1) {
    ++ceil_log2_bs;
  }
  const int64_t level_power =
      std::max<int64_t>(4, ceil_log2_bs / kCascadeLevels);
  const int64_t level_step = int64_t{1} << level_power;
  const int64_t level_mask = level_step - 1;
  float loss_partial[kCascadeLevels] = {};
  for (int64_t i = 0; i < bs; ++i) {
    float max_logit = kNegativeInfinity;
    for (int64_t j = 0; j < num_classes; ++j) {
      max_logit = std::max(
          max_logit,
          static_cast<const float *>(input->DataPtr())[i * num_classes + j]);
    }
    float sum_exp = 0.0f;
    for (int64_t j = 0; j < num_classes; ++j) {
      sum_exp += SleefExpf(
          static_cast<const float *>(input->DataPtr())[i * num_classes + j] -
          max_logit);
    }
    const float log_sum_exp = std::log(sum_exp);
    float target_log_prob = 0.0f;
    if (target->Dtype() == DataType::kUINT8) {
      const auto target_idx =
          static_cast<const uint8_t *>(target->DataPtr())[i];
      target_log_prob = (static_cast<const float *>(
                             input->DataPtr())[i * num_classes + target_idx] -
                         max_logit) -
                        log_sum_exp;
    } else if (target->Dtype() == DataType::kINT64) {
      const auto target_idx =
          static_cast<const int64_t *>(target->DataPtr())[i];
      target_log_prob = (static_cast<const float *>(
                             input->DataPtr())[i * num_classes + target_idx] -
                         max_logit) -
                        log_sum_exp;
    } else {
      LOG(FATAL) << "Unsupported target data type: "
                 << static_cast<int>(target->Dtype());
    }
    loss_partial[0] -= target_log_prob;
    for (int64_t j = 0; j + 1 < kCascadeLevels; ++j) {
      const int64_t mask = level_mask << (j * level_power);
      if ((i & mask) != 0) {
        break;
      }
      loss_partial[j + 1] += loss_partial[j];
      loss_partial[j] = 0.0f;
    }
  }
  float output_val = 0.0f;
  for (int64_t j = 0; j < kCascadeLevels; ++j) {
    output_val += loss_partial[j];
  }
  output_val /= static_cast<float>(bs);
  static_cast<float *>(output->DataPtr())[0] = output_val;
  return {output};
}

std::shared_ptr<Tensor> CrossEntropyBackward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &target,
    const std::shared_ptr<Tensor> &grad_output) {
  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     1, std::multiplies<int64_t>{});
  const int num_classes = *input_dims.rbegin();

  CHECK_EQ(grad_output->Dims().size(), 0);
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  std::vector<float> log_softmax(bs * num_classes, 0.0f);
  for (int64_t i = 0; i < bs; ++i) {
    float max_logit = kNegativeInfinity;
    for (int64_t j = 0; j < num_classes; ++j) {
      max_logit = std::max(
          max_logit,
          static_cast<const float *>(input->DataPtr())[i * num_classes + j]);
    }
    float sum_exp = 0.0f;
    for (int64_t j = 0; j < num_classes; ++j) {
      sum_exp += SleefExpf(
          static_cast<const float *>(input->DataPtr())[i * num_classes + j] -
          max_logit);
    }
    const float log_sum_exp = std::log(sum_exp);
    for (int64_t j = 0; j < num_classes; ++j) {
      const auto idx = i * num_classes + j;
      log_softmax[idx] =
          (static_cast<const float *>(input->DataPtr())[idx] - max_logit) -
          log_sum_exp;
    }
  }
  for (int64_t i = 0; i < bs; ++i) {
    auto target_idx = 0;
    // TODO(dcj): support multi datatypes later
    if (target->Dtype() == DataType::kUINT8) {
      target_idx = static_cast<const uint8_t *>(target->DataPtr())[i];
    } else if (target->Dtype() == DataType::kINT64) {
      target_idx = static_cast<const int64_t *>(target->DataPtr())[i];
    } else {
      LOG(FATAL) << "Unsupported target data type: "
                 << static_cast<int>(target->Dtype());
    }
    for (int64_t j = 0; j < num_classes; ++j) {
      const auto idx = i * num_classes + j;
      const float softmax = SleefExpf(log_softmax[idx]);
      static_cast<float *>(grad_input->DataPtr())[idx] =
          static_cast<const float *>(grad_output->DataPtr())[0] *
          (softmax - (j == target_idx ? 1.0f : 0.0f)) / bs;
    }
  }
  return {grad_input};
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_CROSS_ENTROPY_KERNEL(kernel_name)                 \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_CROSS_ENTROPY_KERNEL(CrossEntropyForward)
REGISTER_CPU_CROSS_ENTROPY_KERNEL(CrossEntropyBackward)

#undef REGISTER_CPU_CROSS_ENTROPY_KERNEL
