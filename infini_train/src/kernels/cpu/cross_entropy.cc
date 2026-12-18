#include <algorithm>
#include <cmath>
#include <cstdint>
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

int64_t ReadTargetIndex(const Tensor &target, int64_t idx) {
  if (target.Dtype() == DataType::kUINT8) {
    return static_cast<int64_t>(
        static_cast<const uint8_t *>(target.DataPtr())[idx]);
  }
  if (target.Dtype() == DataType::kINT64) {
    return static_cast<const int64_t *>(target.DataPtr())[idx];
  }
  LOG(FATAL) << "Unsupported target data type: "
             << static_cast<int>(target.Dtype());
  return -1;
}
}  // namespace

std::shared_ptr<Tensor> CrossEntropyForward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &target) {
  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2u);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  CHECK_GT(bs, 0);
  const int64_t num_classes = *input_dims.rbegin();
  CHECK_GT(num_classes, 0);
  CHECK(input->Dtype() == DataType::kFLOAT32)
      << "CPU CrossEntropyForward only supports kFLOAT32 input";
  CHECK(target->GetDevice() == input->GetDevice())
      << "CrossEntropyForward: target and input must be on the same device";
  CHECK_EQ(static_cast<int64_t>(target->NumElements()), bs);

  auto output =
      std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32);
  const auto *input_ptr = static_cast<const float *>(input->DataPtr());
  double loss_sum = 0.0;
  for (int64_t i = 0; i < bs; ++i) {
    const float *row_ptr = input_ptr + i * num_classes;
    float max_logit = kNegativeInfinity;
    for (int64_t j = 0; j < num_classes; ++j) {
      max_logit = std::max(max_logit, row_ptr[j]);
    }
    float sum_exp = 0.0f;
    for (int64_t j = 0; j < num_classes; ++j) {
      sum_exp += std::exp(row_ptr[j] - max_logit);
    }
    const int64_t target_idx = ReadTargetIndex(*target, i);
    CHECK_GE(target_idx, 0) << "CrossEntropyForward: target out of range";
    CHECK_LT(target_idx, num_classes)
        << "CrossEntropyForward: target out of range";
    const float sample_loss =
        (max_logit - row_ptr[target_idx]) + std::log(sum_exp);
    loss_sum += static_cast<double>(sample_loss);
  }
  static_cast<float *>(output->DataPtr())[0] =
      static_cast<float>(loss_sum / static_cast<double>(bs));
  return {output};
}

std::shared_ptr<Tensor> CrossEntropyBackward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &target,
    const std::shared_ptr<Tensor> &grad_output) {
  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2u);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  CHECK_GT(bs, 0);
  const int64_t num_classes = *input_dims.rbegin();
  CHECK_GT(num_classes, 0);
  CHECK(input->Dtype() == DataType::kFLOAT32)
      << "CPU CrossEntropyBackward only supports kFLOAT32 input";
  CHECK(grad_output->Dtype() == DataType::kFLOAT32)
      << "CPU CrossEntropyBackward only supports kFLOAT32 grad_output";
  CHECK(target->GetDevice() == input->GetDevice())
      << "CrossEntropyBackward: target and input must be on the same device";
  CHECK(grad_output->GetDevice() == input->GetDevice())
      << "CrossEntropyBackward: grad_output and input must be on the same "
         "device";
  CHECK_EQ(static_cast<int64_t>(target->NumElements()), bs);
  CHECK_EQ(grad_output->Dims().size(), 0u);

  for (int64_t i = 0; i < bs; ++i) {
    const int64_t target_idx = ReadTargetIndex(*target, i);
    CHECK_GE(target_idx, 0) << "CrossEntropyBackward: target out of range";
    CHECK_LT(target_idx, num_classes)
        << "CrossEntropyBackward: target out of range";
  }

  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  const auto *input_ptr = static_cast<const float *>(input->DataPtr());
  auto *grad_input_ptr = static_cast<float *>(grad_input->DataPtr());
  const float grad_out_val =
      static_cast<const float *>(grad_output->DataPtr())[0];
  const float bs_f = static_cast<float>(bs);

#pragma omp parallel for if (bs * num_classes >= 4096)
  for (int64_t i = 0; i < bs; ++i) {
    const float *in_row = input_ptr + i * num_classes;
    float *grad_row = grad_input_ptr + i * num_classes;
    float max_logit = kNegativeInfinity;
    for (int64_t j = 0; j < num_classes; ++j) {
      max_logit = std::max(max_logit, in_row[j]);
    }
    float sum_exp = 0.0f;
    for (int64_t j = 0; j < num_classes; ++j) {
      const float e = std::exp(in_row[j] - max_logit);
      grad_row[j] = e;
      sum_exp += e;
    }
    const int64_t target_idx = ReadTargetIndex(*target, i);
    for (int64_t j = 0; j < num_classes; ++j) {
      const float prob = grad_row[j] / sum_exp;
      grad_row[j] =
          grad_out_val * (prob - (j == target_idx ? 1.0f : 0.0f)) / bs_f;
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
