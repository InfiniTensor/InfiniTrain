#include <cmath>
#include <cstdint>
#include <memory>
#include <ostream>
#include <tuple>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
void CheckFloat32(const std::shared_ptr<Tensor> &tensor, const char *name) {
  CHECK(tensor->Dtype() == DataType::kFLOAT32) << name << ": expected float32";
}

void CheckChannelVector(const std::shared_ptr<Tensor> &tensor, int64_t channels,
                        const char *name) {
  if (!tensor) {
    return;
  }
  CheckFloat32(tensor, name);
  CHECK_EQ(tensor->Dims().size(), 1) << name << ": expected a 1-D tensor";
  CHECK_EQ(tensor->Dims()[0], channels)
      << name << ": expected " << channels << " channels";
}
}  // namespace

// Contract (identical to torch.nn.BatchNorm2d):
//   input        [N, C, H, W]
//   weight       [C] or nullptr (affine = false)
//   bias         [C] or nullptr
//   running_mean [C] or nullptr (track_running_stats = false)
//   running_var  [C] or nullptr
// Output: {output [N, C, H, W], save_mean [C], save_invstd [C]}
//
// While training, the kernel normalizes with the current batch statistics,
// writes the updated running statistics back into running_mean / running_var
// in place, and returns the statistics used for the forward pass so that the
// backward pass does not recompute them. While evaluating, it reads the running
// statistics and leaves them untouched.
//
// Statistical detail to get right: normalization uses the biased variance
// (divide by N), while the running variance update uses the unbiased variance
// (divide by N - 1), exactly like PyTorch.
std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                   const std::shared_ptr<Tensor> &weight,
                   const std::shared_ptr<Tensor> &bias,
                   const std::shared_ptr<Tensor> &running_mean,
                   const std::shared_ptr<Tensor> &running_var, bool training,
                   float momentum, float eps) {
  CHECK(input != nullptr) << "BatchNorm2dForward: input must not be null";
  CheckFloat32(input, "input");
  CHECK_EQ(input->Dims().size(), 4)
      << "BatchNorm2dForward: input must be [N, C, H, W]";

  const int64_t batch = input->Dims()[0];
  const int64_t channels = input->Dims()[1];
  const int64_t height = input->Dims()[2];
  const int64_t width = input->Dims()[3];
  const int64_t area = height * width;
  const int64_t count = batch * area;
  CHECK_GT(channels, 0);
  CHECK_GT(count, 0);

  CheckChannelVector(weight, channels, "weight");
  CheckChannelVector(bias, channels, "bias");
  CheckChannelVector(running_mean, channels, "running_mean");
  CheckChannelVector(running_var, channels, "running_var");
  CHECK_EQ(weight != nullptr, bias != nullptr)
      << "BatchNorm2dForward: weight and bias must be both present or both "
         "null";
  CHECK_EQ(running_mean != nullptr, running_var != nullptr)
      << "BatchNorm2dForward: running_mean and running_var must be both "
         "present or both null";
  if (training) {
    CHECK_GT(count, 1) << "BatchNorm2dForward: training requires more than one "
                          "value per channel";
  } else {
    CHECK(running_mean != nullptr)
        << "BatchNorm2dForward: evaluation requires running statistics";
  }

  const auto device = input->GetDevice();
  auto output =
      std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, device);
  auto save_mean = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                            DataType::kFLOAT32, device);
  auto save_invstd = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                              DataType::kFLOAT32, device);

  const float *input_ptr = static_cast<const float *>(input->DataPtr());
  float *output_ptr = static_cast<float *>(output->DataPtr());
  float *mean_ptr = static_cast<float *>(save_mean->DataPtr());
  float *invstd_ptr = static_cast<float *>(save_invstd->DataPtr());
  const float *weight_ptr =
      weight ? static_cast<const float *>(weight->DataPtr()) : nullptr;
  const float *bias_ptr =
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  float *running_mean_ptr =
      running_mean ? static_cast<float *>(running_mean->DataPtr()) : nullptr;
  float *running_var_ptr =
      running_var ? static_cast<float *>(running_var->DataPtr()) : nullptr;

  // Each channel owns its reductions, affine parameters and running state.
  // The reduction within a channel remains in N, then H/W order.
#ifdef USE_OMP
#pragma omp parallel for schedule( \
        static) if (channels >= 8 && input->NumElements() >= 32768)
#endif
  for (int64_t channel = 0; channel < channels; ++channel) {
    double mean = 0.0;
    double variance = 0.0;
    if (training) {
      double sum = 0.0;
      for (int64_t n = 0; n < batch; ++n) {
        const auto plane = (n * channels + channel) * area;
        for (int64_t i = 0; i < area; ++i) {
          sum += input_ptr[plane + i];
        }
      }
      mean = sum / static_cast<double>(count);

      // Second pass keeps the variance accurate for large activations.
      double squared_sum = 0.0;
      for (int64_t n = 0; n < batch; ++n) {
        const auto plane = (n * channels + channel) * area;
        for (int64_t i = 0; i < area; ++i) {
          const double diff = input_ptr[plane + i] - mean;
          squared_sum += diff * diff;
        }
      }
      variance = squared_sum / static_cast<double>(count);

      mean_ptr[channel] = static_cast<float>(mean);
      invstd_ptr[channel] = static_cast<float>(1.0 / std::sqrt(variance + eps));
      if (running_mean_ptr) {
        const double unbiased = variance * static_cast<double>(count) /
                                static_cast<double>(count - 1);
        running_mean_ptr[channel] =
            (1.0f - momentum) * running_mean_ptr[channel] +
            momentum * static_cast<float>(mean);
        running_var_ptr[channel] =
            (1.0f - momentum) * running_var_ptr[channel] +
            momentum * static_cast<float>(unbiased);
      }
    } else {
      mean = running_mean_ptr[channel];
      variance = running_var_ptr[channel];
      mean_ptr[channel] = static_cast<float>(mean);
      invstd_ptr[channel] = static_cast<float>(1.0 / std::sqrt(variance + eps));
    }

    const float channel_mean = mean_ptr[channel];
    const float channel_invstd = invstd_ptr[channel];
    for (int64_t n = 0; n < batch; ++n) {
      const auto plane = (n * channels + channel) * area;
      for (int64_t i = 0; i < area; ++i) {
        const float normalized =
            (input_ptr[plane + i] - channel_mean) * channel_invstd;
        output_ptr[plane + i] =
            weight_ptr ? weight_ptr[channel] * normalized + bias_ptr[channel]
                       : normalized;
      }
    }
  }

  return {output, save_mean, save_invstd};
}

// Returns {grad_input, grad_weight, grad_bias}; grad_weight / grad_bias are
// nullptr when affine is disabled.
std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dBackward(const std::shared_ptr<Tensor> &grad_output,
                    const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &weight,
                    const std::shared_ptr<Tensor> &bias,
                    const std::shared_ptr<Tensor> &save_mean,
                    const std::shared_ptr<Tensor> &save_invstd, bool training,
                    float eps) {
  CHECK(input != nullptr) << "BatchNorm2dBackward: input must not be null";
  CHECK(grad_output != nullptr)
      << "BatchNorm2dBackward: grad_output must not be null";
  CHECK(save_mean != nullptr) << "BatchNorm2dBackward: save_mean is required";
  CHECK(save_invstd != nullptr)
      << "BatchNorm2dBackward: save_invstd is required";
  CheckFloat32(input, "input");
  CheckFloat32(grad_output, "grad_output");
  CHECK(input->Dims() == grad_output->Dims())
      << "BatchNorm2dBackward: grad_output shape must match input";
  CHECK_EQ(input->Dims().size(), 4);

  const int64_t batch = input->Dims()[0];
  const int64_t channels = input->Dims()[1];
  const int64_t height = input->Dims()[2];
  const int64_t width = input->Dims()[3];
  const int64_t area = height * width;
  const int64_t count = batch * area;
  CHECK_GT(count, 0);
  CheckChannelVector(weight, channels, "weight");
  CheckChannelVector(bias, channels, "bias");
  CheckChannelVector(save_mean, channels, "save_mean");
  CheckChannelVector(save_invstd, channels, "save_invstd");

  const auto device = input->GetDevice();
  auto grad_input =
      std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, device);
  std::shared_ptr<Tensor> grad_weight;
  std::shared_ptr<Tensor> grad_bias;
  if (weight) {
    grad_weight = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                           DataType::kFLOAT32, device);
    grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                         DataType::kFLOAT32, device);
  }

  const float *grad_ptr = static_cast<const float *>(grad_output->DataPtr());
  const float *input_ptr = static_cast<const float *>(input->DataPtr());
  float *grad_input_ptr = static_cast<float *>(grad_input->DataPtr());
  const float *weight_ptr =
      weight ? static_cast<const float *>(weight->DataPtr()) : nullptr;
  float *grad_weight_ptr =
      grad_weight ? static_cast<float *>(grad_weight->DataPtr()) : nullptr;
  float *grad_bias_ptr =
      grad_bias ? static_cast<float *>(grad_bias->DataPtr()) : nullptr;
  const float *mean_ptr = static_cast<const float *>(save_mean->DataPtr());
  const float *invstd_ptr = static_cast<const float *>(save_invstd->DataPtr());

  const double inv_count = 1.0 / static_cast<double>(count);
#ifdef USE_OMP
#pragma omp parallel for schedule( \
        static) if (channels >= 8 && input->NumElements() >= 32768)
#endif
  for (int64_t channel = 0; channel < channels; ++channel) {
    const float mean = mean_ptr[channel];
    const float invstd = invstd_ptr[channel];

    double sum_grad = 0.0;
    double sum_grad_xhat = 0.0;
    if (training || grad_weight_ptr) {
      for (int64_t n = 0; n < batch; ++n) {
        const auto plane = (n * channels + channel) * area;
        for (int64_t i = 0; i < area; ++i) {
          const double grad = grad_ptr[plane + i];
          const double xhat = (input_ptr[plane + i] - mean) * invstd;
          sum_grad += grad;
          sum_grad_xhat += grad * xhat;
        }
      }
    }

    if (grad_bias_ptr) {
      grad_bias_ptr[channel] = static_cast<float>(sum_grad);
      grad_weight_ptr[channel] = static_cast<float>(sum_grad_xhat);
    }

    const double mean_grad = sum_grad * inv_count;
    const double mean_grad_xhat = sum_grad_xhat * inv_count;
    for (int64_t n = 0; n < batch; ++n) {
      const auto plane = (n * channels + channel) * area;
      for (int64_t i = 0; i < area; ++i) {
        const double grad = grad_ptr[plane + i];
        double value = 0.0;
        if (training) {
          const double xhat = (input_ptr[plane + i] - mean) * invstd;
          value = (grad - mean_grad - xhat * mean_grad_xhat) * invstd;
        } else {
          // Evaluation statistics are constants, so the cross-sample terms
          // of the training formula do not apply.
          value = grad * invstd;
        }
        if (weight_ptr) {
          value *= weight_ptr[channel];
        }
        grad_input_ptr[plane + i] = static_cast<float>(value);
      }
    }
  }

  return {grad_input, grad_weight, grad_bias};
}

// num_batches_tracked is an integer scalar buffer; the regular Fill kernel only
// writes values, so the increment gets its own trivial entry point.
void IncrementNumBatchesTracked(
    const std::shared_ptr<Tensor> &num_batches_tracked) {
  CHECK(num_batches_tracked != nullptr)
      << "IncrementNumBatchesTracked: buffer must not be null";
  CHECK(num_batches_tracked->Dtype() == DataType::kINT64)
      << "IncrementNumBatchesTracked: buffer must be int64";
  CHECK_EQ(num_batches_tracked->NumElements(), 1)
      << "IncrementNumBatchesTracked: buffer must hold exactly one value";
  *static_cast<int64_t *>(num_batches_tracked->DataPtr()) += 1;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_BATCHNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_BATCHNORM_KERNEL(BatchNorm2dForward)
REGISTER_CPU_BATCHNORM_KERNEL(BatchNorm2dBackward)
REGISTER_CPU_BATCHNORM_KERNEL(IncrementNumBatchesTracked)

#undef REGISTER_CPU_BATCHNORM_KERNEL
