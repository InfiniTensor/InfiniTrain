#include <stdint.h>

#include <cmath>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
using Tensors = std::vector<std::shared_ptr<Tensor>>;

template <typename Visit>
void VisitChannel(const std::vector<int64_t> &dims, int64_t channel,
                  Visit visit) {
  const auto plane = dims[2] * dims[3];
  for (int64_t batch = 0; batch < dims[0]; ++batch) {
    const auto start = (batch * dims[1] + channel) * plane;
    for (auto index = start; index < start + plane; ++index) {
      visit(index);
    }
  }
}

Tensors BatchNorm2dForward(const Tensors &inputs, const Tensors &buffers,
                           float eps, float momentum, bool training,
                           bool save) {
  const auto &dims = inputs.front()->Dims();
  const auto samples = inputs.front()->NumElements() / dims[1];
  if (training) {
    CHECK_GT(samples, 1)
        << "BatchNorm2d training requires more than one value per channel";
  }
  const auto *data = static_cast<const float *>(inputs.front()->DataPtr());
  const auto *scale = inputs.size() == 3
                          ? static_cast<const float *>(inputs[1]->DataPtr())
                          : nullptr;
  const auto *shift = inputs.size() == 3
                          ? static_cast<const float *>(inputs[2]->DataPtr())
                          : nullptr;
  auto *mean_buffer = static_cast<float *>(buffers[0]->DataPtr());
  auto *var_buffer = static_cast<float *>(buffers[1]->DataPtr());
  auto output = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  auto normalized =
      save ? std::make_shared<Tensor>(dims, DataType::kFLOAT32) : nullptr;
  auto inverse_std =
      save ? std::make_shared<Tensor>(buffers[0]->Dims(), DataType::kFLOAT32)
           : nullptr;
  auto *out = static_cast<float *>(output->DataPtr());
  auto *norm =
      normalized ? static_cast<float *>(normalized->DataPtr()) : nullptr;
  auto *inv =
      inverse_std ? static_cast<float *>(inverse_std->DataPtr()) : nullptr;
  for (int64_t channel = 0; channel < dims[1]; ++channel) {
    double mean = mean_buffer[channel];
    double variance = var_buffer[channel];
    if (training) {
      double sum = 0;
      VisitChannel(dims, channel, [&](auto index) { sum += data[index]; });
      mean = sum / samples;
      double squared = 0;
      VisitChannel(dims, channel, [&](auto index) {
        const auto delta = data[index] - mean;
        squared += delta * delta;
      });
      variance = squared / samples;
      mean_buffer[channel] =
          (1.0f - momentum) * mean_buffer[channel] + momentum * mean;
      var_buffer[channel] = (1.0f - momentum) * var_buffer[channel] +
                            momentum * squared / (samples - 1);
    }
    const float factor = 1.0 / std::sqrt(variance + eps);
    if (inv) {
      inv[channel] = factor;
    }
    VisitChannel(dims, channel, [&](auto index) {
      const float value = (data[index] - mean) * factor;
      if (norm) {
        norm[index] = value;
      }
      out[index] = scale ? value * scale[channel] + shift[channel] : value;
    });
  }
  if (training) {
    ++*static_cast<int64_t *>(buffers[2]->DataPtr());
  }
  return {output, normalized, inverse_std};
}

Tensors BatchNorm2dBackward(const Tensors &grads, const Tensors &saved,
                            const std::vector<bool> &needs, bool training) {
  const auto &dims = grads.front()->Dims();
  const auto samples = grads.front()->NumElements() / dims[1];
  const auto *upstream = static_cast<const float *>(grads.front()->DataPtr());
  const auto *norm =
      saved[0] ? static_cast<const float *>(saved[0]->DataPtr()) : nullptr;
  const auto *inv =
      saved[1] ? static_cast<const float *>(saved[1]->DataPtr()) : nullptr;
  const auto *scale =
      saved[2] ? static_cast<const float *>(saved[2]->DataPtr()) : nullptr;
  Tensors result(needs.size());
  float *dx = nullptr;
  float *dw = nullptr;
  float *db = nullptr;
  if (needs[0]) {
    result[0] = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
    dx = static_cast<float *>(result[0]->DataPtr());
  }
  if (needs.size() == 3 && needs[1]) {
    result[1] = std::make_shared<Tensor>(saved[2]->Dims(), DataType::kFLOAT32);
    dw = static_cast<float *>(result[1]->DataPtr());
  }
  if (needs.size() == 3 && needs[2]) {
    result[2] = std::make_shared<Tensor>(saved[2]->Dims(), DataType::kFLOAT32);
    db = static_cast<float *>(result[2]->DataPtr());
  }
  for (int64_t channel = 0; channel < dims[1]; ++channel) {
    double sum = 0;
    double dot = 0;
    if (db || dw || (dx && training)) {
      VisitChannel(dims, channel, [&](auto index) {
        sum += upstream[index];
        if (dw || (dx && training)) {
          dot += static_cast<double>(upstream[index]) * norm[index];
        }
      });
    }
    if (db) {
      db[channel] = sum;
    }
    if (dw) {
      dw[channel] = dot;
    }
    if (dx) {
      const float factor = inv[channel] * (scale ? scale[channel] : 1.0f);
      VisitChannel(dims, channel, [&](auto index) {
        const auto centered = training ? upstream[index] - sum / samples -
                                             norm[index] * dot / samples
                                       : upstream[index];
        dx[index] = factor * centered;
      });
    }
  }
  return result;
}
}  // namespace
}  // namespace infini_train::kernels::cpu

REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, BatchNorm2dForward,
                infini_train::kernels::cpu::BatchNorm2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, BatchNorm2dBackward,
                infini_train::kernels::cpu::BatchNorm2dBackward)
