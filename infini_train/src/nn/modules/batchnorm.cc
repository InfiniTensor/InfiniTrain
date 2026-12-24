#include "infini_train/include/autograd/batchnorm.h"

#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
BatchNorm2d::BatchNorm2d(int64_t num_features, float eps,
                         std::optional<float> momentum, bool affine,
                         bool track_running_stats, Device device)
    : CloneableModule(kType),
      num_features_(num_features),
      eps_(eps),
      momentum_(momentum),
      affine_(affine),
      track_running_stats_(track_running_stats) {
  CHECK_GT(num_features, 0);
  CHECK(std::isfinite(eps) && eps > 0.0f);
  CHECK(!momentum ||
        (std::isfinite(*momentum) && *momentum >= 0.0f && *momentum <= 1.0f));
  device_ = device;
  const std::vector<int64_t> shape{num_features};
  if (affine_) {
    parameters_["weight"] =
        std::make_shared<Tensor>(shape, DataType::kFLOAT32, device_)
            ->RequiresGrad();
    parameters_["bias"] =
        std::make_shared<Tensor>(shape, DataType::kFLOAT32, device_)
            ->RequiresGrad();
    parameters_.at("weight")->Fill(1.0f);
    parameters_.at("bias")->Fill(0.0f);
  }
  if (track_running_stats_) {
    buffers_["running_mean"] =
        std::make_shared<Tensor>(shape, DataType::kFLOAT32, device_);
    buffers_["running_var"] =
        std::make_shared<Tensor>(shape, DataType::kFLOAT32, device_);
    buffers_["num_batches_tracked"] = std::make_shared<Tensor>(
        std::vector<int64_t>{}, DataType::kINT64, device_);
    buffers_.at("running_mean")->Fill(0.0f);
    buffers_.at("running_var")->Fill(1.0f);
    buffers_.at("num_batches_tracked")->Fill(int64_t{0});
  }
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  const auto &input = inputs[0];
  CHECK(input != nullptr);
  CHECK_EQ(input->Dims().size(), 4);
  CHECK(input->Dtype() == DataType::kFLOAT32 ||
        (input->GetDevice().type() == Device::DeviceType::kCUDA &&
         input->Dtype() == DataType::kBFLOAT16));
  CHECK_EQ(input->Dims()[1], num_features_);
  for (const auto dim : input->Dims()) {
    CHECK_GT(dim, 0);
  }
  if (affine_) {
    CHECK(parameters_.at("weight")->GetDevice() == input->GetDevice());
    const auto &weight = parameters_.at("weight");
    const auto &bias = parameters_.at("bias");
    CHECK(bias->GetDevice() == input->GetDevice());
    CHECK(weight->Dtype() == DataType::kFLOAT32 ||
          (input->GetDevice().type() == Device::DeviceType::kCUDA &&
           weight->Dtype() == DataType::kBFLOAT16));
    CHECK(bias->Dtype() == weight->Dtype());
  }

  const bool use_batch_stats = is_training() || !track_running_stats_;
  const bool update_running_stats = is_training() && track_running_stats_;
  const int64_t samples = input->NumElements() / num_features_;
  if (use_batch_stats) {
    CHECK_GT(samples, 1);
  }

  float factor = 0.0f;
  std::shared_ptr<Tensor> running_mean =
      track_running_stats_ ? buffers_.at("running_mean") : nullptr;
  std::shared_ptr<Tensor> running_var =
      track_running_stats_ ? buffers_.at("running_var") : nullptr;
  std::shared_ptr<Tensor> num_batches_tracked =
      track_running_stats_ ? buffers_.at("num_batches_tracked") : nullptr;

  if (track_running_stats_) {
    CHECK(running_mean->Dtype() == DataType::kFLOAT32);
    CHECK(running_var->Dtype() == DataType::kFLOAT32);
  }

  if (update_running_stats) {
    if (momentum_.has_value()) {
      factor = *momentum_;
    } else {
      const auto counter = num_batches_tracked->To(Device());
      const auto batches = *static_cast<const int64_t *>(counter.DataPtr()) + 1;
      factor = 1.0f / static_cast<float>(batches);
    }
  }

  auto fn = std::make_shared<autograd::BatchNorm2d>(
      running_mean, running_var, num_batches_tracked, use_batch_stats,
      update_running_stats, factor, eps_);
  std::vector<std::shared_ptr<Tensor>> outputs;
  if (affine_) {
    outputs =
        fn->Apply({input, parameters_.at("weight"), parameters_.at("bias")});
  } else {
    outputs = fn->Apply({input});
  }
  return {outputs[0]};
}
}  // namespace infini_train::nn
