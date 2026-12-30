#pragma once

#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {

// Synchronized BatchNorm2d autograd node. Per-channel statistics are
// all-reduced across the whole data-parallel group before normalization,
// backward and running-stat updates (standard SyncBatchNorm semantics).
class SyncBatchNorm2d : public Function {
 public:
  static constexpr char kType[] = "SyncBatchNorm2dFunction";

  SyncBatchNorm2d(std::shared_ptr<Tensor> running_mean,
                  std::shared_ptr<Tensor> running_var, bool training,
                  float momentum, float eps);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  std::shared_ptr<Tensor> running_mean_;
  std::shared_ptr<Tensor> running_var_;
  bool training_ = true;
  float momentum_ = 0.1f;
  float eps_ = 1e-5f;
  DataType input_dtype_ = DataType::kFLOAT32;
};
}  // namespace infini_train::autograd
