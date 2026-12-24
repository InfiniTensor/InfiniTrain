#pragma once

#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {
class BatchNorm2d : public Function {
 public:
  static constexpr char kType[] = "BatchNorm2dFunction";

  BatchNorm2d(std::shared_ptr<Tensor> running_mean,
              std::shared_ptr<Tensor> running_var,
              std::shared_ptr<Tensor> num_batches_tracked, bool use_batch_stats,
              bool update_running_stats, float momentum_factor, float eps);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &inputs,
      const std::vector<std::shared_ptr<Tensor>> &outputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  std::shared_ptr<Tensor> running_mean_;
  std::shared_ptr<Tensor> running_var_;
  std::shared_ptr<Tensor> num_batches_tracked_;
  bool use_batch_stats_ = true;
  bool update_running_stats_ = false;
  float momentum_factor_ = 0.1f;
  float eps_ = 1e-5f;
  bool has_affine_ = false;
};
}  // namespace infini_train::autograd
