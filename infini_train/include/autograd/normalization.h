#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {
class LayerNorm : public Function {
 public:
  static constexpr char kType[] = "LayerNormFunction";

  explicit LayerNorm(float eps) : Function(kType), eps_(eps) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float eps_ = 1e-5f;
};

class BatchNorm2d : public Function {
 public:
  static constexpr char kType[] = "BatchNorm2dFunction";

  // Running statistics and `training` are passed via the constructor rather
  // than Apply() inputs so Function::Apply()'s autocast copy does not drop
  // in-place buffer updates and NoGradGuard does not conflate training mode.
  // In eval mode, Backward() reads the live `running_mean` and `running_var`
  // buffers directly; callers must not mutate them between Forward() and
  // Backward().
  BatchNorm2d(std::shared_ptr<Tensor> running_mean,
              std::shared_ptr<Tensor> running_var,
              std::shared_ptr<Tensor> num_batches_tracked, bool training,
              float momentum, float eps, int64_t num_features = -1);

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
  std::shared_ptr<Tensor> num_batches_tracked_;
  bool training_ = false;
  float momentum_ = 0.1f;
  float eps_ = 1e-5f;
  int64_t num_features_ = -1;
  bool has_affine_ = false;
  bool need_grad_input_ = false;
  bool need_grad_weight_ = false;
  bool need_grad_bias_ = false;
};
}  // namespace infini_train::autograd
