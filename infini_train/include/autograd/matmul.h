#pragma once

#include <stdint.h>

#include <memory>
#include <utility>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {
class Matmul : public Function {
 public:
  static constexpr char kType[] = "MatmulFunction";

  explicit Matmul(std::vector<int64_t> output_physical_perm = {})
      : Function(kType),
        output_physical_perm_(std::move(output_physical_perm)) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  int64_t out_features_ = 0;
  std::vector<int64_t> output_physical_perm_;
  std::vector<int64_t> input1_dims_;
  std::vector<int64_t> input2_dims_;
  std::vector<int64_t> input1_strides_;
  std::vector<int64_t> input2_strides_;
  std::shared_ptr<GradDestinationHint> input1_dest_hint_;
  std::shared_ptr<GradDestinationHint> input2_dest_hint_;
};
}  // namespace infini_train::autograd
