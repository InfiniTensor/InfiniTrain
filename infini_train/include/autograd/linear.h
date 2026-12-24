#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/core/stride_feedback.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {

class Linear : public Function {
 public:
  static constexpr char kType[] = "LinearFunction";

  Linear() : Function(kType) {}

  bool AcceptsNonContiguousInputs(
      Device::DeviceType device_type) const override {
    return core::BackendSupportsStridedOp(device_type, core::StridedOp::kLinear);
  }
  bool AcceptsNonContiguousGradOutputs(
      Device::DeviceType device_type) const override {
    return core::BackendSupportsStridedOp(device_type, core::StridedOp::kLinear);
  }

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  bool transpose_ = false;
  bool bias_ = false;
  int64_t in_features_ = 0;
  int64_t out_features_ = 0;
  std::vector<int64_t> input_dims_;
};
}  // namespace infini_train::autograd
