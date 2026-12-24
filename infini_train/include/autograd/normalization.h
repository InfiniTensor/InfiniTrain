#pragma once

#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/core/stride_feedback.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {
class LayerNorm : public Function {
 public:
  static constexpr char kType[] = "LayerNormFunction";

  explicit LayerNorm(float eps) : Function(kType), eps_(eps) {}

  bool AcceptsNonContiguousInputs(
      Device::DeviceType device_type) const override {
    return core::BackendSupportsStridedOp(device_type,
                                          core::StridedOp::kLayerNorm);
  }
  bool AcceptsNonContiguousGradOutputs(
      Device::DeviceType device_type) const override {
    return core::BackendSupportsStridedOp(device_type,
                                          core::StridedOp::kLayerNorm);
  }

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
}  // namespace infini_train::autograd
