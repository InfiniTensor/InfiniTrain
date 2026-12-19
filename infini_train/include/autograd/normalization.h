#pragma once

#include <memory>
#include <optional>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {
class LayerNorm : public Function {
 public:
  static constexpr char kType[] = "LayerNormFunction";

  explicit LayerNorm(float eps,
                     std::optional<DataType> out_dtype = std::nullopt)
      : Function(kType), eps_(eps), out_dtype_(out_dtype) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float eps_ = 1e-5f;
  const std::optional<DataType> out_dtype_;
};

class RMSNorm : public Function {
 public:
  static constexpr char kType[] = "RMSNormFunction";

  explicit RMSNorm(float eps, std::optional<DataType> out_dtype = std::nullopt)
      : Function(kType), eps_(eps), out_dtype_(out_dtype) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float eps_ = 1e-6f;
  const std::optional<DataType> out_dtype_;
};

class ResidualAddRMSNorm : public Function {
 public:
  static constexpr char kType[] = "ResidualAddRMSNormFunction";

  explicit ResidualAddRMSNorm(float eps,
                              std::optional<DataType> out_dtype = std::nullopt,
                              bool return_residual = true)
      : Function(kType),
        eps_(eps),
        out_dtype_(out_dtype),
        return_residual_(return_residual) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
  std::optional<DataType> RequiredGradOutputDtype(int output_idx,
                                                  int depth) const override;

 protected:
  std::vector<std::shared_ptr<Tensor>> BackwardForEngine(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  std::vector<std::shared_ptr<Tensor>> BackwardImpl(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
      bool use_engine_hints);

  const float eps_ = 1e-6f;
  const std::optional<DataType> out_dtype_;
  const bool return_residual_ = true;
  bool out_res_is_cuda_fp32_ = false;
};

class ResidualAddLayerNorm : public Function {
 public:
  static constexpr char kType[] = "ResidualAddLayerNormFunction";

  explicit ResidualAddLayerNorm(
      float eps, std::optional<DataType> out_dtype = std::nullopt,
      bool return_residual = true)
      : Function(kType),
        eps_(eps),
        out_dtype_(out_dtype),
        return_residual_(return_residual) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
  std::optional<DataType> RequiredGradOutputDtype(int output_idx,
                                                  int depth) const override;

 protected:
  std::vector<std::shared_ptr<Tensor>> BackwardForEngine(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  std::vector<std::shared_ptr<Tensor>> BackwardImpl(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs,
      bool use_engine_hints);

  const float eps_ = 1e-5f;
  const std::optional<DataType> out_dtype_;
  const bool return_residual_ = true;
  bool out_res_is_cuda_fp32_ = false;
};
}  // namespace infini_train::autograd
