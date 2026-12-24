#pragma once

#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/core/stride_feedback.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {

// Shared base for unary elementwise Functions: opts into native strided inputs
// and grad_outputs strictly via the per-device capability gate (never
// unconditionally enabling unverified PrivateUse1 backends).
class StridedUnaryElementwiseFunction : public Function {
 public:
  using Function::Function;

  bool AcceptsNonContiguousInputs(
      Device::DeviceType device_type) const override {
    return core::BackendSupportsStridedOp(device_type,
                                          core::StridedOp::kElementwiseUnary);
  }
  bool AcceptsNonContiguousGradOutputs(
      Device::DeviceType device_type) const override {
    return core::BackendSupportsStridedOp(device_type,
                                          core::StridedOp::kElementwiseUnary);
  }
};

// Shared base for binary elementwise Functions: opts into native strided
// inputs and grad_outputs strictly via the per-device capability gate.
class StridedBinaryElementwiseFunction : public Function {
 public:
  using Function::Function;

  bool AcceptsNonContiguousInputs(
      Device::DeviceType device_type) const override {
    return core::BackendSupportsStridedOp(device_type,
                                          core::StridedOp::kElementwiseBinary);
  }
  bool AcceptsNonContiguousGradOutputs(
      Device::DeviceType device_type) const override {
    return core::BackendSupportsStridedOp(device_type,
                                          core::StridedOp::kElementwiseBinary);
  }
};

class Neg : public StridedUnaryElementwiseFunction {
 public:
  static constexpr char kType[] = "NegFunction";

  Neg() : StridedUnaryElementwiseFunction(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Reciprocal : public StridedUnaryElementwiseFunction {
 public:
  static constexpr char kType[] = "ReciprocalFunction";

  Reciprocal() : StridedUnaryElementwiseFunction(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Sin : public StridedUnaryElementwiseFunction {
 public:
  static constexpr char kType[] = "SinFunction";

  Sin() : StridedUnaryElementwiseFunction(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Cos : public StridedUnaryElementwiseFunction {
 public:
  static constexpr char kType[] = "CosFunction";

  Cos() : StridedUnaryElementwiseFunction(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Tanh : public StridedUnaryElementwiseFunction {
 public:
  static constexpr char kType[] = "TanhFunction";

  Tanh() : StridedUnaryElementwiseFunction(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Pow : public StridedUnaryElementwiseFunction {
 public:
  static constexpr char kType[] = "PowFunction";

  explicit Pow(float exponent, bool scalar_is_base = false)
      : StridedUnaryElementwiseFunction(kType),
        exponent_(exponent),
        scalar_is_base_(scalar_is_base) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float exponent_ = 0.0f;
  const bool scalar_is_base_ = false;
};

class Rsqrt : public StridedUnaryElementwiseFunction {
 public:
  static constexpr char kType[] = "RsqrtFunction";

  explicit Rsqrt() : StridedUnaryElementwiseFunction(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Exp : public StridedUnaryElementwiseFunction {
 public:
  static constexpr char kType[] = "ExpFunction";

  explicit Exp() : StridedUnaryElementwiseFunction(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Log : public StridedUnaryElementwiseFunction {
 public:
  static constexpr char kType[] = "LogFunction";

  explicit Log() : StridedUnaryElementwiseFunction(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Equals : public StridedBinaryElementwiseFunction {
 public:
  static constexpr char kType[] = "EqualsFunction";

  explicit Equals() : StridedBinaryElementwiseFunction(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class EqualsScalar : public StridedUnaryElementwiseFunction {
 public:
  static constexpr char kType[] = "EqualsScalarFunction";

  explicit EqualsScalar(float scalar)
      : StridedUnaryElementwiseFunction(kType), scalar_(scalar) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float scalar_ = 0.0f;
};

class Lt : public StridedBinaryElementwiseFunction {
 public:
  static constexpr char kType[] = "LtFunction";

  explicit Lt() : StridedBinaryElementwiseFunction(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class LtScalar : public StridedUnaryElementwiseFunction {
 public:
  static constexpr char kType[] = "LtScalarFunction";

  explicit LtScalar(float scalar)
      : StridedUnaryElementwiseFunction(kType), scalar_(scalar) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float scalar_ = 0.0f;
};

class Le : public StridedBinaryElementwiseFunction {
 public:
  static constexpr char kType[] = "LeFunction";

  explicit Le() : StridedBinaryElementwiseFunction(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class LeScalar : public StridedUnaryElementwiseFunction {
 public:
  static constexpr char kType[] = "LeScalarFunction";

  explicit LeScalar(float scalar)
      : StridedUnaryElementwiseFunction(kType), scalar_(scalar) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float scalar_ = 0.0f;
};

class Gt : public StridedBinaryElementwiseFunction {
 public:
  static constexpr char kType[] = "GtFunction";

  explicit Gt() : StridedBinaryElementwiseFunction(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class GtScalar : public StridedUnaryElementwiseFunction {
 public:
  static constexpr char kType[] = "GtScalarFunction";

  explicit GtScalar(float scalar)
      : StridedUnaryElementwiseFunction(kType), scalar_(scalar) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float scalar_ = 0.0f;
};

class Ge : public StridedBinaryElementwiseFunction {
 public:
  static constexpr char kType[] = "GeFunction";

  explicit Ge() : StridedBinaryElementwiseFunction(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class GeScalar : public StridedUnaryElementwiseFunction {
 public:
  static constexpr char kType[] = "GeScalarFunction";

  explicit GeScalar(float scalar)
      : StridedUnaryElementwiseFunction(kType), scalar_(scalar) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float scalar_ = 0.0f;
};

class And : public StridedBinaryElementwiseFunction {
 public:
  static constexpr char kType[] = "AndFunction";

  explicit And() : StridedBinaryElementwiseFunction(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Or : public StridedBinaryElementwiseFunction {
 public:
  static constexpr char kType[] = "OrFunction";

  explicit Or() : StridedBinaryElementwiseFunction(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Add : public StridedBinaryElementwiseFunction {
 public:
  static constexpr char kType[] = "AddFunction";

  explicit Add() : StridedBinaryElementwiseFunction(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  std::vector<int64_t> a_dims_;
  std::vector<int64_t> b_dims_;
};

class AddScalar : public StridedUnaryElementwiseFunction {
 public:
  static constexpr char kType[] = "AddScalarFunction";

  explicit AddScalar(float scalar)
      : StridedUnaryElementwiseFunction(kType), scalar_(scalar) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float scalar_ = 0.0f;
};

class Sub : public StridedBinaryElementwiseFunction {
 public:
  static constexpr char kType[] = "SubFunction";

  explicit Sub() : StridedBinaryElementwiseFunction(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  std::vector<int64_t> a_dims_;
  std::vector<int64_t> b_dims_;
};

class Mul : public StridedBinaryElementwiseFunction {
 public:
  static constexpr char kType[] = "MulFunction";

  explicit Mul() : StridedBinaryElementwiseFunction(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class MulScalar : public StridedUnaryElementwiseFunction {
 public:
  static constexpr char kType[] = "MulScalarFunction";

  explicit MulScalar(float scalar)
      : StridedUnaryElementwiseFunction(kType), scalar_(scalar) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float scalar_ = 0.0f;
};

class Div : public StridedBinaryElementwiseFunction {
 public:
  static constexpr char kType[] = "DivFunction";

  explicit Div() : StridedBinaryElementwiseFunction(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

}  // namespace infini_train::autograd
