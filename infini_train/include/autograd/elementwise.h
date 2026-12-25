#pragma once

#include <stdint.h>

#include <memory>
#include <string>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {
class StridedElementwise : public Function {
 public:
  using Function::Function;
  bool SupportsStridedInput(const Tensor &input) const override;
};

class Neg : public StridedElementwise {
 public:
  static constexpr char kType[] = "NegFunction";

  Neg() : StridedElementwise(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Reciprocal : public StridedElementwise {
 public:
  static constexpr char kType[] = "ReciprocalFunction";

  Reciprocal() : StridedElementwise(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Sin : public StridedElementwise {
 public:
  static constexpr char kType[] = "SinFunction";

  Sin() : StridedElementwise(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Cos : public StridedElementwise {
 public:
  static constexpr char kType[] = "CosFunction";

  Cos() : StridedElementwise(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Tanh : public StridedElementwise {
 public:
  static constexpr char kType[] = "TanhFunction";

  Tanh() : StridedElementwise(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Pow : public StridedElementwise {
 public:
  static constexpr char kType[] = "PowFunction";

  explicit Pow(float exponent, bool scalar_is_base = false)
      : StridedElementwise(kType),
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

class Rsqrt : public StridedElementwise {
 public:
  static constexpr char kType[] = "RsqrtFunction";

  explicit Rsqrt() : StridedElementwise(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Exp : public StridedElementwise {
 public:
  static constexpr char kType[] = "ExpFunction";

  explicit Exp() : StridedElementwise(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Log : public StridedElementwise {
 public:
  static constexpr char kType[] = "LogFunction";

  explicit Log() : StridedElementwise(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Equals : public Function {
 public:
  static constexpr char kType[] = "EqualsFunction";

  explicit Equals() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class EqualsScalar : public Function {
 public:
  static constexpr char kType[] = "EqualsScalarFunction";

  explicit EqualsScalar(float scalar) : Function(kType), scalar_(scalar) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float scalar_ = 0.0f;
};

class Lt : public Function {
 public:
  static constexpr char kType[] = "LtFunction";

  explicit Lt() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class LtScalar : public Function {
 public:
  static constexpr char kType[] = "LtScalarFunction";

  explicit LtScalar(float scalar) : Function(kType), scalar_(scalar) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float scalar_ = 0.0f;
};

class Le : public Function {
 public:
  static constexpr char kType[] = "LeFunction";

  explicit Le() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class LeScalar : public Function {
 public:
  static constexpr char kType[] = "LeScalarFunction";

  explicit LeScalar(float scalar) : Function(kType), scalar_(scalar) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float scalar_ = 0.0f;
};

class Gt : public Function {
 public:
  static constexpr char kType[] = "GtFunction";

  explicit Gt() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class GtScalar : public Function {
 public:
  static constexpr char kType[] = "GtScalarFunction";

  explicit GtScalar(float scalar) : Function(kType), scalar_(scalar) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float scalar_ = 0.0f;
};

class Ge : public Function {
 public:
  static constexpr char kType[] = "GeFunction";

  explicit Ge() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class GeScalar : public Function {
 public:
  static constexpr char kType[] = "GeScalarFunction";

  explicit GeScalar(float scalar) : Function(kType), scalar_(scalar) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float scalar_ = 0.0f;
};

class And : public Function {
 public:
  static constexpr char kType[] = "AndFunction";

  explicit And() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Or : public Function {
 public:
  static constexpr char kType[] = "OrFunction";

  explicit Or() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Add : public StridedElementwise {
 public:
  static constexpr char kType[] = "AddFunction";

  explicit Add() : StridedElementwise(kType) {}
  bool SupportsStridedGradOutput(const Tensor &input) const override;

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

class AddScalar : public StridedElementwise {
 public:
  static constexpr char kType[] = "AddScalarFunction";

  explicit AddScalar(float scalar)
      : StridedElementwise(kType), scalar_(scalar) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float scalar_ = 0.0f;
};

class Sub : public StridedElementwise {
 public:
  static constexpr char kType[] = "SubFunction";

  explicit Sub() : StridedElementwise(kType) {}
  bool SupportsStridedGradOutput(const Tensor &input) const override;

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

class Mul : public StridedElementwise {
 public:
  static constexpr char kType[] = "MulFunction";

  explicit Mul() : StridedElementwise(kType) {}
  bool SupportsStridedGradOutput(const Tensor &input) const override;

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class MulScalar : public StridedElementwise {
 public:
  static constexpr char kType[] = "MulScalarFunction";

  explicit MulScalar(float scalar)
      : StridedElementwise(kType), scalar_(scalar) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float scalar_ = 0.0f;
};

class Div : public StridedElementwise {
 public:
  static constexpr char kType[] = "DivFunction";

  explicit Div() : StridedElementwise(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

}  // namespace infini_train::autograd
