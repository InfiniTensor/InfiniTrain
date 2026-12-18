#pragma once

#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {
class Neg : public Function {
 public:
  static constexpr char kType[] = "NegFunction";

  Neg() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

  bool AllowsNonContiguousInputs() const override { return true; }
};

class Reciprocal : public Function {
 public:
  static constexpr char kType[] = "ReciprocalFunction";

  Reciprocal() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

  bool AllowsNonContiguousInputs() const override { return true; }
};

class Sin : public Function {
 public:
  static constexpr char kType[] = "SinFunction";

  Sin() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

  bool AllowsNonContiguousInputs() const override { return true; }
};

class Cos : public Function {
 public:
  static constexpr char kType[] = "CosFunction";

  Cos() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

  bool AllowsNonContiguousInputs() const override { return true; }
};

class Tanh : public Function {
 public:
  static constexpr char kType[] = "TanhFunction";

  Tanh() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

  bool AllowsNonContiguousInputs() const override { return true; }
};

class Pow : public Function {
 public:
  static constexpr char kType[] = "PowFunction";

  explicit Pow(float exponent, bool scalar_is_base = false)
      : Function(kType), exponent_(exponent), scalar_is_base_(scalar_is_base) {}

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

  bool AllowsNonContiguousInputs() const override { return true; }
};

class Rsqrt : public Function {
 public:
  static constexpr char kType[] = "RsqrtFunction";

  explicit Rsqrt() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

  bool AllowsNonContiguousInputs() const override { return true; }
};

class Exp : public Function {
 public:
  static constexpr char kType[] = "ExpFunction";

  explicit Exp() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

  bool AllowsNonContiguousInputs() const override { return true; }
};

class Log : public Function {
 public:
  static constexpr char kType[] = "LogFunction";

  explicit Log() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

  bool AllowsNonContiguousInputs() const override { return true; }
};

class Equals : public Function {
 public:
  static constexpr char kType[] = "EqualsFunction";

  explicit Equals() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

  bool AllowsNonContiguousInputs() const override { return true; }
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

  bool AllowsNonContiguousInputs() const override { return true; }
};

class Lt : public Function {
 public:
  static constexpr char kType[] = "LtFunction";

  explicit Lt() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

  bool AllowsNonContiguousInputs() const override { return true; }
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

  bool AllowsNonContiguousInputs() const override { return true; }
};

class Le : public Function {
 public:
  static constexpr char kType[] = "LeFunction";

  explicit Le() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

  bool AllowsNonContiguousInputs() const override { return true; }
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

  bool AllowsNonContiguousInputs() const override { return true; }
};

class Gt : public Function {
 public:
  static constexpr char kType[] = "GtFunction";

  explicit Gt() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

  bool AllowsNonContiguousInputs() const override { return true; }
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

  bool AllowsNonContiguousInputs() const override { return true; }
};

class Ge : public Function {
 public:
  static constexpr char kType[] = "GeFunction";

  explicit Ge() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

  bool AllowsNonContiguousInputs() const override { return true; }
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

  bool AllowsNonContiguousInputs() const override { return true; }
};

class And : public Function {
 public:
  static constexpr char kType[] = "AndFunction";

  explicit And() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

  bool AllowsNonContiguousInputs() const override { return true; }
};

class Or : public Function {
 public:
  static constexpr char kType[] = "OrFunction";

  explicit Or() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

  bool AllowsNonContiguousInputs() const override { return true; }
};

class Add : public Function {
 public:
  static constexpr char kType[] = "AddFunction";

  explicit Add() : Function(kType) {}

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

  bool AllowsNonContiguousInputs() const override { return true; }
};

class AddScalar : public Function {
 public:
  static constexpr char kType[] = "AddScalarFunction";

  explicit AddScalar(float scalar) : Function(kType), scalar_(scalar) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float scalar_ = 0.0f;

  bool AllowsNonContiguousInputs() const override { return true; }
};

class Sub : public Function {
 public:
  static constexpr char kType[] = "SubFunction";

  explicit Sub() : Function(kType) {}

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

  bool AllowsNonContiguousInputs() const override { return true; }
};

class Mul : public Function {
 public:
  static constexpr char kType[] = "MulFunction";

  explicit Mul() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

  bool AllowsNonContiguousInputs() const override { return true; }
};

class MulScalar : public Function {
 public:
  static constexpr char kType[] = "MulScalarFunction";

  explicit MulScalar(float scalar) : Function(kType), scalar_(scalar) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float scalar_ = 0.0f;

  bool AllowsNonContiguousInputs() const override { return true; }
};

class Div : public Function {
 public:
  static constexpr char kType[] = "DivFunction";

  explicit Div() : Function(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

  bool AllowsNonContiguousInputs() const override { return true; }
};

}  // namespace infini_train::autograd
