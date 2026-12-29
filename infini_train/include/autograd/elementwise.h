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

  Neg() : Function(kType, StrideSupport::kSharedViews) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Reciprocal : public Function {
 public:
  static constexpr char kType[] = "ReciprocalFunction";

  Reciprocal() : Function(kType, StrideSupport::kSharedViews) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Sin : public Function {
 public:
  static constexpr char kType[] = "SinFunction";

  Sin() : Function(kType, StrideSupport::kSharedViews) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Cos : public Function {
 public:
  static constexpr char kType[] = "CosFunction";

  Cos() : Function(kType, StrideSupport::kSharedViews) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Tanh : public Function {
 public:
  static constexpr char kType[] = "TanhFunction";

  Tanh() : Function(kType, StrideSupport::kSharedViews) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Pow : public Function {
 public:
  static constexpr char kType[] = "PowFunction";

  explicit Pow(float exponent, bool scalar_is_base = false)
      : Function(kType, StrideSupport::kSharedViews),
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

class Rsqrt : public Function {
 public:
  static constexpr char kType[] = "RsqrtFunction";

  explicit Rsqrt() : Function(kType, StrideSupport::kSharedViews) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Exp : public Function {
 public:
  static constexpr char kType[] = "ExpFunction";

  explicit Exp() : Function(kType, StrideSupport::kSharedViews) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Log : public Function {
 public:
  static constexpr char kType[] = "LogFunction";

  explicit Log() : Function(kType, StrideSupport::kSharedViews) {}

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

  explicit Equals() : Function(kType, StrideSupport::kSharedViews) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class EqualsScalar : public Function {
 public:
  static constexpr char kType[] = "EqualsScalarFunction";

  explicit EqualsScalar(float scalar)
      : Function(kType, StrideSupport::kSharedViews), scalar_(scalar) {}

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

  explicit Lt() : Function(kType, StrideSupport::kSharedViews) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class LtScalar : public Function {
 public:
  static constexpr char kType[] = "LtScalarFunction";

  explicit LtScalar(float scalar)
      : Function(kType, StrideSupport::kSharedViews), scalar_(scalar) {}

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

  explicit Le() : Function(kType, StrideSupport::kSharedViews) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class LeScalar : public Function {
 public:
  static constexpr char kType[] = "LeScalarFunction";

  explicit LeScalar(float scalar)
      : Function(kType, StrideSupport::kSharedViews), scalar_(scalar) {}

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

  explicit Gt() : Function(kType, StrideSupport::kSharedViews) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class GtScalar : public Function {
 public:
  static constexpr char kType[] = "GtScalarFunction";

  explicit GtScalar(float scalar)
      : Function(kType, StrideSupport::kSharedViews), scalar_(scalar) {}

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

  explicit Ge() : Function(kType, StrideSupport::kSharedViews) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class GeScalar : public Function {
 public:
  static constexpr char kType[] = "GeScalarFunction";

  explicit GeScalar(float scalar)
      : Function(kType, StrideSupport::kSharedViews), scalar_(scalar) {}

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

  explicit And() : Function(kType, StrideSupport::kSharedViews) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Or : public Function {
 public:
  static constexpr char kType[] = "OrFunction";

  explicit Or() : Function(kType, StrideSupport::kSharedViews) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Add : public Function {
 public:
  static constexpr char kType[] = "AddFunction";

  explicit Add()
      : Function(kType, StrideSupport::kSharedViews, AutocastGrad::kFloat32) {}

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

class AddScalar : public Function {
 public:
  static constexpr char kType[] = "AddScalarFunction";

  explicit AddScalar(float scalar)
      : Function(kType, StrideSupport::kSharedViews), scalar_(scalar) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float scalar_ = 0.0f;
};

class Sub : public Function {
 public:
  static constexpr char kType[] = "SubFunction";

  explicit Sub() : Function(kType, StrideSupport::kSharedViews) {}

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

class Mul : public Function {
 public:
  static constexpr char kType[] = "MulFunction";

  explicit Mul() : Function(kType, StrideSupport::kAlways) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  std::weak_ptr<Tensor> saved_a_;
  std::weak_ptr<Tensor> saved_b_;
  uint64_t version_a_ = 0;
  uint64_t version_b_ = 0;
};

class MulScalar : public Function {
 public:
  static constexpr char kType[] = "MulScalarFunction";

  explicit MulScalar(float scalar)
      : Function(kType, StrideSupport::kSharedViews, AutocastGrad::kFloat32),
        scalar_(scalar) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const float scalar_ = 0.0f;
};

class Div : public Function {
 public:
  static constexpr char kType[] = "DivFunction";

  explicit Div() : Function(kType, StrideSupport::kSharedViews) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

}  // namespace infini_train::autograd
