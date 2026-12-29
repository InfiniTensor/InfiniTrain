#include "infini_train/include/autograd/elementwise.h"

#include <stddef.h>

#include <optional>
#include <ostream>
#include <stdexcept>
#include <typeinfo>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/elementwise_layout.h"
#include "infini_train/src/layout_dispatch.h"

namespace infini_train::autograd {
namespace {
using TensorPtr = std::shared_ptr<Tensor>;
using Shape = std::vector<int64_t>;
using Gradients = std::pair<TensorPtr, TensorPtr>;

// Apply sets one needs_input_grad entry per input when it will consume
// output metadata (including checkpoint recomputation).
std::vector<TensorPtr> ComparisonResult(FunctionCtx &ctx, TensorPtr result) {
  std::vector<TensorPtr> outputs;
  outputs.push_back(std::move(result));
  if (!ctx.needs_input_grad().empty()) ctx.MarkNonDifferentiable(outputs);
  return outputs;
}

void CheckOperand(LayoutPlan &plan, const Tensor &t, bool allow_int64 = false) {
  const bool valid_dtype = IsFloatingPointDType(t.Dtype()) ||
                           (allow_int64 && t.Dtype() == DataType::kINT64);
  if (!valid_dtype) plan.Reject("unsupported_dtype");
  const auto device = t.GetDevice();
  // Original pointwise kernels accept nonempty, dense operands.
  if (!SupportsSharedViews(device)) {
    if (!t.IsContiguous()) plan.Reject("unsupported_layout");
    if (!t.NumElements()) plan.Reject("empty_legacy_kernel");
  }
  if (device.IsCUDA() &&
      (t.Dims().size() > kMaxCudaLayoutRank || t.NumElements() > INT32_MAX))
    plan.Reject("kernel_size_limit");
}

TensorPtr PromoteTo(const TensorPtr &t, DataType target) {
  if (!t || t->Dtype() == target) return t;
  return std::make_shared<Tensor>(t->To(target));
}

// Plan reads at the autograd boundary. The same registered kernel handles
// compact and strided inputs. Legacy mode packs only the actual reads.
template <bool kAllowInt64 = false, class... Args>
TensorPtr RunPointwise(const char *op, const char *key, bool backward,
                       const TensorPtr &first, const TensorPtr &second,
                       Args... args) {
  const KernelFunction *resolved = nullptr;
  const auto call = [&](const TensorPtr &x, const TensorPtr &y) {
#ifdef PROFILE_MODE
    // GetKernel sets the current profiling context immediately before Call.
    resolved = nullptr;
#endif
    const auto &kernel =
        resolved
            ? *resolved
            : Dispatcher::Instance().GetKernel({x->GetDevice().type(), key});
    if (y)
      return kernel
          .Call<TensorPtr, const TensorPtr &, const TensorPtr &, Args...>(
              x, y, args...);
    return kernel.Call<TensorPtr, const TensorPtr &, Args...>(x, args...);
  };
  if (!CurrentLayoutOptions().shared_views) return call(first, second);
  LayoutPlan plan(op, backward);
  const bool same = !second || first->Dims() == second->Dims();
  // No equivalent old implementation exists for empty or two-way
  // broadcasts. Report the general branch even for two dense inputs.
  const bool empty =
      !first->NumElements() || (second && !second->NumElements());
  const char *reason = empty ? "empty" : same ? nullptr : "broadcast";
  if (second) {
    resolved = plan.PlanLayout(
        {{*first, LayoutRole::kRead}, {*second, LayoutRole::kRead}}, key, key,
        !reason, reason);
    // Equal shape and dtype do not guarantee equal strides.
    if (!same || first->Dtype() != second->Dtype() || !second->IsContiguous())
      CheckOperand(plan, *second, kAllowInt64);
    if (first->Dtype() != second->Dtype() &&
        (!IsFloatingPointDType(first->Dtype()) ||
         !IsFloatingPointDType(second->Dtype())))
      plan.Reject("unsupported_dtype");
    if (backward && !same) plan.Reject("gradient_shape_mismatch");
  } else {
    resolved = plan.PlanLayout({{*first, LayoutRole::kRead}}, key, key, !reason,
                               reason);
  }
  CheckOperand(plan, *first, kAllowInt64);
  if (!same) {
    Shape shape;
    try {
      shape = BroadcastShape(first->Dims(), second->Dims());
    } catch (const std::invalid_argument &) {
      plan.Reject("incompatible_shape");
    }
    // The original kernels only broadcast the right-hand input.
    if (!SupportsSharedViews(first->GetDevice()) && shape != first->Dims())
      plan.Reject("unsupported_broadcast");
    if (!empty && first->GetDevice().IsCUDA()) {
      int64_t count = 1;
      for (auto dim : shape) {
        if (count > INT32_MAX / dim) plan.Reject("kernel_size_limit");
        count *= dim;
      }
    }
  }
  // CUDA forward kernels lease dense inputs themselves. For direct,
  // same-dtype calls there is nothing to pack or promote at this boundary.
  if (!backward && plan.Direct() && first->GetDevice().IsCUDA() &&
      first->IsContiguous() &&
      (!second ||
       (second->IsContiguous() && first->Dtype() == second->Dtype()))) {
    auto out = call(first, second);
    plan.Output(*out);
    return out;
  }
  auto x = plan.PrepareRead(first, 0);
  auto y = second ? plan.PrepareRead(second, 1) : nullptr;
  if (y && x->Dtype() != y->Dtype()) {
    const auto promoted = PromoteDataTypes(x->Dtype(), y->Dtype());
    x = PromoteTo(x, promoted);
    y = PromoteTo(y, promoted);
  }
  LayoutRead left(*x);
  std::optional<LayoutRead> right;
  if (y) right.emplace(*y);
  auto out = call(x, y);
  plan.Output(*out);
  return out;
}

std::vector<TensorPtr> RunBinaryBackward(
    const char *op, const char *key, const TensorPtr &seed, const Shape &a_dims,
    const Shape &b_dims, const TensorPtr &a = nullptr,
    const TensorPtr &b = nullptr, const char *left_only_kernel = nullptr) {
  const auto call = [&](const TensorPtr &dy, const TensorPtr &x,
                        const TensorPtr &y) {
    const auto &kernel =
        Dispatcher::Instance().GetKernel({dy->GetDevice().type(), key});
    if (x)
      return kernel.Call<Gradients, const TensorPtr &, const TensorPtr &,
                         const TensorPtr &>(dy, x, y);
    return kernel
        .Call<Gradients, const TensorPtr &, const Shape &, const Shape &>(
            dy, a_dims, b_dims);
  };
  if (!CurrentLayoutOptions().shared_views) {
    auto [da, db] = call(seed, a, b);
    return {da, db};
  }
  if (left_only_kernel) key = left_only_kernel;
  LayoutPlan plan(op, true);
  const bool same = a_dims == b_dims;
  const char *reason = !seed->NumElements() ? "empty"
                       : same               ? nullptr
                                            : "broadcast";
  if (a) {
    plan.PlanLayout({{*a, LayoutRole::kRead},
                     {*b, LayoutRole::kRead},
                     {*seed, LayoutRole::kRead}},
                    key, key, !reason, reason);
    CheckOperand(plan, *a);
    CheckOperand(plan, *b);
  } else {
    plan.PlanLayout({{*seed, LayoutRole::kRead}}, key, key, !reason, reason);
  }
  CheckOperand(plan, *seed);
  if (same ? seed->Dims() != a_dims
           : seed->Dims() != BroadcastShape(a_dims, b_dims))
    plan.Reject("gradient_shape_mismatch");
  auto x = a && !left_only_kernel ? plan.PrepareRead(a, 0) : nullptr;
  auto y = b ? plan.PrepareRead(b, 1) : nullptr;
  auto dy = plan.PrepareRead(seed, a ? 2 : 0);
  if (left_only_kernel) {
    LayoutRead right(*y);
    LayoutRead upstream(*dy);
    const auto &kernel =
        Dispatcher::Instance().GetKernel({dy->GetDevice().type(), key});
    auto da =
        kernel.Call<TensorPtr, const TensorPtr &, const TensorPtr &>(dy, y);
    plan.Output(*da);
    return {da, nullptr};
  }
  if (x) {
    const auto promoted =
        PromoteDataTypes(PromoteDataTypes(x->Dtype(), y->Dtype()), dy->Dtype());
    x = PromoteTo(x, promoted);
    y = PromoteTo(y, promoted);
    dy = PromoteTo(dy, promoted);
  }
  Gradients grads;
  {
    std::optional<LayoutRead> left, right;
    if (x) {
      left.emplace(*x);
      right.emplace(*y);
    }
    LayoutRead upstream(*dy);
    grads = call(dy, x, y);
  }
  auto &[da, db] = grads;
  // ExecuteBackward converts each contribution once, to the destination
  // edge's accumulation dtype (which can be wider under autocast).
  // Equal-shape Add may pass its read-only seed down both edges.
  if (da.get() != dy.get()) plan.Output(*da);
  if (db.get() != dy.get()) plan.Output(*db);
  return {da, db};
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> Sigmoid::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  return {RunPointwise("Sigmoid", "SigmoidForward", false, input, nullptr)};
}

void Sigmoid::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &output = output_tensors[0];
  ctx_.SaveForBackward({output});
}

std::vector<std::shared_ptr<Tensor>> Sigmoid::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &output = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  return {
      RunPointwise("Sigmoid", "SigmoidBackward", true, output, grad_output)};
}

std::vector<std::shared_ptr<Tensor>> Neg::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  return {RunPointwise("Neg", "NegForward", false, input, nullptr)};
}

std::vector<std::shared_ptr<Tensor>> Neg::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  return {RunPointwise("Neg", "NegBackward", true, grad_output, nullptr)};
}

std::vector<std::shared_ptr<Tensor>> Reciprocal::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  return {
      RunPointwise("Reciprocal", "ReciprocalForward", false, input, nullptr)};
}

void Reciprocal::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Reciprocal::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  return {RunPointwise("Reciprocal", "ReciprocalBackward", true, grad_output,
                       input)};
}

std::vector<std::shared_ptr<Tensor>> Sin::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  return {RunPointwise("Sin", "SinForward", false, input, nullptr)};
}

void Sin::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Sin::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  return {RunPointwise("Sin", "SinBackward", true, grad_output, input)};
}

std::vector<std::shared_ptr<Tensor>> Cos::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  return {RunPointwise("Cos", "CosForward", false, input, nullptr)};
}

void Cos::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Cos::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  return {RunPointwise("Cos", "CosBackward", true, grad_output, input)};
}

std::vector<std::shared_ptr<Tensor>> Tanh::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  return {RunPointwise("Tanh", "TanhForward", false, input, nullptr)};
}

void Tanh::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &output = output_tensors[0];
  ctx_.SaveForBackward({output});
}

std::vector<std::shared_ptr<Tensor>> Tanh::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &output = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  return {RunPointwise("Tanh", "TanhBackward", true, grad_output, output)};
}

std::vector<std::shared_ptr<Tensor>> Pow::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  return {RunPointwise("Pow", "PowForward", false, input, nullptr, exponent_,
                       scalar_is_base_)};
}

void Pow::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Pow::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  return {RunPointwise("Pow", "PowBackward", true, grad_output, input,
                       exponent_, scalar_is_base_)};
}

std::vector<std::shared_ptr<Tensor>> Rsqrt::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  return {RunPointwise("Rsqrt", "RsqrtForward", false, input, nullptr)};
}

void Rsqrt::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Rsqrt::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  return {RunPointwise("Rsqrt", "RsqrtBackward", true, grad_output, input)};
}

std::vector<std::shared_ptr<Tensor>> Exp::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  return {RunPointwise("Exp", "ExpForward", false, input, nullptr)};
}

void Exp::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &output = output_tensors[0];
  ctx_.SaveForBackward({output});
}

std::vector<std::shared_ptr<Tensor>> Exp::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &output = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  return {RunPointwise("Exp", "ExpBackward", true, grad_output, output)};
}

std::vector<std::shared_ptr<Tensor>> Log::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  return {RunPointwise("Log", "LogForward", false, input, nullptr)};
}

void Log::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  ctx_.SaveForBackward({input});
}

std::vector<std::shared_ptr<Tensor>> Log::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &input = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  return {RunPointwise("Log", "LogBackward", true, grad_output, input)};
}

std::vector<std::shared_ptr<Tensor>> Equals::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input = input_tensors[0];
  const auto &other = input_tensors[1];

  auto result =
      RunPointwise<true>("Equals", "EqualsForward", false, input, other);
  return ComparisonResult(ctx_, std::move(result));
}

std::vector<std::shared_ptr<Tensor>> Equals::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "Equals::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> EqualsScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto result = RunPointwise<true>("EqualsScalar", "EqualsScalarForward", false,
                                   input, nullptr, scalar_);
  return ComparisonResult(ctx_, std::move(result));
}

std::vector<std::shared_ptr<Tensor>> EqualsScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "EqualsScalar::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> Lt::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto result = RunPointwise<true>("Lt", "LtForward", false, a, b);
  return ComparisonResult(ctx_, std::move(result));
}

std::vector<std::shared_ptr<Tensor>> Lt::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "Lt::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> LtScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto result = RunPointwise<true>("LtScalar", "LtScalarForward", false, input,
                                   nullptr, scalar_);
  return ComparisonResult(ctx_, std::move(result));
}

std::vector<std::shared_ptr<Tensor>> LtScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "LtScalar::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> Le::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto result = RunPointwise<true>("Le", "LeForward", false, a, b);
  return ComparisonResult(ctx_, std::move(result));
}

std::vector<std::shared_ptr<Tensor>> Le::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "Le::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> LeScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto result = RunPointwise<true>("LeScalar", "LeScalarForward", false, input,
                                   nullptr, scalar_);
  return ComparisonResult(ctx_, std::move(result));
}

std::vector<std::shared_ptr<Tensor>> LeScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "LeScalar::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> Gt::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto result = RunPointwise<true>("Gt", "GtForward", false, a, b);
  return ComparisonResult(ctx_, std::move(result));
}

std::vector<std::shared_ptr<Tensor>> Gt::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "Gt::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> GtScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto result = RunPointwise<true>("GtScalar", "GtScalarForward", false, input,
                                   nullptr, scalar_);
  return ComparisonResult(ctx_, std::move(result));
}

std::vector<std::shared_ptr<Tensor>> GtScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "GtScalar::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> Ge::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto result = RunPointwise<true>("Ge", "GeForward", false, a, b);
  return ComparisonResult(ctx_, std::move(result));
}

std::vector<std::shared_ptr<Tensor>> Ge::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "Ge::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> GeScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto result = RunPointwise<true>("GeScalar", "GeScalarForward", false, input,
                                   nullptr, scalar_);
  return ComparisonResult(ctx_, std::move(result));
}

std::vector<std::shared_ptr<Tensor>> GeScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "GeScalar::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> Or::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto result = RunPointwise<true>("Or", "OrForward", false, a, b);
  return ComparisonResult(ctx_, std::move(result));
}

std::vector<std::shared_ptr<Tensor>> Or::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "Or::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> And::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  auto result = RunPointwise<true>("And", "AndForward", false, a, b);
  return ComparisonResult(ctx_, std::move(result));
}

std::vector<std::shared_ptr<Tensor>> And::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  LOG(FATAL) << "And::Backward shall not be called anytime";
  return {};
}

std::vector<std::shared_ptr<Tensor>> Add::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  return {RunPointwise("Add", "AddForward", false, a, b)};
}

void Add::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  a_dims_ = input_tensors[0]->Dims();
  b_dims_ = input_tensors[1]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Add::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  return RunBinaryBackward("Add", "AddBackward", grad_outputs[0], a_dims_,
                           b_dims_);
}

std::vector<std::shared_ptr<Tensor>> AddScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto result = RunPointwise<true>("AddScalar", "AddScalarForward", false,
                                   input, nullptr, scalar_);
  if (!IsFloatingPointDType(input->Dtype())) {
    ctx_.MarkNonDifferentiable({result});
  }
  return {result};
}

std::vector<std::shared_ptr<Tensor>> AddScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  return {RunPointwise("AddScalar", "AddScalarBackward", true, grad_output,
                       nullptr)};
}

std::vector<std::shared_ptr<Tensor>> Sub::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  return {RunPointwise("Sub", "SubForward", false, a, b)};
}

void Sub::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  a_dims_ = input_tensors[0]->Dims();
  b_dims_ = input_tensors[1]->Dims();
}

std::vector<std::shared_ptr<Tensor>> Sub::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  return RunBinaryBackward("Sub", "SubBackward", grad_outputs[0], a_dims_,
                           b_dims_);
}

namespace {

std::vector<TensorPtr> RunMul(const TensorPtr &a, const TensorPtr &b,
                              const TensorPtr &dy, bool stale = false) {
  const bool backward = dy != nullptr;
  const auto device = a->GetDevice();
  const bool same_shape = a->Dims() == b->Dims();
  const bool native =
      same_shape && device.IsCPU() && a->Dtype() == DataType::kFLOAT32;
  LayoutPlan plan("Mul", backward);
  const KernelFunction *resolved;
  if (backward) {
    resolved =
        plan.PlanLayout({{*a, LayoutRole::kRead},
                         {*b, LayoutRole::kRead},
                         {*dy, LayoutRole::kRead}},
                        "MulBackward", native ? "StridedMulBackward" : nullptr,
                        /*allow_legacy=*/true);
  } else {
    resolved =
        plan.PlanLayout({{*a, LayoutRole::kRead}, {*b, LayoutRole::kRead}},
                        "MulForward", native ? "StridedMulForward" : nullptr,
                        /*allow_legacy=*/true);
  }
  if (stale) plan.Reject("version_mismatch");
  if ((!a->IsContiguous() || !b->IsContiguous()) &&
      (a->requires_grad() || b->requires_grad()) &&
      (a->HasExternalWriter() || b->HasExternalWriter()))
    plan.Reject("external_writer");
  if (dy && dy->Dims() != a->Dims()) plan.Reject("gradient_shape_mismatch");
  if (device.IsCPU()) {
    if (a->Dtype() != DataType::kFLOAT32 || b->Dtype() != DataType::kFLOAT32 ||
        (dy && dy->Dtype() != DataType::kFLOAT32))
      plan.Reject("unsupported_dtype");
  } else if (device.IsCUDA()) {
    const auto promoted = PromoteDataTypes(a->Dtype(), b->Dtype());
    if (!IsFloatingPointDType(a->Dtype()) ||
        (promoted != DataType::kFLOAT32 && promoted != DataType::kBFLOAT16) ||
        (dy && !IsFloatingPointDType(dy->Dtype())))
      plan.Reject("unsupported_dtype");
    if (a->NumElements() > INT32_MAX ||
        (!same_shape && a->Dims().size() > kMaxCudaLayoutRank))
      plan.Reject("kernel_size_limit");
  } else if (!a->IsContiguous() || !b->IsContiguous() ||
             (dy && !dy->IsContiguous())) {
    plan.Reject("unsupported_layout");
  }
  // The original binary kernels only broadcast the right operand.
  if (!same_shape) {
    if (a->Dims().size() < b->Dims().size()) plan.Reject("incompatible_shape");
    const auto shift = a->Dims().size() - b->Dims().size();
    for (size_t i = 0; i < b->Dims().size(); ++i) {
      if (b->Dims()[i] != 1 && b->Dims()[i] != a->Dims()[i + shift])
        plan.Reject("incompatible_shape");
    }
  }
  if (!a->NumElements()) plan.Reject("empty_legacy_kernel");

  TensorPtr packed_left, packed_right;
  const auto &left = plan.Direct() ? a : (packed_left = plan.PrepareRead(a, 0));
  const auto &right =
      plan.Direct() ? b : (packed_right = plan.PrepareRead(b, 1));
  auto seed = dy ? plan.PrepareRead(dy, 2) : nullptr;
  LayoutRead read_left(*left);
  LayoutRead read_right(*right);
#ifdef PROFILE_MODE
  resolved = &Dispatcher::Instance().GetKernel({device.type(), plan.Kernel()});
#endif
  if (!backward) {
    auto output =
        resolved->Call<TensorPtr, const TensorPtr &, const TensorPtr &>(left,
                                                                        right);
    plan.Output(*output);
    return {output};
  }

  LayoutRead read_seed(*seed);
  auto [da, db] =
      resolved->Call<std::pair<TensorPtr, TensorPtr>, const TensorPtr &,
                     const TensorPtr &, const TensorPtr &>(seed, left, right);
  plan.Output(*da);
  plan.Output(*db);
  // Preserve the compute dtype on intermediate edges. Only the leaf
  // accumulator knows the destination dtype for a parameter gradient.
  return {da, db};
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> Mul::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  if (layout_options_.shared_views)
    return {RunPointwise("Mul", "MulForward", false, input_tensors[0],
                         input_tensors[1])};
  return RunMul(input_tensors[0], input_tensors[1], nullptr);
}

void Mul::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];
  saved_a_ = a;
  saved_b_ = b;
  version_a_ = a->StorageVersion();
  version_b_ = b->StorageVersion();
  ctx_.SaveForBackward(input_tensors);
}

std::vector<std::shared_ptr<Tensor>> Mul::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 2);
  CHECK_EQ(grad_outputs.size(), 1);
  const bool stale = (saved_a_.lock().get() == saved[0].get() &&
                      version_a_ != saved[0]->StorageVersion()) ||
                     (saved_b_.lock().get() == saved[1].get() &&
                      version_b_ != saved[1]->StorageVersion());
  if (layout_options_.shared_views) {
    const auto &needs = ctx_.needs_input_grad();
    const auto &dy = grad_outputs[0];
    // RoPE broadcasts FP32 frequencies. With no right gradient consumer,
    // da = dy * b needs neither the promoted left input nor a reduction.
    const bool left_only =
        needs.size() == 2 && needs[0] && !needs[1] &&
        dy->GetDevice().IsCUDA() && !CurrentLayoutOptions().force_legacy &&
        dy->Dims() == saved[0]->Dims() && dy->Dims() != saved[1]->Dims() &&
        dy->NumElements() && dy->Dtype() == DataType::kFLOAT32 &&
        saved[1]->Dtype() == DataType::kFLOAT32 &&
        (saved[0]->Dtype() == DataType::kBFLOAT16 ||
         saved[0]->Dtype() == DataType::kFLOAT32) &&
        CanSkipInputGradient(1, grad_outputs) && typeid(*this) == typeid(Mul);
    return RunBinaryBackward("Mul", "MulBackward", dy, saved[0]->Dims(),
                             saved[1]->Dims(), saved[0], saved[1],
                             left_only ? "MulForward" : nullptr);
  }
  return RunMul(saved[0], saved[1], grad_outputs[0], stale);
}

std::vector<std::shared_ptr<Tensor>> MulScalar::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  return {RunPointwise("MulScalar", "MulScalarForward", false, input, nullptr,
                       scalar_)};
}

std::vector<std::shared_ptr<Tensor>> MulScalar::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  return {RunPointwise("MulScalar", "MulScalarBackward", true, grad_output,
                       nullptr, scalar_)};
}

std::vector<std::shared_ptr<Tensor>> Div::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &a = input_tensors[0];
  const auto &b = input_tensors[1];

  return {RunPointwise("Div", "DivForward", false, a, b)};
}

void Div::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  ctx_.SaveForBackward(input_tensors);
}

std::vector<std::shared_ptr<Tensor>> Div::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  const auto &a = saved_tensors[0];
  const auto &b = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  return RunBinaryBackward("Div", "DivBackward", grad_outputs[0], a->Dims(),
                           b->Dims(), a, b);
}
}  // namespace infini_train::autograd
