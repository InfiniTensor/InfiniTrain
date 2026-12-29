#include <stdint.h>

#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/layout_dispatch.h"

namespace infini_train {
namespace {
void CheckCast(LayoutPlan &plan, const Tensor &input, DataType dtype) {
  const auto device = input.GetDevice();
  if (device.IsPrivateUse1() || !kDataTypeToSize.contains(dtype))
    plan.Reject("unsupported_dtype");
  if (device.IsCUDA() && input.NumElements() > UINT32_MAX - 255)
    plan.Reject("kernel_size_limit");
  if (device.IsCUDA() && !input.IsContiguous() &&
      input.Dims().size() > kMaxCudaLayoutRank)
    plan.Reject("unsupported_layout");
  if (!input.NumElements()) plan.Empty();
}

void RunCast(const LayoutPlan &plan, const Tensor &input, Tensor &output) {
  Dispatcher::Instance()
      .GetKernel({input.GetDevice().type(), plan.Kernel()})
      .Call<void, const Tensor &, Tensor &>(input, output);
}

// Value conversion is also used by To and autocast. Only CastFunction
// connects the conversion to its original input in the autograd graph.
std::shared_ptr<Tensor> CastValue(const Tensor &input, DataType dtype,
                                  bool backward) {
  LayoutPlan plan("Cast", backward);
  plan.PlanLayout({{input, LayoutRole::kRead}}, "Cast", "CastStrided", true);
  CheckCast(plan, input, dtype);
  const auto device = input.GetDevice();
  core::DeviceGuard guard(device);
  std::shared_ptr<Tensor> output;
  if (!input.NumElements() || (plan.Direct() && !input.IsContiguous())) {
    output = std::make_shared<Tensor>(input.Dims(), dtype, device);
    if (input.NumElements()) RunCast(plan, input, *output);
  } else {
    auto src = plan.PrepareRead(input.Detach(), 0);
    output = Dispatcher::Instance()
                 .GetKernel({device.type(), plan.Kernel()})
                 .Call<std::shared_ptr<Tensor>>(src, dtype);
  }
  plan.Output(*output);
  return output;
}

class CastFunction final : public autograd::Function {
 public:
  CastFunction(DataType from, DataType to)
      : Function("Cast", StrideSupport::kAlways), from_(from), to_(to) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override {
    auto output = CastValue(*inputs.front(), to_, false);
    if (!IsFloatingPointDType(from_) || !IsFloatingPointDType(to_))
      ctx_.MarkNonDifferentiable({output});
    return {output};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    // An autocast producer can accumulate FP32 contributions even though
    // its activation was BF16. Avoid narrowing and immediately widening
    // this branch before it meets the others. Leaves retain their dtype.
    const auto dtype = InputGradientDtype(0);
    // Copy mode may accumulate in place on the first contribution.
    if (layout_options_.shared_views && dtype != from_ &&
        dtype == grad_outputs.front()->Dtype())
      return {grad_outputs.front()};
    return {CastValue(*grad_outputs.front(), dtype, true)};
  }

 private:
  DataType from_;
  DataType to_;
};
}  // namespace

std::shared_ptr<Tensor> Tensor::Cast(DataType dtype) {
  auto self = shared_from_this();
  (void)GetDevice();
  if (dtype == dtype_) return self;
  return std::make_shared<CastFunction>(dtype_, dtype)->Apply({self}).front();
}

void Tensor::CastFrom(const Tensor &src) {
  LayoutPlan plan("CastFrom");
  // Storage aliases always have the same scalar representation. Reuse
  // CopyFrom's identity and snapshot rules before allowing a kernel write.
  if (SharesStorageWith(src)) {
    CopyData(src, false, plan);
    return;
  }
  plan.PlanLayout({{src, LayoutRole::kRead}, {*this, LayoutRole::kWrite}},
                  "CastOut", "CastStrided", true);
  if (src.Dims() != dims_) plan.Reject("shape_mismatch");
  CheckCast(plan, src, dtype_);
  if (!num_elements_) return;
  const auto device = GetDevice();
  if (device.IsCUDA() && !IsContiguous() && dims_.size() > kMaxCudaLayoutRank)
    plan.Reject("unsupported_layout");
  core::DeviceGuard guard(device);
  if (plan.Direct()) {
    RunCast(plan, src, *this);
    return;
  }
  auto input = plan.PrepareRead(src.Detach(), 0);
  if (IsContiguous()) {
    RunCast(plan, *input, *this);
  } else {
    Tensor temporary(dims_, dtype_, device);
    RunCast(plan, *input, temporary);
    plan.WriteBack(*this, temporary, 1);
  }
}

Tensor Tensor::Convert(Device device, DataType dtype) {
  Tensor result;
  const bool alias = device == GetDevice() && dtype == dtype_;
  if (alias) {
    result = std::move(*Detach());
  } else if (dtype == dtype_) {
    result = Tensor(dims_, dtype, device);
    LayoutPlan plan("ToDevice");
    result.CopyData(*this, true, plan);
  } else {
    result = *CastValue(*this, dtype, false);
  }
  // An identity conversion keeps the storage but drops the graph edge.
  // Preserve its write restriction even if To ran under a NoGradGuard.
  result.copied_leaf_ = copied_leaf_ || (alias && HasActiveGradBinding());
  if (alias && requires_grad_ && !result.copied_leaf_) {
    // Both leaf handles can still be initialized. Whichever enters a graph
    // first must also protect the other until its graph is released.
    if (!identity_aliases_) identity_aliases_ = std::make_shared<AliasGroup>();
    result.identity_aliases_ = identity_aliases_;
  }
  // Preserve existing grad data when moving a value, but a conversion
  // involving an integer or a logical type cannot introduce a new leaf.
  result.requires_grad_ =
      requires_grad_ && (dtype == dtype_ || (IsFloatingPointDType(dtype_) &&
                                             IsFloatingPointDType(dtype)));
  result.sequence_parallel_ = sequence_parallel_;
  result.is_expert_parallel_ = is_expert_parallel_;
  if (grad_)
    result.grad_ = std::make_shared<Tensor>(grad_->Convert(device, dtype));
  return result;
}

Tensor Tensor::To(Device device) { return Convert(device, dtype_); }
Tensor Tensor::To(DataType dtype) { return Convert(GetDevice(), dtype); }

}  // namespace infini_train
