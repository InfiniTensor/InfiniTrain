#include "infini_train/include/autograd/accumulate.h"

#include <ostream>
#include <stdexcept>

#include "glog/logging.h"

#include "infini_train/include/autograd/function_hook.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/layout_dispatch.h"

namespace infini_train::autograd {
AccumulateGrad::AccumulateGrad(std::shared_ptr<Tensor> tensor,
                               float learning_rate)
    : Function("AccumulateGrad", StrideSupport::kAlways),
      tensor_(tensor),
      learning_rate_(learning_rate) {
  // A leaf can have live graph edges even when no op saves its value.
  if (tensor_->identity_aliases_) alias_binding_ = tensor_->PinBinding();
}

std::vector<std::shared_ptr<Tensor>> AccumulateGrad::Forward(
    const std::vector<std::shared_ptr<Tensor>> &) {
  LOG(FATAL) << "AccumulateGrad::Forward shall not be called directly!";
  return {};
}

std::vector<std::shared_ptr<Tensor>> AccumulateGrad::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  auto grad_output = grad_outputs[0];

  auto device = tensor_->GetDevice();
  core::DeviceGuard guard(device);

  if (grad_output) {
    if (grad_output->Dtype() != tensor_->Dtype()) {
      if (!IsFloatingPointDType(grad_output->Dtype()) ||
          !IsFloatingPointDType(tensor_->Dtype()))
        throw std::invalid_argument("non-floating gradient dtype mismatch");
      grad_output = std::make_shared<Tensor>(grad_output->To(tensor_->Dtype()));
    }

    if (auto grad = tensor_->grad()) tensor_->CheckGradBinding(*grad);
    const bool overwrite = tensor_->ConsumeGradOverwriteFlag();
    auto pre_hook = tensor_->pre_accumulate_grad_hook();
    if (pre_hook) {
      // Add can forward one read-only seed to multiple leaves. Both hook
      // entry points may write their argument in place.
      if (layout_options_.shared_views)
        grad_output = grad_output->CopyLogical(true);
      if (pre_hook->TryBypassAccumulate(tensor_, grad_output, overwrite,
                                        learning_rate_)) {
        tensor_->ResetAccumulator();
        return {};
      }
      (*pre_hook)(grad_output);
    }

    auto grad = tensor_->grad();
    if (grad) {
      if (overwrite) {
        // If the tensor is marked to overrite its current grad on next grad
        // update See notes in
        // `infini_train::nn::parallel::Reducer::PrepareForBackward()`
        // NOTE(zbl): must copy, cannot change grad buffer address
        grad->CopyFrom(grad_output);
      } else {
        AccumulateGradient(grad_output, learning_rate_, grad);
      }
    } else if (layout_options_.shared_views || !grad_output->IsContiguous()) {
      // Inverse transposes can refer to a caller-owned seed. Give the
      // original leaf an independent dense gradient in logical order.
      tensor_->set_grad(grad_output->CopyLogical(true));
    } else {
      auto new_grad =
          std::make_shared<Tensor>(*grad_output.get(), 0, grad_output->Dims());
      tensor_->set_grad(new_grad);
    }
    auto post_hook = tensor_->post_accumulate_grad_hook();
    if (post_hook != nullptr) {
      (*post_hook)(tensor_->grad());
    }
    tensor_->ResetAccumulator();
  }
  return {};
}
}  // namespace infini_train::autograd
