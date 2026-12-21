#include "infini_train/include/autograd/accumulate.h"

#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/autograd/function_hook.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/autograd/gradient_accumulation.h"

namespace infini_train::autograd {
AccumulateGrad::AccumulateGrad(std::shared_ptr<Tensor> tensor,
                               float learning_rate)
    : tensor_(tensor), learning_rate_(learning_rate) {}

float AccumulateGrad::learning_rate() const { return learning_rate_; }

std::vector<std::shared_ptr<Tensor>> AccumulateGrad::Forward(
    const std::vector<std::shared_ptr<Tensor>> &) {
  LOG(FATAL) << "AccumulateGrad::Forward shall not be called directly!";
  return {};
}

std::vector<std::shared_ptr<Tensor>> AccumulateGrad::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto tensor = tensor_.lock();
  if (!tensor) return {};
  CHECK_EQ(grad_outputs.size(), 1);
  auto grad_output = grad_outputs[0];

  auto device = tensor->GetDevice();
  core::DeviceGuard guard(device);

  if (grad_output) {
    if (grad_output->Dtype() != tensor->Dtype()) {
      // GEMM can return FP32 accumulation for BF16 operands. Leaf gradients
      // follow the parameter dtype, including its optimizer state.
      grad_output = std::make_shared<Tensor>(grad_output->To(tensor->Dtype()));
    }

    const bool overwrite = tensor->ConsumeGradOverwriteFlag();
    auto pre_hook = tensor->pre_accumulate_grad_hook();
    if (pre_hook) {
      if (pre_hook->TryBypassAccumulate(tensor, grad_output, overwrite,
                                        learning_rate_)) {
        if (active_backward_count_ <= 1) tensor->ResetAccumulator(this);
        return {};
      }
      (*pre_hook)(grad_output);
    }

    auto grad = tensor->grad();
    if (grad) {
      if (overwrite) {
        // Reducer::PrepareForBackward requires a stable gradient address.
        grad->CopyFrom(grad_output);
      } else if (!leaf_grad_accumulated_ || grad.get() != grad_output.get() ||
                 learning_rate_ != 1.f) {
        // An explicit backward(leaf.grad) still needs to add the gradient.
        const auto &kernel =
            Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
        AccumulateInto(kernel, grad_output, learning_rate_, grad);
      }
    } else if (grad_output.use_count() ==
                   (grad_output.get() == grad_outputs[0].get() ? 2 : 1) &&
               grad_output->buffer_.use_count() == 1 &&
               grad_output->IsContiguous() &&
               grad_output->StorageOffset() == 0 &&
               grad_output->SizeInBytes() == grad_output->buffer_->Size()) {
      // The slot and this local reference are the only owners. Reuse a
      // freshly computed dense gradient without retaining a larger backing
      // tensor.
      tensor->set_grad(grad_output);
    } else {
      // The caller may keep or mutate grad_output, and expanded gradients may
      // overlap internally. Keep leaf gradients independently writable.
      auto new_grad = std::make_shared<Tensor>(grad_output->Dims(),
                                               grad_output->Dtype(), device);
      new_grad->CopyFrom(*grad_output);
      tensor->set_grad(new_grad);
    }
    auto post_hook = tensor->post_accumulate_grad_hook();
    if (post_hook != nullptr) {
      (*post_hook)(tensor->grad());
    }
    if (active_backward_count_ <= 1) tensor->ResetAccumulator(this);
  }
  return {};
}
}  // namespace infini_train::autograd
