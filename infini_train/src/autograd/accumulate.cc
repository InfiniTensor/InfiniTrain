#include "infini_train/include/autograd/accumulate.h"

#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/autograd/function_hook.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/tensor_view_options.h"

namespace infini_train::autograd {
AccumulateGrad::AccumulateGrad(std::shared_ptr<Tensor> tensor,
                               float learning_rate)
    : tensor_(tensor), learning_rate_(learning_rate) {}

std::vector<std::shared_ptr<Tensor>> AccumulateGrad::Forward(
    const std::vector<std::shared_ptr<Tensor>> &) {
  LOG(FATAL) << "AccumulateGrad::Forward shall not be called directly!";
  return {};
}

std::vector<std::shared_ptr<Tensor>> AccumulateGrad::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  Accumulate(grad_outputs.front(), false);
  return {};
}

void AccumulateGrad::Accumulate(std::shared_ptr<Tensor> grad_output,
                                bool can_transfer) {
  auto device = tensor_->GetDevice();
  core::DeviceGuard guard(device);

  if (grad_output) {
    const bool overwrite = tensor_->ConsumeGradOverwriteFlag();
    auto pre_hook = tensor_->pre_accumulate_grad_hook();
    if (pre_hook) {
      if (pre_hook->TryBypassAccumulate(tensor_, grad_output, overwrite,
                                        learning_rate_)) {
        tensor_->ResetAccumulator();
        return;
      }
      (*pre_hook)(grad_output);
    }

    const bool cast = grad_output->Dtype() != tensor_->Dtype();
    if (cast) {
      grad_output = std::make_shared<Tensor>(grad_output->To(tensor_->Dtype()));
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
        // Inverse views can read from a shifted slice of the grad buffer.
        // Preserve the destination address and snapshot the source first.
        if (grad->MayOverlap(*grad_output)) {
          grad_output = grad_output->ContiguousCopy();
        }
        const auto &kernel =
            Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
        kernel.Call<void>(grad_output, learning_rate_, grad);
      }
    } else {
      const bool reuse =
          can_transfer && !pre_hook && !tensor_->post_accumulate_grad_hook() &&
          grad_output.use_count() == 1 && grad_output->CanReuseAsCudaGradient();
      if (view_options::TraceFirstGrad()) {
        const long local_refs = can_transfer || cast ? 1 : 2;
        LOG(INFO) << (reuse ? "FirstGradReuse" : "FirstGradCopy")
                  << " bytes=" << grad_output->SizeInBytes()
                  << " contiguous=" << grad_output->IsContiguous()
                  << " tensor_refs=" << grad_output.use_count()
                  << " local_refs=" << local_refs
                  << " storage_refs=" << grad_output->buffer_.use_count();
      }
      tensor_->set_grad(reuse ? grad_output->Detach()
                              : grad_output->ContiguousCopy());
    }
    auto post_hook = tensor_->post_accumulate_grad_hook();
    if (post_hook != nullptr) {
      (*post_hook)(tensor_->grad());
    }
    tensor_->ResetAccumulator();
  }
}
}  // namespace infini_train::autograd
