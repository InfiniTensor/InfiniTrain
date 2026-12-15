#include "infini_train/include/autograd/accumulate.h"

#include <ostream>
#include <string>
#include <unordered_map>

#include "glog/logging.h"

#include "infini_train/include/autograd/function_hook.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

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
  auto grad_output = grad_outputs[0];

  auto device = tensor_->GetDevice();
  core::DeviceGuard guard(device);

  if (grad_output) {
    if (grad_output->Dtype() != tensor_->Dtype()) {
      LOG(WARNING) << "AccumulateGrad: grad dtype ("
                   << kDataTypeToDesc.at(grad_output->Dtype())
                   << ") does not match parameter dtype ("
                   << kDataTypeToDesc.at(tensor_->Dtype())
                   << "). This indicates a dtype mismatch in the autograd "
                      "graph (e.g. autocast "
                      "running before autograd). The grad is not cast and will "
                      "be used as-is.";
    }

    const bool overwrite = tensor_->ConsumeGradOverwriteFlag();
    auto pre_hook = tensor_->pre_accumulate_grad_hook();
    if (pre_hook) {
      if (pre_hook->TryBypassAccumulate(tensor_, grad_output, overwrite,
                                        learning_rate_)) {
        tensor_->ResetAccumulator();
        return {};
      }
      grad_output = FeedbackManager::Instance().EnsureContiguous(
          grad_output, "AccumulateGradPreHook", "grad_output",
          FallbackReason::kKernelNotStrideAware,
          "AccumulateGrad pre-hook requires contiguous grad_output");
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
        grad_output = FeedbackManager::Instance().EnsureContiguous(
            grad_output, "AccumulateGrad", "grad_output",
            FallbackReason::kKernelNotStrideAware,
            "AccumulateGrad kernel requires contiguous grad_output");
        if (!grad->IsContiguous()) {
          grad = FeedbackManager::Instance().EnsureContiguous(
              grad, "AccumulateGrad", "grad",
              FallbackReason::kKernelNotStrideAware,
              "AccumulateGrad kernel requires contiguous target grad");
          tensor_->set_grad(grad);
        }
        auto kernel =
            Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
        kernel.Call<void>(grad_output, learning_rate_, grad);
      }
    } else {
      grad_output = FeedbackManager::Instance().EnsureContiguous(
          grad_output, "AccumulateGrad", "grad_output",
          FallbackReason::kKernelNotStrideAware,
          "Leaf gradient buffer materialized to contiguous storage");
      std::shared_ptr<Tensor> new_grad;
      if (grad_output->Storage().use_count() > 1) {
        // Copy-on-Write: avoid aliasing a leaf parameter's grad buffer with
        // another live tensor sharing the same storage.
        new_grad = std::make_shared<Tensor>(
            grad_output->Dims(), grad_output->Dtype(), grad_output->GetDevice());
        new_grad->CopyFrom(*grad_output);
      } else {
        new_grad = std::make_shared<Tensor>(*grad_output.get(), 0,
                                            grad_output->Dims());
      }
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
