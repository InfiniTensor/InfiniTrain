#include "infini_train/include/autograd/accumulate.h"

#include <cstdlib>
#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/autograd/function_hook.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
AccumulateGrad::AccumulateGrad(std::shared_ptr<Tensor> tensor,
                               float learning_rate)
    : tensor_(tensor), learning_rate_(learning_rate) {}

std::shared_ptr<Tensor> AccumulateGrad::TryAcquireGradBuffer(
    const Tensor &source, const std::vector<int64_t> &shape) {
  auto grad = tensor_->grad();
  if (!grad || !IsExecutingBackward() || grad.use_count() != 2 ||
      !grad->OwnsStorage() || grad->MutationCounter().use_count() != 1 ||
      !grad->IsContiguous() || grad->requires_grad() || grad->Dims() != shape ||
      grad->StorageOffset() != 0 || !tensor_->is_leaf() ||
      !tensor_->IsContiguous() || !tensor_->OwnsStorage() ||
      tensor_->Dims() != shape || tensor_->Dtype() != DataType::kFLOAT32 ||
      grad->Dtype() != DataType::kFLOAT32 || !source.GetDevice().IsCUDA() ||
      grad->GetDevice() != source.GetDevice() ||
      tensor_->GetDevice() != source.GetDevice() || learning_rate_ != 1.0f ||
      !HasSingleConsumer() || HasBackwardHooks() ||
      tensor_->pre_accumulate_grad_hook() ||
      tensor_->post_accumulate_grad_hook() ||
      nn::parallel::global::GetWorldSize() != 1 || tensor_->sequence_parallel())
    return nullptr;
  static const bool disabled =
      std::getenv("INFINITRAIN_DISABLE_DIRECT_GRAD") != nullptr;
  if (disabled) return nullptr;
  if (tensor_->ConsumeGradOverwriteFlag()) {
    tensor_->MarkGradOverwriteOnNextAccum();
    return nullptr;
  }
  grad->MarkModified();
  tensor_->ResetAccumulator();
  return grad;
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
      CHECK(IsFloatingPointDType(grad_output->Dtype()) &&
            IsFloatingPointDType(tensor_->Dtype()));
      grad_output =
          std::make_shared<Tensor>(grad_output->ToData(tensor_->Dtype()));
    }

    const bool overwrite = tensor_->ConsumeGradOverwriteFlag();
    auto pre_hook = tensor_->pre_accumulate_grad_hook();
    if (pre_hook) {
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
        auto kernel =
            Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
        auto writable = grad->Contiguous();
        writable->MarkModified();
        kernel.Call<void>(grad_output, learning_rate_, writable);
        if (writable.get() != grad.get()) grad->CopyFrom(writable);
      }
    } else {
      // Keep separate storage if a view or another edge still owns this
      // gradient.
      if (!grad_output->OwnsStorage() || grad_output.use_count() > 2) {
        auto owned = std::make_shared<Tensor>(grad_output->Dims(),
                                              grad_output->Dtype(), device);
        owned->CopyFrom(grad_output);
        tensor_->set_grad(owned);
      } else {
        tensor_->set_grad(grad_output->Detach());
      }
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
