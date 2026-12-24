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
#include "infini_train/include/stride_feedback.h"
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

    grad_output = grad_output->EnsureContiguous(
        "AccumulateGrad", FallbackReason::kUnadaptedOp,
        "AccumulateGrad requires contiguous grad_output");

    auto is_grad_shared = [&]() {
      const long expected_refs =
          (grad_output.get() == grad_outputs[0].get()) ? 2L : 1L;
      return grad_output.use_count() > expected_refs ||
             (grad_output->GetStorage() &&
              grad_output->GetStorage().use_count() > 1L);
    };
    auto clone_grad_output = [&]() {
      auto cloned = std::make_shared<Tensor>(
          grad_output->Dims(), grad_output->Dtype(), grad_output->GetDevice());
      cloned->CopyFrom(grad_output);
      return cloned;
    };

    const bool overwrite = tensor_->ConsumeGradOverwriteFlag();
    auto pre_hook = tensor_->pre_accumulate_grad_hook();
    if (pre_hook) {
      if (is_grad_shared()) {
        grad_output = clone_grad_output();
      }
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
        CHECK(grad->IsContiguous())
            << "AccumulateGrad: target grad tensor must be contiguous";
        auto kernel =
            Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
        kernel.Call<void>(grad_output, learning_rate_, grad);
      }
    } else {
      auto new_grad = is_grad_shared()
                          ? clone_grad_output()
                          : std::make_shared<Tensor>(*grad_output.get(), 0,
                                                     grad_output->Dims());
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
