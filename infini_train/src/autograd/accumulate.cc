#include "infini_train/include/autograd/accumulate.h"

#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/autograd/function_hook.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
AccumulateGrad::AccumulateGrad(std::shared_ptr<Tensor> tensor,
                               float learning_rate)
    : tensor_(tensor), learning_rate_(learning_rate) {}

bool AccumulateGrad::CanReuseBuffer(const std::shared_ptr<Tensor> &gradient) {
  return gradient.use_count() == 1 && gradient->buffer_.use_count() == 1 &&
         gradient->IsContiguous();
}

std::vector<std::shared_ptr<Tensor>> AccumulateGrad::Forward(
    const std::vector<std::shared_ptr<Tensor>> &) {
  LOG(FATAL) << "AccumulateGrad::Forward shall not be called directly!";
  return {};
}

std::vector<std::shared_ptr<Tensor>> AccumulateGrad::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &incoming = grad_outputs[0];

  auto device = tensor_->GetDevice();
  core::DeviceGuard guard(device);

  if (incoming) {
    const bool overwrite = tensor_->ConsumeGradOverwriteFlag();
    auto pre_hook = tensor_->pre_accumulate_grad_hook();
    if (pre_hook) {
      if (pre_hook->TryBypassAccumulate(tensor_, incoming, overwrite,
                                        learning_rate_)) {
        tensor_->ResetAccumulator();
        return {};
      }
      (*pre_hook)(incoming);
    }

    // Mixed-precision kernels can propagate FP32 gradients all the way to
    // a lower-precision leaf. Its persistent gradient has the leaf dtype.
    std::shared_ptr<Tensor> converted;
    if (incoming->Dtype() == DataType::kFLOAT32 &&
        (tensor_->Dtype() == DataType::kBFLOAT16 ||
         tensor_->Dtype() == DataType::kFLOAT16)) {
      converted = std::make_shared<Tensor>(incoming->To(tensor_->Dtype()));
    }
    const auto &grad_output = converted ? converted : incoming;
    auto grad = tensor_->grad();
    if (grad) {
      if (overwrite) {
        // Reducer::PrepareForBackward keeps an address into a shared bucket.
        // Overwrite its contents without replacing the allocation.
        grad->CopyFrom(grad_output);
      } else {
        auto kernel =
            Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
        kernel.Call<void>(grad_output, learning_rate_, grad);
      }
    } else {
      // ZeroGrad(false) and later backward calls mutate the leaf gradient.
      // An exclusive dense contribution can keep its allocation, including
      // lazily materialized indexed rows.
      tensor_->set_grad(CanReuseBuffer(grad_output) ? grad_output->Detach()
                                                    : grad_output->DenseCopy());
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
