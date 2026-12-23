#include "infini_train/include/autograd/accumulate.h"

#include <stdint.h>

#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/autograd/function_hook.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/strided_copy.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
enum class DataType : int8_t;
}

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
  if (!grad_outputs[0]) {
    return {};
  }

  auto device = tensor_->GetDevice();
  core::DeviceGuard guard(device);

  std::shared_ptr<Tensor> hook_grad;
  const std::shared_ptr<Tensor> *grad_ptr = &grad_outputs[0];

  CHECK((*grad_ptr)->GetDevice() == device)
      << "AccumulateGrad requires a gradient on the parameter device";
  // Hooks see the incoming dtype. Normal accumulation casts to the existing
  // gradient buffer's dtype, or the parameter dtype on first installation.

  const bool overwrite = tensor_->ConsumeGradOverwriteFlag();
  auto pre_hook = tensor_->pre_accumulate_grad_hook();
  if (pre_hook) {
    hook_grad = *grad_ptr;
    if (pre_hook->TryBypassAccumulate(tensor_, hook_grad, overwrite,
                                      learning_rate_)) {
      tensor_->ResetAccumulator();
      return {};
    }
    (*pre_hook)(hook_grad);
    grad_ptr = &hook_grad;
  }
  const auto &grad_output = *grad_ptr;

  auto align_dtype = [&](const std::shared_ptr<Tensor> &src,
                         DataType target_dtype) {
    if (src->Dtype() == target_dtype) {
      return src;
    }
    return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device.type(), "Cast"}, src, target_dtype);
  };

  auto grad = tensor_->grad();
  if (grad) {
    auto aligned_grad = align_dtype(grad_output, grad->Dtype());
    if (overwrite) {
      // Overwrite in place to preserve the reducer's gradient buffer address.
      grad->CopyFrom(aligned_grad);
    } else {
      auto kernel =
          Dispatcher::Instance().GetKernel({device.type(), "AccumulateGrad"});
      kernel.Call<void>(aligned_grad, learning_rate_, grad);
    }
  } else {
    // Take ownership of exclusively owned fresh contiguous gradients to avoid
    // doubling peak VRAM (e.g. 1 GiB embedding grads); otherwise allocate a
    // private contiguous buffer so ZeroGrad(false) or accumulation never
    // mutates caller-owned upstream gradients.
    if (grad_output->Dtype() != tensor_->Dtype()) {
      auto cast_grad = align_dtype(grad_output, tensor_->Dtype());
      tensor_->set_grad(cast_grad);
    } else if (grad_output.use_count() == 1 &&
               grad_output->GetStorage().use_count() == 1 &&
               grad_output->IsContiguous() &&
               grad_output->StorageOffset() == 0 && !grad_output->IsView()) {
      tensor_->set_grad(grad_output);
    } else {
      auto new_grad =
          layout::CloneContiguous(grad_output, /*record_feedback=*/false);
      tensor_->set_grad(new_grad);
    }
  }
  auto post_hook = tensor_->post_accumulate_grad_hook();
  if (post_hook != nullptr) {
    (*post_hook)(tensor_->grad());
  }
  tensor_->ResetAccumulator();
  return {};
}
}  // namespace infini_train::autograd
