#include "infini_train/include/autograd/accumulate.h"

#include <initializer_list>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/function_hook.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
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
  const auto &incoming = grad_outputs[0];

  auto device = tensor_->GetDevice();
  core::DeviceGuard guard(device);

  if (incoming) {
    CHECK(incoming->Dims() == tensor_->Dims());
    std::shared_ptr<Tensor> converted;
    if (incoming->Dtype() != tensor_->Dtype()) {
      CHECK(IsFloatingPointDType(incoming->Dtype()) &&
            IsFloatingPointDType(tensor_->Dtype()));
      converted =
          std::make_shared<Tensor>(incoming->Detach()->To(tensor_->Dtype()));
    }
    const auto &grad_output = converted ? converted : incoming;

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
        stride::WriteBack(grad_output, grad);
      } else {
        auto target = stride::Prepare(grad);
        Dispatcher::Instance().Call<void>(
            {device.type(), "AccumulateGrad"},
            stride::PrepareCopySource(grad_output, target), learning_rate_,
            target);
        stride::WriteBack(target, grad);
      }
    } else if (grad_output.use_count() == 1 &&
               grad_output->HasUniqueStorage() && grad_output->IsContiguous()) {
      tensor_->set_grad(grad_output);
    } else if (!grad_output->IsContiguous() &&
               grad_output->GetDevice() == device) {
      tensor_->set_grad(stride::Copy(*grad_output));
    } else {
      auto new_grad = std::make_shared<Tensor>(grad_output->Dims(),
                                               grad_output->Dtype(), device);
      new_grad->CopyFrom(grad_output);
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

std::shared_ptr<Tensor> AccumulateGrad::TryDirectGradTarget(
    DataType expected_dtype, const std::vector<int64_t> &expected_dims,
    const Device &expected_device,
    std::initializer_list<const Tensor *> forbidden_aliases,
    bool *out_overwrite) {
  if (!tensor_ || learning_rate_ != 1.0f ||
      tensor_->pre_accumulate_grad_hook() != nullptr ||
      !backward_pre_hooks_.empty() || !backward_post_hooks_.empty()) {
    return nullptr;
  }
  auto matches_contract = [&](const std::shared_ptr<Tensor> &candidate) {
    if (!candidate || candidate->GetDevice() != expected_device ||
        candidate->Dtype() != expected_dtype ||
        candidate->Dims() != expected_dims || !candidate->IsContiguous()) {
      return false;
    }
    for (const Tensor *alias : forbidden_aliases) {
      if (alias && candidate->SharesStorage(*alias)) {
        return false;
      }
    }
    return true;
  };
  if (auto grad = tensor_->grad(); matches_contract(grad)) {
    *out_overwrite = tensor_->ConsumeGradOverwriteFlag();
    return grad;
  }
  if (!tensor_->grad() && grad_outputs_.size() == 1 &&
      grad_outputs_[0] != nullptr && grad_outputs_[0].use_count() == 1 &&
      grad_outputs_[0]->HasUniqueStorage() &&
      matches_contract(grad_outputs_[0])) {
    *out_overwrite = false;
    return grad_outputs_[0];
  }
  return nullptr;
}

void AccumulateGrad::CompleteDirectAccumulate() {
  auto device = tensor_->GetDevice();
  core::DeviceGuard guard(device);
  ++dependencies_reached_;
  if (dependencies_reached_ == dependencies_number_ ||
      dependencies_number_ == 0) {
    if (!grad_outputs_.empty() && grad_outputs_[0]) {
      autograd::NoGradGuard no_grad;
      Backward(grad_outputs_);
    } else {
      auto post_hook = tensor_->post_accumulate_grad_hook();
      if (post_hook != nullptr) {
        (*post_hook)(tensor_->grad());
      }
      tensor_->ResetAccumulator();
    }
    grad_outputs_.clear();
    grad_outputs_reached_ = 0;
    dependencies_reached_ = 0;
  }
}
}  // namespace infini_train::autograd
