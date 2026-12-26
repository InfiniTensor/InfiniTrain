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
    if (!grad_output->IsContiguous()) {
      // 视图算子会把非连续布局的梯度直接传回叶子节点，累加 kernel 以连续布局
      // 为前提，这里统一先做一次逻辑顺序的连续化（等价 PyTorch 的
      // grad.contiguous()）。
      grad_output = grad_output->CopiedContiguous();
    }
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
        kernel.Call<void>(grad_output, learning_rate_, grad);
      }
    } else {
      // 首次累加：梯度已经是连续且独占整块存储时直接复用它的
      // Storage（零拷贝），
      // 只有它本身是更大存储上的视图时才物化一份独立副本。若一律拷贝，
      // 每个叶子在首次累加时都会多出一份与参数等大的临时缓冲，
      // Llama-3.2-1B 反向末尾的 embedding 梯度（1 GB）会因此把峰值顶穿。
      std::shared_ptr<Tensor> new_grad;
      // grad_outputs[0] and our local handle account for two references.
      if (grad_output->IsView() || !grad_output->HasUniqueStorage() ||
          grad_output.use_count() > 2) {
        new_grad = grad_output->CopiedContiguous("AccumulateGradBackward",
                                                 "isolate leaf gradient");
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
