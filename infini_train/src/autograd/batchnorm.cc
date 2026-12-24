#include "infini_train/include/autograd/batchnorm.h"

#include <array>
#include <memory>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
BatchNorm2d::BatchNorm2d(std::shared_ptr<Tensor> running_mean,
                         std::shared_ptr<Tensor> running_var,
                         std::shared_ptr<Tensor> num_batches_tracked,
                         bool use_batch_stats, bool update_running_stats,
                         float momentum_factor, float eps)
    : Function(kType),
      running_mean_(std::move(running_mean)),
      running_var_(std::move(running_var)),
      num_batches_tracked_(std::move(num_batches_tracked)),
      use_batch_stats_(use_batch_stats),
      update_running_stats_(update_running_stats),
      momentum_factor_(momentum_factor),
      eps_(eps) {}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK(inputs.size() == 1 || inputs.size() == 3);
  const auto input =
      (inputs[0]->IsContiguous() ? inputs[0] : inputs[0]->Contiguous());
  const auto weight =
      inputs.size() == 3
          ? (inputs[1]->IsContiguous() ? inputs[1] : inputs[1]->Contiguous())
          : nullptr;
  const auto bias =
      inputs.size() == 3
          ? (inputs[2]->IsContiguous() ? inputs[2] : inputs[2]->Contiguous())
          : nullptr;
  return Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
      {input->GetDevice().type(), "BatchNorm2dForward"}, input, weight, bias,
      running_mean_, running_var_, num_batches_tracked_, use_batch_stats_,
      update_running_stats_, momentum_factor_, eps_);
}

void BatchNorm2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &inputs,
    const std::vector<std::shared_ptr<Tensor>> &outputs) {
  CHECK_EQ(outputs.size(), 3);
  ctx_.MarkNonDifferentiable({outputs[1], outputs[2]});
  has_affine_ = (inputs.size() == 3);
  if (has_affine_) {
    ctx_.SaveForBackward(
        {(inputs[0]->IsContiguous() ? inputs[0] : inputs[0]->Contiguous()),
         (inputs[1]->IsContiguous() ? inputs[1] : inputs[1]->Contiguous()),
         outputs[1], outputs[2]});
  } else {
    ctx_.SaveForBackward(
        {(inputs[0]->IsContiguous() ? inputs[0] : inputs[0]->Contiguous()),
         outputs[1], outputs[2]});
  }
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_GE(grad_outputs.size(), 1);
  const auto saved = ctx_.GetSavedTensors();
  const auto &needs = ctx_.needs_input_grad();
  CHECK_EQ(needs.size(), has_affine_ ? 3 : 1);
  const std::shared_ptr<Tensor> input = saved[0];
  const std::shared_ptr<Tensor> weight = has_affine_ ? saved[1] : nullptr;
  const std::shared_ptr<Tensor> save_mean = has_affine_ ? saved[2] : saved[1];
  const std::shared_ptr<Tensor> save_invstd = has_affine_ ? saved[3] : saved[2];
  const std::array<bool, 3> requested{needs[0], has_affine_ && needs[1],
                                      has_affine_ && needs[2]};
  auto gradients =
      Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
          {grad_outputs[0]->GetDevice().type(), "BatchNorm2dBackward"},
          (grad_outputs[0]->IsContiguous() ? grad_outputs[0]
                                           : grad_outputs[0]->Contiguous()),
          input, weight, save_mean, save_invstd, use_batch_stats_, requested);
  gradients.resize(needs.size());
  return gradients;
}
}  // namespace infini_train::autograd
