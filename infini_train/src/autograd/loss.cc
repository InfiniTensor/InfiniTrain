#include "infini_train/include/autograd/loss.h"

#include <typeinfo>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> CrossEntropy::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input = input_tensors[0];
  const auto &target = input_tensors[1];

  auto device = input->GetDevice().type();
  const bool promote = input->Dtype() == DataType::kBFLOAT16 &&
                       GetCurrentAutocastContext().enabled;
  if (device == Device::DeviceType::kCUDA &&
      (input->Dtype() == DataType::kFLOAT32 || promote)) {
    auto [loss, stats] =
        Dispatcher::Instance()
            .Call<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>(
                {device, "CrossEntropyForwardWithStats"}, input, target);
    // Save through FunctionCtx so checkpoint hooks see the same tensors
    // in forward and recomputation. The statistics are not graph outputs.
    // The saved logits and their aliases must not be mutated until backward.
    ctx_.SaveForBackward({input, target, stats});
    return {loss};
  }
  ctx_.SaveForBackward({input, target});
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "CrossEntropyForward"}, input, target)};
}

std::vector<std::shared_ptr<Tensor>> CrossEntropy::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const bool reuse = typeid(*this) == typeid(CrossEntropy) &&
                     CanReuseLinearOutput(grad_outputs);
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK(saved_tensors.size() == 2 || saved_tensors.size() == 3);
  const auto &input = saved_tensors[0];
  const auto &target = saved_tensors[1];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  if (saved_tensors.size() == 3 && grad_output->Dtype() == DataType::kFLOAT32) {
    auto grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, reuse ? "CrossEntropyBackwardReuseLogits"
                       : "CrossEntropyBackwardWithStats"},
        input, target, grad_output, saved_tensors[2]);
    return {grad_input, nullptr};
  }
  auto grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "CrossEntropyBackward"}, input, target, grad_output);
  return {grad_input, nullptr};
}
}  // namespace infini_train::autograd
