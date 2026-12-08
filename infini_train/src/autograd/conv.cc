#include "infini_train/include/autograd/conv.h"

#include <memory>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/autograd/vision_utils.h"

namespace infini_train::autograd {
Conv2d::Conv2d(std::vector<int64_t> stride, std::vector<int64_t> padding,
               int64_t groups)
    : Function("Conv2d"),
      stride_(std::move(stride)),
      padding_(std::move(padding)),
      groups_(groups) {
  CHECK_EQ(stride_.size(), 2);
  CHECK_EQ(padding_.size(), 2);
  CHECK_GT(groups_, 0);
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(input_tensors.size() == 2 || input_tensors.size() == 3);
  const auto input = EnsureContiguousNCHW(input_tensors[0], "Conv2d input");
  const auto weight = EnsureContiguousNCHW(input_tensors[1], "Conv2d weight");
  CheckSameDevice(input, weight, "Conv2d input", "Conv2d weight");
  std::shared_ptr<Tensor> bias = nullptr;
  if (input_tensors.size() == 3 && input_tensors[2] != nullptr) {
    bias = EnsureContiguous(input_tensors[2], "Conv2d bias");
    CheckSameDevice(input, bias, "Conv2d input", "Conv2d bias");
  }

  auto device = input->GetDevice().type();
  auto output = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "Conv2dForward"}, input, weight, bias, stride_, padding_,
      groups_);
  return {output};
}

void Conv2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 1);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];

  // Backward needs the forward inputs and the convolution configuration only;
  // intermediate buffers (for example an im2col patch matrix) are private to a
  // kernel implementation and must not be cached here.
  ctx_.SaveForBackward({input, weight});
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto grad_output =
      EnsureContiguousNCHW(grad_outputs[0], "Conv2d grad_output");

  auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 2);
  const auto input = EnsureContiguousNCHW(saved[0], "Conv2d input");
  const auto weight = EnsureContiguousNCHW(saved[1], "Conv2d weight");
  CheckSameDevice(grad_output, input, "Conv2d grad_output", "Conv2d input");
  CheckSameDevice(grad_output, weight, "Conv2d grad_output", "Conv2d weight");

  const auto &needs_grad = ctx_.needs_input_grad();
  CHECK(needs_grad.size() == 2 || needs_grad.size() == 3);
  const auto device = grad_output->GetDevice().type();
  auto &dispatcher = Dispatcher::Instance();
  std::vector<std::shared_ptr<Tensor>> grads(needs_grad.size());

  // Preserve one backward slot per forward input even for frozen tensors.
  if (needs_grad[0]) {
    grads[0] = dispatcher.Call<std::shared_ptr<Tensor>>(
        {device, "Conv2dBackwardInput"}, grad_output, weight, input, stride_,
        padding_, groups_);
  }
  if (needs_grad[1]) {
    grads[1] = dispatcher.Call<std::shared_ptr<Tensor>>(
        {device, "Conv2dBackwardWeight"}, grad_output, input, weight, stride_,
        padding_, groups_);
  }
  if (needs_grad.size() == 3 && needs_grad[2]) {
    grads[2] = dispatcher.Call<std::shared_ptr<Tensor>>(
        {device, "Conv2dBackwardBias"}, grad_output);
  }
  return grads;
}
}  // namespace infini_train::autograd
