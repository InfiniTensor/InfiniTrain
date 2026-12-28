#include "infini_train/include/autograd/sparse.h"

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> Embedding::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];

  auto device = input->GetDevice().type();
  contiguous_input_ =
      input->IsContiguous()
          ? input
          : Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                {device, "ContiguousForward"}, input);
  const auto &weight_contig =
      weight->IsContiguous()
          ? weight
          : Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                {device, "ContiguousForward"}, weight);
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "EmbeddingForward"}, contiguous_input_, weight_contig)};
}

void Embedding::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  weight_dims_ = weight->Dims();
  auto saved_input =
      contiguous_input_ ? std::move(contiguous_input_) : input;
  if (!saved_input->IsContiguous()) {
    saved_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {saved_input->GetDevice().type(), "ContiguousForward"}, saved_input);
  }
  ctx_.SaveForBackward({std::move(saved_input)});
}

std::vector<std::shared_ptr<Tensor>> Embedding::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  auto saved_tensors = ctx_.GetSavedTensors();
  const auto &input = saved_tensors[0];
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  const auto &input_contig =
      input->IsContiguous()
          ? input
          : Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                {device, "ContiguousForward"}, input);
  const auto &grad_output_contig =
      grad_output->IsContiguous()
          ? grad_output
          : Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                {device, "ContiguousForward"}, grad_output);
  auto grad_weight = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "EmbeddingBackward"}, input_contig, weight_dims_,
      grad_output_contig);
  return {nullptr, grad_weight};
}
}  // namespace infini_train::autograd
