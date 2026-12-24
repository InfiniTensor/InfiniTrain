#include "infini_train/include/autograd/softmax.h"

#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_impl.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> Softmax::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  if (!input->IsContiguous() &&
      input->Impl()->IsInnerContiguousCompactPermutation(dim_)) {
    const int64_t ndim = static_cast<int64_t>(input->Dims().size());
    const int64_t actual_dim = dim_ < 0 ? dim_ + ndim : dim_;
    const int64_t k = input->Dims()[actual_dim];
    const int64_t outer = static_cast<int64_t>(input->NumElements()) / k;
    auto flat_2d =
        std::make_shared<Tensor>(input->Storage(), input->StorageOffset(),
                                 std::vector<int64_t>{outer, k},
                                 std::vector<int64_t>{k, 1}, input->Dtype());
    FeedbackManager::Instance().RecordNativeStride(
        "SoftmaxForward", device, *input, "input",
        "Layout-preserving inner-contiguous compact-permutation Softmax");
    auto out_2d = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "SoftmaxForward"}, flat_2d, int64_t{-1});
    return {std::make_shared<Tensor>(out_2d->Storage(), out_2d->StorageOffset(),
                                     input->Dims(), input->Strides(),
                                     out_2d->Dtype())};
  }
  auto prepared_input = FeedbackManager::Instance().EnsureContiguous(
      input, "SoftmaxForward", "input", FallbackReason::kKernelNotStrideAware,
      "Softmax kernel requires contiguous input");
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SoftmaxForward"}, prepared_input, dim_)};
}

void Softmax::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &output = output_tensors[0];
  ctx_.SaveForBackward({output});
}

std::vector<std::shared_ptr<Tensor>> Softmax::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 1);
  const auto &output = saved_tensors[0];
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = output->GetDevice().type();
  if ((!output->IsContiguous() || !grad_output->IsContiguous()) &&
      output->Dims() == grad_output->Dims() &&
      output->Strides() == grad_output->Strides() &&
      output->Impl()->IsInnerContiguousCompactPermutation(dim_)) {
    const int64_t ndim = static_cast<int64_t>(output->Dims().size());
    const int64_t actual_dim = dim_ < 0 ? dim_ + ndim : dim_;
    const int64_t k = output->Dims()[actual_dim];
    const int64_t outer = static_cast<int64_t>(output->NumElements()) / k;
    auto flat_grad = std::make_shared<Tensor>(
        grad_output->Storage(), grad_output->StorageOffset(),
        std::vector<int64_t>{outer, k}, std::vector<int64_t>{k, 1},
        grad_output->Dtype());
    auto flat_out =
        std::make_shared<Tensor>(output->Storage(), output->StorageOffset(),
                                 std::vector<int64_t>{outer, k},
                                 std::vector<int64_t>{k, 1}, output->Dtype());
    FeedbackManager::Instance().RecordNativeStride(
        "SoftmaxBackward", device, *output, "output",
        "Layout-preserving inner-contiguous compact-permutation "
        "SoftmaxBackward");
    auto res_2d = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "SoftmaxBackward"}, flat_grad, flat_out, int64_t{-1});
    return {std::make_shared<Tensor>(res_2d->Storage(), res_2d->StorageOffset(),
                                     output->Dims(), output->Strides(),
                                     res_2d->Dtype())};
  }
  auto prepared_grad = FeedbackManager::Instance().EnsureContiguous(
      grad_output, "SoftmaxBackward", "grad_output",
      FallbackReason::kKernelNotStrideAware,
      "Softmax backward requires contiguous grad_output");
  auto prepared_output = FeedbackManager::Instance().EnsureContiguous(
      output, "SoftmaxBackward", "output",
      FallbackReason::kKernelNotStrideAware,
      "Softmax backward requires contiguous output");
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SoftmaxBackward"}, prepared_grad, prepared_output, dim_)};
}
}  // namespace infini_train::autograd
