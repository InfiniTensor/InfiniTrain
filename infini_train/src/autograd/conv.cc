#include "infini_train/include/autograd/conv.h"

#include <memory>
#include <ostream>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {

Conv2d::Conv2d(std::pair<int64_t, int64_t> stride,
               std::pair<int64_t, int64_t> padding,
               std::pair<int64_t, int64_t> dilation, int64_t groups)
    : Function(kType),
      stride_(stride),
      padding_(padding),
      dilation_(dilation),
      groups_(groups) {
  CHECK_EQ(dilation_.first, 1) << "Conv2d currently supports dilation=1 only";
  CHECK_EQ(dilation_.second, 1) << "Conv2d currently supports dilation=1 only";
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(input_tensors.size() == 2 || input_tensors.size() == 3);
  const auto &input = input_tensors[0]->Contiguous();
  const auto &weight = input_tensors[1]->Contiguous();
  const auto &bias =
      input_tensors.size() == 3 ? input_tensors[2]->Contiguous() : nullptr;

  auto device = input->GetDevice().type();
  auto output = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "Conv2dForward"}, input, weight, bias, stride_.first,
      stride_.second, padding_.first, padding_.second, groups_);
  return {output};
}

void Conv2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  const bool need_input =
      ctx_.needs_input_grad().size() > 0 && ctx_.needs_input_grad()[0];
  const bool need_weight =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];

  ctx_.SaveForBackward(
      {need_weight ? input : nullptr, need_input ? weight : nullptr});
  has_bias_ = (input_tensors.size() == 3);
  input_dims_ = input->Dims();
  weight_dims_ = weight->Dims();
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];
  const auto &grad_output = grad_outputs[0]->Contiguous();

  CHECK(!ctx_.needs_input_grad().empty())
      << "needs_input_grad not populated in Conv2d::Backward";
  const bool need_grad_input = ctx_.needs_input_grad()[0];
  const bool need_grad_weight =
      ctx_.needs_input_grad().size() > 1 && ctx_.needs_input_grad()[1];
  const bool need_grad_bias = has_bias_ && ctx_.needs_input_grad().size() > 2 &&
                              ctx_.needs_input_grad()[2];

  auto device = grad_output->GetDevice().type();

  // Mixed-precision (autocast) fix:
  //   The conv inputs saved for backward (input/weight) are in the autocast
  //   compute dtype (e.g. BF16), while grad_output arrives in FP32 because the
  //   FP32-policy ops that follow conv (BatchNorm2d/ReLU/MaxPool2d/...) promote
  //   gradients back to FP32.  The conv backward kernels (cuDNN in particular)
  //   derive their tensor descriptor dtype from grad_output, so passing an FP32
  //   dy together with BF16 saved w/x makes cuDNN reinterpret BF16 buffers as
  //   FP32 -> garbage gradients and out-of-bounds reads (illegal memory
  //   access). Cast dy back to the saved compute dtype before the conv
  //   backward, then promote the resulting grads to FP32 so they match the FP32
  //   master parameters and the earlier FP32-policy layers.
  DataType compute_dtype =
      (weight != nullptr) ? weight->Dtype() : input->Dtype();
  if (need_grad_input && input != nullptr && input->Dtype() != compute_dtype) {
    compute_dtype = input->Dtype();
  }
  const DataType return_dtype = (compute_dtype == DataType::kBFLOAT16 ||
                                 compute_dtype == DataType::kFLOAT16)
                                    ? DataType::kFLOAT32
                                    : compute_dtype;

  std::shared_ptr<Tensor> grad_output_compute = grad_output;
  if (grad_output->Dtype() != compute_dtype) {
    grad_output_compute =
        std::make_shared<Tensor>(grad_output->To(compute_dtype));
  }

  auto promote_grad = [&](std::shared_ptr<Tensor> &g) {
    if (g && g->Dtype() != return_dtype) {
      g = std::make_shared<Tensor>(g->To(return_dtype));
    }
  };

  std::shared_ptr<Tensor> grad_input = nullptr;
  std::shared_ptr<Tensor> grad_weight = nullptr;
  std::shared_ptr<Tensor> grad_bias = nullptr;

  if (need_grad_input) {
    grad_input = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "Conv2dBackwardInput"}, weight->Contiguous(),
        grad_output_compute, input_dims_, stride_.first, stride_.second,
        padding_.first, padding_.second, groups_);
  }
  if (need_grad_weight) {
    grad_weight = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "Conv2dBackwardWeight"}, input->Contiguous(),
        grad_output_compute, weight_dims_, stride_.first, stride_.second,
        padding_.first, padding_.second, groups_);
  }
  if (need_grad_bias) {
    grad_bias = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "Conv2dBackwardBias"}, grad_output_compute);
  }

  promote_grad(grad_input);
  promote_grad(grad_weight);
  promote_grad(grad_bias);

  if (has_bias_) {
    return {grad_input, grad_weight, grad_bias};
  }
  return {grad_input, grad_weight};
}

}  // namespace infini_train::autograd
