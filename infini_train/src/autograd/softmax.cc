#include "infini_train/include/autograd/softmax.h"

#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>

#include "glog/logging.h"

#include "infini_train/include/core/privateuse1_backend.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace {
bool MacaRowSoftmax(const Tensor &x, int64_t dim) {
  static const bool enabled = [] {
    const auto *flag = std::getenv("INFINITRAIN_MACA_ROW_SOFTMAX");
    return flag && std::string_view(flag) == "1";
  }();
  const auto &shape = x.Dims();
  if (!enabled || !x.GetDevice().IsPrivateUse1() || shape.empty() ||
      (dim != -1 && dim != static_cast<int64_t>(shape.size()) - 1) ||
      shape.back() <= 0 || shape.back() > 64 || !x.IsContiguous() ||
      !x.NumElements() ||
      x.NumElements() >
          static_cast<size_t>(std::numeric_limits<int>::max() - 64) ||
      (x.Dtype() != DataType::kFLOAT32 && x.Dtype() != DataType::kBFLOAT16) ||
      core::GetPrivateUse1BackendName() != "maca")
    return false;
  auto &dispatch = Dispatcher::Instance();
  const auto device = x.GetDevice().type();
  return dispatch.HasKernel({device, "MacaRowSoftmaxForward"});
}
}  // namespace

std::vector<std::shared_ptr<Tensor>> Softmax::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  if (MacaRowSoftmax(*input, dim_)) {
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device, "MacaRowSoftmaxForward"}, input)};
  }
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SoftmaxForward"}, input, dim_)};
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
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "SoftmaxBackward"}, grad_output, output, dim_)};
}
}  // namespace infini_train::autograd
