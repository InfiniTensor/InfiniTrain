#include "infini_train/include/autograd/conv2d.h"

#include <cstdint>
#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace {

void CheckTensor(const std::shared_ptr<Tensor> &tensor, const Device &device) {
  CHECK(tensor != nullptr);
  CHECK(tensor->Dtype() == DataType::kFLOAT32);
  CHECK(tensor->GetDevice() == device);
  CHECK(tensor->IsContiguous());
}

}  // namespace

Conv2d::Conv2d(Conv2dOptions options)
    : Function(kType), options_(options) {
  CHECK_GT(options_.stride, 0);
  CHECK_GE(options_.padding, 0);
  CHECK_GT(options_.groups, 0);
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK(inputs.size() == 2 || inputs.size() == 3);
  CHECK(inputs[0] != nullptr);
  const auto device = inputs[0]->GetDevice();
  for (const auto &input : inputs) {
    CheckTensor(input, device);
  }

  const auto &x = inputs[0]->Dims();
  const auto &w = inputs[1]->Dims();
  CHECK_EQ(x.size(), 4);
  CHECK_EQ(w.size(), 4);
  CHECK_GT(x[0], 0);
  CHECK_GT(x[1], 0);
  CHECK_GT(w[0], 0);
  CHECK_GT(w[2], 0);
  CHECK_GT(w[3], 0);
  CHECK_EQ(x[1] % options_.groups, 0);
  CHECK_EQ(w[0] % options_.groups, 0);
  CHECK_EQ(x[1] / options_.groups, w[1]);
  CHECK_GT(x[2], 0);
  CHECK_GT(x[3], 0);
  CHECK_GE(x[2] + 2 * options_.padding, w[2]);
  CHECK_GE(x[3] + 2 * options_.padding, w[3]);

  const auto bias = inputs.size() == 3 ? inputs[2] : nullptr;
  if (bias != nullptr) {
    CHECK(bias->Dims() == std::vector<int64_t>{w[0]});
  }

  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device.type(), "Conv2dForward"}, inputs[0], inputs[1], bias, options_)};
}

void Conv2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &inputs,
    const std::vector<std::shared_ptr<Tensor>> &) {
  ctx_.SaveForBackward({inputs[0], inputs[1]});
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto saved = ctx_.GetSavedTensors();
  const auto &needed = ctx_.needs_input_grad();
  CHECK(needed.size() == 2 || needed.size() == 3);
  const auto device = saved[0]->GetDevice();
  CheckTensor(grad_outputs[0], device);
  return Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
      {device.type(), "Conv2dBackward"}, saved[0], saved[1], grad_outputs[0],
      needed, options_);
}

}  // namespace infini_train::autograd
