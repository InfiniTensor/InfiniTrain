#include "infini_train/include/nn/modules/pooling.h"

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/pooling_geometry.h"

namespace infini_train::nn {
namespace {

const std::shared_ptr<Tensor> &CheckInput(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  const auto &input = inputs[0];
  CHECK(input != nullptr);
  CHECK(input->Dtype() == DataType::kFLOAT32);
  CHECK(input->IsContiguous());
  CHECK_EQ(input->Dims().size(), 4);
  for (const auto dim : input->Dims()) {
    CHECK_GT(dim, 0);
  }
  return input;
}

class MaxPool2dFunction : public autograd::Function {
 public:
  explicit MaxPool2dFunction(kernels::pooling::Geometry geometry);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &inputs,
      const std::vector<std::shared_ptr<Tensor>> &outputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  kernels::pooling::Geometry geometry_;
};

MaxPool2dFunction::MaxPool2dFunction(kernels::pooling::Geometry geometry)
    : Function("MaxPool2dFunction"), geometry_(geometry) {}

std::vector<std::shared_ptr<Tensor>> MaxPool2dFunction::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {inputs[0]->GetDevice().type(), "MaxPool2dForward"}, inputs[0],
      geometry_)};
}

void MaxPool2dFunction::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &inputs,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &needed = ctx_.needs_input_grad();
  if (!needed.empty() && needed[0]) {
    ctx_.SaveForBackward({inputs[0]});
  }
}

std::vector<std::shared_ptr<Tensor>> MaxPool2dFunction::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK(ctx_.needs_input_grad()[0]);
  const auto saved = ctx_.GetSavedTensors();
  const auto &input = saved[0];
  const auto &grad = CheckInput(grad_outputs);
  CHECK(grad->GetDevice() == input->GetDevice());
  CHECK(grad->Dims() == kernels::pooling::OutputDims(input->Dims(), geometry_));
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {input->GetDevice().type(), "MaxPool2dBackward"}, input, grad,
      geometry_)};
}

}  // namespace

MaxPool2d::MaxPool2d(int64_t kernel_size, int64_t stride, int64_t padding)
    : CloneableModule("MaxPool2d"),
      kernel_size_(kernel_size),
      stride_(stride == 0 ? kernel_size : stride),
      padding_(padding) {
  CHECK_GT(kernel_size_, 0);
  CHECK_GT(stride_, 0);
  CHECK_GE(padding_, 0);
  CHECK_LE(padding_, kernel_size_ / 2);
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  const auto &input = CheckInput(inputs);
  const auto &dims = input->Dims();
  for (const auto size : {dims[2], dims[3]}) {
    CHECK_LE(padding_, (std::numeric_limits<int64_t>::max() - size) / 2);
    CHECK_GE(size + 2 * padding_, kernel_size_);
  }
  const kernels::pooling::Geometry geometry{dims[2], dims[3], kernel_size_,
                                            stride_, padding_};
  return std::make_shared<MaxPool2dFunction>(geometry)->Apply(inputs);
}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(int64_t output_size)
    : CloneableModule("AdaptiveAvgPool2d") {
  CHECK_EQ(output_size, 1) << "Only global average pooling is supported";
}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  return {CheckInput(inputs)->Mean(3, true)->Mean(2, true)};
}

}  // namespace infini_train::nn
