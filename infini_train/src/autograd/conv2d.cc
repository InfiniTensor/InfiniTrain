#include "infini_train/include/autograd/conv2d.h"

#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/conv2d.h"

namespace infini_train::kernels {
Conv2dGeometry::Conv2dGeometry(const std::vector<int64_t> &input,
                               const std::vector<int64_t> &weight,
                               int64_t stride_value, int64_t padding_value,
                               int64_t group_value)
    : stride(stride_value), padding(padding_value), groups(group_value) {
  CHECK_EQ(input.size(), 4);
  CHECK_EQ(weight.size(), 4);
  CHECK_GT(stride, 0);
  CHECK_GE(padding, 0);
  CHECK_GT(groups, 0);
  n = input[0];
  ci = input[1];
  h = input[2];
  w = input[3];
  co = weight[0];
  kh = weight[2];
  kw = weight[3];
  CHECK_GT(n, 0);
  CHECK_GT(ci, 0);
  CHECK_GT(co, 0);
  CHECK_GT(h, 0);
  CHECK_GT(w, 0);
  CHECK_GT(kh, 0);
  CHECK_GT(kw, 0);
  CHECK_EQ(ci % groups, 0);
  CHECK_EQ(co % groups, 0);
  ci_group = ci / groups;
  co_group = co / groups;
  CHECK_EQ(weight[1], ci_group);
  CHECK_GE(h + 2 * padding, kh);
  CHECK_GE(w + 2 * padding, kw);
  oh = (h + 2 * padding - kh) / stride + 1;
  ow = (w + 2 * padding - kw) / stride + 1;
  spatial = oh * ow;
  input_spatial = h * w;
  k = ci_group * kh * kw;
  pointwise = kh == 1 && kw == 1 && stride == 1 && padding == 0;
  depthwise = groups == ci;
}

std::vector<int64_t> Conv2dGeometry::OutputDims() const {
  return {n, co, oh, ow};
}
}  // namespace infini_train::kernels

namespace infini_train::autograd {
Conv2d::Conv2d(int64_t stride, int64_t padding, int64_t groups)
    : Function(kType), stride_(stride), padding_(padding), groups_(groups) {}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK(inputs.size() == 2 || inputs.size() == 3);
  const auto &input = inputs[0];
  const auto &weight = inputs[1];
  CHECK(input && weight);
  CHECK(input->Dtype() == DataType::kFLOAT32);
  CHECK(weight->Dtype() == DataType::kFLOAT32);
  CHECK(input->GetDevice() == weight->GetDevice());
  const kernels::Conv2dGeometry geo(input->Dims(), weight->Dims(), stride_,
                                    padding_, groups_);
  const std::shared_ptr<Tensor> bias = inputs.size() == 3 ? inputs[2] : nullptr;
  if (inputs.size() == 3) {
    CHECK(bias);
    CHECK(bias->Dtype() == DataType::kFLOAT32);
    CHECK(bias->GetDevice() == input->GetDevice());
    CHECK_EQ(bias->Dims().size(), 1);
    CHECK_EQ(bias->Dims()[0], geo.co);
  }
  auto output = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {input->GetDevice().type(), "Conv2dForward"}, input, weight, bias,
      stride_, padding_, groups_);
  return {output};
}

void Conv2d::SetupContext(const std::vector<std::shared_ptr<Tensor>> &inputs,
                          const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &needs = ctx_.needs_input_grad();
  const bool need_input = !needs.empty() && needs[0];
  const bool need_weight = needs.size() > 1 && needs[1];
  ctx_.SaveForBackward(
      {need_weight ? inputs[0] : nullptr, need_input ? inputs[1] : nullptr});
  input_dims_ = inputs[0]->Dims();
  weight_dims_ = inputs[1]->Dims();
  bias_ = inputs.size() == 3;
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad = grad_outputs[0];
  CHECK(grad);
  CHECK(grad->Dtype() == DataType::kFLOAT32);
  const kernels::Conv2dGeometry geo(input_dims_, weight_dims_, stride_,
                                    padding_, groups_);
  CHECK(grad->Dims() == geo.OutputDims());
  auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 2);
  const auto &needs = ctx_.needs_input_grad();
  CHECK_GE(needs.size(), 2);
  std::shared_ptr<Tensor> dx, dw, db;
  if (needs[0]) {
    CHECK(saved[1]);
    CHECK(grad->GetDevice() == saved[1]->GetDevice());
    dx = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {grad->GetDevice().type(), "Conv2dBackwardInput"}, saved[1], grad,
        input_dims_, stride_, padding_, groups_);
  }
  if (needs[1]) {
    CHECK(saved[0]);
    CHECK(grad->GetDevice() == saved[0]->GetDevice());
    dw = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {grad->GetDevice().type(), "Conv2dBackwardWeight"}, saved[0], grad,
        weight_dims_, stride_, padding_, groups_);
  }
  if (bias_ && needs.size() > 2 && needs[2]) {
    db = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {grad->GetDevice().type(), "Conv2dBackwardBias"}, grad);
  }
  if (bias_) return {dx, dw, db};
  return {dx, dw};
}
}  // namespace infini_train::autograd
