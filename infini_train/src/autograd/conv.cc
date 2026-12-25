#include "infini_train/include/autograd/conv.h"

#include <limits>
#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
namespace {
int64_t OutputSize(int64_t input, int64_t kernel, int64_t stride,
                   int64_t padding) {
  CHECK_LE(padding, (std::numeric_limits<int64_t>::max() - input) / 2);
  const auto padded = input + 2 * padding;
  CHECK_GE(padded, kernel) << "Conv2d kernel exceeds padded input";
  return (padded - kernel) / stride + 1;
}
}  // namespace

Conv2d::Conv2d(int64_t stride, int64_t padding, int64_t groups)
    : Function("Conv2dFunction"),
      geometry_{{}, {}, {}, stride, padding, groups} {
  CHECK_GT(stride, 0);
  CHECK_GE(padding, 0);
  CHECK_GT(groups, 0);
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK(inputs.size() == 2 || inputs.size() == 3);
  const auto &input = inputs[0];
  const auto &weight = inputs[1];
  for (const auto &tensor : inputs) {
    CHECK(tensor);
    CHECK(tensor->Dtype() == DataType::kFLOAT32) << "Conv2d requires float32";
    CHECK(tensor->GetDevice() == input->GetDevice());
    CHECK(tensor->IsContiguous()) << "Conv2d requires contiguous tensors";
  }
  geometry_.input = input->Dims();
  geometry_.weight = weight->Dims();
  const auto &input_dims = geometry_.input;
  const auto &weight_dims = geometry_.weight;
  CHECK_EQ(input_dims.size(), 4) << "Conv2d requires NCHW input";
  CHECK_EQ(weight_dims.size(), 4);
  for (auto dim : input_dims) {
    CHECK_GT(dim, 0);
  }
  for (auto dim : weight_dims) {
    CHECK_GT(dim, 0);
  }
  CHECK_EQ(input_dims[1] % geometry_.groups, 0);
  CHECK_EQ(input_dims[1] / geometry_.groups, weight_dims[1]);
  CHECK_EQ(weight_dims[0] % geometry_.groups, 0);
  const auto bias = inputs.size() == 3 ? inputs[2] : nullptr;
  if (bias) {
    CHECK(bias->Dims() == std::vector<int64_t>{weight_dims[0]});
  }
  geometry_.output = {input_dims[0], weight_dims[0],
                      OutputSize(input_dims[2], weight_dims[2],
                                 geometry_.stride, geometry_.padding),
                      OutputSize(input_dims[3], weight_dims[3],
                                 geometry_.stride, geometry_.padding)};
  return {Dispatcher::Instance()
              .Call<std::shared_ptr<Tensor>, const std::shared_ptr<Tensor> &,
                    const std::shared_ptr<Tensor> &,
                    const std::shared_ptr<Tensor> &, const Conv2dGeometry &>(
                  {input->GetDevice().type(), "Conv2dForward"}, input, weight,
                  bias, geometry_)};
}

void Conv2d::SetupContext(const std::vector<std::shared_ptr<Tensor>> &inputs,
                          const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &needs = ctx_.needs_input_grad();
  if (!needs.empty() && (needs[0] || needs[1])) {
    ctx_.SaveForBackward(
        {needs[1] ? inputs[0] : nullptr, needs[0] ? inputs[1] : nullptr});
  }
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &needs = ctx_.needs_input_grad();
  const auto saved = ctx_.GetSavedTensors();
  const auto &grad_output = grad_outputs.front();
  CHECK(grad_output->IsContiguous());
  return Dispatcher::Instance()
      .Call<std::vector<std::shared_ptr<Tensor>>,
            const std::shared_ptr<Tensor> &, const std::shared_ptr<Tensor> &,
            const std::shared_ptr<Tensor> &, const Conv2dGeometry &,
            const std::vector<bool> &>(
          {grad_output->GetDevice().type(), "Conv2dBackward"}, grad_output,
          saved.empty() ? nullptr : saved[0],
          saved.empty() ? nullptr : saved[1], geometry_, needs);
}
}  // namespace infini_train::autograd
