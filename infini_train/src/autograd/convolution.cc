#include "infini_train/include/autograd/convolution.h"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
Conv2d::Conv2d(std::array<int64_t, 2> stride, std::array<int64_t, 2> padding,
               int64_t groups)
    : Function(kType), stride_(stride), padding_(padding), groups_(groups) {}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK(inputs.size() == 2 || inputs.size() == 3);
  const auto input =
      (inputs[0]->IsContiguous() ? inputs[0] : inputs[0]->Contiguous());
  const auto bias = inputs.size() == 3 ? inputs[2] : nullptr;
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {input->GetDevice().type(), "Conv2dForward"}, input,
      (inputs[1]->IsContiguous() ? inputs[1] : inputs[1]->Contiguous()), bias,
      stride_, padding_, groups_)};
}

void Conv2d::SetupContext(const std::vector<std::shared_ptr<Tensor>> &inputs,
                          const std::vector<std::shared_ptr<Tensor>> &) {
  ctx_.SaveForBackward({inputs[0], inputs[1]});
  has_bias_ = inputs.size() == 3;
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto saved = ctx_.GetSavedTensors();
  CHECK_EQ(saved.size(), 2);
  const auto &needs = ctx_.needs_input_grad();
  CHECK_EQ(needs.size(), has_bias_ ? 3 : 2);
  const std::array<bool, 3> requested{needs[0], needs[1],
                                      has_bias_ && needs[2]};
  auto gradients =
      Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
          {grad_outputs[0]->GetDevice().type(), "Conv2dBackward"},
          (saved[0]->IsContiguous() ? saved[0] : saved[0]->Contiguous()),
          (saved[1]->IsContiguous() ? saved[1] : saved[1]->Contiguous()),
          (grad_outputs[0]->IsContiguous() ? grad_outputs[0]
                                           : grad_outputs[0]->Contiguous()),
          stride_, padding_, groups_, requested);
  gradients.resize(needs.size());
  return gradients;
}
}  // namespace infini_train::autograd
