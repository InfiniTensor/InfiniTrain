#include "infini_train/include/autograd/layout.h"

#include <stddef.h>

#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::autograd {
Contiguous::Contiguous() : Function(kType) {}

std::vector<std::shared_ptr<Tensor>> Contiguous::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  return {inputs.at(0)->DenseCopy()};
}

std::vector<std::shared_ptr<Tensor>> Contiguous::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return {grad_outputs.at(0)->Detach()};
}

Expand::Expand(const std::vector<int64_t> &sizes)
    : Function(kType), sizes_(sizes) {}

std::vector<std::shared_ptr<Tensor>> Expand::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  const auto &input = inputs.at(0);
  input_sizes_ = input->Dims();
  return {std::make_shared<Tensor>(*input, input->Layout().Expand(sizes_))};
}

std::vector<std::shared_ptr<Tensor>> Expand::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto grad = grad_outputs.at(0);
  const size_t padding = grad->Dims().size() - input_sizes_.size();
  for (size_t dim = 0; dim < grad->Dims().size(); ++dim) {
    if (dim < padding ||
        (input_sizes_[dim - padding] == 1 && grad->Dims()[dim] != 1))
      grad = grad->Sum(dim, true);
  }
  return {grad->Reshape(input_sizes_)};
}
}  // namespace infini_train::autograd
