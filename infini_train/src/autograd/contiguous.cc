#include "infini_train/include/autograd/contiguous.h"

#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/tensor.h"

namespace infini_train::autograd {
Contiguous::Contiguous() : Function(kType) {}

std::vector<std::shared_ptr<Tensor>> Contiguous::Forward(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  CHECK_EQ(inputs.size(), 1);
  auto output = std::make_shared<Tensor>(inputs[0]->Dims(), inputs[0]->Dtype(),
                                         inputs[0]->GetDevice());
  output->CopyFrom(inputs[0]);
  return {output};
}

std::vector<std::shared_ptr<Tensor>> Contiguous::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grads) {
  CHECK_EQ(grads.size(), 1);
  return {grads[0]};
}
}  // namespace infini_train::autograd
