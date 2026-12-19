#include "infini_train/include/nn/modules/add.h"

#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {

std::vector<std::shared_ptr<Tensor>> Add::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 2);
  return std::make_shared<autograd::Add>()->Apply(
      {input_tensors[0], input_tensors[1]});
}

}  // namespace infini_train::nn
