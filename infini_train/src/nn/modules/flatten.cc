#include "infini_train/include/nn/modules/flatten.h"

#include "infini_train/include/autograd/flatten.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {

std::vector<std::shared_ptr<Tensor>> Flatten::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  return std::make_shared<autograd::Flatten>()->Apply({input_tensors[0]});
}

}  // namespace infini_train::nn
