#include "infini_train/include/nn/modules/relu6.h"

#include <memory>
#include <vector>

#include "infini_train/include/autograd/relu6.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
std::vector<std::shared_ptr<Tensor>> ReLU6::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return std::make_shared<autograd::ReLU6>()->Apply({input_tensors[0]});
}
}  // namespace infini_train::nn
