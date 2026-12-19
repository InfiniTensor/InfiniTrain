#include "infini_train/include/nn/modules/relu.h"

#include <memory>
#include <vector>

#include "infini_train/include/autograd/relu.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
std::vector<std::shared_ptr<Tensor>> ReLU::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return std::make_shared<autograd::ReLU>()->Apply({input_tensors[0]});
}
}  // namespace infini_train::nn
