#include "infini_train/include/nn/modules/loss.h"

#include <memory>
#include <vector>

#include "infini_train/include/autograd/loss.h"

namespace infini_train::nn {
std::vector<std::shared_ptr<Tensor>> CrossEntropyLoss::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  if (input_tensors.size() == 2 && input_tensors[0] && input_tensors[1] &&
      autograd::CompactCrossEntropy::Supports(*input_tensors[0],
                                              *input_tensors[1])) {
    auto outputs =
        std::make_shared<autograd::CompactCrossEntropy>()->Apply(input_tensors);
    return {outputs[0]};
  }
  return std::make_shared<autograd::CrossEntropy>()->Apply(input_tensors);
}
}  // namespace infini_train::nn
