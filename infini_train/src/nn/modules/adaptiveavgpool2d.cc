#include "infini_train/include/nn/modules/adaptiveavgpool2d.h"

#include <memory>
#include <vector>

#include "infini_train/include/autograd/adaptiveavgpool2d.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
AdaptiveAvgPool2d::AdaptiveAvgPool2d(int64_t output_size, Device device)
    : CloneableModule(kType), output_size_(output_size) {
  device_ = device;
  // No parameters to register — AdaptiveAvgPool2d has no learnable weights.
}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return std::make_shared<autograd::AdaptiveAvgPool2d>(output_size_)
      ->Apply({input_tensors[0]});
}
}  // namespace infini_train::nn
