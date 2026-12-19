#include "infini_train/include/nn/modules/maxpool2d.h"

#include <memory>
#include <vector>

#include "infini_train/include/autograd/maxpool2d.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
MaxPool2d::MaxPool2d(std::vector<int64_t> kernel_size, int64_t stride,
                     int64_t padding, Device device)
    : CloneableModule(kType) {
  CHECK_GE(kernel_size.size(), 1);
  kH_ = kernel_size[0];
  kW_ = kernel_size.size() > 1 ? kernel_size[1] : kernel_size[0];
  // PyTorch convention: stride defaults to kernel_size when not specified.
  stride_ = (stride == 0) ? kH_ : stride;
  padding_ = padding;
  device_ = device;
  // No parameters to register — MaxPool2d has no learnable weights.
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return std::make_shared<autograd::MaxPool2d>(kH_, kW_, stride_, padding_)
      ->Apply({input_tensors[0]});
}
}  // namespace infini_train::nn
