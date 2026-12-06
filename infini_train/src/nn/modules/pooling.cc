#include "infini_train/include/nn/modules/pooling.h"

#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/vision.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
MaxPool2d::MaxPool2d(int64_t kernel_size, int64_t stride, int64_t padding,
                     Device device)
    : CloneableModule(kType),
      kernel_size_(kernel_size),
      stride_(stride == 0 ? kernel_size : stride),
      padding_(padding) {
  CHECK_GT(kernel_size, 0);
  CHECK_GT(stride_, 0);
  CHECK_GE(padding, 0);
  device_ = device;
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto outputs =
      std::make_shared<autograd::MaxPool2d>(kernel_size_, stride_, padding_)
          ->Apply(input_tensors);
  return {outputs[0]};
}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  CHECK_EQ(input->Dims().size(), 4);
  auto pooled = input->Mean(2)->Mean(2);  // [N, C]
  return {pooled->Unsqueeze(2)->Unsqueeze(3)};
}

std::vector<std::shared_ptr<Tensor>> Flatten::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  return {input_tensors[0]->Flatten(start_)};
}
}  // namespace infini_train::nn
