#include "infini_train/include/nn/modules/pooling.h"

#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/tensor.h"

namespace infini_train::nn {

std::vector<std::shared_ptr<Tensor>> GlobalAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];
  CHECK_EQ(input->Dims().size(), 4);
  auto output = input->Mean(2, true)->Mean(3, true);
  return {output->View({input->Dims()[0], input->Dims()[1]})};
}

}  // namespace infini_train::nn
