#include "infini_train/include/nn/modules/dropout.h"

#include "glog/logging.h"

#include "infini_train/include/autograd/dropout.h"

namespace infini_train::nn {
Dropout::Dropout(float p) : CloneableModule(kType), p_(p) {
  CHECK_GE(p_, 0.0f);
  CHECK_LE(p_, 1.0f);
}

std::vector<std::shared_ptr<Tensor>> Dropout::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  if (!is_training() || p_ == 0.0f) {
    return input_tensors;
  }
  return {std::make_shared<autograd::Dropout>(p_)->Apply(input_tensors)[0]};
}

float Dropout::p() const { return p_; }
}  // namespace infini_train::nn
