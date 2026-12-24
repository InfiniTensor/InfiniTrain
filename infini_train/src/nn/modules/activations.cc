#include "infini_train/include/nn/modules/activations.h"

#include <cmath>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
std::vector<std::shared_ptr<Tensor>> Sigmoid::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  return std::make_shared<autograd::Sigmoid>()->Apply(input_tensors);
}

std::vector<std::shared_ptr<Tensor>> NewGELU::Forward(
    const std::vector<std::shared_ptr<Tensor>> &x) {
  CHECK_EQ(x.size(), 1);
  return {ForwardWithDtype(x[0], std::nullopt)};
}

std::shared_ptr<Tensor> NewGELU::ForwardWithDtype(
    const std::shared_ptr<Tensor> &input, std::optional<DataType> out_dtype) {
  const DataType dtype = input->Dtype();
  const auto dev_type = input->GetDevice().type();
  const bool supported_dtype = dtype == DataType::kFLOAT32 ||
                               dtype == DataType::kBFLOAT16 ||
                               dtype == DataType::kFLOAT16;
  auto &disp = Dispatcher::Instance();
  if (supported_dtype && disp.HasKernel({dev_type, "NewGELUForward"}) &&
      disp.HasKernel({dev_type, "NewGELUBackward"})) {
    std::optional<DataType> req_dtype;
    if (out_dtype.has_value() &&
        (*out_dtype == dtype || *out_dtype == DataType::kFLOAT32)) {
      req_dtype = out_dtype;
    }
    return std::make_shared<autograd::NewGELU>(req_dtype)->Apply({input})[0];
  }
  return 0.5 * input *
         (1.0 + function::Tanh(std::sqrt(2.0 / M_PI) *
                               (input + 0.044715 * function::Pow(input, 3.0))));
}

std::vector<std::shared_ptr<Tensor>> SwiGLU::Forward(
    const std::vector<std::shared_ptr<Tensor>> &x) {
  return std::make_shared<autograd::SwiGLU>()->Apply(x);
}
}  // namespace infini_train::nn
