#include "infini_train/include/nn/modules/pooling.h"

#include <ostream>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
AdaptiveAvgPool2d::AdaptiveAvgPool2d(int64_t output_size)
    : CloneableModule(kType) {
  CHECK_EQ(output_size, 1) << "AdaptiveAvgPool2d only supports output size 1";
}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors.front();
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4) << "AdaptiveAvgPool2d requires NCHW input";
  CHECK_GT(dims[0], 0);
  CHECK_GT(dims[1], 0);
  CHECK_GT(dims[2], 0);
  CHECK_GT(dims[3], 0);
  CHECK(input->Dtype() == DataType::kFLOAT32)
      << "AdaptiveAvgPool2d requires float32";
  return {input->Flatten(2)->Mean(2, true)->View({dims[0], dims[1], 1, 1})};
}
}  // namespace infini_train::nn
