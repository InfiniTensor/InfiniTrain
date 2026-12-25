#include "infini_train/include/nn/modules/flatten.h"

#include <cstdint>
#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/tensor.h"

namespace infini_train::nn {

Flatten::Flatten(int64_t start_dim, int64_t end_dim)
    : CloneableModule(kType), start_dim_(start_dim), end_dim_(end_dim) {}

std::vector<std::shared_ptr<Tensor>> Flatten::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1)
      << "Flatten::Forward expects exactly 1 input tensor";
  return {input_tensors[0]->Flatten(start_dim_, end_dim_)};
}

int64_t Flatten::start_dim() const { return start_dim_; }

int64_t Flatten::end_dim() const { return end_dim_; }

}  // namespace infini_train::nn
