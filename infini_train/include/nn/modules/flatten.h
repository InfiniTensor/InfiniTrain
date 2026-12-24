#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::nn {

// Flattens a contiguous range of dimensions [start_dim, end_dim] (inclusive,
// supporting negative indices) into a single dimension, matching
// torch.nn.Flatten.
class Flatten : public CloneableModule<Flatten> {
 public:
  static constexpr char kType[] = "Flatten";

  explicit Flatten(int64_t start_dim = 1, int64_t end_dim = -1);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

  int64_t start_dim() const;
  int64_t end_dim() const;

 private:
  int64_t start_dim_ = 1;
  int64_t end_dim_ = -1;
};

}  // namespace infini_train::nn
