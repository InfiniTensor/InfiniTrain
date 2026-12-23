#pragma once

#include <stdint.h>

#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {

// All three outputs feed the same attention operation. Their gradients cover
// disjoint, exhaustive intervals in the packed projection.
class QkvSplit final : public autograd::Function {
 public:
  QkvSplit(int64_t q_width, int64_t kv_width);

  static std::vector<std::shared_ptr<Tensor>> SliceParts(
      const std::shared_ptr<Tensor> &input, int64_t q_width, int64_t kv_width);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const int64_t q_width_;
  const int64_t kv_width_;
};

}  // namespace infini_train::nn
