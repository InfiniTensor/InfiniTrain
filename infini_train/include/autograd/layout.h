#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"

namespace infini_train {
class Tensor;
namespace autograd {

class Contiguous : public Function {
 public:
  static constexpr char kType[] = "ContiguousFunction";
  Contiguous();
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;
};

class Expand : public Function {
 public:
  static constexpr char kType[] = "ExpandFunction";
  explicit Expand(const std::vector<int64_t> &sizes);
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &inputs) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  std::vector<int64_t> sizes_;
  std::vector<int64_t> input_sizes_;
};
}  // namespace autograd
}  // namespace infini_train
