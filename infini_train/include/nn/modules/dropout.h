#pragma once

#include <memory>
#include <vector>

#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::nn {
class Dropout : public CloneableModule<Dropout> {
 public:
  static constexpr char kType[] = "Dropout";

  explicit Dropout(float p = 0.5f);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

  float p() const;

 private:
  const float p_ = 0.5f;
};
}  // namespace infini_train::nn
