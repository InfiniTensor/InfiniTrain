#pragma once
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
enum class DataType : int8_t;
}

namespace infini_train::nn {
class BatchNorm2d : public CloneableModule<BatchNorm2d> {
 public:
  static constexpr char kType[] = "BatchNorm2d";
  using Module::To;
  void To(DataType dtype) override;
  explicit BatchNorm2d(int64_t channels, double eps = 1e-5,
                       float momentum = 0.1f, Device device = Device());
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>>& inputs) override;

 private:
  double eps_;
  float momentum_;
};
}  // namespace infini_train::nn
