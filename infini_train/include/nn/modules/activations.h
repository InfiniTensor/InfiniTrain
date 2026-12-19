#pragma once

#include <stdint.h>

#include <memory>
#include <optional>
#include <vector>

#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
enum class DataType : int8_t;
}  // namespace infini_train

namespace infini_train::nn {
class Sigmoid : public CloneableModule<Sigmoid> {
 public:
  static constexpr char kType[] = "Sigmoid";
  Sigmoid() : CloneableModule(kType) {}
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
};

class NewGELU : public CloneableModule<NewGELU> {
 public:
  static constexpr char kType[] = "NewGELU";
  NewGELU() : CloneableModule(kType) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &x) override;
  std::shared_ptr<Tensor> ForwardWithDtype(const std::shared_ptr<Tensor> &input,
                                           std::optional<DataType> out_dtype);
};

class SwiGLU : public CloneableModule<SwiGLU> {
 public:
  static constexpr char kType[] = "SwiGLU";
  SwiGLU() : CloneableModule(kType) {}

  // The last input dimension is packed as [gate, up], matching Megatron-LM.
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &x) override;
};
}  // namespace infini_train::nn
