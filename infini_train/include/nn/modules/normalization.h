#pragma once

#include <stdint.h>

#include <memory>
#include <optional>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
enum class DataType : int8_t;
}  // namespace infini_train

namespace infini_train::nn {
class LayerNorm : public CloneableModule<LayerNorm> {
 public:
  static constexpr char kType[] = "LayerNorm";
  static constexpr char kParamWeightName[] = "weight";
  static constexpr char kParamBiasName[] = "bias";

  LayerNorm(const std::vector<int64_t> &normalized_shape, float eps = 1e-5f,
            Device device = Device());
  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  std::shared_ptr<Tensor> ForwardWithDtype(const std::shared_ptr<Tensor> &input,
                                           std::optional<DataType> out_dtype);
  float eps() const;

 private:
  void ResetParameters();

  const float eps_ = 1e-5f;
};

class RMSNorm : public CloneableModule<RMSNorm> {
 public:
  static constexpr char kType[] = "RMSNorm";
  static constexpr char kParamWeightName[] = "weight";

  explicit RMSNorm(int64_t dim, float eps = 1e-6f, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &x) override;
  std::shared_ptr<Tensor> ForwardWithDtype(const std::shared_ptr<Tensor> &input,
                                           std::optional<DataType> out_dtype);
  float eps() const;

 private:
  float eps_ = 1e-5f;
};
}  // namespace infini_train::nn
