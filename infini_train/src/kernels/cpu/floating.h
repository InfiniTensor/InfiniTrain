#pragma once
#include <memory>

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
inline bool IsLowPrecision(const std::shared_ptr<Tensor> &tensor) {
  return tensor && (tensor->Dtype() == DataType::kBFLOAT16 ||
                    tensor->Dtype() == DataType::kFLOAT16);
}

inline std::shared_ptr<Tensor> Convert(const std::shared_ptr<Tensor> &tensor,
                                       DataType dtype = DataType::kFLOAT32) {
  if (!tensor || tensor->Dtype() == dtype) return tensor;
  return std::make_shared<Tensor>(tensor->ToData(dtype));
}
}  // namespace infini_train::kernels::cpu
