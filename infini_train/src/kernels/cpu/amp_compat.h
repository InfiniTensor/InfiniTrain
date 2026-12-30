#pragma once

#include <memory>

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

inline std::shared_ptr<Tensor> ToFloat32(const std::shared_ptr<Tensor> &t) {
  if (t == nullptr || t->Dtype() == DataType::kFLOAT32) {
    return t;
  }
  return std::make_shared<Tensor>(t->To(DataType::kFLOAT32));
}

}  // namespace infini_train::kernels::cpu
