#pragma once

#include <cstdint>
#include <initializer_list>

#include "glog/logging.h"

#include "infini_train/include/tensor.h"

namespace infini_train::kernels {

inline int64_t LayerNormWidth(const Tensor &input, const Tensor &weight,
                              const Tensor &bias) {
  CHECK(!input.Dims().empty());
  const auto width = input.Dims().back();
  // Preserve the original feature-axis bound when generalizing input rank.
  // A parameter's total element count alone can hide a shorter first axis.
  for (const auto *parameter : {&weight, &bias}) {
    CHECK(!parameter->Dims().empty() && parameter->Dims().front() >= width)
        << "LayerNorm parameter is shorter than the feature dimension";
    CHECK_LE(width, parameter->NumElements());
  }
  return width;
}

}  // namespace infini_train::kernels
