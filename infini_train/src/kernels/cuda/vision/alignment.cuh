#pragma once

#include <cstdint>
#include <memory>
#include <utility>

#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cuda {
// Tensor views may start at an element-aligned byte offset. Vector loads of
// uint4/float4 require 16 bytes. Only copy read operands, never running state.
inline void AlignVisionRead(std::shared_ptr<Tensor> &input) {
  if (!input || !(reinterpret_cast<uintptr_t>(input->DataPtr()) & 15)) return;
  auto copy = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                       input->GetDevice());
  copy->set_nhwc(input->is_nhwc());
  copy->CopyFrom(input);
  input = std::move(copy);
}
}  // namespace infini_train::kernels::cuda
