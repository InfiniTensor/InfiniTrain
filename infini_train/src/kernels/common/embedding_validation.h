#pragma once

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/tensor_access.h"

namespace infini_train::detail {

inline void ValidateEmbeddingAccumulation(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &grad_weight) {
  if (!input || !grad_output || !grad_weight ||
      input->Dtype() != DataType::kINT64 ||
      !IsFloatingPointDType(grad_output->Dtype()) ||
      grad_weight->Dtype() != grad_output->Dtype() ||
      input->GetDevice() != grad_weight->GetDevice() ||
      grad_output->GetDevice() != grad_weight->GetDevice())
    throw std::invalid_argument("Invalid embedding gradient dtype or device");
  const auto &dims = grad_output->Dims();
  if (input->Dims().empty() || grad_weight->Dims().size() != 2 ||
      dims.size() != input->Dims().size() + 1 ||
      dims.back() != grad_weight->Dims()[1] ||
      !std::equal(input->Dims().begin(), input->Dims().end(), dims.begin()))
    throw std::invalid_argument("Embedding gradient shape mismatch");
  if (!grad_weight->IsContiguous() || grad_weight->HasInternalOverlap() ||
      TensorAccess::StorageRangesOverlap(*input, *grad_weight) ||
      TensorAccess::StorageRangesOverlap(*grad_output, *grad_weight))
    throw std::invalid_argument("Invalid embedding gradient destination");
}

}  // namespace infini_train::detail
