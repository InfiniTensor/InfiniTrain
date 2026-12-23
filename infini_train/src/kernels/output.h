#pragma once

#include <optional>
#include <stdexcept>
#include <utility>

#include "infini_train/include/datatype.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/layout_dispatch.h"

namespace infini_train::kernels {
// Keep dense reads leased until the kernel has been submitted. Use the
// const accessor even in legacy mode and retain its contiguity check.
struct DenseInput {
  std::optional<LayoutRead> lease;
  const void *data = lease ? lease->Data() : nullptr;
};

[[nodiscard]] inline DenseInput ReadDense(const Tensor *tensor) {
  if (!tensor) return {std::nullopt, nullptr};
  if (!tensor->IsContiguous()) return {std::nullopt, tensor->DataPtr()};
  if (const auto *read = LayoutRead::Find(tensor))
    return {std::nullopt, read->Data()};
  if (!CurrentLayoutOptions().shared_views)
    return {std::nullopt, tensor->DataPtr()};
  return {std::optional<LayoutRead>(std::in_place, *tensor)};
}

[[nodiscard]] inline DenseInput ReadDense(const Tensor *tensor,
                                          DataType expected) {
  if (tensor && tensor->Dtype() != expected)
    throw std::invalid_argument("unexpected dense kernel input dtype");
  return ReadDense(tensor);
}

// A fresh dense kernel output can be saved by the next node, including across
// a shared_views=false -> shared_views=true boundary. Always scope the write
// through BeginDenseWrite so no mutable address escapes and externally_mutable_
// stays false.
template <typename Submit>
void WriteOutput(Tensor &output, Submit submit) {
  auto write = output.BeginDenseWrite();
  submit(write.MutableDataPtr());
}

// Legacy-ABI in-place kernels (Fill, AccumulateGrad) may run either inside an
// enclosing TensorAccess + LegacyArgument scope (Tensor::Fill,
// AccumulateGradient, ScaleGradient) or directly via Dispatcher.
template <typename Submit>
void WriteTarget(Tensor &target, Submit submit) {
  if (IsLegacyArgument(&target)) {
    submit(target.DataPtr());
  } else {
    auto write = target.BeginWrite();
    submit(write.MutableDataPtr());
  }
}
}  // namespace infini_train::kernels
