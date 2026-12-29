#pragma once

#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <tuple>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/layout_dispatch.h"

namespace infini_train::kernels {
using NormTensor = std::shared_ptr<Tensor>;
using NormTriple = std::tuple<NormTensor, NormTensor, NormTensor>;

// Validate at the registered kernel boundary, including direct dispatcher
// calls. Both backends normalize exactly one trailing axis of [B,T,H].
inline void CheckLayerNorm(LayoutPlan &plan, const Tensor &x, const Tensor &w,
                           const Tensor &b) {
  const auto &dims = x.Dims();
  if (dims.size() != 3 || dims.back() == 0 || w.Dims().size() != 1 ||
      w.Dims()[0] != dims.back() || b.Dims() != w.Dims())
    plan.Reject("incompatible_shape");
  const auto dtype = x.Dtype();
  if (w.Dtype() != dtype || b.Dtype() != dtype ||
      (dtype != DataType::kFLOAT32 &&
       !(x.GetDevice().IsCUDA() &&
         (dtype == DataType::kFLOAT16 || dtype == DataType::kBFLOAT16))))
    plan.Reject("unsupported_dtype");
  if (x.GetDevice() != b.GetDevice()) plan.Reject("device_mismatch");
  if (x.NumElements() > INT32_MAX || dims.back() > INT32_MAX - 256)
    plan.Reject("kernel_size_limit");
}

inline NormTriple PrepareLayerNorm(LayoutPlan &plan, const NormTensor &x,
                                   const NormTensor &w, const NormTensor &b) {
  plan.PlanLayout({{*x, LayoutRole::kRead},
                   {*w, LayoutRole::kRead},
                   {*b, LayoutRole::kRead}},
                  "LayerNormForward", "LayerNormForward", true);
  CheckLayerNorm(plan, *x, *w, *b);
  return {plan.PrepareRead(x, 0), plan.PrepareRead(w, 1),
          plan.PrepareRead(b, 2)};
}

inline NormTriple PrepareLayerNormBackward(
    LayoutPlan &plan, const NormTensor &x, const NormTensor &w,
    const NormTensor &b, const NormTensor &mean, const NormTensor &rstd,
    const NormTensor &dy) {
  // dB is a sum of dY. Bias provides metadata only, never pack its values.
  plan.PlanLayout({{*x, LayoutRole::kRead},
                   {*w, LayoutRole::kRead},
                   {*dy, LayoutRole::kRead},
                   {*mean, LayoutRole::kRead},
                   {*rstd, LayoutRole::kRead}},
                  "LayerNormBackward", "LayerNormBackward", true);
  CheckLayerNorm(plan, *x, *w, *b);
  if (dy->Dims() != x->Dims() || dy->Dtype() != x->Dtype())
    plan.Reject("gradient_mismatch");
  const std::vector<int64_t> rows{x->Dims()[0], x->Dims()[1]};
  for (const auto &stat : {mean, rstd}) {
    if (stat->Dims() != rows || stat->Dtype() != DataType::kFLOAT32 ||
        !stat->IsContiguous())
      plan.Reject("invalid_saved_statistics");
  }
  return {plan.PrepareRead(x, 0), plan.PrepareRead(w, 1),
          plan.PrepareRead(dy, 2)};
}
}  // namespace infini_train::kernels
