#pragma once

#include <memory>

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {

// The accumulation contract makes only the source read-only. Legacy
// registrations do not declare this to the dispatcher. Preserve the target
// address, which may point into a gradient bucket.
inline void AccumulateInto(const KernelFunction &kernel,
                           const std::shared_ptr<Tensor> &source, float rate,
                           const std::shared_ptr<Tensor> &target) {
  if (kernel.Capabilities().ArgumentMutability(0) == ArgMutability::kUnknown &&
      !source->IsContiguous()) {
    NoGradGuard guard;
    kernel.Call<void>(source->Contiguous(), rate, target);
    return;
  }
  kernel.Call<void>(source, rate, target);
}

}  // namespace infini_train::autograd
