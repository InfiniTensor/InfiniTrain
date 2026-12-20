#pragma once

#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels {
// A fresh dense kernel output can be saved by the next node. Keep the
// write scoped through submission so no mutable address escapes. Legacy
// graphs retain their original pointer path and stream behavior.
template <typename Submit>
void WriteOutput(Tensor &output, Submit submit) {
  if (CurrentLayoutOptions().shared_views) {
    auto write = output.BeginWrite();
    submit(write.MutableDataPtr());
  } else {
    submit(output.DataPtr());
  }
}
}  // namespace infini_train::kernels
