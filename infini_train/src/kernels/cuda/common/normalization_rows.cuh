#pragma once

#include <cstdint>
#include <vector>

#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cuda {

// Address a [batch, token, channel] activation or [batch, token] statistic
// relative to DataPtr(), which already includes the storage offset.
struct RowLayout {
  int64_t tokens_per_batch, batch_stride, token_stride, channel_stride;
  __device__ constexpr int64_t Base(int64_t token) const {
    return token / tokens_per_batch * batch_stride +
           token % tokens_per_batch * token_stride;
  }
};

inline RowLayout Rows(const Tensor &t) {
  return {t.Dims()[1], t.Strides()[0], t.Strides()[1],
          t.Dims().size() == 3 ? t.Strides()[2] : 0};
}

}  // namespace infini_train::kernels::cuda
