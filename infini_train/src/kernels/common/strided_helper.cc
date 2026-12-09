#include "infini_train/src/kernels/common/strided_helper.h"

#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <string>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/strided_feedback.h"

namespace infini_train::kernels::strided {

std::shared_ptr<Tensor> EnsureContiguousWithFeedback(
    const std::shared_ptr<Tensor> &t, const std::string &op_name,
    const std::string &reason) {
  if (t == nullptr || t->IsContiguous()) {
    return t;
  }
  infini_train::utils::StridedFeedback::Instance().RecordFallback(
      op_name, reason, t->Dims(), t->Strides());
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {t->GetDevice().type(), "ContiguousForward"}, t);
}

bool HasBroadcastZeroStride(const Tensor &tensor) {
  const auto &dims = tensor.Dims();
  const auto &strides = tensor.Strides();
  for (size_t i = 0; i < dims.size(); ++i) {
    if (dims[i] > 1 && strides[i] == 0) {
      return true;
    }
  }
  return false;
}

int64_t ComputeStridedElementOffset(int64_t linear_idx,
                                    const std::vector<int64_t> &dims,
                                    const std::vector<int64_t> &strides) {
  int64_t offset = 0;
  int64_t rem = linear_idx;
  for (int64_t d = static_cast<int64_t>(dims.size()) - 1; d >= 0; --d) {
    const int64_t dim = dims[d];
    if (dim <= 1) {
      continue;
    }
    const int64_t coord = rem % dim;
    rem /= dim;
    offset += coord * strides[d];
  }
  return offset;
}

}  // namespace infini_train::kernels::strided
