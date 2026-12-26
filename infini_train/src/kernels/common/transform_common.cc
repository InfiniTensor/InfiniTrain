#include "infini_train/src/kernels/common/transform_common.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/tensor_access.h"

namespace infini_train::kernels {

std::shared_ptr<Tensor> ReshapeContiguous(const std::shared_ptr<Tensor>& input,
                                          const std::vector<int64_t>& dims) {
  if (!input || input->NumElements() != layout::Numel(dims))
    throw std::invalid_argument("NoOp must preserve the element count");
  if (!input->NumElements())
    return TensorAccess::Alias(*input, dims, layout::ContiguousStrides(dims));
  return std::make_shared<Tensor>(*input, 0, dims);
}

std::shared_ptr<Tensor> JoinSplitGradients(
    const std::vector<int64_t>& input_dims, int64_t split_size, int dim,
    const std::vector<std::shared_ptr<Tensor>>& grad_outputs) {
  const auto axis = layout::NormalizeDim(dim, input_dims.size());
  int64_t remaining = input_dims[axis];
  if (split_size <= 0 || remaining < 0)
    throw std::invalid_argument("Invalid SplitBackward size or extent");
  // Splitting an empty dimension still returns a single empty tensor.
  const size_t count = remaining ? 1 + (remaining - 1) / split_size : 1;
  if (grad_outputs.size() != count || !grad_outputs.front())
    throw std::invalid_argument("SplitBackward gradient count mismatch");
  const auto& first = grad_outputs.front();
  auto shape = input_dims;
  for (const auto& grad : grad_outputs) {
    shape[axis] = std::min(split_size, remaining);
    if (!grad || grad->Dims() != shape || grad->Dtype() != first->Dtype() ||
        grad->GetDevice() != first->GetDevice())
      throw std::invalid_argument("Incompatible SplitBackward gradient");
    remaining -= shape[axis];
  }
  // The legacy autograd path has already filled unused gradients with zeros.
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {first->GetDevice().type(), "ConcatForward"}, grad_outputs, axis);
}

}  // namespace infini_train::kernels
