#include "infini_train/include/common/tensor_index.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "infini_train/include/tensor.h"

namespace infini_train::common {
TensorIndex MakeTensorIndex(const Tensor &tensor) {
  if (tensor.Dims().size() > kMaxTensorIndexDims)
    throw std::invalid_argument(
        "Strided kernels support at most 16 dimensions");
  TensorIndex result;
  result.rank = tensor.Dims().size();
  result.contiguous = tensor.IsContiguous();
  std::copy(tensor.Dims().begin(), tensor.Dims().end(), result.sizes);
  std::copy(tensor.Strides().begin(), tensor.Strides().end(), result.strides);
  return result;
}
}  // namespace infini_train::common
