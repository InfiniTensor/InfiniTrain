#pragma once

#include <cstddef>
#include <cstdint>

namespace infini_train {
class Tensor;
namespace common {

constexpr int kMaxTensorIndexDims = 16;
struct TensorIndex {
  int rank = 0;
  bool contiguous = true;
  int64_t sizes[kMaxTensorIndexDims]{};
  int64_t strides[kMaxTensorIndexDims]{};
};

TensorIndex MakeTensorIndex(const Tensor &tensor);

#ifdef __CUDACC__
__host__ __device__
#endif
    inline size_t
    TensorIndexOffset(const TensorIndex &index, size_t linear) {
  if (index.contiguous) return linear;
  size_t offset = 0;
  for (int dim = index.rank - 1; dim >= 0; --dim) {
    offset += (linear % index.sizes[dim]) * index.strides[dim];
    linear /= index.sizes[dim];
  }
  return offset;
}

}  // namespace common
}  // namespace infini_train
