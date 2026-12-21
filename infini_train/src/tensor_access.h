#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/src/view_geometry.h"

namespace infini_train {

class Tensor;
class TensorBuffer;

// Storage operations used by layout implementations and mutating kernels.
class TensorAccess {
 public:
  static std::shared_ptr<Tensor> Alias(
      const Tensor &tensor, const std::vector<int64_t> &dims,
      const std::vector<int64_t> &strides,
      RelativeElementOffset relative_offset = {});
  static void BumpVersion(Tensor &tensor);
  // Fork before creating aliases of a disjoint region of the root buffer.
  static void ForkVersionDomain(Tensor &view);
  static bool StorageRangesOverlap(const Tensor &lhs, const Tensor &rhs);
  static bool HasUniqueStorage(const Tensor &tensor);
  static std::weak_ptr<const TensorBuffer> WeakStorage(const Tensor &tensor);
  static std::shared_ptr<const std::atomic<uint64_t>> VersionCounter(
      const Tensor &tensor);
};

}  // namespace infini_train
