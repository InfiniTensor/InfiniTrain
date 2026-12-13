#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cuda {
inline constexpr int kCrossEntropyThreads = 256;

#ifdef __CUDACC__
__host__ __device__
#endif
    inline bool
    ValidCrossEntropyLabel(int64_t value, int classes) {
  return value >= 0 && value < classes;
}

struct CrossEntropyShape {
  int rows;
  int classes;
};

inline CrossEntropyShape CheckedCrossEntropyShape(
    const Tensor &input, const Tensor &target, const Tensor *grad = nullptr) {
  CHECK(input.GetDevice() == target.GetDevice());
  CHECK(IsFloatingPointDType(input.Dtype()));
  CHECK(target.Dtype() == DataType::kUINT8 ||
        target.Dtype() == DataType::kINT64);
  if (grad) {
    CHECK(grad->Dims().empty()) << "Expected scalar gradient";
    CHECK(grad->GetDevice() == input.GetDevice());
    CHECK(IsFloatingPointDType(grad->Dtype()));
  }
  CHECK_GE(input.Dims().size(), 2u);
  const auto classes = input.Dims().back();
  CHECK_GT(classes, 0);
  CHECK_LE(classes,
           std::numeric_limits<int>::max() - (kCrossEntropyThreads - 1));
  const auto rows = input.NumElements() / static_cast<size_t>(classes);
  CHECK_GT(rows, 0u);
  CHECK_LE(rows, static_cast<size_t>(std::numeric_limits<int>::max()));
  CHECK_EQ(target.NumElements(), rows);
  return {static_cast<int>(rows), static_cast<int>(classes)};
}

inline constexpr int kFillThreads = 256;

inline int FillBlocks(size_t count) {
  if (!count) return 0;
  return static_cast<int>(
      std::min<size_t>(1 + (count - 1) / kFillThreads, 65535));
}
}  // namespace infini_train::kernels::cuda
