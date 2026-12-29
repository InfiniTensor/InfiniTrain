#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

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

enum class MatmulOp { kForward, kBackwardInput, kBackwardOther };

struct MatmulShape {
  int64_t m, k, n;
  int batches;
};

inline int CheckedGemmInt(int64_t value) {
  CHECK_GE(value, 0);
  CHECK_LE(value, std::numeric_limits<int>::max());
  return static_cast<int>(value);
}

// In backward the saved shape supplies the missing operand of X @ Y = Z.
inline MatmulShape CheckedMatmulShape(const Tensor &operand,
                                      const Tensor &second, MatmulOp op,
                                      const std::vector<int64_t> &saved = {},
                                      bool time_major = false) {
  CHECK(operand.GetDevice() == second.GetDevice());
  CHECK(operand.Dtype() == DataType::kFLOAT32 ||
        operand.Dtype() == DataType::kFLOAT16 ||
        operand.Dtype() == DataType::kBFLOAT16);
  const bool backward = op != MatmulOp::kForward;
  if (backward) {
    CHECK(IsFloatingPointDType(second.Dtype()));
  } else {
    CHECK(operand.Dtype() == second.Dtype());
  }
  const auto &x = op == MatmulOp::kBackwardInput ? saved : operand.Dims();
  const auto &y = op == MatmulOp::kBackwardOther
                      ? saved
                      : (backward ? operand.Dims() : second.Dims());
  const auto &z = second.Dims();
  const auto rank = x.size();
  CHECK_GE(rank, 2u);
  CHECK_EQ(y.size(), rank);
  CHECK_EQ(z.size(), rank);
  if (time_major) CHECK(rank == 4 || rank == 5);
  const auto m = x[rank - 2], k = x.back(), n = y.back();
  CHECK_EQ(k, y[rank - 2]);
  if (backward) {
    CHECK_EQ(m, z[rank - 2]);
    CHECK_EQ(n, z.back());
  }
  bool empty = !m || !k || !n;
  for (size_t i = 0; i < rank - 2; ++i) {
    CHECK_EQ(x[i], y[i]);
    if (backward) CHECK_EQ(x[i], z[i]);
    empty |= x[i] == 0;
  }
  if (empty) return {m, k, n, 0};
  CheckedGemmInt(m);
  CheckedGemmInt(k);
  CheckedGemmInt(n);
  int batches = 1;
  for (size_t i = 0; i < rank - 2; ++i) {
    CHECK_LE(x[i], std::numeric_limits<int>::max() / batches);
    batches *= static_cast<int>(x[i]);
  }
  if (time_major) CheckedGemmInt(n * (batches / x[0]));
  return {m, k, n, batches};
}

inline constexpr int kFillThreads = 256;

inline int FillBlocks(size_t count) {
  if (!count) return 0;
  return static_cast<int>(
      std::min<size_t>(1 + (count - 1) / kFillThreads, 65535));
}

template <size_t Capacity>
bool CanFillInParallel(int rank, const int64_t (&sizes)[Capacity],
                       const int64_t (&strides)[Capacity]) {
  if (!rank) return true;
  std::array<int, Capacity> order{};
  std::iota(order.begin(), order.begin() + rank, 0);
  std::sort(order.begin(), order.begin() + rank, [&](int left, int right) {
    return strides[left] < strides[right];
  });
  size_t span = 1;
  for (int index = 0; index < rank; ++index) {
    const int axis = order[index];
    if (sizes[axis] <= 1) continue;
    const auto step = static_cast<size_t>(strides[axis]);
    if (step < span) return false;
    span += static_cast<size_t>(sizes[axis] - 1) * step;
  }
  return true;
}
}  // namespace infini_train::kernels::cuda
