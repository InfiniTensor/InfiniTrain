#pragma once

#include <cstddef>
#include <cstdint>

#include "glog/logging.h"

namespace infini_train::kernels::cuda {

struct StridedLayout {
  static constexpr int kMaxRank = 8;
  int rank = 0;
  int64_t sizes[kMaxRank]{};
  int64_t strides[kMaxRank]{};

  template <typename TensorType>
  static StridedLayout From(const TensorType &tensor) {
    StridedLayout layout;
    CHECK_LE(tensor.Dims().size(), static_cast<size_t>(kMaxRank));
    layout.rank = tensor.Dims().size();
    for (int i = 0; i < layout.rank; ++i) {
      layout.sizes[i] = tensor.Dims()[i];
      layout.strides[i] = tensor.Strides()[i];
    }
    return layout;
  }

  __device__ size_t Offset(size_t index) const {
    size_t offset = 0;
    for (int i = rank - 1; i >= 0; --i) {
      offset += (index % sizes[i]) * strides[i];
      index /= sizes[i];
    }
    return offset;
  }
};

// Right-align operands to a logical domain. Collapse axes only when *every*
// operand traverses both axes with one affine stride, including broadcast.
// Keep the raw StridedLayout above for operators that address named axes.
template <int N>
struct StridedIterator {
  static constexpr int kMaxRank = StridedLayout::kMaxRank;
  int rank = 0;
  bool narrow = false;
  size_t sizes[kMaxRank]{};
  size_t strides[kMaxRank][N]{};

  template <typename TensorType>
  bool Append(const TensorType &domain, size_t axis,
              const TensorType *const (&args)[N]) {
    const size_t size = domain.Dims()[axis];
    if (size <= 1) return true;
    size_t step[N]{};
    bool join = rank > 0;
    for (int j = 0; j < N; ++j) {
      if (args[j]) {
        const auto pad = domain.Dims().size() - args[j]->Dims().size();
        if (axis >= pad && args[j]->Dims()[axis - pad] != 1) {
          step[j] = args[j]->Strides()[axis - pad];
        }
      }
      join = join && strides[rank - 1][j] / size == step[j] &&
             strides[rank - 1][j] % size == 0;
    }
    if (join) {
      sizes[rank - 1] *= size;
    } else {
      if (rank == kMaxRank) return false;
      sizes[rank++] = size;
    }
    for (int j = 0; j < N; ++j) strides[rank - 1][j] = step[j];
    return true;
  }

  // Use indices relative to DataPtr(), which already includes the view offset.
  // Bound the whole logical domain and every physical span before narrowing.
  bool Fits32() const {
    size_t count = 1, span[N]{};
    for (int i = 0; i < rank; ++i) {
      if (sizes[i] <= 1) continue;
      if (count > UINT32_MAX / sizes[i]) return false;
      count *= sizes[i];
      for (int j = 0; j < N; ++j) {
        if (strides[i][j] > (UINT32_MAX - span[j]) / (sizes[i] - 1))
          return false;
        span[j] += (sizes[i] - 1) * strides[i][j];
      }
    }
    return true;
  }

  template <typename TensorType>
  bool Init(const TensorType &domain, const TensorType *const (&args)[N]) {
    rank = 0;
    if (domain.NumElements()) {
      for (size_t i = 0; i < domain.Dims().size(); ++i) {
        if (!Append(domain, i, args)) return false;
      }
    }
    narrow = Fits32();
    return true;
  }

  template <typename TensorType>
  static StridedIterator From(const TensorType &domain,
                              const TensorType *const (&args)[N]) {
    StridedIterator result;
    CHECK(result.Init(domain, args));
    return result;
  }

  // Re-express all operands in units of one vector. Pointers must be aligned
  // separately. Do not change the layout on failure.
  bool Vectorize(size_t lanes) {
    if (rank == 0 || sizes[rank - 1] % lanes) return false;
    for (int j = 0; j < N; ++j) {
      if (strides[rank - 1][j] != 1) return false;
      for (int i = 0; i + 1 < rank; ++i) {
        if (strides[i][j] % lanes) return false;
      }
    }
    sizes[rank - 1] /= lanes;
    for (int i = 0; i + 1 < rank; ++i)
      for (int j = 0; j < N; ++j) strides[i][j] /= lanes;
    return true;
  }

  struct Offsets {
    size_t data[N];
  };

  template <typename Index>
  __device__ __forceinline__ Offsets Compute(Index index) const {
    Offsets result{};
    if (rank <= 2) {
      const Index row =
          rank == 2 ? index / static_cast<Index>(sizes[1]) : index;
      const Index col =
          rank == 2 ? index - row * static_cast<Index>(sizes[1]) : 0;
#pragma unroll
      for (int j = 0; j < N; ++j)
        result.data[j] = row * static_cast<Index>(strides[0][j]) +
                         col * static_cast<Index>(strides[1][j]);
      return result;
    }
    Index accum[N]{};
    for (int i = rank - 1; i > 0; --i) {
      const Index size = sizes[i];
      const Index q = index / size;
      const Index coord = index - q * size;
#pragma unroll
      for (int j = 0; j < N; ++j)
        accum[j] += coord * static_cast<Index>(strides[i][j]);
      index = q;
    }
#pragma unroll
    for (int j = 0; j < N; ++j)
      result.data[j] = accum[j] + index * static_cast<Index>(strides[0][j]);
    return result;
  }

  __device__ __forceinline__ Offsets At(size_t index) const {
    return narrow ? Compute(static_cast<uint32_t>(index)) : Compute(index);
  }

  __device__ __forceinline__ size_t Offset(size_t index) const {
    static_assert(N == 1);
    return At(index).data[0];
  }
};

}  // namespace infini_train::kernels::cuda
