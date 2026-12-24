#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace infini_train::common {

constexpr int kMaxStridedDims = 8;

struct StridedLayoutMeta {
  int ndim = 0;
  int64_t strides[kMaxStridedDims] = {0};
  int64_t linear_strides[kMaxStridedDims] = {0};
};

// Removes size==1 dimensions and merges adjacent dimensions whose strides are
// contiguous (`eff_strides.back() == strides[i] * dims[i]`, computed with
// `__int128` to prevent signed 64-bit overflow). Returns `{1}/{0}` for 0-D
// scalars or all-singleton shapes.
inline void CollapseStridedDims(const std::vector<int64_t> &dims,
                                const std::vector<int64_t> &strides,
                                std::vector<int64_t> &eff_dims,
                                std::vector<int64_t> &eff_strides) {
  eff_dims.clear();
  eff_strides.clear();
  for (size_t i = 0; i < dims.size(); ++i) {
    if (dims[i] == 1) {
      continue;
    }
    if (!eff_dims.empty() &&
        static_cast<__int128>(eff_strides.back()) ==
            static_cast<__int128>(strides[i]) *
                static_cast<__int128>(dims[i])) {
      eff_dims.back() *= dims[i];
      eff_strides.back() = strides[i];
    } else {
      eff_dims.push_back(dims[i]);
      eff_strides.push_back(strides[i]);
    }
  }
  if (eff_dims.empty()) {
    eff_dims.push_back(1);
    eff_strides.push_back(0);
  }
}

inline std::vector<int64_t> ComputeLinearStrides(
    const std::vector<int64_t> &eff_dims) {
  const size_t ndim = eff_dims.size();
  std::vector<int64_t> linear_strides(ndim, 1);
  for (int64_t d = static_cast<int64_t>(ndim) - 2; d >= 0; --d) {
    linear_strides[static_cast<size_t>(d)] =
        linear_strides[static_cast<size_t>(d) + 1] *
        eff_dims[static_cast<size_t>(d) + 1];
  }
  return linear_strides;
}

inline StridedLayoutMeta MakeStridedLayoutMeta(
    const std::vector<int64_t> &eff_dims,
    const std::vector<int64_t> &eff_strides) {
  StridedLayoutMeta meta{};
  const size_t ndim = eff_dims.size();
  meta.ndim = static_cast<int>(ndim);
  const auto linear_strides = ComputeLinearStrides(eff_dims);
  for (size_t d = 0; d < ndim && d < static_cast<size_t>(kMaxStridedDims);
       ++d) {
    meta.strides[d] = eff_strides[d];
    meta.linear_strides[d] = linear_strides[d];
  }
  return meta;
}

}  // namespace infini_train::common
