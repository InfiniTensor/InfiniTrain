#include "infini_train/include/stride_utils.h"

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <utility>

#include "glog/logging.h"

namespace infini_train {

int64_t ComputeNumElements(const std::vector<int64_t> &dims) {
  int64_t numel = 1;
  for (int64_t d : dims) {
    CHECK_GE(d, 0) << "Dimension size must be non-negative, got " << d;
    numel *= d;
  }
  return numel;
}

std::vector<int64_t> ComputeContiguousStrides(
    const std::vector<int64_t> &dims) {
  std::vector<int64_t> strides(dims.size(), 1);
  int64_t stride = 1;
  for (int64_t i = static_cast<int64_t>(dims.size()) - 1; i >= 0; --i) {
    CHECK_GE(dims[i], 0) << "Dimension size must be non-negative, got "
                         << dims[i];
    strides[i] = stride;
    stride *= std::max<int64_t>(dims[i], 1);
  }
  return strides;
}

bool IsContiguousLayout(const std::vector<int64_t> &dims,
                        const std::vector<int64_t> &strides) {
  CHECK_EQ(dims.size(), strides.size())
      << "dims and strides must have the same rank";
  for (int64_t d : dims) {
    if (d == 0) {
      return true;
    }
  }
  int64_t expected_stride = 1;
  for (int64_t i = static_cast<int64_t>(dims.size()) - 1; i >= 0; --i) {
    if (dims[i] == 1) {
      continue;
    }
    if (strides[i] != expected_stride) {
      return false;
    }
    expected_stride *= dims[i];
  }
  return true;
}

std::vector<int64_t> InferViewShape(
    const std::vector<int64_t> &old_dims,
    const std::vector<int64_t> &requested_dims) {
  const int64_t old_numel = ComputeNumElements(old_dims);
  std::vector<int64_t> result = requested_dims;
  int64_t infer_idx = -1;
  int64_t known_numel = 1;

  for (size_t i = 0; i < requested_dims.size(); ++i) {
    const int64_t d = requested_dims[i];
    if (d == -1) {
      CHECK_EQ(infer_idx, -1) << "Only one dimension can be inferred (-1) in "
                              << FormatInt64Vector(requested_dims);
      infer_idx = static_cast<int64_t>(i);
    } else {
      CHECK_GE(d, 0) << "Invalid shape dimension " << d << " in "
                     << FormatInt64Vector(requested_dims);
      known_numel *= d;
    }
  }

  if (infer_idx != -1) {
    CHECK_GT(known_numel, 0)
        << "Cannot infer -1 dimension with zero-sized known dims for shape "
        << FormatInt64Vector(requested_dims);
    CHECK_EQ(old_numel % known_numel, 0)
        << "Shape " << FormatInt64Vector(requested_dims)
        << " is invalid for input of size " << old_numel;
    result[infer_idx] = old_numel / known_numel;
  } else {
    CHECK_EQ(known_numel, old_numel)
        << "Shape " << FormatInt64Vector(requested_dims)
        << " is invalid for input of size " << old_numel;
  }

  return result;
}

std::optional<std::vector<int64_t>> ComputeViewStrides(
    const std::vector<int64_t> &old_dims,
    const std::vector<int64_t> &old_strides,
    const std::vector<int64_t> &new_dims) {
  CHECK_EQ(old_dims.size(), old_strides.size())
      << "old_dims and old_strides must have the same rank";

  const int64_t old_numel = ComputeNumElements(old_dims);
  const int64_t new_numel = ComputeNumElements(new_dims);
  if (old_numel != new_numel) {
    return std::nullopt;
  }

  if (old_numel == 0) {
    return ComputeContiguousStrides(new_dims);
  }

  if (new_dims.empty()) {
    return std::vector<int64_t>{};
  }

  const int64_t old_ndim = static_cast<int64_t>(old_dims.size());
  const int64_t new_ndim = static_cast<int64_t>(new_dims.size());
  std::vector<int64_t> new_strides(new_ndim, 0);

  int64_t view_d = new_ndim - 1;
  int64_t chunk_base_stride = old_ndim > 0 ? old_strides.back() : 1;
  int64_t tensor_numel = 1;
  int64_t view_numel = 1;

  for (int64_t tensor_d = old_ndim - 1; tensor_d >= 0; --tensor_d) {
    tensor_numel *= old_dims[tensor_d];

    // Check if tensor_d can be merged into the current contiguous chunk with
    // tensor_d - 1.
    const bool is_chunk_end =
        (tensor_d == 0) ||
        (old_dims[tensor_d - 1] != 1 &&
         old_strides[tensor_d - 1] != tensor_numel * chunk_base_stride);

    if (is_chunk_end) {
      while (view_d >= 0 &&
             (view_numel < tensor_numel || new_dims[view_d] == 1)) {
        new_strides[view_d] = view_numel * chunk_base_stride;
        view_numel *= new_dims[view_d];
        --view_d;
      }
      if (view_numel != tensor_numel) {
        return std::nullopt;
      }
      if (tensor_d > 0) {
        chunk_base_stride = old_strides[tensor_d - 1];
        tensor_numel = 1;
        view_numel = 1;
      }
    }
  }

  // Handle any remaining leading size-1 dimensions in new_dims (including when
  // old_dims is 0-D scalar).
  while (view_d >= 0 && new_dims[view_d] == 1) {
    new_strides[view_d] = view_numel * chunk_base_stride;
    --view_d;
  }

  if (view_d != -1) {
    return std::nullopt;
  }

  return new_strides;
}

bool HasBroadcastDim(const std::vector<int64_t> &dims,
                     const std::vector<int64_t> &strides) {
  CHECK_EQ(dims.size(), strides.size());
  for (size_t i = 0; i < dims.size(); ++i) {
    if (dims[i] > 1 && strides[i] == 0) {
      return true;
    }
  }
  return false;
}

bool HasInternalOverlap(const std::vector<int64_t> &dims,
                        const std::vector<int64_t> &strides) {
  CHECK_EQ(dims.size(), strides.size());
  if (ComputeNumElements(dims) <= 1) {
    return false;
  }

  std::vector<std::pair<int64_t, int64_t>> active_dims;
  active_dims.reserve(dims.size());
  for (size_t i = 0; i < dims.size(); ++i) {
    if (dims[i] <= 1) {
      continue;
    }
    if (strides[i] == 0) {
      return true;
    }
    active_dims.emplace_back(std::llabs(strides[i]), dims[i]);
  }

  std::sort(active_dims.begin(), active_dims.end());

  int64_t max_extent = 0;
  for (const auto &[abs_stride, size] : active_dims) {
    if (abs_stride <= max_extent) {
      return true;
    }
    max_extent += (size - 1) * abs_stride;
  }
  return false;
}

std::vector<int64_t> ComputeBroadcastShape(const std::vector<int64_t> &dims_a,
                                           const std::vector<int64_t> &dims_b) {
  const size_t ndim = std::max(dims_a.size(), dims_b.size());
  std::vector<int64_t> out(ndim, 1);

  for (size_t i = 0; i < ndim; ++i) {
    const int64_t da =
        (i < ndim - dims_a.size()) ? 1 : dims_a[i - (ndim - dims_a.size())];
    const int64_t db =
        (i < ndim - dims_b.size()) ? 1 : dims_b[i - (ndim - dims_b.size())];
    CHECK(da == db || da == 1 || db == 1)
        << "Shapes " << FormatInt64Vector(dims_a) << " and "
        << FormatInt64Vector(dims_b) << " are not broadcastable at dim " << i;
    out[i] = (da == 0 || db == 0) ? 0 : std::max(da, db);
  }
  return out;
}

std::vector<int64_t> ComputeBroadcastStrides(
    const std::vector<int64_t> &src_dims,
    const std::vector<int64_t> &src_strides,
    const std::vector<int64_t> &target_dims) {
  CHECK_EQ(src_dims.size(), src_strides.size());
  CHECK_GE(target_dims.size(), src_dims.size())
      << "Cannot broadcast shape " << FormatInt64Vector(src_dims)
      << " to lower-rank shape " << FormatInt64Vector(target_dims);

  const size_t pad = target_dims.size() - src_dims.size();
  std::vector<int64_t> out_strides(target_dims.size(), 0);

  for (size_t i = 0; i < src_dims.size(); ++i) {
    const int64_t sd = src_dims[i];
    const int64_t td = target_dims[pad + i];
    if (sd == td) {
      out_strides[pad + i] = src_strides[i];
    } else if (sd == 1) {
      out_strides[pad + i] = 0;
    } else {
      LOG(FATAL) << "Cannot broadcast dim " << i << " from size " << sd
                 << " to " << td << " (src=" << FormatInt64Vector(src_dims)
                 << ", target=" << FormatInt64Vector(target_dims) << ")";
    }
  }
  return out_strides;
}

CoalescedLayout CoalesceDimensions(
    const std::vector<int64_t> &dims,
    const std::vector<std::vector<int64_t>> &strides_list) {
  for (const auto &strides : strides_list) {
    CHECK_EQ(strides.size(), dims.size());
  }

  CoalescedLayout result;
  result.strides_list.resize(strides_list.size());

  // Collect non-trivial dimensions (size != 1).
  std::vector<int64_t> active_dims;
  std::vector<std::vector<int64_t>> active_strides(strides_list.size());

  for (size_t d = 0; d < dims.size(); ++d) {
    if (dims[d] == 1) {
      continue;
    }
    active_dims.push_back(dims[d]);
    for (size_t t = 0; t < strides_list.size(); ++t) {
      active_strides[t].push_back(strides_list[t][d]);
    }
  }

  if (active_dims.empty()) {
    if (!dims.empty()) {
      result.dims.push_back(1);
      for (size_t t = 0; t < strides_list.size(); ++t) {
        result.strides_list[t].push_back(0);
      }
    }
    return result;
  }

  result.dims.push_back(active_dims[0]);
  for (size_t t = 0; t < strides_list.size(); ++t) {
    result.strides_list[t].push_back(active_strides[t][0]);
  }

  for (size_t i = 1; i < active_dims.size(); ++i) {
    const int64_t cur_dim = active_dims[i];
    bool can_merge = true;
    for (size_t t = 0; t < strides_list.size(); ++t) {
      const int64_t prev_stride = result.strides_list[t].back();
      const int64_t cur_stride = active_strides[t][i];
      const bool both_zero = (prev_stride == 0 && cur_stride == 0);
      const bool contiguous_pair = (prev_stride == cur_stride * cur_dim);
      if (!both_zero && !contiguous_pair) {
        can_merge = false;
        break;
      }
    }

    if (can_merge) {
      result.dims.back() *= cur_dim;
      for (size_t t = 0; t < strides_list.size(); ++t) {
        result.strides_list[t].back() = active_strides[t][i];
      }
    } else {
      result.dims.push_back(cur_dim);
      for (size_t t = 0; t < strides_list.size(); ++t) {
        result.strides_list[t].push_back(active_strides[t][i]);
      }
    }
  }

  return result;
}

int64_t ComputeMaxElementIndex(const std::vector<int64_t> &dims,
                               const std::vector<int64_t> &strides,
                               int64_t storage_offset) {
  CHECK_EQ(dims.size(), strides.size());
  if (ComputeNumElements(dims) == 0) {
    return storage_offset;
  }
  int64_t max_idx = storage_offset;
  for (size_t i = 0; i < dims.size(); ++i) {
    if (dims[i] > 1 && strides[i] > 0) {
      max_idx += (dims[i] - 1) * strides[i];
    }
  }
  return max_idx;
}

std::string FormatInt64Vector(const std::vector<int64_t> &vec) {
  std::ostringstream oss;
  oss << "[";
  for (size_t i = 0; i < vec.size(); ++i) {
    if (i > 0) {
      oss << ", ";
    }
    oss << vec[i];
  }
  oss << "]";
  return oss.str();
}

BlasMatrixLayout InspectBlasMatrixLayout(int64_t rows, int64_t cols,
                                         int64_t row_stride,
                                         int64_t col_stride) {
  if (rows <= 0 || cols <= 0) {
    return BlasMatrixLayout{
        .supported = true,
        .is_row_major = true,
        .ld = std::max<int64_t>(cols, 1),
    };
  }

  const int64_t min_row_ld = std::max<int64_t>(cols, 1);
  if ((cols == 1 || col_stride == 1) &&
      (rows == 1 || row_stride >= min_row_ld)) {
    return BlasMatrixLayout{
        .supported = true,
        .is_row_major = true,
        .ld = rows == 1 ? min_row_ld : row_stride,
    };
  }

  const int64_t min_col_ld = std::max<int64_t>(rows, 1);
  if ((rows == 1 || row_stride == 1) &&
      (cols == 1 || col_stride >= min_col_ld)) {
    return BlasMatrixLayout{
        .supported = true,
        .is_row_major = false,
        .ld = cols == 1 ? min_col_ld : col_stride,
    };
  }

  return BlasMatrixLayout{};
}

std::optional<int64_t> InspectUniformBatchStride(
    const std::vector<int64_t> &batch_dims,
    const std::vector<int64_t> &batch_strides) {
  CHECK_EQ(batch_dims.size(), batch_strides.size())
      << "batch_dims and batch_strides must have the same rank";

  std::vector<std::pair<int64_t, int64_t>> active;
  active.reserve(batch_dims.size());
  for (size_t i = 0; i < batch_dims.size(); ++i) {
    if (batch_dims[i] == 0) {
      return int64_t{0};
    }
    if (batch_dims[i] > 1) {
      active.emplace_back(batch_dims[i], batch_strides[i]);
    }
  }

  if (active.empty()) {
    return int64_t{0};
  }

  const int64_t base_stride = active.back().second;
  int64_t expected_numel = active.back().first;
  for (int64_t i = static_cast<int64_t>(active.size()) - 2; i >= 0; --i) {
    if (active[i].second != expected_numel * base_stride) {
      return std::nullopt;
    }
    expected_numel *= active[i].first;
  }
  return base_stride;
}

}  // namespace infini_train
