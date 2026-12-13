#include "infini_train/include/utils/view_utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/storage.h"
#include "infini_train/include/tensor.h"

namespace infini_train::utils {

size_t ComputeNumElements(const std::vector<int64_t> &sizes) {
  size_t numel = 1;
  for (int64_t dim : sizes) {
    CHECK_GE(dim, 0) << "Tensor dimension size must be non-negative, got "
                     << dim;
    numel *= static_cast<size_t>(dim);
  }
  return numel;
}

std::vector<int64_t> ComputeDefaultStrides(const std::vector<int64_t> &sizes) {
  const size_t ndim = sizes.size();
  std::vector<int64_t> strides(ndim, 1);
  if (ndim == 0) {
    return strides;
  }
  int64_t running_stride = 1;
  for (int64_t i = static_cast<int64_t>(ndim) - 1; i >= 0; --i) {
    strides[static_cast<size_t>(i)] = running_stride;
    running_stride *= std::max<int64_t>(sizes[static_cast<size_t>(i)], 1);
  }
  return strides;
}

bool ComputeContiguous(const std::vector<int64_t> &sizes,
                       const std::vector<int64_t> &strides) {
  CHECK_EQ(sizes.size(), strides.size());
  int64_t expected_stride = 1;
  for (int64_t i = static_cast<int64_t>(sizes.size()) - 1; i >= 0; --i) {
    const int64_t size = sizes[static_cast<size_t>(i)];
    if (size == 0) {
      return true;
    }
    if (size != 1) {
      if (strides[static_cast<size_t>(i)] != expected_stride) {
        return false;
      }
      expected_stride *= size;
    }
  }
  return true;
}

bool ComputeNonOverlappingAndDense(const std::vector<int64_t> &sizes,
                                   const std::vector<int64_t> &strides) {
  CHECK_EQ(sizes.size(), strides.size());
  const size_t ndim = sizes.size();
  if (ndim == 0) {
    return true;
  }
  if (ComputeNumElements(sizes) == 0) {
    return true;
  }

  std::vector<size_t> active_dims;
  active_dims.reserve(ndim);
  for (size_t i = 0; i < ndim; ++i) {
    if (sizes[i] > 1) {
      if (strides[i] <= 0) {
        return false;
      }
      active_dims.push_back(i);
    }
  }

  std::sort(active_dims.begin(), active_dims.end(),
            [&](size_t lhs, size_t rhs) {
              if (strides[lhs] != strides[rhs]) {
                return strides[lhs] < strides[rhs];
              }
              return sizes[lhs] < sizes[rhs];
            });

  int64_t expected_stride = 1;
  for (size_t d : active_dims) {
    if (strides[d] != expected_stride) {
      return false;
    }
    expected_stride *= sizes[d];
  }
  return true;
}

std::vector<int64_t> InferViewShape(size_t old_numel,
                                    const std::vector<int64_t> &raw_new_sizes) {
  std::vector<int64_t> new_sizes = raw_new_sizes;
  int64_t infer_dim = -1;
  size_t known_numel = 1;

  for (size_t i = 0; i < new_sizes.size(); ++i) {
    if (new_sizes[i] == -1) {
      CHECK_EQ(infer_dim, -1) << "Only one dimension can be inferred (-1)";
      infer_dim = static_cast<int64_t>(i);
    } else {
      CHECK_GE(new_sizes[i], 0)
          << "Invalid shape dimension " << new_sizes[i] << " in view/reshape";
      known_numel *= static_cast<size_t>(new_sizes[i]);
    }
  }

  if (infer_dim != -1) {
    CHECK_GT(known_numel, 0u)
        << "Cannot infer dimension -1 for empty target shape with zero size";
    CHECK_EQ(old_numel % known_numel, 0u)
        << "Shape is invalid for input of size " << old_numel;
    new_sizes[static_cast<size_t>(infer_dim)] =
        static_cast<int64_t>(old_numel / known_numel);
  } else {
    CHECK_EQ(known_numel, old_numel)
        << "Shape mismatch: cannot view/reshape tensor of " << old_numel
        << " elements into " << known_numel << " elements";
  }

  return new_sizes;
}

std::optional<std::pair<std::vector<int64_t>, std::vector<int64_t>>>
ComputeViewStrides(const std::vector<int64_t> &old_sizes,
                   const std::vector<int64_t> &old_strides,
                   const std::vector<int64_t> &raw_new_sizes) {
  CHECK_EQ(old_sizes.size(), old_strides.size());
  const size_t old_numel = ComputeNumElements(old_sizes);
  std::vector<int64_t> new_sizes = InferViewShape(old_numel, raw_new_sizes);

  if (old_sizes.empty()) {
    std::vector<int64_t> new_strides(new_sizes.size(), 1);
    return std::make_pair(std::move(new_sizes), std::move(new_strides));
  }

  if (old_numel == 0) {
    if (old_sizes == new_sizes) {
      return std::make_pair(std::move(new_sizes), old_strides);
    }
    std::vector<int64_t> new_strides = ComputeDefaultStrides(new_sizes);
    return std::make_pair(std::move(new_sizes), std::move(new_strides));
  }

  // Reference algorithm: PyTorch ATen/TensorUtils.cpp (computeStride_impl).
  const size_t new_ndim = new_sizes.size();
  std::vector<int64_t> new_strides(new_ndim, 0);
  if (new_ndim == 0) {
    // old_numel == 1 guaranteed by InferViewShape.
    return std::make_pair(std::move(new_sizes), std::move(new_strides));
  }

  int64_t view_d = static_cast<int64_t>(new_ndim) - 1;
  int64_t chunk_base_stride = old_strides.back();
  int64_t tensor_numel = 1;
  int64_t view_numel = 1;

  for (int64_t tensor_d = static_cast<int64_t>(old_sizes.size()) - 1;
       tensor_d >= 0; --tensor_d) {
    tensor_numel *= old_sizes[static_cast<size_t>(tensor_d)];
    const bool is_chunk_end =
        (tensor_d == 0) ||
        (old_sizes[static_cast<size_t>(tensor_d - 1)] != 1 &&
         old_strides[static_cast<size_t>(tensor_d - 1)] !=
             tensor_numel * chunk_base_stride);
    if (is_chunk_end) {
      while (view_d >= 0 &&
             (view_numel < tensor_numel ||
              new_sizes[static_cast<size_t>(view_d)] == 1)) {
        new_strides[static_cast<size_t>(view_d)] =
            view_numel * chunk_base_stride;
        view_numel *= new_sizes[static_cast<size_t>(view_d)];
        --view_d;
      }
      if (view_numel != tensor_numel) {
        return std::nullopt;
      }
      if (tensor_d > 0) {
        chunk_base_stride = old_strides[static_cast<size_t>(tensor_d - 1)];
        tensor_numel = 1;
        view_numel = 1;
      }
    }
  }

  if (view_d != -1) {
    return std::nullopt;
  }

  return std::make_pair(std::move(new_sizes), std::move(new_strides));
}

std::pair<std::vector<int64_t>, std::vector<int64_t>> InferExpandGeometry(
    const std::vector<int64_t> &old_sizes,
    const std::vector<int64_t> &old_strides,
    const std::vector<int64_t> &target_sizes) {
  CHECK_EQ(old_sizes.size(), old_strides.size());
  CHECK_GE(target_sizes.size(), old_sizes.size())
      << "The number of sizes provided (" << target_sizes.size()
      << ") must be greater or equal to the number of dimensions in the tensor "
         "("
      << old_sizes.size() << ")";

  const size_t ndim = target_sizes.size();
  const size_t old_ndim = old_sizes.size();

  if (old_ndim == 0) {
    for (int64_t s : target_sizes) {
      CHECK_GE(s, 0) << "Cannot pass -1 for non-existent leading dimension in "
                        "expand";
    }
    return {target_sizes, std::vector<int64_t>(ndim, 0)};
  }

  // Reference algorithm: PyTorch ATen/ExpandUtils.cpp (inferExpandGeometryImpl).
  std::vector<int64_t> expanded_sizes(ndim, 0);
  std::vector<int64_t> expanded_strides(ndim, 0);

  for (int64_t i = static_cast<int64_t>(ndim) - 1; i >= 0; --i) {
    const int64_t offset = static_cast<int64_t>(ndim) - 1 - i;
    const int64_t dim = static_cast<int64_t>(old_ndim) - 1 - offset;
    int64_t size = (dim >= 0) ? old_sizes[static_cast<size_t>(dim)] : 1;
    int64_t stride =
        (dim >= 0)
            ? old_strides[static_cast<size_t>(dim)]
            : expanded_sizes[static_cast<size_t>(i + 1)] *
                  expanded_strides[static_cast<size_t>(i + 1)];
    int64_t target = target_sizes[static_cast<size_t>(i)];

    if (target == -1) {
      CHECK_GE(dim, 0) << "The expanded size of the tensor (-1) isn't allowed "
                          "in a leading, non-existing dimension "
                       << i;
      target = size;
    }
    CHECK_GE(target, 0) << "Expand target size must be non-negative, got "
                        << target;

    if (size != target) {
      CHECK_EQ(size, 1) << "The expanded size of the tensor (" << target
                        << ") must match the existing size (" << size
                        << ") at non-singleton dimension " << i;
      size = target;
      stride = 0;
    }

    expanded_sizes[static_cast<size_t>(i)] = size;
    expanded_strides[static_cast<size_t>(i)] = stride;
  }

  return {std::move(expanded_sizes), std::move(expanded_strides)};
}

MemOverlap HasInternalOverlap(const Tensor &tensor) {
  if (tensor.IsNonOverlappingAndDense()) {
    return MemOverlap::kNo;
  }
  const auto &sizes = tensor.Dims();
  const auto &strides = tensor.Strides();
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (sizes[i] > 1 && strides[i] == 0) {
      return MemOverlap::kYes;
    }
  }
  return MemOverlap::kTooHard;
}

void AssertNoInternalOverlap(const Tensor &tensor) {
  CHECK(HasInternalOverlap(tensor) != MemOverlap::kYes)
      << "Unsupported in-place operation on expanded/overlapping view "
         "(more than one element of the written-to tensor refers to a single "
         "memory location)";
}

MemOverlapStatus GetOverlapStatus(const Tensor &a, const Tensor &b) {
  if (a.NumElements() == 0 || b.NumElements() == 0) {
    return MemOverlapStatus::kNo;
  }
  if (a.Storage() != b.Storage() || a.Storage() == nullptr) {
    return MemOverlapStatus::kNo;
  }

  auto byte_span = [](const Tensor &t) -> std::pair<size_t, size_t> {
    const size_t elem_size = kDataTypeToSize.at(t.Dtype());
    const auto &sizes = t.Dims();
    const auto &strides = t.Strides();
    int64_t min_elem = t.StorageOffset();
    int64_t max_elem = t.StorageOffset();
    for (size_t i = 0; i < sizes.size(); ++i) {
      if (sizes[i] > 1) {
        max_elem += (sizes[i] - 1) * strides[i];
      }
    }
    return {static_cast<size_t>(min_elem) * elem_size,
            static_cast<size_t>(max_elem + 1) * elem_size};
  };

  const auto [a_begin, a_end] = byte_span(a);
  const auto [b_begin, b_end] = byte_span(b);

  if (a_end <= b_begin || b_end <= a_begin) {
    return MemOverlapStatus::kNo;
  }
  if (a_begin == b_begin && a_end == b_end && a.Dims() == b.Dims() &&
      a.Strides() == b.Strides() && a.Dtype() == b.Dtype()) {
    return MemOverlapStatus::kFull;
  }
  return MemOverlapStatus::kPartial;
}

BlasMatrixLayout TryExtractBlasLayout(const Tensor &tensor) {
  BlasMatrixLayout layout;
  const auto &sizes = tensor.Dims();
  const auto &strides = tensor.Strides();
  const size_t ndim = sizes.size();
  if (ndim < 2 || tensor.NumElements() == 0) {
    return layout;
  }

  const int64_t rows = sizes[ndim - 2];
  const int64_t cols = sizes[ndim - 1];
  const int64_t stride_row = strides[ndim - 2];
  const int64_t stride_col = strides[ndim - 1];

  // Reference: PyTorch ATen/native/Blas.cpp lda_cond.
  if (stride_col == 1 && (rows == 1 || stride_row >= cols)) {
    layout.is_col_major = false;
    layout.ld = (rows == 1) ? std::max<int64_t>(1, cols) : stride_row;
  } else if (stride_row == 1 && (cols == 1 || stride_col >= rows)) {
    layout.is_col_major = true;
    layout.ld = (cols == 1) ? std::max<int64_t>(1, rows) : stride_col;
  } else {
    return layout;
  }

  int64_t batch_count = 1;
  std::vector<size_t> active_batch_dims;
  for (size_t d = 0; d + 2 < ndim; ++d) {
    batch_count *= sizes[d];
    if (sizes[d] > 1) {
      active_batch_dims.push_back(d);
    }
  }
  layout.batch_count = batch_count;

  if (active_batch_dims.empty()) {
    layout.batch_stride = 0;
    layout.valid = true;
    return layout;
  }

  const int64_t inner_batch_stride = strides[active_batch_dims.back()];
  int64_t expected_stride =
      sizes[active_batch_dims.back()] * inner_batch_stride;
  for (int64_t idx = static_cast<int64_t>(active_batch_dims.size()) - 2;
       idx >= 0; --idx) {
    const size_t d = active_batch_dims[static_cast<size_t>(idx)];
    if (strides[d] != expected_stride) {
      layout.has_nested_batches = true;
      layout.valid = false;
      return layout;
    }
    expected_stride *= sizes[d];
  }

  layout.batch_stride = inner_batch_stride;
  layout.valid = true;
  return layout;
}

common::StrideMeta BuildStrideMeta(const std::vector<int64_t> &sizes,
                                   const std::vector<int64_t> &strides) {
  CHECK_EQ(sizes.size(), strides.size());
  CHECK_LE(sizes.size(), static_cast<size_t>(common::kMaxTensorDims))
      << "Tensor rank exceeds kMaxTensorDims (" << common::kMaxTensorDims
      << ")";

  common::StrideMeta meta;
  meta.ndim = static_cast<int>(sizes.size());
  auto out_strides = ComputeDefaultStrides(sizes);
  for (int i = 0; i < meta.ndim; ++i) {
    meta.sizes[i] = sizes[static_cast<size_t>(i)];
    meta.strides[i] = strides[static_cast<size_t>(i)];
    meta.out_strides[i] = out_strides[static_cast<size_t>(i)];
  }
  return meta;
}

common::StridedCopyMeta BuildStridedCopyMeta(
    const std::vector<int64_t> &sizes, const std::vector<int64_t> &dst_strides,
    const std::vector<int64_t> &src_strides) {
  CHECK_EQ(sizes.size(), dst_strides.size());
  CHECK_EQ(sizes.size(), src_strides.size());
  CHECK_LE(sizes.size(), static_cast<size_t>(common::kMaxTensorDims))
      << "Tensor rank exceeds kMaxTensorDims (" << common::kMaxTensorDims
      << ")";

  common::StridedCopyMeta meta;
  meta.ndim = static_cast<int>(sizes.size());
  auto linear_strides = ComputeDefaultStrides(sizes);
  for (int i = 0; i < meta.ndim; ++i) {
    meta.sizes[i] = sizes[static_cast<size_t>(i)];
    meta.dst_strides[i] = dst_strides[static_cast<size_t>(i)];
    meta.src_strides[i] = src_strides[static_cast<size_t>(i)];
    meta.linear_strides[i] = linear_strides[static_cast<size_t>(i)];
  }
  return meta;
}

}  // namespace infini_train::utils
