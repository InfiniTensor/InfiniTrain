#include "infini_train/include/layout.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <vector>

#include "glog/logging.h"

#include "infini_train/src/view_geometry.h"

namespace infini_train::layout {
namespace {

int64_t CheckedMulInt64(int64_t a, int64_t b) {
  int64_t result;
  if (__builtin_mul_overflow(a, b, &result))
    throw std::overflow_error("Tensor stride overflow");
  return result;
}

}  // namespace

std::vector<int64_t> BroadcastShape(const std::vector<int64_t> &a,
                                    const std::vector<int64_t> &b) {
  const size_t rank = std::max(a.size(), b.size());
  std::vector<int64_t> out(rank, 1);
  for (size_t d = 0; d < rank; ++d) {
    auto ad = d < rank - a.size() ? 1 : a[d - (rank - a.size())];
    auto bd = d < rank - b.size() ? 1 : b[d - (rank - b.size())];
    if (ad < 0 || bd < 0)
      throw std::invalid_argument("Negative broadcast dimension");
    if (ad != bd && ad != 1 && bd != 1)
      throw std::invalid_argument("Incompatible broadcast dimensions");
    out[d] = ad == 1 ? bd : ad;
  }
  return out;
}

MaskMode DecideMaskMode(const std::vector<int64_t> &input,
                        const std::vector<int64_t> &mask) {
  CHECK_LE(mask.size(), input.size());
  const auto matches = [&](size_t start) {
    for (size_t d = 0; d < mask.size(); ++d) {
      if (mask[d] != 1 && mask[d] != input[start + d]) return false;
    }
    return true;
  };
  if (matches(input.size() - mask.size())) return MaskMode::kTail;
  CHECK(matches(0)) << "Mask must broadcast to leading or trailing axes";
  return MaskMode::kLead;
}

std::vector<int64_t> SliceShape(const std::vector<int64_t> &dims,
                                const std::vector<int64_t> &starts,
                                const std::vector<int64_t> &ends,
                                const std::vector<int64_t> &steps) {
  if (starts.size() != dims.size() || ends.size() != dims.size() ||
      steps.size() != dims.size())
    throw std::invalid_argument("Slice rank mismatch");
  std::vector<int64_t> shape(dims.size());
  for (size_t d = 0; d < dims.size(); ++d) {
    if (steps[d] <= 0 || starts[d] < 0 || starts[d] > ends[d] ||
        ends[d] > dims[d])
      throw std::invalid_argument("Invalid slice bounds or step");
    const int64_t length = ends[d] - starts[d];
    shape[d] = length == 0 ? 0 : 1 + (length - 1) / steps[d];
  }
  return shape;
}

size_t Numel(const std::vector<int64_t> &dims) {
  size_t n = 1;
  for (auto d : dims) {
    if (d < 0) throw std::invalid_argument("Negative tensor dimension");
    if (d && n > static_cast<size_t>(std::numeric_limits<int64_t>::max()) / d)
      throw std::overflow_error("Tensor shape overflow");
    n *= d;
  }
  return n;
}

std::vector<int64_t> ContiguousStrides(const std::vector<int64_t> &dims) {
  std::vector<int64_t> strides(dims.size());
  int64_t stride = 1;
  for (size_t d = dims.size(); d-- > 0;) {
    if (dims[d] < 0) throw std::invalid_argument("Negative tensor dimension");
    strides[d] = stride;
    stride = CheckedMulInt64(stride, std::max<int64_t>(dims[d], 1));
  }
  return strides;
}

bool IsContiguousLayout(const std::vector<int64_t> &dims,
                        const std::vector<int64_t> &strides, size_t numel) {
  if (numel == 0) return true;
  int64_t expected = 1;
  for (size_t d = dims.size(); d-- > 0;) {
    if (dims[d] > 1 && strides[d] != expected) return false;
    if (d && __builtin_mul_overflow(expected, dims[d], &expected))
      return std::none_of(dims.begin(), dims.begin() + d,
                          [](int64_t extent) { return extent > 1; });
  }
  return true;
}

std::vector<int64_t> InferShape(std::vector<int64_t> shape, size_t numel) {
  int infer = -1;
  for (size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] == -1) {
      if (infer != -1)
        throw std::invalid_argument("Only one inferred dimension allowed");
      infer = i;
      shape[i] = 1;
    }
  }
  const auto known = layout::Numel(shape);
  if (infer >= 0) {
    if (!known || numel % known)
      throw std::invalid_argument("Ambiguous or incompatible inferred shape");
    shape[infer] = numel / known;
  } else if (known != numel)
    throw std::invalid_argument("Incompatible shape");
  return shape;
}

// Collapse contiguous subspaces, then split them into requested dimensions.
std::optional<std::vector<int64_t>> ViewStrides(
    const std::vector<int64_t> &dims, const std::vector<int64_t> &strides,
    const std::vector<int64_t> &shape) {
  if (dims.empty() || std::find(dims.begin(), dims.end(), 0) != dims.end())
    return dims == shape ? strides : ContiguousStrides(shape);
  std::vector<int64_t> result(shape.size());
  int64_t view_axis = static_cast<int64_t>(shape.size()) - 1;
  int64_t chunk_stride = strides.back(), chunk_numel = 1, view_numel = 1;
  for (int64_t d = static_cast<int64_t>(dims.size()) - 1; d >= 0; --d) {
    chunk_numel = CheckedMulInt64(chunk_numel, dims[d]);
    // An unrepresentable adjacent stride prevents a merge, but the two
    // chunks can still be viewed independently.
    int64_t expected_stride;
    const bool overflow =
        __builtin_mul_overflow(chunk_numel, chunk_stride, &expected_stride);
    if (d == 0 ||
        (dims[d - 1] != 1 && (overflow || strides[d - 1] != expected_stride))) {
      while (view_axis >= 0 &&
             (view_numel < chunk_numel || shape[view_axis] == 1)) {
        result[view_axis] = CheckedMulInt64(view_numel, chunk_stride);
        view_numel = CheckedMulInt64(view_numel, shape[view_axis--]);
      }
      if (view_numel != chunk_numel) return std::nullopt;
      if (d > 0) {
        chunk_stride = strides[d - 1];
        chunk_numel = view_numel = 1;
      }
    }
  }
  if (view_axis != -1) return std::nullopt;
  return result;
}

int64_t NormalizeDim(int64_t dim, size_t rank) {
  if (dim < 0) dim += rank;
  if (dim < 0 || dim >= static_cast<int64_t>(rank))
    throw std::out_of_range("Tensor dimension out of range");
  return dim;
}

size_t Offset(size_t index, const std::vector<int64_t> &dims,
              const std::vector<int64_t> &strides) {
  size_t offset = 0;
  for (size_t d = dims.size(); d-- > 0;) {
    offset += (index % dims[d]) * strides[d];
    index /= dims[d];
  }
  return offset;
}

}  // namespace infini_train::layout
