#include "infini_train/include/tensor_layout.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <ostream>
#include <utility>
#include <vector>

#include "glog/logging.h"

namespace infini_train::layout {

std::optional<int64_t> CheckedAdd(int64_t a, int64_t b) {
  if (a < 0 || b < 0) {
    return std::nullopt;
  }
  if (a > std::numeric_limits<int64_t>::max() - b) {
    return std::nullopt;
  }
  return a + b;
}

std::optional<int64_t> CheckedMul(int64_t a, int64_t b) {
  if (a < 0 || b < 0) {
    return std::nullopt;
  }
  if (a == 0 || b == 0) {
    return 0;
  }
  if (a > std::numeric_limits<int64_t>::max() / b) {
    return std::nullopt;
  }
  return a * b;
}

std::optional<size_t> CheckedByteSize(int64_t elements, size_t elem_size) {
  if (elements < 0) {
    return std::nullopt;
  }
  const size_t n = static_cast<size_t>(elements);
  if (n == 0 || elem_size == 0) {
    return 0;
  }
  if (n > std::numeric_limits<size_t>::max() / elem_size) {
    return std::nullopt;
  }
  return n * elem_size;
}

std::vector<int64_t> ContiguousStrides(const std::vector<int64_t> &sizes) {
  std::vector<int64_t> strides(sizes.size(), 1);
  int64_t running = 1;
  for (int64_t i = static_cast<int64_t>(sizes.size()) - 1; i >= 0; --i) {
    CHECK_GE(sizes[i], 0) << "negative dimension size";
    strides[i] = running;
    const auto next = CheckedMul(running, std::max<int64_t>(sizes[i], 1));
    CHECK(next.has_value()) << "stride overflow in ContiguousStrides";
    running = *next;
  }
  return strides;
}

int64_t NumElements(const std::vector<int64_t> &sizes) {
  int64_t total = 1;
  for (int64_t s : sizes) {
    CHECK_GE(s, 0) << "negative dimension size";
    if (s == 0) {
      return 0;
    }
    const auto prod = CheckedMul(total, s);
    CHECK(prod.has_value()) << "element count overflow in NumElements";
    total = *prod;
  }
  return total;
}

bool IsOneWayBroadcastable(const std::vector<int64_t> &a,
                           const std::vector<int64_t> &b) {
  if (a.size() < b.size()) {
    return false;
  }
  const size_t offset = a.size() - b.size();
  for (size_t i = 0; i < b.size(); ++i) {
    if (b[i] != 1 && b[i] != a[offset + i]) {
      return false;
    }
  }
  return true;
}

bool IsContiguous(const std::vector<int64_t> &sizes,
                  const std::vector<int64_t> &strides) {
  CHECK_EQ(sizes.size(), strides.size());
  if (NumElements(sizes) == 0) {
    return true;
  }
  int64_t expected = 1;
  for (int64_t i = static_cast<int64_t>(sizes.size()) - 1; i >= 0; --i) {
    if (sizes[i] == 1) {
      continue;
    }
    if (strides[i] != expected) {
      return false;
    }
    const auto next = CheckedMul(expected, sizes[i]);
    if (!next.has_value()) {
      return false;
    }
    expected = *next;
  }
  return true;
}

bool IsNonOverlappingAndDense(const std::vector<int64_t> &sizes,
                              const std::vector<int64_t> &strides) {
  CHECK_EQ(sizes.size(), strides.size());
  std::vector<int64_t> dims;
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (sizes[i] == 0) {
      return true;
    }
    if (sizes[i] > 1) {
      dims.push_back(static_cast<int64_t>(i));
    }
  }
  std::stable_sort(dims.begin(), dims.end(), [&](int64_t a, int64_t b) {
    return strides[a] < strides[b];
  });
  int64_t expected = 1;
  for (int64_t d : dims) {
    if (strides[d] != expected) {
      return false;
    }
    const auto next = CheckedMul(expected, sizes[d]);
    if (!next.has_value()) {
      return false;
    }
    expected = *next;
  }
  return true;
}

bool HasInternalOverlap(const std::vector<int64_t> &sizes,
                        const std::vector<int64_t> &strides) {
  CHECK_EQ(sizes.size(), strides.size());
  std::vector<int64_t> dims;
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (sizes[i] == 0) {
      return false;
    }
    if (sizes[i] > 1) {
      if (strides[i] <= 0) {
        return true;
      }
      dims.push_back(static_cast<int64_t>(i));
    }
  }
  std::stable_sort(dims.begin(), dims.end(), [&](int64_t a, int64_t b) {
    return strides[a] < strides[b];
  });
  // Sufficient condition for disjointness: each stride exceeds the span of
  // all smaller-stride dimensions. Anything else is reported as overlapping.
  int64_t span = 0;
  for (int64_t d : dims) {
    if (strides[d] <= span) {
      return true;
    }
    const auto extent = CheckedMul(sizes[d] - 1, strides[d]);
    if (!extent.has_value()) {
      return true;
    }
    const auto next_span = CheckedAdd(span, *extent);
    if (!next_span.has_value()) {
      return true;
    }
    span = *next_span;
  }
  return false;
}

int64_t StorageSpan(const std::vector<int64_t> &sizes,
                    const std::vector<int64_t> &strides) {
  CHECK_EQ(sizes.size(), strides.size());
  for (size_t i = 0; i < sizes.size(); ++i) {
    CHECK_GE(sizes[i], 0) << "negative size in StorageSpan";
    CHECK_GE(strides[i], 0) << "negative strides are not supported";
    if (sizes[i] == 0) {
      return 0;
    }
  }
  int64_t span = 1;
  for (size_t i = 0; i < sizes.size(); ++i) {
    const auto extent = CheckedMul(sizes[i] - 1, strides[i]);
    CHECK(extent.has_value()) << "storage span multiplication overflow";
    const auto next = CheckedAdd(span, *extent);
    CHECK(next.has_value()) << "storage span addition overflow";
    span = *next;
  }
  return span;
}

std::optional<std::vector<int64_t>> ComputeViewStrides(
    const std::vector<int64_t> &old_sizes,
    const std::vector<int64_t> &old_strides,
    const std::vector<int64_t> &new_sizes) {
  CHECK_EQ(old_sizes.size(), old_strides.size());
  std::vector<int64_t> new_strides(new_sizes.size(), 1);
  if (old_sizes.empty()) {
    return new_strides;
  }

  const int64_t numel = NumElements(old_sizes);
  if (numel == 0 && old_sizes == new_sizes) {
    return old_strides;
  }
  if (numel == 0) {
    for (int64_t d = static_cast<int64_t>(new_sizes.size()) - 1; d >= 0; --d) {
      if (d == static_cast<int64_t>(new_sizes.size()) - 1) {
        new_strides[d] = 1;
      } else {
        const auto prod = CheckedMul(std::max<int64_t>(new_sizes[d + 1], 1),
                                     new_strides[d + 1]);
        if (!prod.has_value()) {
          return std::nullopt;
        }
        new_strides[d] = *prod;
      }
    }
    return new_strides;
  }

  int64_t view_d = static_cast<int64_t>(new_sizes.size()) - 1;
  int64_t chunk_base_stride = old_strides.back();
  int64_t tensor_numel = 1;
  int64_t view_numel = 1;
  for (int64_t tensor_d = static_cast<int64_t>(old_sizes.size()) - 1;
       tensor_d >= 0; --tensor_d) {
    const auto next_tn = CheckedMul(tensor_numel, old_sizes[tensor_d]);
    if (!next_tn.has_value()) {
      return std::nullopt;
    }
    tensor_numel = *next_tn;
    // A chunk ends where the next outer dimension is not mergeable with it.
    bool mergeable = false;
    if (tensor_d > 0) {
      if (old_sizes[tensor_d - 1] == 1) {
        mergeable = true;
      } else {
        const auto expected = CheckedMul(tensor_numel, chunk_base_stride);
        mergeable =
            expected.has_value() && old_strides[tensor_d - 1] == *expected;
      }
    }
    if (tensor_d == 0 || !mergeable) {
      while (view_d >= 0 &&
             (view_numel < tensor_numel || new_sizes[view_d] == 1)) {
        const auto stride = CheckedMul(view_numel, chunk_base_stride);
        if (!stride.has_value()) {
          return std::nullopt;
        }
        new_strides[view_d] = *stride;
        const auto next_vn = CheckedMul(view_numel, new_sizes[view_d]);
        if (!next_vn.has_value()) {
          return std::nullopt;
        }
        view_numel = *next_vn;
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
  if (view_d != -1) {
    return std::nullopt;
  }
  return new_strides;
}

std::vector<int64_t> InferSize(const std::vector<int64_t> &sizes,
                               int64_t numel) {
  std::vector<int64_t> result = sizes;
  int64_t infer_dim = -1;
  int64_t known = 1;
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (sizes[i] == -1) {
      CHECK_EQ(infer_dim, -1) << "only one dimension can be inferred";
      infer_dim = static_cast<int64_t>(i);
    } else {
      CHECK_GE(sizes[i], 0) << "invalid shape dimension " << sizes[i];
      const auto prod = CheckedMul(known, sizes[i]);
      CHECK(prod.has_value()) << "shape product overflow in InferSize";
      known = *prod;
    }
  }
  if (infer_dim >= 0) {
    CHECK_NE(known, 0) << "cannot infer a -1 dimension for a shape with zero "
                          "elements (ambiguous)";
    CHECK_EQ(numel % known, 0)
        << "shape is invalid for input of size " << numel;
    result[infer_dim] = numel / known;
  } else {
    CHECK_EQ(known, numel) << "shape is invalid for input of size " << numel;
  }
  return result;
}

int64_t WrapDim(int64_t dim, int64_t rank) {
  const int64_t effective = std::max<int64_t>(rank, 1);
  CHECK(dim >= -effective && dim < effective)
      << "dimension out of range (expected to be in range of [" << -effective
      << ", " << effective - 1 << "], but got " << dim << ")";
  return dim < 0 ? dim + effective : dim;
}

SliceRange NormalizeSlice(int64_t n, int64_t start, int64_t end, int64_t step) {
  CHECK_GT(step, 0) << "slice step must be positive";
  auto clamp = [n](int64_t v) {
    if (v < 0) {
      v += n;
    }
    return std::min<int64_t>(n, std::max<int64_t>(0, v));
  };
  const int64_t a = clamp(start);
  const int64_t b = std::max(a, clamp(end));
  SliceRange range;
  range.start = a;
  range.step = step;
  range.length = (b == a) ? 0 : 1 + (b - a - 1) / step;
  return range;
}

CoalescedLayout CoalesceDims(const std::vector<int64_t> &sizes,
                             const std::vector<std::vector<int64_t>> &strides) {
  for (const auto &s : strides) {
    CHECK_EQ(s.size(), sizes.size());
  }
  CoalescedLayout out;
  out.strides.resize(strides.size());
  if (NumElements(sizes) == 0) {
    out.sizes = {0};
    for (auto &s : out.strides) {
      s = {1};
    }
    return out;
  }
  for (size_t d = 0; d < sizes.size(); ++d) {
    if (sizes[d] == 1) {
      continue;
    }
    if (!out.sizes.empty()) {
      bool mergeable = true;
      for (size_t op = 0; op < strides.size(); ++op) {
        const auto prod = CheckedMul(sizes[d], strides[op][d]);
        if (!prod.has_value() || out.strides[op].back() != *prod) {
          mergeable = false;
          break;
        }
      }
      if (mergeable) {
        const auto merged = CheckedMul(out.sizes.back(), sizes[d]);
        if (merged.has_value()) {
          out.sizes.back() = *merged;
          for (size_t op = 0; op < strides.size(); ++op) {
            out.strides[op].back() = strides[op][d];
          }
          continue;
        }
      }
    }
    out.sizes.push_back(sizes[d]);
    for (size_t op = 0; op < strides.size(); ++op) {
      out.strides[op].push_back(strides[op][d]);
    }
  }
  if (out.sizes.empty()) {
    out.sizes = {1};
    for (auto &s : out.strides) {
      s = {1};
    }
  }
  return out;
}

std::optional<SlicePermutePlan> PlanSlicePermute(
    const std::vector<int64_t> &sizes, const std::vector<int64_t> &strides,
    int64_t storage_offset, int64_t storage_numel) {
  CHECK_EQ(sizes.size(), strides.size());
  CHECK_GE(storage_offset, 0);
  if (NumElements(sizes) == 0) {
    return std::nullopt;
  }

  std::vector<int64_t> sq_sizes;
  std::vector<int64_t> sq_strides;
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (sizes[i] == 1) {
      continue;
    }
    if (strides[i] <= 0) {
      return std::nullopt;  // broadcast (stride 0) or unsupported negative
    }
    sq_sizes.push_back(sizes[i]);
    sq_strides.push_back(strides[i]);
  }
  if (sq_sizes.empty()) {
    sq_sizes = {1};
    sq_strides = {1};
  }
  const int64_t m = static_cast<int64_t>(sq_sizes.size());

  SlicePermutePlan plan;
  plan.squeezed_sizes = sq_sizes;
  plan.perm.resize(m);
  std::iota(plan.perm.begin(), plan.perm.end(), 0);
  std::stable_sort(
      plan.perm.begin(), plan.perm.end(),
      [&](int64_t a, int64_t b) { return sq_strides[a] > sq_strides[b]; });

  std::vector<int64_t> sorted_sizes(m), sorted_strides(m);
  for (int64_t k = 0; k < m; ++k) {
    sorted_sizes[k] = sq_sizes[plan.perm[k]];
    sorted_strides[k] = sq_strides[plan.perm[k]];
    if (k > 0 && sorted_strides[k] == sorted_strides[k - 1]) {
      return std::nullopt;  // two dims share a stride: overlapping view
    }
  }

  // cstride[k]: row-major stride of base dim k. step[k]: slice step.
  std::vector<int64_t> cstride(m), step(m, 1);
  cstride[m - 1] = 1;
  step[m - 1] = sorted_strides[m - 1];
  for (int64_t k = 0; k < m - 1; ++k) {
    cstride[k] = sorted_strides[k];
  }
  plan.base_sizes.assign(m, 0);
  for (int64_t k = 0; k + 1 < m; ++k) {
    if (cstride[k] % cstride[k + 1] != 0) {
      return std::nullopt;
    }
    plan.base_sizes[k + 1] = cstride[k] / cstride[k + 1];
  }

  plan.starts.assign(m, 0);
  int64_t rem = storage_offset;
  plan.starts[0] = rem / cstride[0];
  rem %= cstride[0];
  for (int64_t k = 1; k < m; ++k) {
    plan.starts[k] = rem / cstride[k];
    rem %= cstride[k];
  }

  plan.ends.assign(m, 0);
  plan.steps = step;
  for (int64_t k = 0; k < m; ++k) {
    const auto extent = CheckedMul(sorted_sizes[k] - 1, step[k]);
    if (!extent.has_value()) {
      return std::nullopt;
    }
    const auto start_plus_extent = CheckedAdd(plan.starts[k], *extent);
    if (!start_plus_extent.has_value()) {
      return std::nullopt;
    }
    const auto end = CheckedAdd(*start_plus_extent, 1);
    if (!end.has_value()) {
      return std::nullopt;
    }
    plan.ends[k] = *end;
    if (k >= 1 && plan.ends[k] > plan.base_sizes[k]) {
      return std::nullopt;
    }
  }
  plan.base_sizes[0] = plan.ends[0];

  const auto total = CheckedMul(plan.base_sizes[0], cstride[0]);
  if (!total.has_value() || *total > storage_numel) {
    return std::nullopt;
  }

  plan.identity_slice = true;
  for (int64_t k = 0; k < m; ++k) {
    if (plan.starts[k] != 0 || plan.steps[k] != 1 ||
        plan.ends[k] != plan.base_sizes[k]) {
      plan.identity_slice = false;
      break;
    }
  }
  return plan;
}

std::vector<std::pair<int64_t, int64_t>> PermutationToTransposes(
    const std::vector<int64_t> &perm) {
  std::vector<int64_t> current = perm;
  std::vector<std::pair<int64_t, int64_t>> swaps;
  for (int64_t target = 0; target < static_cast<int64_t>(current.size());
       ++target) {
    if (current[target] == target) {
      continue;
    }
    auto it = std::find(current.begin() + target, current.end(), target);
    CHECK(it != current.end()) << "invalid permutation";
    const int64_t pos = static_cast<int64_t>(it - current.begin());
    swaps.emplace_back(target, pos);
    std::swap(current[target], current[pos]);
  }
  return swaps;
}

}  // namespace infini_train::layout
