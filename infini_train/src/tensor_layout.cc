#include "infini_train/include/tensor_layout.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace infini_train::layout {
namespace {
int64_t CheckedProduct(int64_t a, int64_t b) {
  if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) {
    throw std::overflow_error("Tensor layout product overflows int64_t");
  }
  return a * b;
}

void Validate(const std::vector<int64_t> &sizes,
              const std::vector<int64_t> &strides) {
  if (sizes.size() != strides.size()) {
    throw std::invalid_argument(
        "Tensor sizes and strides must have equal rank");
  }
  for (size_t d = 0; d < sizes.size(); ++d) {
    if (sizes[d] < 0 || strides[d] < 0) {
      throw std::invalid_argument(
          "Negative tensor sizes/strides are unsupported");
    }
  }
}
}  // namespace

std::vector<int64_t> InferShape(const std::vector<int64_t> &requested,
                                size_t count) {
  auto shape = requested;
  size_t inferred = shape.size();
  for (size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] != -1) continue;
    if (inferred != shape.size())
      throw std::invalid_argument("Only one inferred dimension is allowed");
    inferred = i;
    shape[i] = 1;
  }
  const size_t known = NumElements(shape);
  if (inferred != shape.size()) {
    if (!known || count % known)
      throw std::invalid_argument(
          "Ambiguous or incompatible inferred dimension");
    shape[inferred] = static_cast<int64_t>(count / known);
  } else if (count != known) {
    throw std::invalid_argument("View would change element count");
  }
  return shape;
}

bool HasBroadcast(const std::vector<int64_t> &sizes,
                  const std::vector<int64_t> &strides) {
  Validate(sizes, strides);
  for (size_t i = 0; i < sizes.size(); ++i)
    if (sizes[i] > 1 && strides[i] == 0) return true;
  return false;
}

std::optional<std::vector<int64_t>> ViewStrides(
    const std::vector<int64_t> &sizes, const std::vector<int64_t> &strides,
    const std::vector<int64_t> &target) {
  Validate(sizes, strides);
  if (NumElements(sizes) != NumElements(target)) return std::nullopt;
  if (target == sizes) return strides;
  if (IsContiguous(sizes, strides)) return ContiguousStrides(target);
  // A target dimension may not span two discontinuous runs.
  std::vector<int64_t> result(target.size(), 1);
  size_t next = target.size();
  int64_t run = 1, unit = 1;
  for (size_t i = sizes.size(); i > 0; --i) {
    if (sizes[i - 1] == 1) continue;
    if (run == 1) unit = strides[i - 1];
    run = CheckedProduct(run, sizes[i - 1]);
    size_t left = i - 1;
    while (left && sizes[left - 1] == 1) --left;
    if (left && strides[left - 1] / run == unit && strides[left - 1] % run == 0)
      continue;
    int64_t used = 1;
    while (next && (used < run || target[next - 1] == 1)) {
      --next;
      result[next] = CheckedProduct(used, unit);
      used = CheckedProduct(used, target[next]);
    }
    if (used != run) return std::nullopt;
    run = 1;
  }
  return result;
}

size_t NumElements(const std::vector<int64_t> &sizes) {
  for (auto size : sizes) {
    if (size < 0) {
      throw std::invalid_argument("Negative tensor size");
    }
  }
  if (std::find(sizes.begin(), sizes.end(), 0) != sizes.end()) {
    return 0;
  }
  int64_t count = 1;
  for (auto size : sizes) {
    count = CheckedProduct(count, size);
  }
  return static_cast<size_t>(count);
}

std::vector<int64_t> ContiguousStrides(const std::vector<int64_t> &sizes) {
  NumElements(sizes);
  std::vector<int64_t> strides(sizes.size());
  int64_t stride = 1;
  for (size_t d = sizes.size(); d > 0; --d) {
    strides[d - 1] = stride;
    stride = CheckedProduct(stride, std::max<int64_t>(sizes[d - 1], 1));
  }
  return strides;
}

bool IsContiguous(const std::vector<int64_t> &sizes,
                  const std::vector<int64_t> &strides) {
  Validate(sizes, strides);
  if (NumElements(sizes) == 0) {
    return true;
  }
  int64_t expected = 1;
  for (size_t d = sizes.size(); d > 0; --d) {
    if (sizes[d - 1] == 1) {
      continue;
    }
    if (strides[d - 1] != expected) {
      return false;
    }
    expected = CheckedProduct(expected, sizes[d - 1]);
  }
  return true;
}

size_t StorageSpan(const std::vector<int64_t> &sizes,
                   const std::vector<int64_t> &strides) {
  Validate(sizes, strides);
  if (NumElements(sizes) == 0) {
    return 0;
  }
  int64_t last = 0;
  for (size_t d = 0; d < sizes.size(); ++d) {
    auto term = CheckedProduct(sizes[d] - 1, strides[d]);
    if (term >= std::numeric_limits<int64_t>::max() - last) {
      throw std::overflow_error("Tensor storage span overflows int64_t");
    }
    last += term;
  }
  return static_cast<size_t>(last) + 1;
}

size_t ElementOffset(size_t index, const std::vector<int64_t> &sizes,
                     const std::vector<int64_t> &strides) {
  Validate(sizes, strides);
  if (index >= NumElements(sizes)) {
    throw std::out_of_range("Tensor logical index out of range");
  }
  size_t offset = 0;
  for (size_t d = sizes.size(); d > 0; --d) {
    const auto size = static_cast<size_t>(sizes[d - 1]);
    const auto term = static_cast<size_t>(
        CheckedProduct(static_cast<int64_t>(index % size), strides[d - 1]));
    if (term > std::numeric_limits<size_t>::max() - offset) {
      throw std::overflow_error("Tensor element offset overflow");
    }
    offset += term;
    index /= size;
  }
  return offset;
}
}  // namespace infini_train::layout
