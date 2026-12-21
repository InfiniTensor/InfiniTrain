#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace infini_train::kernels::cuda {

constexpr int64_t LinearRowOffset(int64_t token_idx, int64_t embed_dim) {
  return token_idx * embed_dim;
}

// Strides and the slice start are expressed in elements of a flattened row.
constexpr int64_t SplitInputOffset(int64_t index, int64_t input_span,
                                   int64_t output_span, int64_t start) {
  return (index / output_span) * input_span + start + index % output_span;
}

inline int CheckedInt32(int64_t value, const char *name) {
  if (value < 0 || value > std::numeric_limits<int>::max()) {
    throw std::overflow_error(std::string(name) + " exceeds int32 range");
  }
  return static_cast<int>(value);
}

inline int CheckedInt32Size(size_t value, const char *name) {
  if (value > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(std::string(name) + " exceeds int32 range");
  }
  return static_cast<int>(value);
}

inline int64_t CheckedMulInt64(int64_t a, int64_t b, const char *name) {
  if (a < 0 || b < 0 ||
      (a > 0 && b > std::numeric_limits<int64_t>::max() / a)) {
    throw std::overflow_error(std::string(name) + " overflows int64");
  }
  return a * b;
}

inline int64_t CheckedProductInt64(const std::vector<int64_t> &dims,
                                   size_t begin, size_t end, const char *name) {
  int64_t product = 1;
  for (size_t i = begin; i < end; ++i) {
    product = CheckedMulInt64(product, dims[i], name);
  }
  return product;
}

inline int CheckedGridBlocks(int64_t total_elements, int threads_per_block,
                             const char *name) {
  if (total_elements < 0) {
    throw std::overflow_error(std::string(name) + " has negative size");
  }
  if (total_elements == 0) return 0;
  const int64_t blocks = (total_elements - 1) / threads_per_block + 1;
  return CheckedInt32(blocks, name);
}

}  // namespace infini_train::kernels::cuda
