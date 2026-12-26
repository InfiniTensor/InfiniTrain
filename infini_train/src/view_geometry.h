#pragma once

#include <compare>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace infini_train {

struct ByteOffset {
  size_t value = 0;

  constexpr ByteOffset() = default;
  constexpr explicit ByteOffset(size_t bytes) : value(bytes) {}
  constexpr auto operator<=>(const ByteOffset &) const = default;
};

// Absolute element index from the start of the allocation.
struct StorageElementOffset {
  size_t value = 0;

  constexpr StorageElementOffset() = default;
  constexpr explicit StorageElementOffset(size_t elements) : value(elements) {}
  constexpr auto operator<=>(const StorageElementOffset &) const = default;

  constexpr ByteOffset ToBytes(size_t item_bytes) const {
    return ByteOffset{value * item_bytes};
  }
};

// Physical displacement from the parent tensor's DataPtr().
struct RelativeElementOffset {
  size_t value = 0;

  constexpr RelativeElementOffset() = default;
  constexpr explicit RelativeElementOffset(size_t elements) : value(elements) {}
  constexpr auto operator<=>(const RelativeElementOffset &) const = default;
};

// Index in the parent's dense logical order, used by view backward.
struct LogicalElementOffset {
  size_t value = 0;

  constexpr LogicalElementOffset() = default;
  constexpr explicit LogicalElementOffset(size_t elements) : value(elements) {}
  constexpr auto operator<=>(const LogicalElementOffset &) const = default;

  constexpr RelativeElementOffset FromDenseOrigin() const {
    return RelativeElementOffset{value};
  }
};

namespace layout {

// Callers provide validated, non-negative layout metadata.
bool IsContiguousLayout(const std::vector<int64_t> &dims,
                        const std::vector<int64_t> &strides, size_t numel);
std::vector<int64_t> InferShape(std::vector<int64_t> shape, size_t numel);

// Shape must have the same element count as dims. A missing result means
// that obtaining this shape would require a copy.
std::optional<std::vector<int64_t>> ViewStrides(
    const std::vector<int64_t> &dims, const std::vector<int64_t> &strides,
    const std::vector<int64_t> &shape);

}  // namespace layout
}  // namespace infini_train
