#include "infini_train/src/elementwise_layout.h"

#include <stddef.h>

#include <stdexcept>

namespace infini_train {
std::vector<int64_t> BroadcastShape(const std::vector<int64_t> &a,
                                    const std::vector<int64_t> &b) {
  const auto &longer = a.size() >= b.size() ? a : b;
  const auto &shorter = a.size() >= b.size() ? b : a;
  auto shape = longer;
  for (size_t i = 0; i < shorter.size(); ++i) {
    auto &dim = shape[i + longer.size() - shorter.size()];
    // A singleton paired with a zero produces a zero, even on the left.
    if (dim == 1)
      dim = shorter[i];
    else if (shorter[i] != 1 && shorter[i] != dim)
      throw std::invalid_argument("incompatible broadcast dimensions");
  }
  return shape;
}

// Align either a physical read layout or a dense gradient write layout.
// An explicit Expand may already have zero read strides on non-singletons.
// Its gradient still needs one slot per logical element.
std::vector<int64_t> BroadcastStrides(const std::vector<int64_t> &shape,
                                      const std::vector<int64_t> &strides,
                                      const std::vector<int64_t> &output) {
  if (shape.size() > output.size() || shape.size() != strides.size())
    throw std::invalid_argument("invalid broadcast rank");
  std::vector<int64_t> aligned(output.size());
  for (size_t i = 0; i < shape.size(); ++i) {
    const auto d = output.size() - shape.size() + i;
    if (shape[i] == 1) continue;
    if (shape[i] != output[d])
      throw std::invalid_argument("invalid broadcast shape");
    aligned[d] = strides[i];
  }
  return aligned;
}
}  // namespace infini_train
