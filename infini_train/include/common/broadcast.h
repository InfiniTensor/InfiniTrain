#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

#include "glog/logging.h"

namespace infini_train {
inline std::vector<int64_t> BroadcastShape(const std::vector<int64_t> &a,
                                           const std::vector<int64_t> &b) {
  std::vector<int64_t> shape(std::max(a.size(), b.size()), 1);
  for (const auto *dims : {&a, &b}) {
    const auto padding = shape.size() - dims->size();
    for (size_t i = 0; i < dims->size(); ++i) {
      auto &out = shape[padding + i];
      const auto size = dims->at(i);
      CHECK(out == 1 || size == 1 || out == size);
      if (size != 1) out = size;
    }
  }
  return shape;
}

}  // namespace infini_train
