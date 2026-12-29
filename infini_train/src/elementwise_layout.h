#pragma once

#include <stdint.h>

#include <vector>

namespace infini_train {
std::vector<int64_t> BroadcastShape(const std::vector<int64_t> &a,
                                    const std::vector<int64_t> &b);
std::vector<int64_t> BroadcastStrides(const std::vector<int64_t> &shape,
                                      const std::vector<int64_t> &strides,
                                      const std::vector<int64_t> &output);
}  // namespace infini_train
