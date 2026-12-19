#pragma once

#include <stdint.h>

namespace infini_train::kernels {

// Maximum number of per-parameter gradient sources packed by one kernel
// launch. The descriptors are passed by value as kernel arguments (64 * 32 =
// 2048 bytes), so no host-to-device metadata copy is required.
constexpr int kMaxPackGradParams = 64;
constexpr int kPackGradThreads = 256;
constexpr int kPackGradWordsPerThread = 4;
constexpr int64_t kPackGradBlockBytes =
    static_cast<int64_t>(kPackGradThreads) * kPackGradWordsPerThread * 4;

struct PackGradParam {
  const void *src = nullptr;
  int64_t dst_offset = 0;
  int64_t bytes = 0;
  int64_t block_prefix = 0;
};

struct PackGradsArgs {
  int num_params = 0;
  int64_t total_blocks = 0;
  PackGradParam params[kMaxPackGradParams];
};

}  // namespace infini_train::kernels
