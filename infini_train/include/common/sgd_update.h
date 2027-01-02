#pragma once

#include <stdint.h>

namespace infini_train::kernels {

// Maximum number of parameters updated by one fused SGD kernel launch. The
// descriptors are passed by value as kernel arguments (<= 32 * 40 = 1280
// bytes), so no host-to-device metadata copy is required.
constexpr int kFusedSgdChunkSize = 32;

struct SgdUpdateParam {
  const float *grad = nullptr;
  float *param = nullptr;
  float *momentum = nullptr;
  int64_t num_elements = 0;
  int64_t num_blocks = 0;
};

struct SgdUpdateArgs {
  int num_params = 0;
  int device_index = 0;
  float lr = 0.0f;
  float momentum = 0.0f;
  float weight_decay = 0.0f;
  SgdUpdateParam params[kFusedSgdChunkSize];
};

}  // namespace infini_train::kernels
