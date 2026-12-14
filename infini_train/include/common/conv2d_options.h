#pragma once

#include <cstdint>

namespace infini_train {

struct Conv2dOptions {
  int64_t stride = 1;
  int64_t padding = 0;
  int64_t groups = 1;
};

}  // namespace infini_train
