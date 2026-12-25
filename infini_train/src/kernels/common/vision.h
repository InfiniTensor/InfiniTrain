#pragma once

#include <cstdint>

namespace infini_train::kernels::vision {

// Dispatcher arguments are passed by value. Pointers refer to contiguous tensor
// storage on the selected device. Null gradient pointers mean "not requested".
struct ConvShape {
  int64_t n, cin, h, w, cout, oh, ow, k, stride, pad, groups;
};
struct ConvArgs {
  ConvShape shape;
  const float *x, *weight, *bias, *dy;
  float *y, *dx, *dw, *db;
};

struct BatchNormArgs {
  int64_t n, c, spatial;
  bool training;
  float eps, momentum;
  const float *x, *weight, *bias, *dy;
  float *running_mean, *running_var;
  int64_t *batches;
  float *mean, *invstd, *y, *dx, *dw, *db;
};

struct ActivationArgs {
  int64_t count;
  bool clipped;
  const float *x, *dy;
  float *out;
};

struct PoolArgs {
  int64_t planes, h, w, oh, ow, k, stride, pad;
  bool average;
  const float *x, *dy;
  float *out;
  int64_t *indices;
};

}  // namespace infini_train::kernels::vision
