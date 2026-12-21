#pragma once
#include <cmath>
#include <cstdint>
#include <memory>

namespace infini_train {
class Tensor;
}  // namespace infini_train

namespace infini_train::kernels::bn {
// One channel per work group. Workers visit different N/H/W positions;
// Sum broadcasts the group result to every worker.
struct Layout {
  int64_t channels, spatial, samples;
  bool training;
};
struct ForwardArgs {
  Layout shape;
  const float *input, *weight, *bias;
  float *output, *normalized, *invstd, *running_mean, *running_var;
  int64_t *batches;
  float eps = 0, momentum;
  // Optional backend-owned tensor returned to autograd. Kept off the device.
  std::shared_ptr<Tensor> *reserve = nullptr;
  // Keep the original scalar for CPU variance transforms in double precision.
  double variance_epsilon = eps;
};
struct BackwardArgs {
  Layout shape;
  const float *gradient, *normalized, *invstd, *weight;
  float *dx, *dw, *db;
  const float *bias = nullptr;
  float eps = 0;
  void *reserve = nullptr;
};
}  // namespace infini_train::kernels::bn
