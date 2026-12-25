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
#ifdef __CUDACC__
#define BN_INLINE __device__ inline
#else
#define BN_INLINE inline
#endif
BN_INLINE int64_t Offset(Layout s, int64_t c, int64_t j) {
  return (j / s.spatial * s.channels + c) * s.spatial + j % s.spatial;
}
template <class Group>
BN_INLINE void Forward(ForwardArgs a, int64_t c, Group g) {
  auto s = a.shape;
  // Keep the reduction mean through centering. A rounded mean can
  // discard the entire offset of a nearly constant channel.
  double mean = 0;
  float variance = 0;
  if (s.training) {
    double sum = 0;
    for (int64_t j = g.id; j < s.samples; j += g.size)
      sum += a.input[Offset(s, c, j)];
    mean = g.Sum(sum) / s.samples;
    double squares = 0;
    for (int64_t j = g.id; j < s.samples; j += g.size) {
      double d = a.input[Offset(s, c, j)] - mean;
      squares += d * d;
    }
    variance = g.Sum(squares) / s.samples;
    if (g.id == 0) {
      a.running_mean[c] += a.momentum * (mean - a.running_mean[c]);
      a.running_var[c] +=
          a.momentum *
          (variance * (double(s.samples) / (s.samples - 1)) - a.running_var[c]);
      if (c == 0) ++*a.batches;
    }
  } else {
    mean = a.running_mean[c];
    variance = a.running_var[c];
  }
  float inv = 1.0f / sqrtf(variance + a.eps);
  if (g.id == 0) a.invstd[c] = inv;
  for (int64_t j = g.id; j < s.samples; j += g.size) {
    auto i = Offset(s, c, j);
    float centered = static_cast<float>(a.input[i] - mean);
    float norm = centered * inv;
    a.normalized[i] = norm;
    a.output[i] = norm * a.weight[c] + a.bias[c];
  }
}
template <class Group>
BN_INLINE void Backward(BackwardArgs a, int64_t c, Group g) {
  auto s = a.shape;
  double db = 0, dw = 0;
  for (int64_t j = g.id; j < s.samples; j += g.size) {
    auto i = Offset(s, c, j);
    db += a.gradient[i];
    dw += a.gradient[i] * a.normalized[i];
  }
  db = g.Sum(db);
  dw = g.Sum(dw);
  if (g.id == 0) {
    a.db[c] = db;
    a.dw[c] = dw;
  }
  for (int64_t j = g.id; j < s.samples; j += g.size) {
    auto i = Offset(s, c, j);
    double grad = a.gradient[i];
    if (s.training) grad -= (db + a.normalized[i] * dw) / s.samples;
    a.dx[i] = grad * a.weight[c] * a.invstd[c];
  }
}
#undef BN_INLINE
}  // namespace infini_train::kernels::bn
