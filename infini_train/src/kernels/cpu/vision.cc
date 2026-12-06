#include <stddef.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
using T = std::shared_ptr<Tensor>;
using Ts = std::vector<T>;
using Shape = std::vector<int64_t>;
float *Ptr(const T &t) { return static_cast<float *>(t->DataPtr()); }
T FloatTensor(const Shape &dims) {
  return std::make_shared<Tensor>(dims, DataType::kFLOAT32);
}
void CheckImage(const T &x) {
  CHECK(x->Dtype() == DataType::kFLOAT32);
  CHECK_EQ(x->Dims().size(), 4);
  for (auto size : x->Dims()) CHECK_GT(size, 0);
}

Ts BatchNorm2dForward(T x, T scale, T bias, T running_mean, T running_var,
                      bool train, double eps, float momentum) {
  CheckImage(x);
  const auto &s = x->Dims();
  const int n = s[0], channels = s[1], spatial = s[2] * s[3],
            count = n * spatial;
  CHECK_EQ(scale->NumElements(), channels);
  CHECK(!train || count > 1);
  auto mean = FloatTensor({channels}), inv = FloatTensor({channels}),
       y = FloatTensor(s);
  auto *x_data = Ptr(x);
  auto *scale_data = Ptr(scale);
  auto *bias_data = Ptr(bias);
  auto *running_mean_data = Ptr(running_mean);
  auto *running_var_data = Ptr(running_var);
  auto *mean_data = Ptr(mean);
  auto *inv_data = Ptr(inv);
  auto *y_data = Ptr(y);
  for (int c = 0; c < channels; ++c) {
    float m = running_mean_data[c], var = running_var_data[c];
    if (train) {
      double sum = 0, ss = 0;
      for (int b = 0; b < n; ++b) {
        const float *row = x_data + (b * channels + c) * spatial;
        sum = std::accumulate(row, row + spatial, sum);
      }
      m = sum / count;
      for (int b = 0; b < n; ++b) {
        const float *row = x_data + (b * channels + c) * spatial;
        for (int j = 0; j < spatial; ++j) {
          float d = row[j] - m;
          ss += d * d;
        }
      }
      var = float(ss) / count;
      running_mean_data[c] =
          (1 - momentum) * running_mean_data[c] + momentum * m;
      running_var_data[c] = (1 - momentum) * running_var_data[c] +
                            double(momentum) * (float(ss) / (count - 1));
    }
    float invstd = train ? float(1.0 / std::sqrt(double(var) + eps))
                         : 1.f / std::sqrt(var + float(eps));
    mean_data[c] = m;
    inv_data[c] = invstd;
    float a = invstd * scale_data[c], offset = bias_data[c] - m * a;
    for (int b = 0; b < n; ++b) {
      int start = (b * channels + c) * spatial;
      for (int j = start; j < start + spatial; ++j)
        y_data[j] = x_data[j] * a + offset;
    }
  }
  return {y, mean, inv};
}
Ts BatchNorm2dBackward(T x, T scale, T mean, T inv, T dy, bool train,
                       double /*eps*/) {
  auto &s = x->Dims();
  const int n = s[0], channels = s[1], spatial = s[2] * s[3],
            count = n * spatial;
  auto dx = FloatTensor(s), dw = FloatTensor({channels}),
       db = FloatTensor({channels});
  auto *x_data = Ptr(x);
  auto *dy_data = Ptr(dy);
  auto *scale_data = Ptr(scale);
  auto *mean_data = Ptr(mean);
  auto *inv_data = Ptr(inv);
  auto *dx_data = Ptr(dx);
  auto *dw_data = Ptr(dw);
  auto *db_data = Ptr(db);
  for (int c = 0; c < channels; ++c) {
    double sum = 0, centered_sum = 0;
    const float m = mean_data[c], iv = inv_data[c];
    for (int b = 0; b < n; ++b) {
      int off = (b * channels + c) * spatial;
      // Accumulate each spatial plane in FP32 lanes, then combine samples
      // in FP64 to retain small channelwise gradients after cancellation.
      float sums[4] = {}, dots[4] = {};
      for (int j = 0; j < spatial; ++j) {
        const int lane = j % 4;
        sums[lane] += dy_data[off + j];
        dots[lane] += (x_data[off + j] - m) * dy_data[off + j];
      }
      sum += (sums[0] + sums[2]) + (sums[1] + sums[3]);
      centered_sum += (dots[0] + dots[2]) + (dots[1] + dots[3]);
    }
    db_data[c] = sum;
    dw_data[c] = centered_sum * iv;
    const float avg = train ? sum / count : 0,
                project = train ? float(centered_sum) * iv * iv / count : 0;

    for (int b = 0; b < n; ++b) {
      int off = (b * channels + c) * spatial;
      for (int j = off; j < off + spatial; ++j)
        dx_data[j] =
            (dy_data[j] - avg - (x_data[j] - m) * project) * iv * scale_data[c];
    }
  }
  return {dx, dw, db};
}
T ReluForward(T x, float cap) {
  CHECK(x->Dtype() == DataType::kFLOAT32);
  auto y = FloatTensor(x->Dims());
  auto *x_data = Ptr(x);
  auto *y_data = Ptr(y);
  for (size_t i = 0, n = x->NumElements(); i < n; ++i)
    y_data[i] = std::clamp(x_data[i], 0.f, cap);
  return y;
}
T ReluBackward(T y, T dy, float cap) {
  auto dx = FloatTensor(y->Dims());
  auto *dy_data = Ptr(dy);
  auto *y_data = Ptr(y);
  auto *dx_data = Ptr(dx);
  for (size_t i = 0, n = y->NumElements(); i < n; ++i)
    dx_data[i] = y_data[i] > 0 && y_data[i] < cap ? dy_data[i] : 0.f;
  return dx;
}
Ts MaxPool2dForward(T x, int kernel, int stride, int pad) {
  CheckImage(x);
  auto &s = x->Dims();
  int h = s[2], w = s[3];
  CHECK_GE(h + 2 * pad, kernel);
  CHECK_GE(w + 2 * pad, kernel);
  int oh = (h + 2 * pad - kernel) / stride + 1,
      ow = (w + 2 * pad - kernel) / stride + 1;
  Shape shape{s[0], s[1], oh, ow};
  auto y = FloatTensor(shape),
       index = std::make_shared<Tensor>(shape, DataType::kINT64);
  auto *x_data = Ptr(x);
  auto *y_data = Ptr(y);
  for (int plane = 0; plane < s[0] * s[1]; ++plane)
    for (int oy = 0; oy < oh; ++oy)
      for (int ox = 0; ox < ow; ++ox) {
        int sy = oy * stride - pad, sx = ox * stride - pad;
        int64_t best = -1;
        float max = -std::numeric_limits<float>::infinity();
        for (int iy = std::max(0, sy); iy < std::min(h, sy + kernel); ++iy)
          for (int ix = std::max(0, sx); ix < std::min(w, sx + kernel); ++ix) {
            int64_t pos = (plane * h + iy) * w + ix;
            float v = x_data[pos];
            if (best < 0 || v > max || std::isnan(v)) {
              best = pos;
              max = v;
            }
          }
        auto j = (plane * oh + oy) * ow + ox;
        y_data[j] = max;
        static_cast<int64_t *>(index->DataPtr())[j] = best;
      }
  return {y, index};
}
T MaxPool2dBackward(T dy, T index, Shape shape, int /*kernel*/, int /*stride*/,
                    int /*padding*/) {
  auto dx = FloatTensor(shape);
  dx->Fill(0.f);
  auto *dx_data = Ptr(dx);
  auto *dy_data = Ptr(dy);
  auto *indices = static_cast<const int64_t *>(index->DataPtr());
  for (size_t i = 0; i < dy->NumElements(); ++i)
    dx_data[indices[i]] += dy_data[i];
  return dx;
}
// Accumulate independent FP32 lanes before the final scalar reduction. On
// the CIFAR feature maps this also agrees with ATen's contiguous ARM sum.
float SpatialSum(const float *row, int size) {
  std::array<float, 32> partial{};
  int i = 0;
  for (; i + 32 <= size; i += 32)
    for (int j = 0; j < 32; ++j) partial[j] += row[i + j];
  for (; i + 8 <= size; i += 8)
    for (int j = 0; j < 8; ++j) partial[j] += row[i + j];
  for (int block = 8; block < 32; block += 8)
    for (int j = 0; j < 8; ++j) partial[j] += partial[block + j];
  float total = std::accumulate(row + i, row + size, 0.f);
  return std::accumulate(partial.begin(), partial.begin() + 8, total);
}
T GlobalAvgForward(T x) {
  CheckImage(x);
  auto &s = x->Dims();
  int spatial = s[2] * s[3];
  auto y = FloatTensor({s[0], s[1], 1, 1});
  for (int i = 0; i < s[0] * s[1]; ++i) {
    auto *row = Ptr(x) + i * spatial;
    Ptr(y)[i] = SpatialSum(row, spatial) / spatial;
  }
  return y;
}
T GlobalAvgBackward(T dy, Shape shape) {
  auto dx = FloatTensor(shape);
  int spatial = shape[2] * shape[3];
  for (size_t i = 0; i < dy->NumElements(); ++i)
    std::fill_n(Ptr(dx) + i * spatial, spatial, Ptr(dy)[i] / spatial);
  return dx;
}
T FusedAddReluForward(T a, T b) {
  CHECK(a->Dims() == b->Dims() && a->Dtype() == DataType::kFLOAT32 &&
        b->Dtype() == DataType::kFLOAT32);
  auto y = FloatTensor(a->Dims());
  const float *ap = Ptr(a), *bp = Ptr(b);
  float *yp = Ptr(y);
  for (size_t i = 0, n = a->NumElements(); i < n; ++i) {
    float v = ap[i] + bp[i];
    yp[i] = v > 0.f ? v : 0.f;
  }
  return y;
}
Ts FusedAddReluBackward(T y, T dy) {
  auto da = FloatTensor(y->Dims());
  auto db = FloatTensor(y->Dims());
  const float *yp = Ptr(y), *gp = Ptr(dy);
  float *ap = Ptr(da), *bp = Ptr(db);
  for (size_t i = 0, n = y->NumElements(); i < n; ++i) {
    float g = yp[i] > 0.f ? gp[i] : 0.f;
    ap[i] = g;
    bp[i] = g;
  }
  return {da, db};
}
Ts FusedBnReluForward(T x, T scale, T bias, T rm, T rv, T counter, bool train,
                      double eps, float momentum, float cap) {
  if (train && counter) ++*static_cast<int64_t *>(counter->DataPtr());
  auto bn = BatchNorm2dForward(x, scale, bias, rm, rv, train, eps, momentum);
  return {ReluForward(bn[0], cap), bn[1], bn[2]};
}
Ts FusedBnReluBackward(T x, T scale, T mean, T inv, T y_act, T dy, bool train,
                       double eps, float cap) {
  auto dpre = ReluBackward(y_act, dy, cap);
  return BatchNorm2dBackward(x, scale, mean, inv, dpre, train, eps);
}
}  // namespace
REGISTER_KERNEL(Device::DeviceType::kCPU, BatchNorm2dForward,
                BatchNorm2dForward)
REGISTER_KERNEL(Device::DeviceType::kCPU, BatchNorm2dBackward,
                BatchNorm2dBackward)
REGISTER_KERNEL(Device::DeviceType::kCPU, ReluForward, ReluForward)
REGISTER_KERNEL(Device::DeviceType::kCPU, ReluBackward, ReluBackward)
REGISTER_KERNEL(Device::DeviceType::kCPU, MaxPool2dForward, MaxPool2dForward)
REGISTER_KERNEL(Device::DeviceType::kCPU, MaxPool2dBackward, MaxPool2dBackward)
REGISTER_KERNEL(Device::DeviceType::kCPU, GlobalAvgForward, GlobalAvgForward)
REGISTER_KERNEL(Device::DeviceType::kCPU, GlobalAvgBackward, GlobalAvgBackward)
REGISTER_KERNEL(Device::DeviceType::kCPU, FusedAddReluForward,
                FusedAddReluForward)
REGISTER_KERNEL(Device::DeviceType::kCPU, FusedAddReluBackward,
                FusedAddReluBackward)
REGISTER_KERNEL(Device::DeviceType::kCPU, FusedBnReluForward,
                FusedBnReluForward)
REGISTER_KERNEL(Device::DeviceType::kCPU, FusedBnReluBackward,
                FusedBnReluBackward)
}  // namespace infini_train::kernels::cpu
