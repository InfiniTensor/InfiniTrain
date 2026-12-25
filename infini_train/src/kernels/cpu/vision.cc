#include "infini_train/src/kernels/common/vision.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "Eigen/Dense"

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"

#include "infini_train/src/kernels/common/vision_spatial.h"

namespace infini_train::kernels::cpu {
namespace {
using namespace vision;
using Matrix =
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using ReadMatrix = Eigen::Map<const Matrix>;
using WriteMatrix = Eigen::Map<Matrix>;

// Columns are output positions. Only one sample/group is materialized at a
// time.
void ImageColumns(const ConvShape &s, const float *image, float *cols) {
  const int64_t channels = s.cin / s.groups;
  for (int64_t c = 0; c < channels; ++c) {
    for (int64_t ky = 0; ky < s.k; ++ky) {
      for (int64_t kx = 0; kx < s.k; ++kx) {
        float *row = cols + ((c * s.k + ky) * s.k + kx) * s.oh * s.ow;
        for (int64_t oy = 0; oy < s.oh; ++oy) {
          const int64_t y = oy * s.stride + ky - s.pad;
          for (int64_t ox = 0; ox < s.ow; ++ox) {
            const int64_t x = ox * s.stride + kx - s.pad;
            const bool inside = y >= 0 && y < s.h && x >= 0 && x < s.w;
            row[oy * s.ow + ox] = inside ? image[(c * s.h + y) * s.w + x] : 0;
          }
        }
      }
    }
  }
}

void FoldColumns(const ConvShape &s, const Matrix &cols, float *image) {
  std::fill_n(image, s.cin / s.groups * s.h * s.w, 0.0f);
  for (int64_t c = 0; c < s.cin / s.groups; ++c) {
    for (int64_t ky = 0; ky < s.k; ++ky) {
      for (int64_t kx = 0; kx < s.k; ++kx) {
        const float *row =
            cols.data() + ((c * s.k + ky) * s.k + kx) * s.oh * s.ow;
        for (int64_t oy = 0; oy < s.oh; ++oy) {
          const int64_t y = oy * s.stride + ky - s.pad;
          if (y < 0 || y >= s.h) continue;
          for (int64_t ox = 0; ox < s.ow; ++ox) {
            const int64_t x = ox * s.stride + kx - s.pad;
            if (x >= 0 && x < s.w)
              image[(c * s.h + y) * s.w + x] += row[oy * s.ow + ox];
          }
        }
      }
    }
  }
}

void Convolution(ConvArgs a, bool backward) {
  const auto &s = a.shape;
  const int64_t cin = s.cin / s.groups, cout = s.cout / s.groups;
  const int64_t rows = cin * s.k * s.k, hw = s.oh * s.ow;
  const bool pointwise = s.k == 1 && s.stride == 1 && s.pad == 0;
#ifdef USE_OMP
#pragma omp parallel for if (s.groups > 1)
#endif
  for (int64_t group = 0; group < s.groups; ++group) {
    const ReadMatrix weight(a.weight + group * cout * rows, cout, rows);
    Matrix columns;
    if (!pointwise) columns.resize(rows, hw);
    if (a.dw) std::fill_n(a.dw + group * cout * rows, cout * rows, 0.0f);
    if (a.db) std::fill_n(a.db + group * cout, cout, 0.0f);
    for (int64_t n = 0; n < s.n; ++n) {
      const int64_t in_offset = (n * s.cin + group * cin) * s.h * s.w;
      const int64_t out_offset = (n * s.cout + group * cout) * hw;
      if (!pointwise && (!backward || a.dw))
        ImageColumns(s, a.x + in_offset, columns.data());
      const ReadMatrix x(pointwise ? a.x + in_offset : columns.data(), rows,
                         hw);
      if (!backward) {
        WriteMatrix y(a.y + out_offset, cout, hw);
        y.noalias() = weight * x;
        if (a.bias)
          y.colwise() +=
              Eigen::Map<const Eigen::VectorXf>(a.bias + group * cout, cout);
        continue;
      }
      const ReadMatrix dy(a.dy + out_offset, cout, hw);
      if (a.dw) {
        WriteMatrix dw(a.dw + group * cout * rows, cout, rows);
        dw.noalias() += dy * x.transpose();
      }
      if (a.db) {
        Eigen::Map<Eigen::VectorXf> db(a.db + group * cout, cout);
        db += dy.rowwise().sum();
      }
      if (a.dx) {
        if (pointwise) {
          WriteMatrix dx(a.dx + in_offset, cin, hw);
          dx.noalias() = weight.transpose() * dy;
        } else {
          columns.noalias() = weight.transpose() * dy;
          FoldColumns(s, columns, a.dx + in_offset);
        }
      }
    }
  }
}

void Conv2dForward(Device, ConvArgs args) { Convolution(args, false); }
void Conv2dBackward(Device, ConvArgs args) { Convolution(args, true); }

void BatchNorm2dForward(Device, BatchNormArgs a) {
  const int64_t m = a.n * a.spatial;
  if (a.training) ++*a.batches;
#ifdef USE_OMP
#pragma omp parallel for
#endif
  for (int64_t c = 0; c < a.c; ++c) {
    double mean = a.running_mean[c], var = a.running_var[c];
    if (a.training) {
      double sum = 0;
      for (int64_t n = 0; n < a.n; ++n) {
        const float *values = a.x + (n * a.c + c) * a.spatial;
        for (int64_t p = 0; p < a.spatial; ++p) sum += values[p];
      }
      mean = sum / m;
      double centered = 0;
      for (int64_t n = 0; n < a.n; ++n) {
        const float *values = a.x + (n * a.c + c) * a.spatial;
        for (int64_t p = 0; p < a.spatial; ++p) {
          const double delta = values[p] - mean;
          centered += delta * delta;
        }
      }
      var = centered / m;
      a.running_mean[c] =
          (1 - a.momentum) * a.running_mean[c] + a.momentum * mean;
      a.running_var[c] =
          (1 - a.momentum) * a.running_var[c] + a.momentum * centered / (m - 1);
    }
    a.mean[c] = static_cast<float>(mean);
    a.invstd[c] = static_cast<float>(1.0 / std::sqrt(var + a.eps));
    for (int64_t n = 0; n < a.n; ++n) {
      const int64_t base = (n * a.c + c) * a.spatial;
      for (int64_t p = 0; p < a.spatial; ++p) {
        const float normalized = (a.x[base + p] - a.mean[c]) * a.invstd[c];
        a.y[base + p] = normalized * a.weight[c] + a.bias[c];
      }
    }
  }
}

void BatchNorm2dBackward(Device, BatchNormArgs a) {
  const int64_t m = a.n * a.spatial;
#ifdef USE_OMP
#pragma omp parallel for
#endif
  for (int64_t c = 0; c < a.c; ++c) {
    double db = 0, dw = 0;
    for (int64_t n = 0; n < a.n; ++n) {
      const int64_t base = (n * a.c + c) * a.spatial;
      for (int64_t p = 0; p < a.spatial; ++p) {
        const float normalized = (a.x[base + p] - a.mean[c]) * a.invstd[c];
        db += a.dy[base + p];
        dw += static_cast<double>(a.dy[base + p]) * normalized;
      }
    }
    if (a.db) a.db[c] = static_cast<float>(db);
    if (a.dw) a.dw[c] = static_cast<float>(dw);
    if (!a.dx) continue;
    for (int64_t n = 0; n < a.n; ++n) {
      const int64_t base = (n * a.c + c) * a.spatial;
      for (int64_t p = 0; p < a.spatial; ++p) {
        const float normalized = (a.x[base + p] - a.mean[c]) * a.invstd[c];
        const double correction = a.training ? (db + normalized * dw) / m : 0;
        a.dx[base + p] =
            a.weight[c] * a.invstd[c] * (a.dy[base + p] - correction);
      }
    }
  }
}

void VisionActivation(Device, ActivationArgs a) {
#ifdef USE_OMP
#pragma omp parallel for if (a.count >= 32768)
#endif
  for (int64_t i = 0; i < a.count; ++i) Activate(a, i);
}
void VisionPoolForward(Device, PoolArgs a) {
#ifdef USE_OMP
#pragma omp parallel for if (a.planes * a.oh * a.ow >= 1024)
#endif
  for (int64_t i = 0; i < a.planes * a.oh * a.ow; ++i) PoolForwardAt(a, i);
}
void VisionPoolBackward(Device, PoolArgs a) {
#ifdef USE_OMP
#pragma omp parallel for if (a.planes * a.h * a.w >= 32768)
#endif
  for (int64_t i = 0; i < a.planes * a.h * a.w; ++i) PoolBackwardAt(a, i);
}

}  // namespace
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_VISION(name)                               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, name, \
                  infini_train::kernels::cpu::name)
REGISTER_CPU_VISION(Conv2dForward)
REGISTER_CPU_VISION(Conv2dBackward)
REGISTER_CPU_VISION(BatchNorm2dForward)
REGISTER_CPU_VISION(BatchNorm2dBackward)
REGISTER_CPU_VISION(VisionActivation)
REGISTER_CPU_VISION(VisionPoolForward)
REGISTER_CPU_VISION(VisionPoolBackward)
#undef REGISTER_CPU_VISION
