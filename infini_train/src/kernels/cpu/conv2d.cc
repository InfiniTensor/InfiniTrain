#include "infini_train/src/kernels/common/conv2d.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "Eigen/Dense"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {
using Matrix =
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using ConstMap = Eigen::Map<const Matrix>;
using Map = Eigen::Map<Matrix>;

void Im2Col(const float *x, float *col, const Conv2dGeometry &g) {
  for (int64_t ic = 0; ic < g.ci_group; ++ic) {
    for (int64_t ky = 0; ky < g.kh; ++ky) {
      for (int64_t kx = 0; kx < g.kw; ++kx) {
        float *dst = col + ((ic * g.kh + ky) * g.kw + kx) * g.spatial;
        for (int64_t oy = 0; oy < g.oh; ++oy) {
          const int64_t iy = oy * g.stride - g.padding + ky;
          for (int64_t ox = 0; ox < g.ow; ++ox) {
            const int64_t ix = ox * g.stride - g.padding + kx;
            dst[oy * g.ow + ox] = iy >= 0 && iy < g.h && ix >= 0 && ix < g.w
                                      ? x[(ic * g.h + iy) * g.w + ix]
                                      : 0.0f;
          }
        }
      }
    }
  }
}

void Col2Im(const float *col, float *dx, const Conv2dGeometry &g) {
  std::fill(dx, dx + g.ci_group * g.input_spatial, 0.0f);
  for (int64_t ic = 0; ic < g.ci_group; ++ic) {
    for (int64_t ky = 0; ky < g.kh; ++ky) {
      for (int64_t kx = 0; kx < g.kw; ++kx) {
        const float *src = col + ((ic * g.kh + ky) * g.kw + kx) * g.spatial;
        for (int64_t oy = 0; oy < g.oh; ++oy) {
          const int64_t iy = oy * g.stride - g.padding + ky;
          for (int64_t ox = 0; ox < g.ow; ++ox) {
            const int64_t ix = ox * g.stride - g.padding + kx;
            if (iy >= 0 && iy < g.h && ix >= 0 && ix < g.w)
              dx[(ic * g.h + iy) * g.w + ix] += src[oy * g.ow + ox];
          }
        }
      }
    }
  }
}

void DepthForward(const float *x, const float *w, const float *bias, float *y,
                  const Conv2dGeometry &g) {
#ifdef USE_OMP
#pragma omp parallel for
#endif
  for (int64_t nc = 0; nc < g.n * g.co; ++nc) {
    const int64_t n = nc / g.co, oc = nc % g.co;
    const float *xi = x + (n * g.ci + oc / g.co_group) * g.input_spatial;
    const float *wi = w + oc * g.kh * g.kw;
    float *yi = y + nc * g.spatial;
    for (int64_t oy = 0; oy < g.oh; ++oy) {
      for (int64_t ox = 0; ox < g.ow; ++ox) {
        float value = bias ? bias[oc] : 0.0f;
        for (int64_t ky = 0; ky < g.kh; ++ky) {
          const int64_t iy = oy * g.stride - g.padding + ky;
          for (int64_t kx = 0; kx < g.kw; ++kx) {
            const int64_t ix = ox * g.stride - g.padding + kx;
            if (iy >= 0 && iy < g.h && ix >= 0 && ix < g.w)
              value += xi[iy * g.w + ix] * wi[ky * g.kw + kx];
          }
        }
        yi[oy * g.ow + ox] = value;
      }
    }
  }
}

void DepthBackwardInput(const float *w, const float *dy, float *dx,
                        const Conv2dGeometry &g) {
#ifdef USE_OMP
#pragma omp parallel for
#endif
  for (int64_t nc = 0; nc < g.n * g.ci; ++nc) {
    const int64_t n = nc / g.ci, ic = nc % g.ci;
    float *dxi = dx + nc * g.input_spatial;
    std::fill(dxi, dxi + g.input_spatial, 0.0f);
    for (int64_t m = 0; m < g.co_group; ++m) {
      const int64_t oc = ic * g.co_group + m;
      const float *wi = w + oc * g.kh * g.kw;
      const float *dyi = dy + (n * g.co + oc) * g.spatial;
      for (int64_t oy = 0; oy < g.oh; ++oy) {
        for (int64_t ox = 0; ox < g.ow; ++ox) {
          const float d = dyi[oy * g.ow + ox];
          for (int64_t ky = 0; ky < g.kh; ++ky) {
            const int64_t iy = oy * g.stride - g.padding + ky;
            for (int64_t kx = 0; kx < g.kw; ++kx) {
              const int64_t ix = ox * g.stride - g.padding + kx;
              if (iy >= 0 && iy < g.h && ix >= 0 && ix < g.w)
                dxi[iy * g.w + ix] += d * wi[ky * g.kw + kx];
            }
          }
        }
      }
    }
  }
}

void DepthBackwardWeight(const float *x, const float *dy, float *dw,
                         const Conv2dGeometry &g) {
#ifdef USE_OMP
#pragma omp parallel for
#endif
  for (int64_t oc = 0; oc < g.co; ++oc) {
    for (int64_t ky = 0; ky < g.kh; ++ky) {
      for (int64_t kx = 0; kx < g.kw; ++kx) {
        float sum = 0.0f;
        for (int64_t n = 0; n < g.n; ++n) {
          const float *xi = x + (n * g.ci + oc / g.co_group) * g.input_spatial;
          const float *dyi = dy + (n * g.co + oc) * g.spatial;
          for (int64_t oy = 0; oy < g.oh; ++oy) {
            const int64_t iy = oy * g.stride - g.padding + ky;
            for (int64_t ox = 0; ox < g.ow; ++ox) {
              const int64_t ix = ox * g.stride - g.padding + kx;
              if (iy >= 0 && iy < g.h && ix >= 0 && ix < g.w)
                sum += xi[iy * g.w + ix] * dyi[oy * g.ow + ox];
            }
          }
        }
        dw[(oc * g.kh + ky) * g.kw + kx] = sum;
      }
    }
  }
}
}  // namespace

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      int64_t stride, int64_t padding,
                                      int64_t groups) {
  const Conv2dGeometry g(input->Dims(), weight->Dims(), stride, padding,
                         groups);
  auto out = std::make_shared<Tensor>(g.OutputDims(), DataType::kFLOAT32,
                                      input->GetDevice());
  const auto *x = static_cast<const float *>(input->DataPtr());
  const auto *w = static_cast<const float *>(weight->DataPtr());
  const auto *b = bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  auto *y = static_cast<float *>(out->DataPtr());
  if (g.depthwise) {
    DepthForward(x, w, b, y, g);
    return out;
  }
  std::vector<float> col(g.pointwise ? 0 : g.k * g.spatial);
  for (int64_t n = 0; n < g.n; ++n) {
    for (int64_t group = 0; group < g.groups; ++group) {
      const float *xi = x + (n * g.ci + group * g.ci_group) * g.input_spatial;
      if (!g.pointwise) Im2Col(xi, col.data(), g);
      const float *columns = g.pointwise ? xi : col.data();
      ConstMap wm(w + group * g.co_group * g.k, g.co_group, g.k);
      ConstMap cm(columns, g.k, g.spatial);
      auto *yi = y + (n * g.co + group * g.co_group) * g.spatial;
      Map ym(yi, g.co_group, g.spatial);
      ym.noalias() = wm * cm;
      if (b) {
        for (int64_t oc = 0; oc < g.co_group; ++oc) {
          const float bias_value = b[group * g.co_group + oc];
          for (int64_t pos = 0; pos < g.spatial; ++pos) {
            yi[oc * g.spatial + pos] += bias_value;
          }
        }
      }
    }
  }
  return out;
}

std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &weight, const std::shared_ptr<Tensor> &grad,
    const std::vector<int64_t> &input_dims, int64_t stride, int64_t padding,
    int64_t groups) {
  const Conv2dGeometry g(input_dims, weight->Dims(), stride, padding, groups);
  auto out = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32,
                                      grad->GetDevice());
  const auto *w = static_cast<const float *>(weight->DataPtr());
  const auto *dy = static_cast<const float *>(grad->DataPtr());
  auto *dx = static_cast<float *>(out->DataPtr());
  if (g.depthwise) {
    DepthBackwardInput(w, dy, dx, g);
    return out;
  }
  std::vector<float> col(g.pointwise ? 0 : g.k * g.spatial);
  for (int64_t n = 0; n < g.n; ++n) {
    for (int64_t group = 0; group < g.groups; ++group) {
      float *dxi = dx + (n * g.ci + group * g.ci_group) * g.input_spatial;
      ConstMap wm(w + group * g.co_group * g.k, g.co_group, g.k);
      ConstMap dym(dy + (n * g.co + group * g.co_group) * g.spatial, g.co_group,
                   g.spatial);
      Map cm(g.pointwise ? dxi : col.data(), g.k, g.spatial);
      cm.noalias() = wm.transpose() * dym;
      if (!g.pointwise) Col2Im(col.data(), dxi, g);
    }
  }
  return out;
}

std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &grad,
    const std::vector<int64_t> &weight_dims, int64_t stride, int64_t padding,
    int64_t groups) {
  const Conv2dGeometry g(input->Dims(), weight_dims, stride, padding, groups);
  auto out = std::make_shared<Tensor>(weight_dims, DataType::kFLOAT32,
                                      grad->GetDevice());
  const auto *x = static_cast<const float *>(input->DataPtr());
  const auto *dy = static_cast<const float *>(grad->DataPtr());
  auto *dw = static_cast<float *>(out->DataPtr());
  if (g.depthwise) {
    DepthBackwardWeight(x, dy, dw, g);
    return out;
  }
  std::fill(dw, dw + out->NumElements(), 0.0f);
  std::vector<float> col(g.pointwise ? 0 : g.k * g.spatial);
  for (int64_t n = 0; n < g.n; ++n) {
    for (int64_t group = 0; group < g.groups; ++group) {
      const float *xi = x + (n * g.ci + group * g.ci_group) * g.input_spatial;
      if (!g.pointwise) Im2Col(xi, col.data(), g);
      ConstMap cm(g.pointwise ? xi : col.data(), g.k, g.spatial);
      ConstMap dym(dy + (n * g.co + group * g.co_group) * g.spatial, g.co_group,
                   g.spatial);
      Map dwm(dw + group * g.co_group * g.k, g.co_group, g.k);
      dwm.noalias() += dym * cm.transpose();
    }
  }
  return out;
}

std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad) {
  const auto &dims = grad->Dims();
  auto out = std::make_shared<Tensor>(std::vector<int64_t>{dims[1]},
                                      DataType::kFLOAT32, grad->GetDevice());
  const auto *dy = static_cast<const float *>(grad->DataPtr());
  auto *db = static_cast<float *>(out->DataPtr());
  const int64_t spatial = dims[2] * dims[3];
  for (int64_t oc = 0; oc < dims[1]; ++oc) {
    float sum = 0.0f;
    for (int64_t n = 0; n < dims[0]; ++n)
      for (int64_t p = 0; p < spatial; ++p)
        sum += dy[(n * dims[1] + oc) * spatial + p];
    db[oc] = sum;
  }
  return out;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_CONV2D_KERNEL(name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, name, \
                  infini_train::kernels::cpu::name)
REGISTER_CPU_CONV2D_KERNEL(Conv2dForward)
REGISTER_CPU_CONV2D_KERNEL(Conv2dBackwardInput)
REGISTER_CPU_CONV2D_KERNEL(Conv2dBackwardWeight)
REGISTER_CPU_CONV2D_KERNEL(Conv2dBackwardBias)
#undef REGISTER_CPU_CONV2D_KERNEL
