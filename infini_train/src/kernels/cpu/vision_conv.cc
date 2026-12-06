#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include "Eigen/Dense"
#endif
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

void Gemm(bool ta, bool tb, int m, int n, int k, const float *a, const float *b,
          float beta, float *c) {
#ifdef __APPLE__
  cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans,
              tb ? CblasTrans : CblasNoTrans, m, n, k, 1, a, ta ? m : k, b,
              tb ? k : n, beta, c, n);
#else
  using Matrix =
      Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  Eigen::Map<const Matrix> lhs(a, ta ? k : m, ta ? m : k),
      rhs(b, tb ? n : k, tb ? k : n);
  Eigen::Map<Matrix> target(c, m, n);
  if (beta == 0) target.setZero();
  if (ta)
    target.noalias() += lhs.transpose() * rhs;
  else if (tb)
    target.noalias() += lhs * rhs.transpose();
  else
    target.noalias() += lhs * rhs;
#endif
}

struct ConvShape {
  int n, ic, h, w, oc, kh, kw, oh, ow, icg, ocg, stride, pad, groups;
  ConvShape(const T &x, const T &weight, int step, int padding, int count)
      : stride(step), pad(padding), groups(count) {
    CHECK(x->Dtype() == DataType::kFLOAT32 &&
          weight->Dtype() == DataType::kFLOAT32);
    CHECK_EQ(x->Dims().size(), 4);
    CHECK_EQ(weight->Dims().size(), 4);
    auto &s = x->Dims();
    auto &f = weight->Dims();
    n = s[0];
    ic = s[1];
    h = s[2];
    w = s[3];
    oc = f[0];
    kh = f[2];
    kw = f[3];
    CHECK_EQ(ic, groups * f[1]);
    CHECK_EQ(oc % groups, 0);
    CHECK_GE(h + 2 * pad, kh);
    CHECK_GE(w + 2 * pad, kw);
    oh = (h + 2 * pad - kh) / stride + 1;
    ow = (w + 2 * pad - kw) / stride + 1;
    icg = ic / groups;
    ocg = oc / groups;
  }
  bool Direct() const { return kh == 1 && kw == 1 && pad == 0 && stride == 1; }
};

// One group's columns fit in a per-call scratch buffer. The scatter uses the
// identical patch indices so overlapping receptive fields accumulate into dx.
template <bool Scatter>
void Patches(float *image, float *columns, const ConvShape &s) {
  for (int c = 0; c < s.icg; ++c)
    for (int ky = 0; ky < s.kh; ++ky)
      for (int kx = 0; kx < s.kw; ++kx)
        for (int oy = 0; oy < s.oh; ++oy, columns += s.ow) {
          int iy = oy * s.stride + ky - s.pad;
          if (iy < 0 || iy >= s.h) {
            if constexpr (!Scatter) std::fill_n(columns, s.ow, 0.f);
            continue;
          }
          float *row = image + (c * s.h + iy) * s.w;
          int start =
              std::clamp((s.pad - kx + s.stride - 1) / s.stride, 0, s.ow);
          int end = std::clamp((s.w + s.pad - kx + s.stride - 1) / s.stride,
                               start, s.ow);
          if constexpr (!Scatter) {
            std::fill_n(columns, start, 0.f);
            std::fill(columns + end, columns + s.ow, 0.f);
          }
          if (start == end) continue;
          if constexpr (!Scatter) {
            if (s.stride == 1) {
              std::copy_n(row + start + kx - s.pad, end - start,
                          columns + start);
              continue;
            }
          }
          for (int ox = start; ox < end; ++ox) {
            auto &pixel = row[ox * s.stride + kx - s.pad];
            if constexpr (Scatter)
              pixel += columns[ox];
            else
              columns[ox] = pixel;
          }
        }
}

float *Ptr(const T &x) { return static_cast<float *>(x->DataPtr()); }

T Conv2dForward(T x, T weight, T bias, int stride, int padding, int groups) {
  ConvShape s(x, weight, stride, padding, groups);
  const int sites = s.oh * s.ow, depth = s.icg * s.kh * s.kw;
  auto y = std::make_shared<Tensor>(Shape{s.n, s.oc, s.oh, s.ow},
                                    DataType::kFLOAT32);
  std::vector<float> scratch(s.Direct() ? 0 : depth * sites);
  for (int b = 0; b < s.n; ++b)
    for (int g = 0; g < groups; ++g) {
      float *input = Ptr(x) + (b * groups + g) * s.icg * s.h * s.w;
      float *cols = input;
      if (!s.Direct()) {
        cols = scratch.data();
        Patches<false>(input, cols, s);
      }
      float *output = Ptr(y) + (b * groups + g) * s.ocg * sites;
      Gemm(false, false, s.ocg, sites, depth, Ptr(weight) + g * s.ocg * depth,
           cols, 0, output);
      if (bias)
        for (int c = 0; c < s.ocg; ++c) {
          const float v = Ptr(bias)[g * s.ocg + c];
          for (int j = 0; j < sites; ++j) output[c * sites + j] += v;
        }
    }
  return y;
}

Ts Conv2dBackward(T x, T weight, T dy, int stride, int padding, int groups,
                  bool need_x, bool need_w, bool need_b) {
  ConvShape s(x, weight, stride, padding, groups);
  const int sites = s.oh * s.ow, depth = s.icg * s.kh * s.kw;
  auto dx = need_x ? std::make_shared<Tensor>(x->Dims(), DataType::kFLOAT32)
                   : nullptr;
  auto dw = need_w
                ? std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32)
                : nullptr;
  auto db = need_b ? std::make_shared<Tensor>(Shape{s.oc}, DataType::kFLOAT32)
                   : nullptr;
  if (dx && !s.Direct()) dx->Fill(0.f);
  if (db) db->Fill(0.f);
  std::vector<float> scratch(s.Direct() ? 0 : depth * sites);
  for (int b = 0; b < s.n; ++b)
    for (int g = 0; g < groups; ++g) {
      const int input_offset = (b * groups + g) * s.icg * s.h * s.w;
      float *output_grad = Ptr(dy) + (b * groups + g) * s.ocg * sites;
      if (dw) {
        float *input = Ptr(x) + input_offset;
        float *cols = input;
        if (!s.Direct()) {
          cols = scratch.data();
          Patches<false>(input, cols, s);
        }
        Gemm(false, true, s.ocg, depth, sites, output_grad, cols,
             b == 0 ? 0.f : 1.f, Ptr(dw) + g * s.ocg * depth);
      }
      if (dx) {
        float *input_grad = Ptr(dx) + input_offset;
        float *cols = s.Direct() ? input_grad : scratch.data();
        Gemm(true, false, depth, sites, s.ocg, Ptr(weight) + g * s.ocg * depth,
             output_grad, 0, cols);
        if (!s.Direct()) Patches<true>(input_grad, cols, s);
      }
      if (db)
        for (int c = 0; c < s.ocg; ++c) {
          double sum = 0;
          for (int j = 0; j < sites; ++j) sum += output_grad[c * sites + j];
          Ptr(db)[g * s.ocg + c] += sum;
        }
    }
  return {dx, dw, db};
}
}  // namespace
REGISTER_KERNEL(Device::DeviceType::kCPU, Conv2dForward, Conv2dForward)
REGISTER_KERNEL(Device::DeviceType::kCPU, Conv2dBackward, Conv2dBackward)
}  // namespace infini_train::kernels::cpu
