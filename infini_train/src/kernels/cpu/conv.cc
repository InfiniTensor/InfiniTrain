#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <ostream>
#include <utility>
#include <vector>

#include "Eigen/Dense"
#include "glog/logging.h"

#ifdef USE_ONEDNN_CONV_GEMM
#include "oneapi/dnnl/dnnl.h"
#include <oneapi/dnnl/dnnl_common_types.h>
#endif

#ifdef USE_ONEDNN_DIRECT_CONV
#include <cstddef>
#include <map>
#include <new>
#include <optional>
#include <unordered_map>

#include "oneapi/dnnl/dnnl.hpp"
#include <oneapi/dnnl/dnnl_common.hpp>
#include <oneapi/dnnl/dnnl_types.h>
#endif

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#ifdef USE_ONEDNN_WINOGRAD_CPU
#include "infini_train/src/kernels/cpu/conv_winograd.h"
#endif

namespace infini_train::kernels::cpu {
namespace {
void CheckCpuFloat(const std::shared_ptr<Tensor> &tensor) {
  CHECK(tensor != nullptr);
  CHECK(tensor->GetDevice().type() == Device::DeviceType::kCPU);
  CHECK(tensor->Dtype() == DataType::kFLOAT32)
      << "CPU Conv2d supports only FP32";
  CHECK(tensor->IsContiguous()) << "CPU Conv2d requires contiguous tensors";
}

int64_t OutputSize(int64_t input, int64_t kernel, int64_t stride,
                   int64_t padding) {
  CHECK_GT(input, 0);
  CHECK_GT(kernel, 0);
  CHECK_GT(stride, 0);
  CHECK_GE(padding, 0);
  CHECK_LE(padding, (std::numeric_limits<int64_t>::max() - input) / 2);
  const int64_t padded = input + 2 * padding;
  CHECK_GE(padded, kernel) << "Conv2d kernel exceeds padded input";
  return (padded - kernel) / stride + 1;
}

// Shared geometry for the FP32 reference kernels. Public tensor layouts are
// NCHW and [C_out, C_in / groups, KH, KW]; no private workspace escapes.
struct ConvGeometry {
  int64_t batch;
  int64_t in_channels;
  int64_t in_height;
  int64_t in_width;
  int64_t out_channels;
  int64_t in_per_group;
  int64_t out_per_group;
  int64_t kernel_height;
  int64_t kernel_width;
  int64_t out_height;
  int64_t out_width;
  int64_t stride_h;
  int64_t stride_w;
  int64_t pad_h;
  int64_t pad_w;

  std::vector<int64_t> OutputDims() const {
    return {batch, out_channels, out_height, out_width};
  }

  template <typename Fn>
  void ForEachOutput(Fn fn) const {
    int64_t index = 0;
    for (int64_t n = 0; n < batch; ++n) {
      for (int64_t oc = 0; oc < out_channels; ++oc) {
        for (int64_t oh = 0; oh < out_height; ++oh) {
          for (int64_t ow = 0; ow < out_width; ++ow) {
            fn(index++, n, oc, oh, ow);
          }
        }
      }
    }
  }

  template <typename Fn>
  void ForEachTap(int64_t n, int64_t oc, int64_t oh, int64_t ow, Fn fn) const {
    const int64_t input_group_start = (oc / out_per_group) * in_per_group;
    const int64_t first_h = oh * stride_h - pad_h;
    const int64_t first_w = ow * stride_w - pad_w;
    for (int64_t ic = 0; ic < in_per_group; ++ic) {
      const int64_t input_channel = input_group_start + ic;
      for (int64_t kh = 0; kh < kernel_height; ++kh) {
        const int64_t h = first_h + kh;
        if (h < 0 || h >= in_height) {
          continue;
        }
        for (int64_t kw = 0; kw < kernel_width; ++kw) {
          const int64_t w = first_w + kw;
          if (w < 0 || w >= in_width) {
            continue;
          }
          const int64_t x_index =
              ((n * in_channels + input_channel) * in_height + h) * in_width +
              w;
          const int64_t w_index =
              ((oc * in_per_group + ic) * kernel_height + kh) * kernel_width +
              kw;
          fn(x_index, w_index);
        }
      }
    }
  }
};

ConvGeometry CheckGeometry(const std::shared_ptr<Tensor> &input,
                           const std::shared_ptr<Tensor> &weight,
                           const std::vector<int64_t> &stride,
                           const std::vector<int64_t> &padding,
                           int64_t groups) {
  CheckCpuFloat(input);
  CheckCpuFloat(weight);
  CHECK(input->GetDevice() == weight->GetDevice());
  const auto &x = input->Dims();
  const auto &w = weight->Dims();
  CHECK_EQ(x.size(), 4);
  CHECK_EQ(w.size(), 4);
  CHECK_EQ(stride.size(), 2);
  CHECK_EQ(padding.size(), 2);
  CHECK_GT(groups, 0);
  CHECK_GT(x[0], 0);
  CHECK_GT(x[1], 0);
  CHECK_GT(w[0], 0);
  CHECK_EQ(x[1] % groups, 0);
  CHECK_EQ(w[0] % groups, 0);
  CHECK_EQ(w[1], x[1] / groups);
  return {x[0],
          x[1],
          x[2],
          x[3],
          w[0],
          w[1],
          w[0] / groups,
          w[2],
          w[3],
          OutputSize(x[2], w[2], stride[0], padding[0]),
          OutputSize(x[3], w[3], stride[1], padding[1]),
          stride[0],
          stride[1],
          padding[0],
          padding[1]};
}

void CheckGradOutput(const std::shared_ptr<Tensor> &grad_output,
                     const std::shared_ptr<Tensor> &input,
                     const ConvGeometry &geometry) {
  CheckCpuFloat(grad_output);
  CHECK(grad_output->GetDevice() == input->GetDevice());
  CHECK(grad_output->Dims() == geometry.OutputDims())
      << "Conv2d upstream gradient does not match output shape";
}

// The public layout stays NCHW. Only a small tile of receptive fields is
// packed as K x tile (K = channels/group * kernel height * kernel width).
using Matrix =
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using MatrixMap = Eigen::Map<Matrix, Eigen::Unaligned, Eigen::OuterStride<>>;
using ConstMatrixMap =
    Eigen::Map<const Matrix, Eigen::Unaligned, Eigen::OuterStride<>>;

int64_t FanIn(const ConvGeometry &g) {
  return g.in_per_group * g.kernel_height * g.kernel_width;
}

bool IsPointwise(const ConvGeometry &g) {
  return g.kernel_height == 1 && g.kernel_width == 1 && g.stride_h == 1 &&
         g.stride_w == 1 && g.pad_h == 0 && g.pad_w == 0;
}

bool UseDepthwise3x3(const ConvGeometry &g) {
  return g.in_per_group == 1 && g.out_per_group == 1 && g.kernel_height == 3 &&
         g.kernel_width == 3 && g.pad_h == 1 && g.pad_w == 1 &&
         g.stride_h == g.stride_w && (g.stride_h == 1 || g.stride_h == 2);
}

#ifdef USE_OMP
bool ParallelDepthwise(const ConvGeometry &g) {
  return g.batch * g.out_channels * g.out_height * g.out_width >= 8192;
}
#endif

// Valid output positions for one tap with unit padding. Keeping the range
// outside the inner loop avoids per-element bounds checks.
template <int64_t Stride>
std::pair<int64_t, int64_t> DepthwiseTapSpan(int64_t input_size,
                                             int64_t output_size, int64_t tap) {
  const auto last_numerator = input_size - tap;
  return {tap == 0 ? 1 : 0,
          last_numerator < 0
              ? 0
              : std::min(output_size, last_numerator / Stride + 1)};
}

template <int64_t Stride>
void ForwardDepthwise3x3(const ConvGeometry &g, const float *x, const float *w,
                         const float *bias, float *y) {
  const auto in_area = g.in_height * g.in_width;
  const auto out_area = g.out_height * g.out_width;
  constexpr int64_t kTile = 64;
  std::array<std::pair<int64_t, int64_t>, 3> col_span;
  for (int64_t kw = 0; kw < 3; ++kw) {
    col_span[kw] = DepthwiseTapSpan<Stride>(g.in_width, g.out_width, kw);
  }
#ifdef USE_OMP
#pragma omp parallel for schedule(static) if (ParallelDepthwise(g))
#endif
  for (int64_t plane = 0; plane < g.batch * g.out_channels; ++plane) {
    const auto channel = plane % g.out_channels;
    const auto *src = x + plane * in_area;
    const auto *weights = w + channel * 9;
    auto *dst = y + plane * out_area;
    std::array<double, kTile> sums;
    const double initial = bias ? bias[channel] : 0.0;
    for (int64_t oh = 0; oh < g.out_height; ++oh) {
      const auto first_h = oh * Stride - 1;
      for (int64_t tile = 0; tile < g.out_width; tile += kTile) {
        const auto end = std::min(tile + kTile, g.out_width);
        std::fill_n(sums.data(), end - tile, initial);
        for (int64_t kh = 0; kh < 3; ++kh) {
          const auto ih = first_h + kh;
          if (ih < 0 || ih >= g.in_height) continue;
          const auto *row = src + ih * g.in_width;
          for (int64_t kw = 0; kw < 3; ++kw) {
            const auto [first, last] = col_span[kw];
            const auto stop = std::min(end, last);
            const double weight = weights[kh * 3 + kw];
            for (int64_t ow = std::max(tile, first); ow < stop; ++ow) {
              sums[ow - tile] +=
                  static_cast<double>(row[ow * Stride + kw - 1]) * weight;
            }
          }
        }
        for (int64_t ow = tile; ow < end; ++ow) {
          dst[oh * g.out_width + ow] = static_cast<float>(sums[ow - tile]);
        }
      }
    }
  }
}

template <int64_t Stride>
void BackwardInputDepthwise3x3(const ConvGeometry &g, const float *dy,
                               const float *w, float *dx) {
  const auto in_area = g.in_height * g.in_width;
  const auto out_area = g.out_height * g.out_width;
#ifdef USE_OMP
#pragma omp parallel for schedule(static) if (ParallelDepthwise(g))
#endif
  for (int64_t plane = 0; plane < g.batch * g.out_channels; ++plane) {
    const auto *weights = w + (plane % g.out_channels) * 9;
    const auto *src = dy + plane * out_area;
    auto *dst = dx + plane * in_area;
    // Gather in ascending (oh, ow) order, exactly as the reference
    // scatter visits each destination. Each plane is independently owned.
    for (int64_t ih = 0; ih < g.in_height; ++ih) {
      const auto first_h = ih == 0 ? 0 : (ih + Stride - 2) / Stride;
      const auto last_h = std::min(g.out_height, (ih + 1) / Stride + 1);
      for (int64_t iw = 0; iw < g.in_width; ++iw) {
        const auto first_w = iw == 0 ? 0 : (iw + Stride - 2) / Stride;
        const auto last_w = std::min(g.out_width, (iw + 1) / Stride + 1);
        float sum = 0.0f;
        for (int64_t oh = first_h; oh < last_h; ++oh) {
          const auto *grad_row = src + oh * g.out_width;
          const auto *kernel_row = weights + (ih - oh * Stride + 1) * 3;
          for (int64_t ow = first_w; ow < last_w; ++ow) {
            sum += grad_row[ow] * kernel_row[iw - ow * Stride + 1];
          }
        }
        dst[ih * g.in_width + iw] = sum;
      }
    }
  }
}

template <int64_t Stride>
void BackwardWeightDepthwise3x3(const ConvGeometry &g, const float *dy,
                                const float *x, float *dw) {
  const auto in_area = g.in_height * g.in_width;
  const auto out_area = g.out_height * g.out_width;
#ifdef USE_OMP
#pragma omp parallel for schedule(static) if (ParallelDepthwise(g))
#endif
  for (int64_t c = 0; c < g.out_channels; ++c) {
    // Each filter weight retains the reference (n, oh, ow) reduction order.
    for (int64_t kh = 0; kh < 3; ++kh) {
      const auto [first_h, last_h] =
          DepthwiseTapSpan<Stride>(g.in_height, g.out_height, kh);
      for (int64_t kw = 0; kw < 3; ++kw) {
        const auto [first_w, last_w] =
            DepthwiseTapSpan<Stride>(g.in_width, g.out_width, kw);
        double sum = 0.0;
        for (int64_t n = 0; n < g.batch; ++n) {
          const auto plane = n * g.out_channels + c;
          const auto *input = x + plane * in_area;
          const auto *grad = dy + plane * out_area;
          for (int64_t oh = first_h; oh < last_h; ++oh) {
            const auto *input_row = input + (oh * Stride + kh - 1) * g.in_width;
            const auto *grad_row = grad + oh * g.out_width;
            for (int64_t ow = first_w; ow < last_w; ++ow) {
              sum += static_cast<double>(grad_row[ow]) *
                     input_row[ow * Stride + kw - 1];
            }
          }
        }
        dw[c * 9 + kh * 3 + kw] = static_cast<float>(sum);
      }
    }
  }
}

constexpr int64_t kMinPackedPositions = 16;

bool UseSmallPointwise(const ConvGeometry &g) {
  return IsPointwise(g) && g.out_height * g.out_width < kMinPackedPositions &&
         g.in_per_group >= 8 && g.out_per_group >= 8;
}

bool UseGemm(const ConvGeometry &g) {
  // With little reuse (e.g. depthwise or tiny tensors), packing is unlikely
  // to pay for itself. Keep a direct path on every supported CPU.
  return g.out_per_group >= 8 &&
         g.out_height * g.out_width >= kMinPackedPositions &&
         (FanIn(g) >= 16 || (IsPointwise(g) && g.in_per_group >= 8));
}

#ifdef USE_OMP
bool ParallelSmallPointwise(const ConvGeometry &g) {
  return g.batch * g.out_channels * g.out_height * g.out_width >= 4096;
}
#endif

// For tiny maps, use contiguous channel planes with no bounds checks in the
// tap loop. Each thread owns disjoint output, input-gradient, or weight rows.
// Accumulation precision and order for each element match the direct kernels.
void ForwardSmallPointwise(const ConvGeometry &g, const float *x,
                           const float *w, const float *bias, float *y) {
  const int64_t area = g.out_height * g.out_width;
#ifdef USE_OMP
#pragma omp parallel for schedule(static) if (ParallelSmallPointwise(g))
#endif
  for (int64_t row = 0; row < g.batch * g.out_channels; ++row) {
    const auto n = row / g.out_channels;
    const auto oc = row % g.out_channels;
    const auto first_ic = oc / g.out_per_group * g.in_per_group;
    const auto *input_plane = x + (n * g.in_channels + first_ic) * area;
    const auto *weights = w + oc * g.in_per_group;
    std::array<double, kMinPackedPositions> sums;
    std::fill_n(sums.data(), area, bias ? bias[oc] : 0.0);
    for (int64_t ic = 0; ic < g.in_per_group; ++ic) {
      const auto *values = input_plane + ic * area;
      const double weight = weights[ic];
      for (int64_t p = 0; p < area; ++p) sums[p] += values[p] * weight;
    }
    for (int64_t p = 0; p < area; ++p) y[row * area + p] = sums[p];
  }
}

void BackwardInputSmallPointwise(const ConvGeometry &g, const float *dy,
                                 const float *w, float *dx) {
  const int64_t area = g.out_height * g.out_width;
#ifdef USE_OMP
#pragma omp parallel for schedule(static) if (ParallelSmallPointwise(g))
#endif
  for (int64_t row = 0; row < g.batch * g.in_channels; ++row) {
    const auto n = row / g.in_channels;
    const auto ic = row % g.in_channels;
    const auto first_oc = ic / g.in_per_group * g.out_per_group;
    const auto *grad_plane = dy + (n * g.out_channels + first_oc) * area;
    const auto *weights = w + first_oc * g.in_per_group + ic % g.in_per_group;
    auto *result = dx + row * area;
    for (int64_t oc = 0; oc < g.out_per_group; ++oc) {
      const auto *values = grad_plane + oc * area;
      const float weight = weights[oc * g.in_per_group];
      for (int64_t p = 0; p < area; ++p) result[p] += values[p] * weight;
    }
  }
}

void BackwardWeightSmallPointwise(const ConvGeometry &g, const float *dy,
                                  const float *x, float *dw) {
  const int64_t area = g.out_height * g.out_width;
  std::vector<double> sums(g.out_channels * g.in_per_group, 0.0);
#ifdef USE_OMP
#pragma omp parallel for schedule(static) if (ParallelSmallPointwise(g))
#endif
  for (int64_t oc = 0; oc < g.out_channels; ++oc) {
    const auto first_ic = oc / g.out_per_group * g.in_per_group;
    auto *row = sums.data() + oc * g.in_per_group;
    for (int64_t n = 0; n < g.batch; ++n) {
      const auto *values = x + (n * g.in_channels + first_ic) * area;
      const auto *grads = dy + (n * g.out_channels + oc) * area;
      for (int64_t ic = 0; ic < g.in_per_group; ++ic) {
        const auto *input = values + ic * area;
        double sum = row[ic];
        for (int64_t p = 0; p < area; ++p) {
          sum += static_cast<double>(grads[p]) * input[p];
        }
        row[ic] = sum;
      }
    }
    std::copy_n(row, g.in_per_group, dw + oc * g.in_per_group);
  }
}

int64_t TileWidth(const ConvGeometry &g) {
  constexpr int64_t kMaxPositions = 128;
  constexpr int64_t kBufferFloats = 128 * 1024;
  return std::min(kMaxPositions,
                  std::max<int64_t>(1, kBufferFloats / FanIn(g)));
}

template <typename Fn>
void ForEachTile(const ConvGeometry &g, Fn fn) {
  const int64_t spatial = g.out_height * g.out_width;
  const int64_t tile_width = TileWidth(g);
  for (int64_t n = 0; n < g.batch; ++n) {
    for (int64_t group = 0; group < g.out_channels / g.out_per_group; ++group) {
      const int64_t x_base = (n * g.in_channels + group * g.in_per_group) *
                             g.in_height * g.in_width;
      const int64_t w_base = group * g.out_per_group * FanIn(g);
      const int64_t y_base =
          (n * g.out_channels + group * g.out_per_group) * spatial;
      for (int64_t start = 0; start < spatial; start += tile_width) {
        const int64_t count = std::min(tile_width, spatial - start);
        fn(x_base, w_base, y_base, group * g.out_per_group, start, count,
           spatial);
      }
    }
  }
}

// Visit valid image spans only, using the same mapping for both im2col and
// its adjoint (col2im). A span never crosses an output row.
template <typename Fn>
void ForEachTileSpan(const ConvGeometry &g, int64_t start, int64_t count,
                     Fn fn) {
  int64_t k = 0;
  for (int64_t ic = 0; ic < g.in_per_group; ++ic) {
    for (int64_t kh = 0; kh < g.kernel_height; ++kh) {
      for (int64_t kw = 0; kw < g.kernel_width; ++kw, ++k) {
        for (int64_t t = 0; t < count;) {
          const int64_t pos = start + t;
          const int64_t oh = pos / g.out_width;
          const int64_t ow = pos % g.out_width;
          const int64_t len = std::min(count - t, g.out_width - ow);
          const int64_t ih = oh * g.stride_h - g.pad_h + kh;
          const int64_t iw = ow * g.stride_w - g.pad_w + kw;
          if (ih >= 0 && ih < g.in_height) {
            const int64_t row = (ic * g.in_height + ih) * g.in_width;
            if (g.stride_w == 1) {
              const int64_t first = std::clamp<int64_t>(-iw, 0, len);
              const int64_t last = std::clamp<int64_t>(g.in_width - iw, 0, len);
              if (first < last) {
                fn(k, t + first, row + iw + first, last - first);
              }
            } else {
              for (int64_t j = 0; j < len; ++j) {
                const int64_t w = iw + j * g.stride_w;
                if (w >= 0 && w < g.in_width) {
                  fn(k, t + j, row + w, 1);
                }
              }
            }
          }
          t += len;
        }
      }
    }
  }
}

void PackTile(const ConvGeometry &g, const float *input, int64_t start,
              int64_t count, Matrix *scratch) {
  scratch->leftCols(count).setZero();
  const int64_t stride = scratch->outerStride();
  ForEachTileSpan(
      g, start, count, [&](int64_t k, int64_t t, int64_t x, int64_t len) {
        std::copy_n(input + x, len, scratch->data() + k * stride + t);
      });
}

void ScatterTile(const ConvGeometry &g, const Matrix &scratch, int64_t start,
                 int64_t count, float *grad_input) {
  const int64_t stride = scratch.outerStride();
  ForEachTileSpan(g, start, count,
                  [&](int64_t k, int64_t t, int64_t x, int64_t len) {
                    const float *src = scratch.data() + k * stride + t;
                    for (int64_t j = 0; j < len; ++j) {
                      grad_input[x + j] += src[j];
                    }
                  });
}

// Keep the existing row-major tiles and the Eigen forward pass. The optional
// backend accelerates only large, packed backward products, so it cannot change
// the forward activation mask for identical input and weights.
template <bool WeightGradient, typename Left, typename Right, typename Output>
void BackwardProduct(int64_t in_channels_per_group, const Left &left,
                     const Right &right, Output &&output) {
#ifdef USE_ONEDNN_CONV_GEMM
  // Thin products (including the RGB stem) do not amortize a backend call.
  if (in_channels_per_group >= 8) {
    const auto status = dnnl_sgemm(
        WeightGradient ? 'N' : 'T', WeightGradient ? 'T' : 'N', output.rows(),
        output.cols(), WeightGradient ? left.cols() : left.rows(), 1.0f,
        left.data(), left.outerStride(), right.data(), right.outerStride(),
        WeightGradient ? 1.0f : 0.0f, output.data(), output.outerStride());
    CHECK_EQ(status, dnnl_success) << "oneDNN Conv2d backward GEMM failed";
    return;
  }
#else
  static_cast<void>(in_channels_per_group);
#endif
  if constexpr (WeightGradient) {
    output.noalias() += left * right.transpose();
  } else {
    output.noalias() = left.transpose() * right;
  }
}

void ForwardGemm(const ConvGeometry &g, const float *x, const float *w,
                 const float *bias, float *y) {
  const int64_t fan_in = FanIn(g);
  const bool pointwise = IsPointwise(g);
  Matrix scratch(fan_in, pointwise ? 0 : TileWidth(g));
  ForEachTile(g, [&](int64_t xb, int64_t wb, int64_t yb, int64_t channel,
                     int64_t start, int64_t count, int64_t spatial) {
    const ConstMatrixMap weights(w + wb, g.out_per_group, fan_in,
                                 Eigen::OuterStride<>(fan_in));
    MatrixMap output(y + yb + start, g.out_per_group, count,
                     Eigen::OuterStride<>(spatial));
    if (pointwise) {
      const ConstMatrixMap input(x + xb + start, fan_in, count,
                                 Eigen::OuterStride<>(spatial));
      output.noalias() = weights * input;
    } else {
      PackTile(g, x + xb, start, count, &scratch);
      output.noalias() = weights * scratch.leftCols(count);
    }
    if (bias != nullptr) {
      output.colwise() +=
          Eigen::Map<const Eigen::VectorXf>(bias + channel, g.out_per_group);
    }
  });
}

void BackwardInputGemm(const ConvGeometry &g, const float *dy, const float *w,
                       float *dx) {
  const int64_t fan_in = FanIn(g);
  const bool pointwise = IsPointwise(g);
  Matrix scratch(fan_in, pointwise ? 0 : TileWidth(g));
  ForEachTile(g, [&](int64_t xb, int64_t wb, int64_t yb, int64_t /*channel*/,
                     int64_t start, int64_t count, int64_t spatial) {
    const ConstMatrixMap weights(w + wb, g.out_per_group, fan_in,
                                 Eigen::OuterStride<>(fan_in));
    const ConstMatrixMap grad_out(dy + yb + start, g.out_per_group, count,
                                  Eigen::OuterStride<>(spatial));
    if (pointwise) {
      MatrixMap grad_input(dx + xb + start, fan_in, count,
                           Eigen::OuterStride<>(spatial));
      grad_input.noalias() = weights.transpose() * grad_out;
    } else {
      BackwardProduct<false>(g.in_per_group, weights, grad_out,
                             scratch.leftCols(count));
      ScatterTile(g, scratch, start, count, dx + xb);
    }
  });
}

void BackwardWeightGemm(const ConvGeometry &g, const float *dy, const float *x,
                        float *dw) {
  const int64_t fan_in = FanIn(g);
  const bool pointwise = IsPointwise(g);
  Matrix scratch(fan_in, pointwise ? 0 : TileWidth(g));
  ForEachTile(g, [&](int64_t xb, int64_t wb, int64_t yb, int64_t /*channel*/,
                     int64_t start, int64_t count, int64_t spatial) {
    MatrixMap grad_weight(dw + wb, g.out_per_group, fan_in,
                          Eigen::OuterStride<>(fan_in));
    const ConstMatrixMap grad_out(dy + yb + start, g.out_per_group, count,
                                  Eigen::OuterStride<>(spatial));
    if (pointwise) {
      const ConstMatrixMap input(x + xb + start, fan_in, count,
                                 Eigen::OuterStride<>(spatial));
      grad_weight.noalias() += grad_out * input.transpose();
    } else {
      PackTile(g, x + xb, start, count, &scratch);
      BackwardProduct<true>(g.in_per_group, grad_out, scratch.leftCols(count),
                            grad_weight);
    }
  });
}

#ifdef USE_ONEDNN_DIRECT_CONV
namespace direct_conv {
using dnnl::algorithm;
using dnnl::convolution_backward_data;
using dnnl::convolution_backward_weights;
using dnnl::convolution_forward;
using dnnl::engine;
using dnnl::memory;
using dnnl::primitive;
using dnnl::prop_kind;
using dnnl::reorder;
using dnnl::stream;
using Desc = memory::desc;
using Dims = memory::dims;
using Format = memory::format_tag;
using Key = std::array<int64_t, 11>;

const engine &Engine() {
  static const engine cpu(engine::kind::cpu, 0);
  return cpu;
}

struct Arg {
  int id;
  Desc plain;
  Desc preferred;
};

struct Operation {
  primitive kernel;
  std::array<Arg, 3> args;
};

// Reuse a bounded number of temporary allocations across layers, not weights
// or activations. Wait for the stream before returning these buffers to reuse.
struct AlignedDelete {
  void operator()(void *ptr) const {
    ::operator delete(ptr, std::align_val_t{64});
  }
};

struct Scratch {
  std::unique_ptr<void, AlignedDelete> data;
  std::size_t capacity = 0;

  void *Get(std::size_t bytes) {
    if (capacity < bytes) {
      data.reset(::operator new(bytes, std::align_val_t{64}));
      capacity = bytes;
    }
    return data.get();
  }
};

void Run(const Operation &op, const float *first, const float *second,
         float *out) {
  const auto &e = Engine();
  stream s(e);
  const std::array<void *, 3> data{const_cast<float *>(first),
                                   const_cast<float *>(second), out};
  thread_local std::array<Scratch, 3> scratch;
  std::array<memory, 3> plain;
  std::array<memory, 3> buffers;
  for (std::size_t i = 0; i < op.args.size(); ++i) {
    const auto &arg = op.args[i];
    plain[i] = memory(arg.plain, e, data[i]);
    if (arg.plain == arg.preferred) {
      buffers[i] = plain[i];
    } else {
      constexpr std::size_t kRetainLimit = 64 * 1024 * 1024;
      const auto bytes = arg.preferred.get_size();
      buffers[i] = bytes <= kRetainLimit
                       ? memory(arg.preferred, e, scratch[i].Get(bytes))
                       : memory(arg.preferred, e);
      if (i != 2)
        reorder(plain[i], buffers[i]).execute(s, plain[i], buffers[i]);
    }
  }
  op.kernel.execute(s, {{op.args[0].id, buffers[0]},
                        {op.args[1].id, buffers[1]},
                        {op.args[2].id, buffers[2]}});
  if (op.args[2].plain != op.args[2].preferred) {
    reorder(buffers[2], plain[2]).execute(s, buffers[2], plain[2]);
  }
  s.wait();
}

struct Plan {
  Operation fwd;
  Operation dx;
  Operation dw;
};

std::optional<Plan> MakePlan(const ConvGeometry &g) {
  const auto &e = Engine();
  const Dims x{g.batch, g.in_channels, g.in_height, g.in_width};
  const Dims w{g.out_channels, g.in_channels, g.kernel_height, g.kernel_width};
  const Dims y{g.batch, g.out_channels, g.out_height, g.out_width};
  const Dims stride{g.stride_h, g.stride_w};
  const Dims pad{g.pad_h, g.pad_w};
  constexpr auto fp32 = memory::data_type::f32;
  constexpr auto algo = algorithm::convolution_direct;
  const Desc xplain(x, fp32, Format::nchw);
  const Desc wplain(w, fp32, Format::oihw);
  const Desc yplain(y, fp32, Format::nchw);
  const Desc xa(x, fp32, Format::any);
  const Desc ya(y, fp32, Format::any);
  const Desc wa(w, fp32, Format::any);
  const dnnl::primitive_attr attr;
  const convolution_forward::primitive_desc fpd(e, prop_kind::forward_training,
                                                algo, xa, wa, ya, stride, pad,
                                                pad, attr, true);
  if (!fpd) return std::nullopt;
  const convolution_backward_data::primitive_desc xpd(
      e, algo, xa, wa, ya, stride, pad, pad, fpd, attr, true);
  const convolution_backward_weights::primitive_desc wpd(
      e, algo, xa, wa, ya, stride, pad, pad, fpd, attr, true);
  if (!xpd || !wpd) return std::nullopt;
  return Plan{{convolution_forward(fpd),
               {{{DNNL_ARG_SRC, xplain, fpd.src_desc()},
                 {DNNL_ARG_WEIGHTS, wplain, fpd.weights_desc()},
                 {DNNL_ARG_DST, yplain, fpd.dst_desc()}}}},
              {convolution_backward_data(xpd),
               {{{DNNL_ARG_DIFF_DST, yplain, xpd.diff_dst_desc()},
                 {DNNL_ARG_WEIGHTS, wplain, xpd.weights_desc()},
                 {DNNL_ARG_DIFF_SRC, xplain, xpd.diff_src_desc()}}}},
              {convolution_backward_weights(wpd),
               {{{DNNL_ARG_SRC, xplain, wpd.src_desc()},
                 {DNNL_ARG_DIFF_DST, yplain, wpd.diff_dst_desc()},
                 {DNNL_ARG_DIFF_WEIGHTS, wplain, wpd.diff_weights_desc()}}}}};
}

const std::optional<Plan> &GetPlan(const ConvGeometry &g) {
  const Key key{g.batch,    g.in_channels,   g.out_channels, g.in_height,
                g.in_width, g.stride_h,      g.stride_w,     g.pad_h,
                g.pad_w,    g.kernel_height, g.kernel_width};
  thread_local std::map<Key, std::optional<Plan>> cache;
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  if (cache.size() >= 64) cache.clear();
  return cache.emplace(key, MakePlan(g)).first->second;
}

bool Eligible(const ConvGeometry &g, int64_t groups) {
  if (groups != 1 || g.batch < 2 || g.in_height > 64 || g.in_width > 64 ||
      g.stride_h != g.stride_w) {
    return false;
  }
  if (g.kernel_height == 3 && g.kernel_width == 3) {
    return g.in_channels >= 8 && g.out_channels >= 8 && g.pad_h == 1 &&
           g.pad_w == 1 && (g.stride_h == 1 || g.stride_h == 2);
  }
  // Strided projections would otherwise lower even a 1x1 kernel into
  // im2col/col2im tiles. Leave ordinary stride-one pointwise kernels alone.
  return g.kernel_height == 1 && g.kernel_width == 1 && g.stride_h == 2 &&
         g.pad_h == 0 && g.pad_w == 0 && g.in_channels >= 16 &&
         g.out_channels >= 32;
}
}  // namespace direct_conv
#endif

#ifdef USE_ONEDNN_WINOGRAD_CPU
bool UseWinogradBackward(const ConvGeometry &g, int64_t groups) {
  static const bool has_avx512f = __builtin_cpu_supports("avx512f");
  if (!has_avx512f || groups != 1 || g.batch != 128 ||
      g.in_channels != g.out_channels || g.in_height != g.in_width ||
      g.kernel_height != 3 || g.kernel_width != 3 || g.stride_h != 1 ||
      g.stride_w != 1 || g.pad_h != 1 || g.pad_w != 1) {
    return false;
  }
  return (g.in_channels == 64 && g.in_height == 32) ||
         (g.in_channels == 128 && g.in_height == 16) ||
         (g.in_channels == 256 && g.in_height == 8);
}
#endif

}  // namespace

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      const std::vector<int64_t> &stride,
                                      const std::vector<int64_t> &padding,
                                      int64_t groups) {
  const auto g = CheckGeometry(input, weight, stride, padding, groups);
  if (bias) {
    CheckCpuFloat(bias);
    CHECK(bias->GetDevice() == input->GetDevice());
    CHECK_EQ(bias->Dims().size(), 1);
    CHECK_EQ(bias->Dims()[0], g.out_channels);
  }
  auto output = std::make_shared<Tensor>(g.OutputDims(), DataType::kFLOAT32,
                                         input->GetDevice());
  const auto *x = static_cast<const float *>(input->DataPtr());
  const auto *w = static_cast<const float *>(weight->DataPtr());
  const auto *b = bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  auto *y = static_cast<float *>(output->DataPtr());
#ifdef USE_ONEDNN_DIRECT_CONV
  if (!b && direct_conv::Eligible(g, groups)) {
    if (const auto &plan = direct_conv::GetPlan(g)) {
      direct_conv::Run(plan->fwd, x, w, y);
      return output;
    }
  }
#endif
  if (UseDepthwise3x3(g)) {
    if (g.stride_h == 1) {
      ForwardDepthwise3x3<1>(g, x, w, b, y);
    } else {
      ForwardDepthwise3x3<2>(g, x, w, b, y);
    }
    return output;
  }
  if (UseSmallPointwise(g)) {
    ForwardSmallPointwise(g, x, w, b, y);
    return output;
  }
  if (UseGemm(g)) {
    ForwardGemm(g, x, w, b, y);
    return output;
  }
  g.ForEachOutput(
      [&](int64_t index, int64_t n, int64_t oc, int64_t oh, int64_t ow) {
        double sum = b ? b[oc] : 0.0;
        g.ForEachTap(n, oc, oh, ow, [&](int64_t xi, int64_t wi) {
          sum += static_cast<double>(x[xi]) * w[wi];
        });
        y[index] = static_cast<float>(sum);
      });
  return output;
}

std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &weight, const std::shared_ptr<Tensor> &input,
    const std::vector<int64_t> &stride, const std::vector<int64_t> &padding,
    int64_t groups) {
  const auto g = CheckGeometry(input, weight, stride, padding, groups);
  CheckGradOutput(grad_output, input, g);
  auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32,
                                             input->GetDevice());
  const auto *dy = static_cast<const float *>(grad_output->DataPtr());
  const auto *w = static_cast<const float *>(weight->DataPtr());
  auto *dx = static_cast<float *>(grad_input->DataPtr());
#ifdef USE_ONEDNN_WINOGRAD_CPU
  if (UseWinogradBackward(g, groups)) {
    Winograd4InputGradient(dy, w, dx, static_cast<int>(g.in_channels),
                           static_cast<int>(g.in_width));
    return grad_input;
  }
#endif
#ifdef USE_ONEDNN_DIRECT_CONV
  if (direct_conv::Eligible(g, groups)) {
    if (const auto &plan = direct_conv::GetPlan(g)) {
      direct_conv::Run(plan->dx, dy, w, dx);
      return grad_input;
    }
  }
#endif
  if (UseDepthwise3x3(g)) {
    if (g.stride_h == 1) {
      BackwardInputDepthwise3x3<1>(g, dy, w, dx);
    } else {
      BackwardInputDepthwise3x3<2>(g, dy, w, dx);
    }
    return grad_input;
  }
  std::fill_n(dx, grad_input->NumElements(), 0.0f);
  if (UseSmallPointwise(g)) {
    BackwardInputSmallPointwise(g, dy, w, dx);
    return grad_input;
  }
  if (UseGemm(g)) {
    BackwardInputGemm(g, dy, w, dx);
    return grad_input;
  }
  g.ForEachOutput([&](int64_t index, int64_t n, int64_t oc, int64_t oh,
                      int64_t ow) {
    g.ForEachTap(n, oc, oh, ow,
                 [&](int64_t xi, int64_t wi) { dx[xi] += dy[index] * w[wi]; });
  });
  return grad_input;
}

std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::vector<int64_t> &stride, const std::vector<int64_t> &padding,
    int64_t groups) {
  const auto g = CheckGeometry(input, weight, stride, padding, groups);
  CheckGradOutput(grad_output, input, g);
  auto grad_weight = std::make_shared<Tensor>(
      weight->Dims(), DataType::kFLOAT32, weight->GetDevice());
  const auto *dy = static_cast<const float *>(grad_output->DataPtr());
  const auto *x = static_cast<const float *>(input->DataPtr());
  auto *dw = static_cast<float *>(grad_weight->DataPtr());
#ifdef USE_ONEDNN_WINOGRAD_CPU
  if (UseWinogradBackward(g, groups)) {
    Winograd4WeightGradient(dy, x, dw, static_cast<int>(g.in_channels),
                            static_cast<int>(g.in_width));
    return grad_weight;
  }
#endif
#ifdef USE_ONEDNN_DIRECT_CONV
  if (direct_conv::Eligible(g, groups)) {
    if (const auto &plan = direct_conv::GetPlan(g)) {
      direct_conv::Run(plan->dw, x, dy, dw);
      return grad_weight;
    }
  }
#endif
  if (UseDepthwise3x3(g)) {
    if (g.stride_h == 1) {
      BackwardWeightDepthwise3x3<1>(g, dy, x, dw);
    } else {
      BackwardWeightDepthwise3x3<2>(g, dy, x, dw);
    }
    return grad_weight;
  }
  if (UseSmallPointwise(g)) {
    BackwardWeightSmallPointwise(g, dy, x, dw);
    return grad_weight;
  }
  if (UseGemm(g)) {
    std::fill_n(dw, grad_weight->NumElements(), 0.0f);
    BackwardWeightGemm(g, dy, x, dw);
    return grad_weight;
  }
  std::vector<double> sums(grad_weight->NumElements(), 0.0);
  g.ForEachOutput(
      [&](int64_t index, int64_t n, int64_t oc, int64_t oh, int64_t ow) {
        g.ForEachTap(n, oc, oh, ow, [&](int64_t xi, int64_t wi) {
          sums[wi] += static_cast<double>(dy[index]) * x[xi];
        });
      });
  std::copy(sums.begin(), sums.end(), dw);
  return grad_weight;
}

std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output) {
  CheckCpuFloat(grad_output);
  const auto &dims = grad_output->Dims();
  CHECK_EQ(dims.size(), 4);
  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{dims[1]},
                               DataType::kFLOAT32, grad_output->GetDevice());
  const auto *dy = static_cast<const float *>(grad_output->DataPtr());
  auto *db = static_cast<float *>(grad_bias->DataPtr());
  const int64_t area = dims[2] * dims[3];
  for (int64_t c = 0; c < dims[1]; ++c) {
    double sum = 0.0;
    for (int64_t n = 0; n < dims[0]; ++n) {
      const int64_t offset = (n * dims[1] + c) * area;
      for (int64_t i = 0; i < area; ++i) {
        sum += dy[offset + i];
      }
    }
    db[c] = static_cast<float>(sum);
  }
  return grad_bias;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_CONV_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_CONV_KERNEL(Conv2dForward)
REGISTER_CPU_CONV_KERNEL(Conv2dBackwardInput)
REGISTER_CPU_CONV_KERNEL(Conv2dBackwardWeight)
REGISTER_CPU_CONV_KERNEL(Conv2dBackwardBias)

#undef REGISTER_CPU_CONV_KERNEL
