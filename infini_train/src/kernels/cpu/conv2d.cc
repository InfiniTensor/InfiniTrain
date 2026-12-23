#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <ostream>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#ifdef USE_OMP
#include <omp.h>
#endif

#include "Eigen/Dense"
#include "glog/logging.h"

#ifdef USE_ONEDNN_VISION
#include <limits>

#include "mkl_cblas.h"
#include "oneapi/dnnl/dnnl.hpp"
#endif

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/vision_utils.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

namespace {

#ifdef USE_ONEDNN_VISION
enum class ConvPass { kForward, kInput, kWeight };

// Keep NCHW at the Tensor boundary. Each primitive chooses its own blocked
// layouts, including the two independent backward weight and data layouts.
struct CpuConv {
  int64_t n, ic, ih, iw, oc, oh, ow, kh, kw, sh, sw, ph, pw, groups;

  bool UseGemm() const {
    // For small single-image convolutions, packing into blocked layouts
    // costs more than a direct SGEMM on the im2col buffer.
    constexpr int64_t kSmallImageElements = 20480;
    constexpr auto kMaxSize = std::numeric_limits<MKL_INT>::max();
    return groups == 1 && n == 1 && kh <= 3 && kw <= 3 &&
           ic * ih * iw <= kSmallImageElements && oc <= kMaxSize &&
           oh * ow <= kMaxSize;
  }

  void Run(ConvPass pass, void *x, void *w, void *y) const {
    using namespace dnnl;
    using Tag = memory::format_tag;
    using Dims = memory::dims;
    static const engine cpu(engine::kind::cpu, 0);
    stream queue(cpu);
    constexpr auto type = memory::data_type::f32;
    const Dims xs{n, ic, ih, iw}, ys{n, oc, oh, ow};
    const Dims ws = groups == 1
                        ? Dims{oc, ic, kh, kw}
                        : Dims{groups, oc / groups, ic / groups, kh, kw};
    const Dims strides{sh, sw}, pad{ph, pw};
    const memory::desc xd(xs, type, Tag::any), yd(ys, type, Tag::any),
        wd(ws, type, Tag::any);
    const memory src({xs, type, Tag::nchw}, cpu, x),
        dst({ys, type, Tag::nchw}, cpu, y);
    const memory weight({ws, type, groups == 1 ? Tag::oihw : Tag::goihw}, cpu,
                        w);
    constexpr auto algo = algorithm::convolution_direct;
    const convolution_forward::primitive_desc fwd(
        cpu, prop_kind::forward_training, algo, xd, wd, yd, strides, pad, pad);
    auto convert = [&](memory tensor, const memory::desc &layout) {
      if (tensor.get_desc() == layout) return tensor;
      memory tmp(layout, cpu);
      reorder(tensor, tmp).execute(queue, tensor, tmp);
      return tmp;
    };
    auto execute = [&](const primitive &op, int a, int b, int c,
                       const memory &left, const memory &right, memory result,
                       const memory::desc &layout) {
      const bool unpack = layout != result.get_desc();
      auto buffer = unpack ? memory(layout, cpu) : result;
      op.execute(queue, {{a, left}, {b, right}, {c, buffer}});
      if (unpack) reorder(buffer, result).execute(queue, buffer, result);
      queue.wait();
    };
    if (pass == ConvPass::kForward) {
      execute(convolution_forward(fwd), DNNL_ARG_SRC, DNNL_ARG_WEIGHTS,
              DNNL_ARG_DST, convert(src, fwd.src_desc()),
              convert(weight, fwd.weights_desc()), dst, fwd.dst_desc());
    } else if (pass == ConvPass::kInput) {
      convolution_backward_data::primitive_desc pd(cpu, algo, xd, wd, yd,
                                                   strides, pad, pad, fwd);
      execute(convolution_backward_data(pd), DNNL_ARG_DIFF_DST,
              DNNL_ARG_WEIGHTS, DNNL_ARG_DIFF_SRC,
              convert(dst, pd.diff_dst_desc()),
              convert(weight, pd.weights_desc()), src, pd.diff_src_desc());
    } else {
      convolution_backward_weights::primitive_desc pd(cpu, algo, xd, wd, yd,
                                                      strides, pad, pad, fwd);
      execute(convolution_backward_weights(pd), DNNL_ARG_SRC, DNNL_ARG_DIFF_DST,
              DNNL_ARG_DIFF_WEIGHTS, convert(src, pd.src_desc()),
              convert(dst, pd.diff_dst_desc()), weight, pd.diff_weights_desc());
    }
  }
};
#endif

using RowMatrixMap = Eigen::Map<
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
using ConstRowMatrixMap =
    Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic,
                                   Eigen::RowMajor>>;

int ChooseCpuOmpThreads(int64_t work_items) {
#ifdef USE_OMP
  const int max_t = std::max(1, omp_get_max_threads());
  if (work_items <= 1) {
    return 1;
  }
  return static_cast<int>(
      std::min<int64_t>(static_cast<int64_t>(max_t), work_items));
#else
  (void)work_items;
  return 1;
#endif
}

// With unit stride and one pixel of padding the input gradient is the
// same depthwise correlation with the filter rotated by 180 degrees.
template <bool kBackward>
void Depthwise3x3Plane(const float *x, const float *weight, float bias,
                       int64_t height, int64_t width, float *y) {
  using Acc = std::conditional_t<kBackward, double, float>;
  Acc w[9];
  for (int i = 0; i < 9; ++i) {
    w[i] = weight[kBackward ? 8 - i : i];
  }
  for (int64_t h = 0; h < height; ++h) {
    const float *row = x + h * width;
    auto pixel = [&](int64_t j, bool left, bool right) {
      Acc sum = bias;
      for (int r = h == 0 ? 1 : 0; r < (h + 1 == height ? 2 : 3); ++r) {
        const float *p = row + (r - 1) * width + j;
        if (left) {
          sum = std::fma(static_cast<Acc>(p[-1]), w[3 * r], sum);
        }
        sum = std::fma(static_cast<Acc>(p[0]), w[3 * r + 1], sum);
        if (right) {
          sum = std::fma(static_cast<Acc>(p[1]), w[3 * r + 2], sum);
        }
      }
      return static_cast<float>(sum);
    };
    y[0] = pixel(0, false, width > 1);
#pragma omp simd
    for (int64_t j = 1; j < width - 1; ++j) {
      y[j] = pixel(j, true, true);
    }
    if (width > 1) {
      y[width - 1] = pixel(width - 1, true, false);
    }
    y += width;
  }
}

// Multiply four output channels by sixteen contiguous spatial positions.
// Visit filter positions inside each channel block to keep FP32 rounding
// stable across Eigen packing and batch sizes.
#if defined(__AVX2__) && defined(__FMA__)
template <int kChannels, int kArea>
void BlockedConvForward(const float *weight, const float *col, float *out,
                        int64_t rows, int64_t cols, int64_t depth) {
  const int64_t chunk = kArea == 1 ? 128 : depth;
  for (int64_t i = 0; i < rows; i += 4) {
    for (int64_t j = 0; j < cols; j += 16) {
      for (int64_t start = 0; start < depth; start += chunk) {
        __m256 acc[4][2] = {};
        const int64_t end = std::min(start + chunk, depth);
        for (int64_t b = start; b < end; b += kChannels * kArea) {
          for (int a = 0; a < kArea; ++a) {
            for (int p = 0; p < kChannels; ++p) {
              const int64_t k = b + p * kArea + a;
              const float *x = col + k * cols + j;
              const auto lo = _mm256_loadu_ps(x);
              const auto hi = _mm256_loadu_ps(x + 8);
              for (int r = 0; r < 4; ++r) {
                const auto w = _mm256_set1_ps(weight[(i + r) * depth + k]);
                acc[r][0] = _mm256_fmadd_ps(lo, w, acc[r][0]);
                acc[r][1] = _mm256_fmadd_ps(hi, w, acc[r][1]);
              }
            }
          }
        }
        for (int r = 0; r < 4; ++r) {
          float *y = out + (i + r) * cols + j;
          for (int v = 0; v < 2; ++v) {
            auto value = acc[r][v];
            if (start != 0) {
              value = _mm256_add_ps(value, _mm256_loadu_ps(y + 8 * v));
            }
            _mm256_storeu_ps(y + 8 * v, value);
          }
        }
      }
    }
  }
}
#endif

int64_t ChooseBatchBlock(int64_t per_thread_n, int64_t k_per_g,
                         int64_t out_hw) {
  if (per_thread_n <= 1 || out_hw >= 256) {
    return 1;
  }
  constexpr int64_t kTargetCols = 256;
  constexpr int64_t kMaxColBytes = 4LL * 1024LL * 1024LL;
  const int64_t desired = (kTargetCols + out_hw - 1) / out_hw;
  const int64_t bytes_per_img = std::max<int64_t>(
      1, k_per_g * out_hw * static_cast<int64_t>(sizeof(float)));
  const int64_t by_mem = std::max<int64_t>(1, kMaxColBytes / bytes_per_img);
  return std::max<int64_t>(
      1, std::min<int64_t>({per_thread_n, desired, by_mem, int64_t{8}}));
}

// Writes one sample's im2col patch matrix [channels * kh * kw, out_hw] into
// column offset `col_offset` of a row-major buffer with row stride
// `col_stride`.
void Im2ColCpuStrided(const float *data_im, int64_t channels, int64_t in_h,
                      int64_t in_w, int64_t kernel_h, int64_t kernel_w,
                      int64_t stride_h, int64_t stride_w, int64_t padding_h,
                      int64_t padding_w, int64_t out_h, int64_t out_w,
                      float *data_col, int64_t col_stride, int64_t col_offset) {
  const int64_t in_hw = in_h * in_w;
  for (int64_t c = 0; c < channels; ++c) {
    const float *im_c = data_im + c * in_hw;
    for (int64_t kh = 0; kh < kernel_h; ++kh) {
      for (int64_t kw = 0; kw < kernel_w; ++kw) {
        const int64_t col_row = (c * kernel_h + kh) * kernel_w + kw;
        float *col_ptr = data_col + col_row * col_stride + col_offset;
        if (stride_w == 1) {
          const int64_t iw_shift = kw - padding_w;
          const int64_t ow_begin = std::max<int64_t>(0, -iw_shift);
          const int64_t ow_end = std::min<int64_t>(out_w, in_w - iw_shift);
          const int64_t copy_len = ow_end - ow_begin;
          for (int64_t oh = 0; oh < out_h; ++oh) {
            const int64_t ih = oh * stride_h - padding_h + kh;
            float *out_row = col_ptr + oh * out_w;
            if (ih < 0 || ih >= in_h || copy_len <= 0) {
              std::fill(out_row, out_row + out_w, 0.0f);
              continue;
            }
            const float *im_row = im_c + ih * in_w;
            if (ow_begin > 0) {
              std::fill(out_row, out_row + ow_begin, 0.0f);
            }
            std::memcpy(out_row + ow_begin, im_row + (ow_begin + iw_shift),
                        static_cast<size_t>(copy_len) * sizeof(float));
            if (ow_end < out_w) {
              std::fill(out_row + ow_end, out_row + out_w, 0.0f);
            }
          }
        } else {
          for (int64_t oh = 0; oh < out_h; ++oh) {
            const int64_t ih = oh * stride_h - padding_h + kh;
            float *out_row = col_ptr + oh * out_w;
            if (ih < 0 || ih >= in_h) {
              std::fill(out_row, out_row + out_w, 0.0f);
              continue;
            }
            const float *im_row = im_c + ih * in_w;
            for (int64_t ow = 0; ow < out_w; ++ow) {
              const int64_t iw = ow * stride_w - padding_w + kw;
              out_row[ow] = (iw >= 0 && iw < in_w) ? im_row[iw] : 0.0f;
            }
          }
        }
      }
    }
  }
}

void Col2ImCpuStrided(const float *data_col, int64_t channels, int64_t in_h,
                      int64_t in_w, int64_t kernel_h, int64_t kernel_w,
                      int64_t stride_h, int64_t stride_w, int64_t padding_h,
                      int64_t padding_w, int64_t out_h, int64_t out_w,
                      int64_t col_stride, int64_t col_offset, float *data_im) {
  const int64_t in_hw = in_h * in_w;
  std::fill(data_im, data_im + channels * in_hw, 0.0f);

  for (int64_t c = 0; c < channels; ++c) {
    float *im_c = data_im + c * in_hw;
    for (int64_t kh = 0; kh < kernel_h; ++kh) {
      for (int64_t kw = 0; kw < kernel_w; ++kw) {
        const int64_t col_row = (c * kernel_h + kh) * kernel_w + kw;
        const float *col_ptr = data_col + col_row * col_stride + col_offset;
        if (stride_w == 1) {
          const int64_t iw_shift = kw - padding_w;
          const int64_t ow_begin = std::max<int64_t>(0, -iw_shift);
          const int64_t ow_end = std::min<int64_t>(out_w, in_w - iw_shift);
          const int64_t add_len = ow_end - ow_begin;
          if (add_len <= 0) {
            continue;
          }
          for (int64_t oh = 0; oh < out_h; ++oh) {
            const int64_t ih = oh * stride_h - padding_h + kh;
            if (ih < 0 || ih >= in_h) {
              continue;
            }
            float *im_dst = im_c + ih * in_w + (ow_begin + iw_shift);
            const float *col_src = col_ptr + oh * out_w + ow_begin;
            for (int64_t j = 0; j < add_len; ++j) {
              im_dst[j] += col_src[j];
            }
          }
        } else {
          for (int64_t oh = 0; oh < out_h; ++oh) {
            const int64_t ih = oh * stride_h - padding_h + kh;
            if (ih < 0 || ih >= in_h) {
              continue;
            }
            float *im_row = im_c + ih * in_w;
            const float *col_row_ptr = col_ptr + oh * out_w;
            for (int64_t ow = 0; ow < out_w; ++ow) {
              const int64_t iw = ow * stride_w - padding_w + kw;
              if (iw >= 0 && iw < in_w) {
                im_row[iw] += col_row_ptr[ow];
              }
            }
          }
        }
      }
    }
  }
}

void PackBatchNCHWToCBlock(const float *src_base, int64_t total_c,
                           int64_t c_offset, int64_t c_count, int64_t hw,
                           int64_t cur_b, float *dst) {
  const int64_t stride = cur_b * hw;
  for (int64_t bi = 0; bi < cur_b; ++bi) {
    const float *src_img = src_base + (bi * total_c + c_offset) * hw;
    for (int64_t ch = 0; ch < c_count; ++ch) {
      std::memcpy(dst + ch * stride + bi * hw, src_img + ch * hw,
                  static_cast<size_t>(hw) * sizeof(float));
    }
  }
}

void UnpackCBlockToBatchNCHW(const float *src, const float *bias,
                             int64_t total_c, int64_t c_offset, int64_t c_count,
                             int64_t hw, int64_t cur_b, float *dst_base) {
  const int64_t stride = cur_b * hw;
  for (int64_t bi = 0; bi < cur_b; ++bi) {
    float *dst_img = dst_base + (bi * total_c + c_offset) * hw;
    for (int64_t ch = 0; ch < c_count; ++ch) {
      const float *src_row = src + ch * stride + bi * hw;
      float *dst_row = dst_img + ch * hw;
      if (bias != nullptr) {
        const float b_val = bias[ch];
        for (int64_t s = 0; s < hw; ++s) {
          dst_row[s] = src_row[s] + b_val;
        }
      } else {
        std::memcpy(dst_row, src_row, static_cast<size_t>(hw) * sizeof(float));
      }
    }
  }
}

}  // namespace

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      int64_t stride_h, int64_t stride_w,
                                      int64_t padding_h, int64_t padding_w,
                                      int64_t groups) {
  CHECK_EQ(static_cast<int>(input->Dtype()),
           static_cast<int>(DataType::kFLOAT32))
      << "CPU Conv2dForward currently supports FP32";
  const auto shape = nn::vision::ValidateConv2dInputs(
      input, weight, bias, stride_h, stride_w, padding_h, padding_w, groups,
      "Conv2dForward");

  const int64_t n = shape.input.n;
  const int64_t in_c = shape.input.c;
  const int64_t in_h = shape.input.h;
  const int64_t in_w = shape.input.w;
  const int64_t out_c = shape.out_channels;
  const int64_t kh = shape.kernel_h;
  const int64_t kw = shape.kernel_w;
  const int64_t out_h = shape.out_h;
  const int64_t out_w = shape.out_w;
  const int64_t in_c_per_g = shape.in_channels_per_group;
  const int64_t out_c_per_g = shape.out_channels_per_group;
  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;

  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{n, out_c, out_h, out_w}, DataType::kFLOAT32);
  const float *x_ptr = static_cast<const float *>(input->DataPtr());
  const float *w_ptr = static_cast<const float *>(weight->DataPtr());
  const float *b_ptr =
      bias != nullptr ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  float *y_ptr = static_cast<float *>(output->DataPtr());

#ifdef USE_ONEDNN_VISION
  const CpuConv plan{n,        in_c,      in_h,      in_w,  out_c,
                     out_h,    out_w,     kh,        kw,    stride_h,
                     stride_w, padding_h, padding_w, groups};
  if (!plan.UseGemm()) {
    plan.Run(ConvPass::kForward, input->DataPtr(), weight->DataPtr(), y_ptr);
    if (b_ptr != nullptr) {
      for (int64_t plane = 0; plane < n * out_c; ++plane) {
        for (int64_t j = 0; j < out_hw; ++j) {
          y_ptr[plane * out_hw + j] += b_ptr[plane % out_c];
        }
      }
    }
    return output;
  }
#endif

  // Path B: dedicated direct depthwise kernel (groups == in_c == out_c).
  if (groups == in_c && out_c == in_c) {
    [[maybe_unused]] const int dw_threads = ChooseCpuOmpThreads(n * out_c);
#pragma omp parallel for collapse(2) num_threads(dw_threads)
    for (int64_t ni = 0; ni < n; ++ni) {
      for (int64_t c = 0; c < out_c; ++c) {
        const float *x_nc = x_ptr + (ni * in_c + c) * in_hw;
        const float *w_c = w_ptr + c * kh * kw;
        float *y_nc = y_ptr + (ni * out_c + c) * out_hw;
        const float b_val = b_ptr != nullptr ? b_ptr[c] : 0.0f;
        if (kh == 3 && kw == 3 && stride_h == 1 && stride_w == 1 &&
            padding_h == 1 && padding_w == 1) {
          Depthwise3x3Plane<false>(x_nc, w_c, b_val, in_h, in_w, y_nc);
          continue;
        }

        for (int64_t oh = 0; oh < out_h; ++oh) {
          for (int64_t ow = 0; ow < out_w; ++ow) {
            float acc = b_val;
            for (int64_t r = 0; r < kh; ++r) {
              const int64_t ih = oh * stride_h - padding_h + r;
              if (ih < 0 || ih >= in_h) {
                continue;
              }
              for (int64_t s = 0; s < kw; ++s) {
                const int64_t iw = ow * stride_w - padding_w + s;
                if (iw >= 0 && iw < in_w) {
                  acc += x_nc[ih * in_w + iw] * w_c[r * kw + s];
                }
              }
            }
            y_nc[oh * out_w + ow] = acc;
          }
        }
      }
    }
    return output;
  }

  // Path A / C: 1x1 pointwise & standard/grouped Im2Col + batch-blocked GEMM.
  const bool is_1x1_direct =
      (kh == 1 && kw == 1 && stride_h == 1 && stride_w == 1 && padding_h == 0 &&
       padding_w == 0);
  const int64_t k_per_g = in_c_per_g * kh * kw;
  [[maybe_unused]] const int num_threads = ChooseCpuOmpThreads(n);

#pragma omp parallel num_threads(num_threads)
  {
#ifdef USE_OMP
    const int tid = omp_get_thread_num();
    const int nt = omp_get_num_threads();
#else
    const int tid = 0;
    const int nt = 1;
#endif
    const int64_t ni_begin = (n * tid) / nt;
    const int64_t ni_end = (n * (tid + 1)) / nt;
    const int64_t local_n = ni_end - ni_begin;
    const int64_t block_n = ChooseBatchBlock(local_n, k_per_g, out_hw);

    std::vector<float> col_buf;
    std::vector<float> y_block;
    if (!is_1x1_direct || block_n > 1) {
      col_buf.resize(static_cast<size_t>(k_per_g * block_n * out_hw));
    }
    if (block_n > 1) {
      y_block.resize(static_cast<size_t>(out_c_per_g * block_n * out_hw));
    }

    for (int64_t ni = ni_begin; ni < ni_end; ni += block_n) {
      const int64_t cur_b = std::min(block_n, ni_end - ni);
      const int64_t cols = cur_b * out_hw;
      for (int64_t g = 0; g < groups; ++g) {
        const float *w_g = w_ptr + g * out_c_per_g * k_per_g;
        const float *b_g = b_ptr != nullptr ? b_ptr + g * out_c_per_g : nullptr;
        ConstRowMatrixMap w_mat(w_g, out_c_per_g, k_per_g);

        auto multiply = [&](const float *col, float *y) {
#ifdef USE_ONEDNN_VISION
          if (plan.UseGemm()) {
            return cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, cols,
                               out_c, k_per_g, 1, col, cols, w_g, k_per_g, 0, y,
                               cols);
          }
#endif
#if defined(__AVX2__) && defined(__FMA__)
          if (cols % 16 == 0 && out_c_per_g % 4 == 0 && groups == 1) {
            if (kh == 1 && kw == 1 && in_c % 8 == 0) {
              return BlockedConvForward<8, 1>(w_g, col, y, out_c, cols,
                                              k_per_g);
            }
            if (kh == 3 && kw == 3) {
              if (in_c % 8 == 0) {
                return BlockedConvForward<8, 9>(w_g, col, y, out_c, cols,
                                                k_per_g);
              }
              if (in_c == 3 && n > 1) {
                return BlockedConvForward<3, 9>(w_g, col, y, out_c, cols,
                                                k_per_g);
              }
            }
          }
#endif
          ConstRowMatrixMap col_mat(col, k_per_g, cols);
          RowMatrixMap y_mat(y, out_c_per_g, cols);
          y_mat.noalias() = w_mat * col_mat;
        };

        if (cur_b == 1) {
          const float *x_ng = x_ptr + (ni * in_c + g * in_c_per_g) * in_hw;
          float *y_ng = y_ptr + (ni * out_c + g * out_c_per_g) * out_hw;
          const float *col_ptr = x_ng;
          if (!is_1x1_direct) {
            Im2ColCpuStrided(x_ng, in_c_per_g, in_h, in_w, kh, kw, stride_h,
                             stride_w, padding_h, padding_w, out_h, out_w,
                             col_buf.data(), out_hw, 0);
            col_ptr = col_buf.data();
          }
          multiply(col_ptr, y_ng);
          if (b_g != nullptr) {
            for (int64_t oc = 0; oc < out_c_per_g; ++oc) {
              const float bias_val = b_g[oc];
              float *y_row = y_ng + oc * out_hw;
              for (int64_t s = 0; s < out_hw; ++s) {
                y_row[s] += bias_val;
              }
            }
          }
        } else {
          const float *x_chunk = x_ptr + ni * in_c * in_hw;
          float *y_chunk = y_ptr + ni * out_c * out_hw;
          if (is_1x1_direct) {
            PackBatchNCHWToCBlock(x_chunk, in_c, g * in_c_per_g, in_c_per_g,
                                  out_hw, cur_b, col_buf.data());
          } else {
            for (int64_t bi = 0; bi < cur_b; ++bi) {
              const float *x_bi =
                  x_chunk + (bi * in_c + g * in_c_per_g) * in_hw;
              Im2ColCpuStrided(x_bi, in_c_per_g, in_h, in_w, kh, kw, stride_h,
                               stride_w, padding_h, padding_w, out_h, out_w,
                               col_buf.data(), cols, bi * out_hw);
            }
          }
          multiply(col_buf.data(), y_block.data());
          UnpackCBlockToBatchNCHW(y_block.data(), b_g, out_c, g * out_c_per_g,
                                  out_c_per_g, out_hw, cur_b, y_chunk);
        }
      }
    }
  }

  return output;
}

std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t stride_h, int64_t stride_w,
    int64_t padding_h, int64_t padding_w, int64_t groups) {
  CHECK_EQ(static_cast<int>(weight->Dtype()),
           static_cast<int>(DataType::kFLOAT32))
      << "CPU Conv2dBackwardInput currently supports FP32";
  CHECK_EQ(static_cast<int>(grad_output->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  CHECK_EQ(input_dims.size(), 4U);
  const auto dy_shape =
      nn::vision::ValidateNCHWInput(grad_output, "Conv2dBackwardInput");
  const auto &w_dims = weight->Dims();
  CHECK_EQ(w_dims.size(), 4U);

  const int64_t n = input_dims[0];
  const int64_t in_c = input_dims[1];
  const int64_t in_h = input_dims[2];
  const int64_t in_w = input_dims[3];
  const int64_t out_c = w_dims[0];
  const int64_t in_c_per_g = w_dims[1];
  const int64_t kh = w_dims[2];
  const int64_t kw = w_dims[3];
  const int64_t out_h = dy_shape.h;
  const int64_t out_w = dy_shape.w;
  const int64_t out_c_per_g = out_c / groups;
  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;

  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  const float *w_ptr = static_cast<const float *>(weight->DataPtr());
  const float *dy_ptr = static_cast<const float *>(grad_output->DataPtr());
  float *dx_ptr = static_cast<float *>(grad_input->DataPtr());

#ifdef USE_ONEDNN_VISION
  const CpuConv plan{n,        in_c,      in_h,      in_w,  out_c,
                     out_h,    out_w,     kh,        kw,    stride_h,
                     stride_w, padding_h, padding_w, groups};
  if (!plan.UseGemm()) {
    plan.Run(ConvPass::kInput, dx_ptr, weight->DataPtr(),
             grad_output->DataPtr());
    return grad_input;
  }
#endif

  // Path B: direct depthwise backward input.
  if (groups == in_c && out_c == in_c) {
    [[maybe_unused]] const int dw_threads = ChooseCpuOmpThreads(n * in_c);
#pragma omp parallel for collapse(2) num_threads(dw_threads)
    for (int64_t ni = 0; ni < n; ++ni) {
      for (int64_t c = 0; c < in_c; ++c) {
        const float *dy_nc = dy_ptr + (ni * out_c + c) * out_hw;
        const float *w_c = w_ptr + c * kh * kw;
        float *dx_nc = dx_ptr + (ni * in_c + c) * in_hw;
        if (kh == 3 && kw == 3 && stride_h == 1 && stride_w == 1 &&
            padding_h == 1 && padding_w == 1) {
          Depthwise3x3Plane<true>(dy_nc, w_c, 0.0f, in_h, in_w, dx_nc);
          continue;
        }
        std::fill(dx_nc, dx_nc + in_hw, 0.0f);

        for (int64_t oh = 0; oh < out_h; ++oh) {
          for (int64_t ow = 0; ow < out_w; ++ow) {
            const float dy_val = dy_nc[oh * out_w + ow];
            for (int64_t r = 0; r < kh; ++r) {
              const int64_t ih = oh * stride_h - padding_h + r;
              if (ih < 0 || ih >= in_h) {
                continue;
              }
              for (int64_t s = 0; s < kw; ++s) {
                const int64_t iw = ow * stride_w - padding_w + s;
                if (iw >= 0 && iw < in_w) {
                  dx_nc[ih * in_w + iw] += dy_val * w_c[r * kw + s];
                }
              }
            }
          }
        }
      }
    }
    return grad_input;
  }

  const bool is_1x1_direct =
      (kh == 1 && kw == 1 && stride_h == 1 && stride_w == 1 && padding_h == 0 &&
       padding_w == 0);
  const int64_t k_per_g = in_c_per_g * kh * kw;
  [[maybe_unused]] const int num_threads = ChooseCpuOmpThreads(n);

#pragma omp parallel num_threads(num_threads)
  {
#ifdef USE_OMP
    const int tid = omp_get_thread_num();
    const int nt = omp_get_num_threads();
#else
    const int tid = 0;
    const int nt = 1;
#endif
    const int64_t ni_begin = (n * tid) / nt;
    const int64_t ni_end = (n * (tid + 1)) / nt;
    const int64_t local_n = ni_end - ni_begin;
    const int64_t block_n = ChooseBatchBlock(local_n, k_per_g, out_hw);

    std::vector<float> col_buf;
    std::vector<float> dy_block;
    if (!is_1x1_direct || block_n > 1) {
      col_buf.resize(static_cast<size_t>(k_per_g * block_n * out_hw));
    }
    if (block_n > 1) {
      dy_block.resize(static_cast<size_t>(out_c_per_g * block_n * out_hw));
    }

    for (int64_t ni = ni_begin; ni < ni_end; ni += block_n) {
      const int64_t cur_b = std::min(block_n, ni_end - ni);
      const int64_t cols = cur_b * out_hw;
      for (int64_t g = 0; g < groups; ++g) {
        const float *w_g = w_ptr + g * out_c_per_g * k_per_g;
        ConstRowMatrixMap w_mat(w_g, out_c_per_g, k_per_g);

        if (cur_b == 1) {
          const float *dy_ng = dy_ptr + (ni * out_c + g * out_c_per_g) * out_hw;
          float *dx_ng = dx_ptr + (ni * in_c + g * in_c_per_g) * in_hw;
#ifdef USE_ONEDNN_VISION
          cblas_sgemm(CblasColMajor, CblasNoTrans, CblasTrans, out_hw, k_per_g,
                      out_c, 1, dy_ng, out_hw, w_g, k_per_g, 0,
                      is_1x1_direct ? dx_ng : col_buf.data(), out_hw);
          if (!is_1x1_direct) {
            Col2ImCpuStrided(col_buf.data(), in_c_per_g, in_h, in_w, kh, kw,
                             stride_h, stride_w, padding_h, padding_w, out_h,
                             out_w, out_hw, 0, dx_ng);
          }
#else
          ConstRowMatrixMap dy_mat(dy_ng, out_c_per_g, out_hw);
          if (is_1x1_direct) {
            RowMatrixMap dx_mat(dx_ng, in_c_per_g, out_hw);
            dx_mat.noalias() = w_mat.transpose() * dy_mat;
          } else {
            RowMatrixMap col_mat(col_buf.data(), k_per_g, out_hw);
            col_mat.noalias() = w_mat.transpose() * dy_mat;
            Col2ImCpuStrided(col_buf.data(), in_c_per_g, in_h, in_w, kh, kw,
                             stride_h, stride_w, padding_h, padding_w, out_h,
                             out_w, out_hw, 0, dx_ng);
          }
#endif
        } else {
          const float *dy_chunk = dy_ptr + ni * out_c * out_hw;
          float *dx_chunk = dx_ptr + ni * in_c * in_hw;
          PackBatchNCHWToCBlock(dy_chunk, out_c, g * out_c_per_g, out_c_per_g,
                                out_hw, cur_b, dy_block.data());
          ConstRowMatrixMap dy_mat(dy_block.data(), out_c_per_g, cols);
          RowMatrixMap col_mat(col_buf.data(), k_per_g, cols);
          col_mat.noalias() = w_mat.transpose() * dy_mat;
          if (is_1x1_direct) {
            UnpackCBlockToBatchNCHW(col_buf.data(), nullptr, in_c,
                                    g * in_c_per_g, in_c_per_g, out_hw, cur_b,
                                    dx_chunk);
          } else {
            for (int64_t bi = 0; bi < cur_b; ++bi) {
              float *dx_bi = dx_chunk + (bi * in_c + g * in_c_per_g) * in_hw;
              Col2ImCpuStrided(col_buf.data(), in_c_per_g, in_h, in_w, kh, kw,
                               stride_h, stride_w, padding_h, padding_w, out_h,
                               out_w, cols, bi * out_hw, dx_bi);
            }
          }
        }
      }
    }
  }

  return grad_input;
}

std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &weight_dims, int64_t stride_h, int64_t stride_w,
    int64_t padding_h, int64_t padding_w, int64_t groups) {
  CHECK_EQ(static_cast<int>(input->Dtype()),
           static_cast<int>(DataType::kFLOAT32))
      << "CPU Conv2dBackwardWeight currently supports FP32";
  CHECK_EQ(static_cast<int>(grad_output->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  CHECK_EQ(weight_dims.size(), 4U);
  const auto in_shape =
      nn::vision::ValidateNCHWInput(input, "Conv2dBackwardWeight");
  const auto dy_shape =
      nn::vision::ValidateNCHWInput(grad_output, "Conv2dBackwardWeight");

  const int64_t n = in_shape.n;
  const int64_t in_c = in_shape.c;
  const int64_t in_h = in_shape.h;
  const int64_t in_w = in_shape.w;
  const int64_t out_c = weight_dims[0];
  const int64_t in_c_per_g = weight_dims[1];
  const int64_t kh = weight_dims[2];
  const int64_t kw = weight_dims[3];
  const int64_t out_h = dy_shape.h;
  const int64_t out_w = dy_shape.w;
  const int64_t out_c_per_g = out_c / groups;
  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;

  auto grad_weight = std::make_shared<Tensor>(weight_dims, DataType::kFLOAT32);
  grad_weight->Fill(0.0);

  const float *x_ptr = static_cast<const float *>(input->DataPtr());
  const float *dy_ptr = static_cast<const float *>(grad_output->DataPtr());
  float *dw_ptr = static_cast<float *>(grad_weight->DataPtr());

#ifdef USE_ONEDNN_VISION
  const CpuConv plan{n,        in_c,      in_h,      in_w,  out_c,
                     out_h,    out_w,     kh,        kw,    stride_h,
                     stride_w, padding_h, padding_w, groups};
  if (!plan.UseGemm()) {
    plan.Run(ConvPass::kWeight, input->DataPtr(), dw_ptr,
             grad_output->DataPtr());
    return grad_weight;
  }
#endif

  // Path B: direct depthwise backward weight (parallel across channels).
  if (groups == in_c && out_c == in_c) {
    [[maybe_unused]] const int dw_threads = ChooseCpuOmpThreads(out_c);
#pragma omp parallel for num_threads(dw_threads)
    for (int64_t c = 0; c < out_c; ++c) {
      float *dw_c = dw_ptr + c * kh * kw;
      for (int64_t r = 0; r < kh; ++r) {
        for (int64_t s = 0; s < kw; ++s) {
          double acc = 0.0;
          for (int64_t ni = 0; ni < n; ++ni) {
            const float *x_nc = x_ptr + (ni * in_c + c) * in_hw;
            const float *dy_nc = dy_ptr + (ni * out_c + c) * out_hw;
            for (int64_t oh = 0; oh < out_h; ++oh) {
              const int64_t ih = oh * stride_h - padding_h + r;
              if (ih < 0 || ih >= in_h) {
                continue;
              }
              for (int64_t ow = 0; ow < out_w; ++ow) {
                const int64_t iw = ow * stride_w - padding_w + s;
                if (iw >= 0 && iw < in_w) {
                  acc += static_cast<double>(dy_nc[oh * out_w + ow]) *
                         static_cast<double>(x_nc[ih * in_w + iw]);
                }
              }
            }
          }
          dw_c[r * kw + s] = static_cast<float>(acc);
        }
      }
    }
    return grad_weight;
  }

  const bool is_1x1_direct =
      (kh == 1 && kw == 1 && stride_h == 1 && stride_w == 1 && padding_h == 0 &&
       padding_w == 0);
  const int64_t k_per_g = in_c_per_g * kh * kw;
  const int64_t dw_numel = out_c * k_per_g;
  constexpr int64_t kMaxThreadDwBytes = 512LL * 1024LL * 1024LL;
  const int64_t dw_bytes =
      std::max<int64_t>(1, dw_numel * static_cast<int64_t>(sizeof(float)));
  int num_threads = ChooseCpuOmpThreads(n);
  if (num_threads > 1) {
    num_threads = static_cast<int>(std::max<int64_t>(
        1, std::min<int64_t>(num_threads, kMaxThreadDwBytes / dw_bytes)));
  }

  std::vector<std::vector<float>> thread_dw;
  if (num_threads > 1) {
    thread_dw.resize(static_cast<size_t>(num_threads));
  }

#pragma omp parallel num_threads(num_threads)
  {
#ifdef USE_OMP
    const int tid = omp_get_thread_num();
    const int nt = omp_get_num_threads();
#else
    const int tid = 0;
    const int nt = 1;
#endif
    const int64_t ni_begin = (n * tid) / nt;
    const int64_t ni_end = (n * (tid + 1)) / nt;
    const int64_t local_n = ni_end - ni_begin;
    const int64_t block_n = ChooseBatchBlock(local_n, k_per_g, out_hw);

    float *local_dw = dw_ptr;
    if (nt > 1) {
      thread_dw[static_cast<size_t>(tid)].assign(static_cast<size_t>(dw_numel),
                                                 0.0f);
      local_dw = thread_dw[static_cast<size_t>(tid)].data();
    }

    std::vector<float> col_buf;
    std::vector<float> dy_block;
    if (!is_1x1_direct || block_n > 1) {
      col_buf.resize(static_cast<size_t>(k_per_g * block_n * out_hw));
    }
    if (block_n > 1) {
      dy_block.resize(static_cast<size_t>(out_c_per_g * block_n * out_hw));
    }

    for (int64_t ni = ni_begin; ni < ni_end; ni += block_n) {
      const int64_t cur_b = std::min(block_n, ni_end - ni);
      const int64_t cols = cur_b * out_hw;
      for (int64_t g = 0; g < groups; ++g) {
        float *dw_g = local_dw + g * out_c_per_g * k_per_g;
        RowMatrixMap dw_mat(dw_g, out_c_per_g, k_per_g);

        if (cur_b == 1) {
          const float *x_ng = x_ptr + (ni * in_c + g * in_c_per_g) * in_hw;
          const float *dy_ng = dy_ptr + (ni * out_c + g * out_c_per_g) * out_hw;
          const float *col_ptr = x_ng;
          if (!is_1x1_direct) {
            Im2ColCpuStrided(x_ng, in_c_per_g, in_h, in_w, kh, kw, stride_h,
                             stride_w, padding_h, padding_w, out_h, out_w,
                             col_buf.data(), out_hw, 0);
            col_ptr = col_buf.data();
          }
#ifdef USE_ONEDNN_VISION
          cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans, k_per_g, out_c,
                      out_hw, 1, col_ptr, out_hw, dy_ng, out_hw, 0, dw_g,
                      k_per_g);
#else
          ConstRowMatrixMap dy_mat(dy_ng, out_c_per_g, out_hw);
          ConstRowMatrixMap col_mat(col_ptr, k_per_g, out_hw);
          dw_mat.noalias() += dy_mat * col_mat.transpose();
#endif
        } else {
          const float *x_chunk = x_ptr + ni * in_c * in_hw;
          const float *dy_chunk = dy_ptr + ni * out_c * out_hw;
          PackBatchNCHWToCBlock(dy_chunk, out_c, g * out_c_per_g, out_c_per_g,
                                out_hw, cur_b, dy_block.data());
          if (is_1x1_direct) {
            PackBatchNCHWToCBlock(x_chunk, in_c, g * in_c_per_g, in_c_per_g,
                                  out_hw, cur_b, col_buf.data());
          } else {
            for (int64_t bi = 0; bi < cur_b; ++bi) {
              const float *x_bi =
                  x_chunk + (bi * in_c + g * in_c_per_g) * in_hw;
              Im2ColCpuStrided(x_bi, in_c_per_g, in_h, in_w, kh, kw, stride_h,
                               stride_w, padding_h, padding_w, out_h, out_w,
                               col_buf.data(), cols, bi * out_hw);
            }
          }
          ConstRowMatrixMap dy_mat(dy_block.data(), out_c_per_g, cols);
          ConstRowMatrixMap col_mat(col_buf.data(), k_per_g, cols);
          dw_mat.noalias() += dy_mat * col_mat.transpose();
        }
      }
    }
  }

  if (num_threads > 1) {
    [[maybe_unused]] const int red_threads =
        ChooseCpuOmpThreads(dw_numel / 4096 + 1);
#pragma omp parallel for schedule(static) num_threads(red_threads)
    for (int64_t idx = 0; idx < dw_numel; ++idx) {
      float acc = 0.0f;
      for (int t = 0; t < num_threads; ++t) {
        if (!thread_dw[static_cast<size_t>(t)].empty()) {
          acc += thread_dw[static_cast<size_t>(t)][static_cast<size_t>(idx)];
        }
      }
      dw_ptr[idx] = acc;
    }
  }

  return grad_weight;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
Conv2dBackwardInputWeight(const std::shared_ptr<Tensor> &input,
                          const std::shared_ptr<Tensor> &weight,
                          const std::shared_ptr<Tensor> &grad_output,
                          int64_t stride_h, int64_t stride_w, int64_t padding_h,
                          int64_t padding_w, int64_t groups) {
  auto grad_input =
      Conv2dBackwardInput(weight, grad_output, input->Dims(), stride_h,
                          stride_w, padding_h, padding_w, groups);
  auto grad_weight =
      Conv2dBackwardWeight(input, grad_output, weight->Dims(), stride_h,
                           stride_w, padding_h, padding_w, groups);
  return {std::move(grad_input), std::move(grad_weight)};
}

std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK_EQ(static_cast<int>(grad_output->Dtype()),
           static_cast<int>(DataType::kFLOAT32))
      << "CPU Conv2dBackwardBias currently supports FP32";
  const auto dy_shape =
      nn::vision::ValidateNCHWInput(grad_output, "Conv2dBackwardBias");
  const int64_t n = dy_shape.n;
  const int64_t out_c = dy_shape.c;
  const int64_t out_hw = dy_shape.h * dy_shape.w;

  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{out_c}, DataType::kFLOAT32);
  const float *dy_ptr = static_cast<const float *>(grad_output->DataPtr());
  float *db_ptr = static_cast<float *>(grad_bias->DataPtr());

  [[maybe_unused]] const int bias_threads = ChooseCpuOmpThreads(out_c);
#pragma omp parallel for num_threads(bias_threads)
  for (int64_t oc = 0; oc < out_c; ++oc) {
    double acc = 0.0;
    for (int64_t ni = 0; ni < n; ++ni) {
      const float *dy_nc = dy_ptr + (ni * out_c + oc) * out_hw;
      for (int64_t idx = 0; idx < out_hw; ++idx) {
        acc += static_cast<double>(dy_nc[idx]);
      }
    }
    db_ptr[oc] = static_cast<float>(acc);
  }

  return grad_bias;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_CONV2D_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_CONV2D_KERNEL(Conv2dForward)
REGISTER_CPU_CONV2D_KERNEL(Conv2dBackwardInput)
REGISTER_CPU_CONV2D_KERNEL(Conv2dBackwardWeight)
REGISTER_CPU_CONV2D_KERNEL(Conv2dBackwardInputWeight)
REGISTER_CPU_CONV2D_KERNEL(Conv2dBackwardBias)

#undef REGISTER_CPU_CONV2D_KERNEL
