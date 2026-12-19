#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <ostream>
#include <utility>
#include <vector>

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#ifdef USE_DNNL
#include <array>
#include <map>
#include <mutex>

#include <oneapi/dnnl/dnnl.hpp>
#endif

namespace infini_train::kernels::cpu {
namespace {
// NCHW convolution via im2col + Eigen GEMM. All temporaries are row-major so
// the GEMMs reuse Eigen's optimized SGEMM (never the framework's scalar path).
struct ConvShape {
  int64_t n, c, h, w, out_c, kh, kw, out_h, out_w, groups, cpg, opg;
};

ConvShape MakeConvShape(const std::vector<int64_t> &input_dims,
                        const std::vector<int64_t> &weight_dims, int64_t stride,
                        int64_t padding, int64_t dilation, int64_t groups) {
  CHECK_EQ(input_dims.size(), 4);
  CHECK_EQ(weight_dims.size(), 4);
  ConvShape s;
  s.n = input_dims[0];
  s.c = input_dims[1];
  s.h = input_dims[2];
  s.w = input_dims[3];
  s.out_c = weight_dims[0];
  s.kh = weight_dims[2];
  s.kw = weight_dims[3];
  s.groups = groups;
  s.cpg = s.c / groups;
  s.opg = s.out_c / groups;
  s.out_h = (s.h + 2 * padding - dilation * (s.kh - 1) - 1) / stride + 1;
  s.out_w = (s.w + 2 * padding - dilation * (s.kw - 1) - 1) / stride + 1;
  CHECK_GT(s.out_h, 0);
  CHECK_GT(s.out_w, 0);
  return s;
}

using RowMatrix = Eigen::Map<
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
using ConstRowMatrix =
    Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic,
                                   Eigen::RowMajor>>;

#ifdef USE_DNNL
struct DnnlConvPrimitives {
  explicit DnnlConvPrimitives(const ConvShape &s, int64_t stride,
                              int64_t padding, int64_t dilation)
      : engine(dnnl::engine::kind::cpu, 0),
        src_user_desc({s.n, s.c, s.h, s.w}, dnnl::memory::data_type::f32,
                      dnnl::memory::format_tag::nchw),
        src_desc({s.n, s.c, s.h, s.w}, dnnl::memory::data_type::f32,
                 dnnl::memory::format_tag::any),
        weights_user_desc(
            s.groups == 1
                ? dnnl::memory::desc({s.out_c, s.cpg, s.kh, s.kw},
                                     dnnl::memory::data_type::f32,
                                     dnnl::memory::format_tag::oihw)
                : dnnl::memory::desc({s.groups, s.opg, s.cpg, s.kh, s.kw},
                                     dnnl::memory::data_type::f32,
                                     dnnl::memory::format_tag::goihw)),
        weights_desc(
            s.groups == 1
                ? dnnl::memory::desc({s.out_c, s.cpg, s.kh, s.kw},
                                     dnnl::memory::data_type::f32,
                                     dnnl::memory::format_tag::any)
                : dnnl::memory::desc({s.groups, s.opg, s.cpg, s.kh, s.kw},
                                     dnnl::memory::data_type::f32,
                                     dnnl::memory::format_tag::any)),
        dst_user_desc({s.n, s.out_c, s.out_h, s.out_w},
                      dnnl::memory::data_type::f32,
                      dnnl::memory::format_tag::nchw),
        dst_desc({s.n, s.out_c, s.out_h, s.out_w}, dnnl::memory::data_type::f32,
                 dnnl::memory::format_tag::any),
        bias_desc({s.out_c}, dnnl::memory::data_type::f32,
                  dnnl::memory::format_tag::x),
        strides({stride, stride}),
        padding_l({padding, padding}),
        padding_r({padding, padding}),
        dilates({dilation - 1, dilation - 1}) {
    forward_pd = std::make_shared<dnnl::convolution_forward::primitive_desc>(
        engine, dnnl::prop_kind::forward_training,
        dnnl::algorithm::convolution_direct, src_desc, weights_desc, dst_desc,
        strides, dilates, padding_l, padding_r);

    forward_bias_pd =
        std::make_shared<dnnl::convolution_forward::primitive_desc>(
            engine, dnnl::prop_kind::forward_training,
            dnnl::algorithm::convolution_direct, src_desc, weights_desc,
            bias_desc, dst_desc, strides, dilates, padding_l, padding_r);
    forward = std::make_shared<dnnl::convolution_forward>(*forward_pd);
    forward_bias =
        std::make_shared<dnnl::convolution_forward>(*forward_bias_pd);

    backward_data_pd =
        std::make_shared<dnnl::convolution_backward_data::primitive_desc>(
            engine, dnnl::algorithm::convolution_direct, src_desc, weights_desc,
            dst_desc, strides, dilates, padding_l, padding_r, *forward_pd);
    backward_data =
        std::make_shared<dnnl::convolution_backward_data>(*backward_data_pd);

    backward_weights_pd =
        std::make_shared<dnnl::convolution_backward_weights::primitive_desc>(
            engine, dnnl::algorithm::convolution_direct, src_desc, weights_desc,
            dst_desc, strides, dilates, padding_l, padding_r, *forward_pd);
    backward_weights = std::make_shared<dnnl::convolution_backward_weights>(
        *backward_weights_pd);
  }

  dnnl::engine engine;
  dnnl::memory::desc src_user_desc;
  dnnl::memory::desc src_desc;
  dnnl::memory::desc weights_user_desc;
  dnnl::memory::desc weights_desc;
  dnnl::memory::desc dst_user_desc;
  dnnl::memory::desc dst_desc;
  dnnl::memory::desc bias_desc;
  dnnl::memory::dims strides;
  dnnl::memory::dims padding_l;
  dnnl::memory::dims padding_r;
  dnnl::memory::dims dilates;
  std::shared_ptr<dnnl::convolution_forward::primitive_desc> forward_pd;
  std::shared_ptr<dnnl::convolution_forward::primitive_desc> forward_bias_pd;
  std::shared_ptr<dnnl::convolution_backward_data::primitive_desc>
      backward_data_pd;
  std::shared_ptr<dnnl::convolution_backward_weights::primitive_desc>
      backward_weights_pd;
  std::shared_ptr<dnnl::convolution_forward> forward;
  std::shared_ptr<dnnl::convolution_forward> forward_bias;
  std::shared_ptr<dnnl::convolution_backward_data> backward_data;
  std::shared_ptr<dnnl::convolution_backward_weights> backward_weights;
};

std::shared_ptr<DnnlConvPrimitives> GetDnnlConvPrimitives(const ConvShape &s,
                                                          int64_t stride,
                                                          int64_t padding,
                                                          int64_t dilation) {
  using Key = std::array<int64_t, 11>;
  const Key key = {s.n,  s.c,    s.h,     s.w,      s.out_c, s.kh,
                   s.kw, stride, padding, dilation, s.groups};
  static std::mutex cache_mutex;
  static std::map<Key, std::shared_ptr<DnnlConvPrimitives>> cache;
  std::lock_guard<std::mutex> lock(cache_mutex);
  auto &entry = cache[key];
  if (!entry) {
    entry = std::make_shared<DnnlConvPrimitives>(s, stride, padding, dilation);
  }
  return entry;
}
#endif

// im2col: col[m * K + k] where m = ((n * out_h + oh) * out_w + ow) and
// k = ((c - g * cpg) * kh + r) * kw + s for group g.
void Im2Col(const float *input, float *col, const ConvShape &s, int64_t group,
            int64_t stride, int64_t padding, int64_t dilation) {
  const int64_t k = s.cpg * s.kh * s.kw;
  const int64_t m_total = s.n * s.out_h * s.out_w;
  std::fill(col, col + k * m_total, 0.0f);
#ifdef USE_OMP
#pragma omp parallel for collapse(3) schedule(static)
#endif
  for (int64_t n = 0; n < s.n; ++n) {
    for (int64_t oh = 0; oh < s.out_h; ++oh) {
      for (int64_t ow = 0; ow < s.out_w; ++ow) {
        const int64_t m = (n * s.out_h + oh) * s.out_w + ow;
        for (int64_t c = 0; c < s.cpg; ++c) {
          for (int64_t r = 0; r < s.kh; ++r) {
            const int64_t ih = oh * stride - padding + r * dilation;
            if (ih < 0 || ih >= s.h) {
              continue;
            }
            for (int64_t q = 0; q < s.kw; ++q) {
              const int64_t iw = ow * stride - padding + q * dilation;
              if (iw < 0 || iw >= s.w) {
                continue;
              }
              const int64_t in_offset =
                  ((n * s.c + group * s.cpg + c) * s.h + ih) * s.w + iw;
              col[m * k + (c * s.kh + r) * s.kw + q] = input[in_offset];
            }
          }
        }
      }
    }
  }
}

void Col2Im(const float *col, float *grad_input, const ConvShape &s,
            int64_t group, int64_t stride, int64_t padding, int64_t dilation) {
  const int64_t k = s.cpg * s.kh * s.kw;
#ifdef USE_OMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (int64_t n = 0; n < s.n; ++n) {
    for (int64_t c = 0; c < s.cpg; ++c) {
      for (int64_t oh = 0; oh < s.out_h; ++oh) {
        for (int64_t ow = 0; ow < s.out_w; ++ow) {
          const int64_t m = (n * s.out_h + oh) * s.out_w + ow;
          for (int64_t r = 0; r < s.kh; ++r) {
            const int64_t ih = oh * stride - padding + r * dilation;
            if (ih < 0 || ih >= s.h) {
              continue;
            }
            for (int64_t q = 0; q < s.kw; ++q) {
              const int64_t iw = ow * stride - padding + q * dilation;
              if (iw < 0 || iw >= s.w) {
                continue;
              }
              const int64_t in_offset =
                  ((n * s.c + group * s.cpg + c) * s.h + ih) * s.w + iw;
              grad_input[in_offset] += col[m * k + (c * s.kh + r) * s.kw + q];
            }
          }
        }
      }
    }
  }
}

// NCHW stores channels with a spatial stride, while the GEMM temporaries use
// [m, o] with m = (n, oh, ow) and o varying fastest. These helpers translate
// between the two layouts for one output-channel group.
void ScatterOutput(const float *buf, float *output, const ConvShape &s,
                   int64_t group) {
  const int64_t spatial = s.out_h * s.out_w;
#ifdef USE_OMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (int64_t n = 0; n < s.n; ++n) {
    for (int64_t p = 0; p < spatial; ++p) {
      const int64_t m = n * spatial + p;
      for (int64_t o = 0; o < s.opg; ++o) {
        output[((n * s.out_c + group * s.opg + o) * spatial) + p] =
            buf[m * s.opg + o];
      }
    }
  }
}

void GatherGradOutput(const float *grad_output, float *buf, const ConvShape &s,
                      int64_t group) {
  const int64_t spatial = s.out_h * s.out_w;
#ifdef USE_OMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (int64_t n = 0; n < s.n; ++n) {
    for (int64_t p = 0; p < spatial; ++p) {
      const int64_t m = n * spatial + p;
      for (int64_t o = 0; o < s.opg; ++o) {
        buf[m * s.opg + o] =
            grad_output[(n * s.out_c + group * s.opg + o) * spatial + p];
      }
    }
  }
}

// Copy one group of weight [opg, cpg * kh * kw] into a dense row-major matrix.
void PackWeightGroup(const float *weight, float *wmat, const ConvShape &s,
                     int64_t group) {
  const int64_t k = s.cpg * s.kh * s.kw;
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t o = 0; o < s.opg; ++o) {
    for (int64_t c = 0; c < s.cpg; ++c) {
      for (int64_t r = 0; r < s.kh; ++r) {
        for (int64_t q = 0; q < s.kw; ++q) {
          const int64_t woff =
              (((group * s.opg + o) * s.cpg + c) * s.kh + r) * s.kw + q;
          wmat[o * k + (c * s.kh + r) * s.kw + q] = weight[woff];
        }
      }
    }
  }
}
// PyTorch's CPU convolution backend selector uses THNN slow_conv2d (im2col +
// MKL SGEMM) instead of oneDNN for single-sample, grouped=False convolutions
// whose input has at most 20480 elements and whose kernel is at most 3x3 in
// both dimensions (assuming multiple intra-op threads, the default). Route the
// same shapes here through an SGEMM-compatible accumulation order so CPU
// alignment matches PyTorch without changing the oneDNN path for other shapes.
bool UseSlowConv2d(const ConvShape &s, int64_t input_numel) {
  return s.groups == 1 && s.n <= 1 && input_numel <= 20480 &&
         !(s.kh > 3 && s.kw > 3);
}

// MKL's small FP32 SGEMM kernels accumulate the reduction dimension in
// blocks: values up to 320 stay sequential, larger reductions up to 768 are
// split into two equal blocks added in order, and larger sizes peel off a
// 384-element block before recursing on the remainder.
void AppendSmallGemmReductionChunks(
    int64_t size, int64_t offset,
    std::vector<std::pair<int64_t, int64_t>> &out) {
  if (size <= 320) {
    out.emplace_back(offset, offset + size);
    return;
  }
  if (size <= 768) {
    const int64_t first = size / 2;
    out.emplace_back(offset, offset + first);
    out.emplace_back(offset + first, offset + size);
    return;
  }
  out.emplace_back(offset, offset + 384);
  AppendSmallGemmReductionChunks(size - 384, offset + 384, out);
}

std::shared_ptr<Tensor> SlowConv2dForward(const std::shared_ptr<Tensor> &input,
                                          const std::shared_ptr<Tensor> &weight,
                                          const std::shared_ptr<Tensor> &bias,
                                          const ConvShape &s, int64_t stride,
                                          int64_t padding, int64_t dilation) {
  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{s.n, s.out_c, s.out_h, s.out_w}, DataType::kFLOAT32,
      input->GetDevice());
  const float *in = static_cast<const float *>(input->DataPtr());
  const float *wt = static_cast<const float *>(weight->DataPtr());
  const float *b = bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  float *out = static_cast<float *>(output->DataPtr());
  const int64_t k = s.cpg * s.kh * s.kw;
  const int64_t m_total = s.n * s.out_h * s.out_w;
  auto col_buf = std::make_unique<float[]>(k * m_total);
  auto w_buf = std::make_unique<float[]>(s.opg * k);
  Im2Col(in, col_buf.get(), s, 0, stride, padding, dilation);
  PackWeightGroup(wt, w_buf.get(), s, 0);
  const bool pointwise = s.kh == 1 && s.kw == 1;
  const bool split_half = pointwise && k > 320;
  const bool split_960 = pointwise && k == 960;
  const int64_t half = split_half ? k / 2 : k;
  const int64_t spatial = s.out_h * s.out_w;
  for (int64_t n = 0; n < s.n; ++n) {
    for (int64_t o = 0; o < s.out_c; ++o) {
      const float bv = b ? b[o] : 0.0f;
      for (int64_t p = 0; p < spatial; ++p) {
        const int64_t m = n * spatial + p;
        const float *col = col_buf.get() + m * k;
        const float *w = w_buf.get() + o * k;
        float value = 0.0f;
        if (split_960) {
          // MKL's small FP32 GEMM (used by PyTorch's _slow_conv2d_forward
          // for this shape) accumulates [0,384), [384,672), [672,960)
          // sequentially and adds the three partial sums in order.
          float s1 = 0.0f;
          float s2 = 0.0f;
          float s3 = 0.0f;
          for (int64_t kk = 0; kk < 384; ++kk) {
            s1 = std::fmaf(col[kk], w[kk], s1);
          }
          for (int64_t kk = 384; kk < 672; ++kk) {
            s2 = std::fmaf(col[kk], w[kk], s2);
          }
          for (int64_t kk = 672; kk < 960; ++kk) {
            s3 = std::fmaf(col[kk], w[kk], s3);
          }
          value = (s1 + s2) + s3;
        } else {
          float s1 = 0.0f;
          float s2 = 0.0f;
          for (int64_t kk = 0; kk < half; ++kk) {
            s1 = std::fmaf(col[kk], w[kk], s1);
          }
          for (int64_t kk = half; kk < k; ++kk) {
            s2 = std::fmaf(col[kk], w[kk], s2);
          }
          value = s1 + s2;
        }
        out[(n * s.out_c + o) * spatial + p] = value + bv;
      }
    }
  }
  return output;
}

std::shared_ptr<Tensor> SlowConv2dBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, const ConvShape &s, int64_t stride,
    int64_t padding, int64_t dilation) {
  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32,
                                             grad_output->GetDevice());
  grad_input->Fill(0.0f);
  const float *wt = static_cast<const float *>(weight->DataPtr());
  const float *go = static_cast<const float *>(grad_output->DataPtr());
  float *gi = static_cast<float *>(grad_input->DataPtr());
  const int64_t k = s.cpg * s.kh * s.kw;
  const int64_t m_total = s.n * s.out_h * s.out_w;
  auto grad_col_buf = std::make_unique<float[]>(k * m_total);
  auto w_buf = std::make_unique<float[]>(s.opg * k);
  auto go_buf = std::make_unique<float[]>(m_total * s.opg);
  PackWeightGroup(wt, w_buf.get(), s, 0);
  GatherGradOutput(go, go_buf.get(), s, 0);
  std::vector<std::pair<int64_t, int64_t>> out_chunks;
  AppendSmallGemmReductionChunks(s.opg, 0, out_chunks);
  for (int64_t m = 0; m < m_total; ++m) {
    for (int64_t kk = 0; kk < k; ++kk) {
      float sum = 0.0f;
      for (const auto &[start, end] : out_chunks) {
        float part = 0.0f;
        for (int64_t o = start; o < end; ++o) {
          part = std::fmaf(go_buf[m * s.opg + o], w_buf[o * k + kk], part);
        }
        sum += part;
      }
      grad_col_buf[m * k + kk] = sum;
    }
  }
  Col2Im(grad_col_buf.get(), gi, s, 0, stride, padding, dilation);
  return grad_input;
}

std::shared_ptr<Tensor> SlowConv2dBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &weight_dims, const ConvShape &s, int64_t stride,
    int64_t padding, int64_t dilation) {
  auto grad_weight =
      std::make_shared<Tensor>(std::vector<int64_t>{s.out_c, s.cpg, s.kh, s.kw},
                               DataType::kFLOAT32, input->GetDevice());
  grad_weight->Fill(0.0f);
  const float *in = static_cast<const float *>(input->DataPtr());
  const float *go = static_cast<const float *>(grad_output->DataPtr());
  float *gw = static_cast<float *>(grad_weight->DataPtr());
  const int64_t k = s.cpg * s.kh * s.kw;
  const int64_t m_total = s.n * s.out_h * s.out_w;
  auto col_buf = std::make_unique<float[]>(k * m_total);
  auto go_buf = std::make_unique<float[]>(m_total * s.opg);
  Im2Col(in, col_buf.get(), s, 0, stride, padding, dilation);
  GatherGradOutput(go, go_buf.get(), s, 0);
  const bool wide_spatial_reduction = m_total > 384;
  for (int64_t o = 0; o < s.opg; ++o) {
    for (int64_t kk = 0; kk < k; ++kk) {
      float value = 0.0f;
      if (wide_spatial_reduction) {
        double sum = 0.0;
        for (int64_t m = 0; m < m_total; ++m) {
          sum += static_cast<double>(go_buf[m * s.opg + o]) *
                 static_cast<double>(col_buf[m * k + kk]);
        }
        value = static_cast<float>(sum);
      } else {
        float sum = 0.0f;
        for (int64_t m = 0; m < m_total; ++m) {
          sum = std::fmaf(go_buf[m * s.opg + o], col_buf[m * k + kk], sum);
        }
        value = sum;
      }
      const int64_t c = kk / (s.kh * s.kw);
      const int64_t r = (kk / s.kw) % s.kh;
      const int64_t q = kk % s.kw;
      gw[((o * s.cpg + c) * s.kh + r) * s.kw + q] = value;
    }
  }
  return grad_weight;
}
}  // namespace

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      int64_t stride, int64_t padding,
                                      int64_t dilation, int64_t groups) {
  const auto s = MakeConvShape(input->Dims(), weight->Dims(), stride, padding,
                               dilation, groups);
  CHECK(input->Dtype() == DataType::kFLOAT32) << "Conv2d requires FP32 input";
  CHECK(weight->Dtype() == DataType::kFLOAT32) << "Conv2d requires FP32 weight";
  if (bias) {
    CHECK(bias->Dims() == std::vector<int64_t>{s.out_c})
        << "bias must have out_channels elements";
  }
  if (UseSlowConv2d(s, input->NumElements())) {
    return SlowConv2dForward(input, weight, bias, s, stride, padding, dilation);
  }
#ifdef USE_DNNL
  if (input->Dtype() == DataType::kFLOAT32 &&
      weight->Dtype() == DataType::kFLOAT32) {
    auto primitives = GetDnnlConvPrimitives(s, stride, padding, dilation);
    auto output = std::make_shared<Tensor>(
        std::vector<int64_t>{s.n, s.out_c, s.out_h, s.out_w},
        DataType::kFLOAT32, input->GetDevice());
    dnnl::stream stream(primitives->engine);
    dnnl::memory src_user(primitives->src_user_desc, primitives->engine,
                          input->DataPtr());
    const auto &forward_pd =
        bias ? *primitives->forward_bias_pd : *primitives->forward_pd;
    dnnl::memory src(forward_pd.src_desc(), primitives->engine);
    dnnl::reorder(src_user, src).execute(stream, src_user, src);
    dnnl::memory weights_user(primitives->weights_user_desc, primitives->engine,
                              weight->DataPtr());
    dnnl::memory weights(forward_pd.weights_desc(), primitives->engine);
    dnnl::reorder(weights_user, weights).execute(stream, weights_user, weights);
    dnnl::memory dst_user(primitives->dst_user_desc, primitives->engine,
                          output->DataPtr());
    dnnl::memory dst(forward_pd.dst_desc(), primitives->engine);
    if (bias) {
      dnnl::memory bias_mem(primitives->bias_desc, primitives->engine,
                            bias->DataPtr());
      primitives->forward_bias->execute(stream, {{DNNL_ARG_SRC, src},
                                                 {DNNL_ARG_WEIGHTS, weights},
                                                 {DNNL_ARG_BIAS, bias_mem},
                                                 {DNNL_ARG_DST, dst}});
    } else {
      primitives->forward->execute(stream, {{DNNL_ARG_SRC, src},
                                            {DNNL_ARG_WEIGHTS, weights},
                                            {DNNL_ARG_DST, dst}});
    }
    dnnl::reorder(dst, dst_user).execute(stream, dst, dst_user);
    stream.wait();
    return output;
  }
#endif
  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{s.n, s.out_c, s.out_h, s.out_w}, DataType::kFLOAT32,
      input->GetDevice());
  const float *in = static_cast<const float *>(input->DataPtr());
  const float *wt = static_cast<const float *>(weight->DataPtr());
  float *out = static_cast<float *>(output->DataPtr());

  const int64_t k = s.cpg * s.kh * s.kw;
  const int64_t m_total = s.n * s.out_h * s.out_w;
  auto col_buf = std::make_unique<float[]>(k * m_total);
  auto w_buf = std::make_unique<float[]>(s.opg * k);
  auto out_buf = std::make_unique<float[]>(m_total * s.opg);

  for (int64_t g = 0; g < s.groups; ++g) {
    Im2Col(in, col_buf.get(), s, g, stride, padding, dilation);
    PackWeightGroup(wt, w_buf.get(), s, g);
    RowMatrix col(col_buf.get(), m_total, k);
    ConstRowMatrix w(w_buf.get(), s.opg, k);
    RowMatrix out_g(out_buf.get(), m_total, s.opg);
    out_g.noalias() = col * w.transpose();
    ScatterOutput(out_buf.get(), out, s, g);
  }
  if (bias) {
    const float *b = static_cast<const float *>(bias->DataPtr());
    for (int64_t n = 0; n < s.n; ++n) {
      for (int64_t o = 0; o < s.out_c; ++o) {
        for (int64_t p = 0; p < s.out_h * s.out_w; ++p) {
          out[(n * s.out_c + o) * s.out_h * s.out_w + p] += b[o];
        }
      }
    }
  }
  return output;
}

std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t stride, int64_t padding,
    int64_t dilation, int64_t groups) {
  const auto s = MakeConvShape(input_dims, weight->Dims(), stride, padding,
                               dilation, groups);
  if (UseSlowConv2d(s, s.n * s.c * s.h * s.w)) {
    return SlowConv2dBackwardInput(weight, grad_output, input_dims, s, stride,
                                   padding, dilation);
  }
#ifdef USE_DNNL
  if (weight->Dtype() == DataType::kFLOAT32 &&
      grad_output->Dtype() == DataType::kFLOAT32) {
    auto primitives = GetDnnlConvPrimitives(s, stride, padding, dilation);
    auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32,
                                               grad_output->GetDevice());
    dnnl::stream stream(primitives->engine);
    const auto &pd = *primitives->backward_data_pd;
    dnnl::memory weights_user(primitives->weights_user_desc, primitives->engine,
                              weight->DataPtr());
    dnnl::memory weights(pd.weights_desc(), primitives->engine);
    dnnl::reorder(weights_user, weights).execute(stream, weights_user, weights);
    dnnl::memory diff_dst_user(primitives->dst_user_desc, primitives->engine,
                               grad_output->DataPtr());
    dnnl::memory diff_dst(pd.diff_dst_desc(), primitives->engine);
    dnnl::reorder(diff_dst_user, diff_dst)
        .execute(stream, diff_dst_user, diff_dst);
    dnnl::memory diff_src_user(primitives->src_user_desc, primitives->engine,
                               grad_input->DataPtr());
    dnnl::memory diff_src(pd.diff_src_desc(), primitives->engine);
    primitives->backward_data->execute(stream, {{DNNL_ARG_WEIGHTS, weights},
                                                {DNNL_ARG_DIFF_DST, diff_dst},
                                                {DNNL_ARG_DIFF_SRC, diff_src}});
    dnnl::reorder(diff_src, diff_src_user)
        .execute(stream, diff_src, diff_src_user);
    stream.wait();
    return grad_input;
  }
#endif
  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32,
                                             grad_output->GetDevice());
  grad_input->Fill(0.0f);
  const float *wt = static_cast<const float *>(weight->DataPtr());
  const float *go = static_cast<const float *>(grad_output->DataPtr());
  float *gi = static_cast<float *>(grad_input->DataPtr());

  const int64_t k = s.cpg * s.kh * s.kw;
  const int64_t m_total = s.n * s.out_h * s.out_w;
  auto grad_col_buf = std::make_unique<float[]>(k * m_total);
  auto w_buf = std::make_unique<float[]>(s.opg * k);
  auto go_buf = std::make_unique<float[]>(m_total * s.opg);

  for (int64_t g = 0; g < s.groups; ++g) {
    PackWeightGroup(wt, w_buf.get(), s, g);
    GatherGradOutput(go, go_buf.get(), s, g);
    ConstRowMatrix go_g(go_buf.get(), m_total, s.opg);
    ConstRowMatrix w(w_buf.get(), s.opg, k);
    RowMatrix grad_col(grad_col_buf.get(), m_total, k);
    grad_col.noalias() = go_g * w;
    Col2Im(grad_col_buf.get(), gi, s, g, stride, padding, dilation);
  }
  return grad_input;
}

std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &weight_dims, int64_t stride, int64_t padding,
    int64_t dilation, int64_t groups) {
  const auto s = MakeConvShape(input->Dims(), weight_dims, stride, padding,
                               dilation, groups);
  if (UseSlowConv2d(s, input->NumElements())) {
    return SlowConv2dBackwardWeight(input, grad_output, weight_dims, s, stride,
                                    padding, dilation);
  }
#ifdef USE_DNNL
  if (input->Dtype() == DataType::kFLOAT32 &&
      grad_output->Dtype() == DataType::kFLOAT32) {
    auto primitives = GetDnnlConvPrimitives(s, stride, padding, dilation);
    auto grad_weight = std::make_shared<Tensor>(
        std::vector<int64_t>{s.out_c, s.cpg, s.kh, s.kw}, DataType::kFLOAT32,
        input->GetDevice());
    dnnl::stream stream(primitives->engine);
    const auto &pd = *primitives->backward_weights_pd;
    dnnl::memory src_user(primitives->src_user_desc, primitives->engine,
                          input->DataPtr());
    dnnl::memory src(pd.src_desc(), primitives->engine);
    dnnl::reorder(src_user, src).execute(stream, src_user, src);
    dnnl::memory diff_dst_user(primitives->dst_user_desc, primitives->engine,
                               grad_output->DataPtr());
    dnnl::memory diff_dst(pd.diff_dst_desc(), primitives->engine);
    dnnl::reorder(diff_dst_user, diff_dst)
        .execute(stream, diff_dst_user, diff_dst);
    dnnl::memory diff_weights_user(primitives->weights_user_desc,
                                   primitives->engine, grad_weight->DataPtr());
    dnnl::memory diff_weights(pd.diff_weights_desc(), primitives->engine);
    primitives->backward_weights->execute(
        stream, {{DNNL_ARG_SRC, src},
                 {DNNL_ARG_DIFF_DST, diff_dst},
                 {DNNL_ARG_DIFF_WEIGHTS, diff_weights}});
    dnnl::reorder(diff_weights, diff_weights_user)
        .execute(stream, diff_weights, diff_weights_user);
    stream.wait();
    return grad_weight;
  }
#endif
  auto grad_weight =
      std::make_shared<Tensor>(std::vector<int64_t>{s.out_c, s.cpg, s.kh, s.kw},
                               DataType::kFLOAT32, input->GetDevice());
  grad_weight->Fill(0.0f);
  const float *in = static_cast<const float *>(input->DataPtr());
  const float *go = static_cast<const float *>(grad_output->DataPtr());
  float *gw = static_cast<float *>(grad_weight->DataPtr());

  const int64_t k = s.cpg * s.kh * s.kw;
  const int64_t m_total = s.n * s.out_h * s.out_w;
  auto col_buf = std::make_unique<float[]>(k * m_total);
  auto go_buf = std::make_unique<float[]>(m_total * s.opg);
  auto grad_w_buf = std::make_unique<float[]>(s.opg * k);

  for (int64_t g = 0; g < s.groups; ++g) {
    Im2Col(in, col_buf.get(), s, g, stride, padding, dilation);
    GatherGradOutput(go, go_buf.get(), s, g);
    ConstRowMatrix go_g(go_buf.get(), m_total, s.opg);
    ConstRowMatrix col(col_buf.get(), m_total, k);
    RowMatrix grad_w(grad_w_buf.get(), s.opg, k);
    grad_w.noalias() = go_g.transpose() * col;
    for (int64_t o = 0; o < s.opg; ++o) {
      for (int64_t kk = 0; kk < k; ++kk) {
        const int64_t c = kk / (s.kh * s.kw);
        const int64_t r = (kk / s.kw) % s.kh;
        const int64_t q = kk % s.kw;
        gw[((g * s.opg + o) * s.cpg + c) * s.kh * s.kw + r * s.kw + q] =
            grad_w_buf[o * k + kk];
      }
    }
  }
  return grad_weight;
}

std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output) {
  const auto &dims = grad_output->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t out_c = dims[1];
  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{out_c}, DataType::kFLOAT32,
                               grad_output->GetDevice());
  const float *go = static_cast<const float *>(grad_output->DataPtr());
  float *gb = static_cast<float *>(grad_bias->DataPtr());
  const int64_t spatial = dims[2] * dims[3];
  for (int64_t o = 0; o < out_c; ++o) {
    float sum = 0.0f;
    for (int64_t n = 0; n < dims[0]; ++n) {
      const float *src = go + (n * out_c + o) * spatial;
      for (int64_t p = 0; p < spatial; ++p) {
        sum += src[p];
      }
    }
    gb[o] = sum;
  }
  return grad_bias;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_CONV_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_CONV_KERNEL(Conv2dForward);
REGISTER_CPU_CONV_KERNEL(Conv2dBackwardInput);
REGISTER_CPU_CONV_KERNEL(Conv2dBackwardWeight);
REGISTER_CPU_CONV_KERNEL(Conv2dBackwardBias);

#undef REGISTER_CPU_CONV_KERNEL
