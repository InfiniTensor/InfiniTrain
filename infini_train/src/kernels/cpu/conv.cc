#include "infini_train/include/autograd/conv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ostream>
#include <tuple>
#include <vector>

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {

using RowMajorMatrixMap = Eigen::Map<
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
using ConstRowMajorMatrixMap =
    Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic,
                                   Eigen::RowMajor>>;

int64_t ComputeConvOutDim(int64_t in_dim, int64_t kernel, int64_t stride,
                          int64_t pad, int64_t dilation) {
  const int64_t numer = in_dim + 2 * pad - dilation * (kernel - 1) - 1;
  CHECK_GE(numer, 0) << "Conv2d kernel exceeds padded input size";
  const int64_t out_dim = numer / stride + 1;
  CHECK_GT(out_dim, 0);
  return out_dim;
}

// For a fixed kernel column, all valid output columns form one interval.
// Inside the interval iw = ow * stride + offset needs no bounds check.
struct ValidColumns {
  int64_t begin;
  int64_t end;
  int64_t offset;
};

std::vector<ValidColumns> ComputeColumns(int64_t in_w, int64_t out_w,
                                         int64_t kw, int64_t stride,
                                         int64_t pad, int64_t dil) {
  std::vector<ValidColumns> columns;
  columns.reserve(kw);
  for (int64_t kx = 0; kx < kw; ++kx) {
    const int64_t offset = kx * dil - pad;
    const auto first_at = [&](int64_t iw) {
      return std::clamp<int64_t>((iw - offset + stride - 1) / stride, 0, out_w);
    };
    columns.push_back({first_at(0), first_at(in_w), offset});
  }
  return columns;
}

void Im2ColSingleSample(const float *im_ptr, int64_t c_in, int64_t in_h,
                        int64_t in_w, int64_t kh, int64_t kw, int64_t stride_h,
                        int64_t stride_w, int64_t pad_h, int64_t pad_w,
                        int64_t dil_h, int64_t dil_w, int64_t out_h,
                        int64_t out_w, float *col_ptr) {
  const auto columns = ComputeColumns(in_w, out_w, kw, stride_w, pad_w, dil_w);
  const int64_t channels_col = c_in * kh * kw;
  const int64_t out_hw = out_h * out_w;
#pragma omp parallel for
  for (int64_t c_col = 0; c_col < channels_col; ++c_col) {
    const auto &cols = columns[c_col % kw];
    const int64_t kh_offset = (c_col / kw) % kh;
    const int64_t c_im = c_col / (kh * kw);
    const float *im_channel = im_ptr + c_im * in_h * in_w;
    float *col_row = col_ptr + c_col * out_hw;

    for (int64_t oh = 0; oh < out_h; ++oh) {
      const int64_t ih = oh * stride_h - pad_h + kh_offset * dil_h;
      float *col_out = col_row + oh * out_w;
      if (ih < 0 || ih >= in_h) {
        std::fill_n(col_out, out_w, 0.0f);
        continue;
      }
      const float *im_row = im_channel + ih * in_w;
      std::fill_n(col_out, cols.begin, 0.0f);
      for (int64_t ow = cols.begin; ow < cols.end; ++ow) {
        col_out[ow] = im_row[ow * stride_w + cols.offset];
      }
      std::fill(col_out + cols.end, col_out + out_w, 0.0f);
    }
  }
}

void Col2ImSingleSample(const float *col_ptr, int64_t c_in, int64_t in_h,
                        int64_t in_w, int64_t kh, int64_t kw, int64_t stride_h,
                        int64_t stride_w, int64_t pad_h, int64_t pad_w,
                        int64_t dil_h, int64_t dil_w, int64_t out_h,
                        int64_t out_w, float *im_ptr) {
  const int64_t out_hw = out_h * out_w;
  const int64_t kernel_hw = kh * kw;
  const auto columns = ComputeColumns(in_w, out_w, kw, stride_w, pad_w, dil_w);
#pragma omp parallel
  {
    std::vector<double> row(in_w);
#pragma omp for
    for (int64_t c = 0; c < c_in; ++c) {
      float *im_channel = im_ptr + c * in_h * in_w;
      const float *col_channel = col_ptr + c * kernel_hw * out_hw;
      for (int64_t ih = 0; ih < in_h; ++ih) {
        std::fill(row.begin(), row.end(), 0.0);
        // Keep the ky/kx reduction order, vectorizing across independent
        // pixels.
        for (int64_t ky = 0; ky < kh; ++ky) {
          const int64_t h_pad = ih + pad_h - ky * dil_h;
          if (h_pad < 0 || h_pad % stride_h != 0 || h_pad / stride_h >= out_h) {
            continue;
          }
          const int64_t oh = h_pad / stride_h;
          for (int64_t kx = 0; kx < kw; ++kx) {
            const auto &cols = columns[kx];
            const float *src =
                col_channel + (ky * kw + kx) * out_hw + oh * out_w;
#pragma omp simd
            for (int64_t ow = cols.begin; ow < cols.end; ++ow) {
              row[ow * stride_w + cols.offset] += static_cast<double>(src[ow]);
            }
          }
        }
        std::copy(row.begin(), row.end(), im_channel + ih * in_w);
      }
    }
  }
}

std::shared_ptr<Tensor> EnsureFP32(const std::shared_ptr<Tensor> &t) {
  if (!t || t->Dtype() == DataType::kFLOAT32) {
    return t;
  }
  return std::make_shared<Tensor>(t->To(DataType::kFLOAT32));
}

std::shared_ptr<Tensor> RestoreDtype(const std::shared_ptr<Tensor> &t,
                                     DataType dtype) {
  if (!t || t->Dtype() == dtype) {
    return t;
  }
  return std::make_shared<Tensor>(t->To(dtype));
}

}  // namespace

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      Conv2dParams params) {
  const auto &in_dims = input->Dims();
  const auto &w_dims = weight->Dims();
  CHECK_EQ(in_dims.size(), 4) << "Conv2d expects 4D NCHW input";
  CHECK_EQ(w_dims.size(), 4) << "Conv2d expects 4D OIHW weight";

  const int64_t n_batch = in_dims[0];
  const int64_t c_in = in_dims[1];
  const int64_t in_h = in_dims[2];
  const int64_t in_w = in_dims[3];

  const int64_t c_out = w_dims[0];
  const int64_t c_in_per_group = w_dims[1];
  const int64_t kh = w_dims[2];
  const int64_t kw = w_dims[3];
  const int64_t groups = params.groups;

  CHECK_EQ(c_in, c_in_per_group * groups);
  CHECK_EQ(c_out % groups, 0);
  if (bias) {
    CHECK_EQ(bias->Dims().size(), 1);
    CHECK_EQ(bias->Dims()[0], c_out);
  }

  const int64_t out_h = ComputeConvOutDim(in_h, kh, params.stride_h,
                                          params.pad_h, params.dilation_h);
  const int64_t out_w = ComputeConvOutDim(in_w, kw, params.stride_w,
                                          params.pad_w, params.dilation_w);
  const std::vector<int64_t> out_dims = {n_batch, c_out, out_h, out_w};

  const DataType orig_dtype = input->Dtype();
  auto in_f32 = EnsureFP32(input);
  auto w_f32 = EnsureFP32(weight);
  auto b_f32 = EnsureFP32(bias);
  auto out_f32 = std::make_shared<Tensor>(out_dims, DataType::kFLOAT32,
                                          input->GetDevice());

  const float *in_ptr = static_cast<const float *>(in_f32->DataPtr());
  const float *w_ptr = static_cast<const float *>(w_f32->DataPtr());
  const float *b_ptr =
      b_f32 ? static_cast<const float *>(b_f32->DataPtr()) : nullptr;
  float *out_ptr = static_cast<float *>(out_f32->DataPtr());

  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;
  const int64_t c_out_per_group = c_out / groups;
  const ConvBackend backend = GetConvBackend();

  if (groups == c_in && backend != ConvBackend::kIm2ColGemm) {
    const int64_t c_mul = c_out / c_in;
    const int64_t total_planes = n_batch * c_out;
#pragma omp parallel for
    for (int64_t plane = 0; plane < total_planes; ++plane) {
      const int64_t n = plane / c_out;
      const int64_t co = plane % c_out;
      const int64_t ci = co / c_mul;
      const float *im_channel = in_ptr + (n * c_in + ci) * in_hw;
      const float *w_filter = w_ptr + co * kh * kw;
      float *out_channel = out_ptr + plane * out_hw;
      const float bias_val = b_ptr ? b_ptr[co] : 0.0f;

      for (int64_t oh = 0; oh < out_h; ++oh) {
        for (int64_t ow = 0; ow < out_w; ++ow) {
          double acc = static_cast<double>(bias_val);
          for (int64_t ky = 0; ky < kh; ++ky) {
            const int64_t ih =
                oh * params.stride_h - params.pad_h + ky * params.dilation_h;
            if (ih < 0 || ih >= in_h) {
              continue;
            }
            for (int64_t kx = 0; kx < kw; ++kx) {
              const int64_t iw =
                  ow * params.stride_w - params.pad_w + kx * params.dilation_w;
              if (iw >= 0 && iw < in_w) {
                acc += static_cast<double>(w_filter[ky * kw + kx]) *
                       static_cast<double>(im_channel[ih * in_w + iw]);
              }
            }
          }
          out_channel[oh * out_w + ow] = static_cast<float>(acc);
        }
      }
    }
    return RestoreDtype(out_f32, orig_dtype);
  }

  const int64_t k_dim = c_in_per_group * kh * kw;
  const bool is_1x1_unit =
      (kh == 1 && kw == 1 && params.stride_h == 1 && params.stride_w == 1 &&
       params.pad_h == 0 && params.pad_w == 0 &&
       backend != ConvBackend::kIm2ColGemm);

  std::vector<float> col_buf;
  if (!is_1x1_unit) {
    col_buf.resize(static_cast<size_t>(groups * k_dim * out_hw));
  }

  for (int64_t n = 0; n < n_batch; ++n) {
    const float *im_n = in_ptr + n * c_in * in_hw;
    const float *col_n = im_n;
    if (!is_1x1_unit) {
      Im2ColSingleSample(im_n, c_in, in_h, in_w, kh, kw, params.stride_h,
                         params.stride_w, params.pad_h, params.pad_w,
                         params.dilation_h, params.dilation_w, out_h, out_w,
                         col_buf.data());
      col_n = col_buf.data();
    }
    float *out_n = out_ptr + n * c_out * out_hw;
    for (int64_t g = 0; g < groups; ++g) {
      ConstRowMajorMatrixMap w_mat(w_ptr + g * c_out_per_group * k_dim,
                                   c_out_per_group, k_dim);
      ConstRowMajorMatrixMap col_mat(col_n + g * k_dim * out_hw, k_dim, out_hw);
      RowMajorMatrixMap out_mat(out_n + g * c_out_per_group * out_hw,
                                c_out_per_group, out_hw);
      out_mat.noalias() = w_mat * col_mat;
      if (b_ptr) {
        Eigen::Map<const Eigen::VectorXf> b_vec(b_ptr + g * c_out_per_group,
                                                c_out_per_group);
        out_mat.colwise() += b_vec;
      }
    }
  }

  return RestoreDtype(out_f32, orig_dtype);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
Conv2dBackward(const std::shared_ptr<Tensor> &input,
               const std::shared_ptr<Tensor> &weight,
               const std::shared_ptr<Tensor> &grad_output,
               const std::vector<int64_t> &input_dims,
               const std::vector<int64_t> &weight_dims, Conv2dParams params,
               bool need_input_grad, bool need_weight_grad,
               bool need_bias_grad) {
  CHECK_EQ(input_dims.size(), 4);
  CHECK_EQ(weight_dims.size(), 4);
  CHECK_EQ(grad_output->Dims().size(), 4);

  const int64_t n_batch = input_dims[0];
  const int64_t c_in = input_dims[1];
  const int64_t in_h = input_dims[2];
  const int64_t in_w = input_dims[3];

  const int64_t c_out = weight_dims[0];
  const int64_t c_in_per_group = weight_dims[1];
  const int64_t kh = weight_dims[2];
  const int64_t kw = weight_dims[3];
  const int64_t groups = params.groups;

  const int64_t out_h = grad_output->Dims()[2];
  const int64_t out_w = grad_output->Dims()[3];
  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;
  const int64_t c_out_per_group = c_out / groups;
  const int64_t k_dim = c_in_per_group * kh * kw;

  const DataType orig_dtype = grad_output->Dtype();
  const Device dev = grad_output->GetDevice();

  auto go_f32 = EnsureFP32(grad_output);
  auto in_f32 = need_weight_grad ? EnsureFP32(input) : nullptr;
  auto w_f32 = need_input_grad ? EnsureFP32(weight) : nullptr;

  const float *go_ptr = static_cast<const float *>(go_f32->DataPtr());

  std::shared_ptr<Tensor> grad_bias_f32 = nullptr;
  if (need_bias_grad) {
    grad_bias_f32 = std::make_shared<Tensor>(std::vector<int64_t>{c_out},
                                             DataType::kFLOAT32, dev);
    float *gb_ptr = static_cast<float *>(grad_bias_f32->DataPtr());
#pragma omp parallel for
    for (int64_t co = 0; co < c_out; ++co) {
      double sum = 0.0;
      for (int64_t n = 0; n < n_batch; ++n) {
        const float *plane = go_ptr + (n * c_out + co) * out_hw;
        for (int64_t i = 0; i < out_hw; ++i) {
          sum += static_cast<double>(plane[i]);
        }
      }
      gb_ptr[co] = static_cast<float>(sum);
    }
  }

  std::shared_ptr<Tensor> grad_input_f32 =
      need_input_grad
          ? std::make_shared<Tensor>(input_dims, DataType::kFLOAT32, dev)
          : nullptr;
  std::shared_ptr<Tensor> grad_weight_f32 =
      need_weight_grad
          ? std::make_shared<Tensor>(weight_dims, DataType::kFLOAT32, dev)
          : nullptr;
  if (grad_weight_f32) {
    grad_weight_f32->Fill(0.0f);
  }

  const ConvBackend backend = GetConvBackend();
  if (groups == c_in && backend != ConvBackend::kIm2ColGemm) {
    const int64_t c_mul = c_out / c_in;
    if (need_input_grad) {
      CHECK_NE(w_f32, nullptr);
      const float *w_ptr = static_cast<const float *>(w_f32->DataPtr());
      float *gi_ptr = static_cast<float *>(grad_input_f32->DataPtr());
      const int64_t total_in_planes = n_batch * c_in;
#pragma omp parallel for
      for (int64_t plane = 0; plane < total_in_planes; ++plane) {
        const int64_t n = plane / c_in;
        const int64_t ci = plane % c_in;
        float *gi_channel = gi_ptr + plane * in_hw;

        for (int64_t ih = 0; ih < in_h; ++ih) {
          for (int64_t iw = 0; iw < in_w; ++iw) {
            double sum = 0.0;
            for (int64_t m = 0; m < c_mul; ++m) {
              const int64_t co = ci * c_mul + m;
              const float *go_channel = go_ptr + (n * c_out + co) * out_hw;
              const float *w_filter = w_ptr + co * kh * kw;
              for (int64_t ky = 0; ky < kh; ++ky) {
                const int64_t h_pad =
                    ih + params.pad_h - ky * params.dilation_h;
                if (h_pad < 0 || h_pad % params.stride_h != 0) {
                  continue;
                }
                const int64_t oh = h_pad / params.stride_h;
                if (oh >= out_h) {
                  continue;
                }
                for (int64_t kx = 0; kx < kw; ++kx) {
                  const int64_t w_pad =
                      iw + params.pad_w - kx * params.dilation_w;
                  if (w_pad < 0 || w_pad % params.stride_w != 0) {
                    continue;
                  }
                  const int64_t ow = w_pad / params.stride_w;
                  if (ow >= out_w) {
                    continue;
                  }
                  sum += static_cast<double>(w_filter[ky * kw + kx]) *
                         static_cast<double>(go_channel[oh * out_w + ow]);
                }
              }
            }
            gi_channel[ih * in_w + iw] = static_cast<float>(sum);
          }
        }
      }
    }

    if (need_weight_grad) {
      CHECK_NE(in_f32, nullptr);
      const float *in_ptr = static_cast<const float *>(in_f32->DataPtr());
      float *gw_ptr = static_cast<float *>(grad_weight_f32->DataPtr());
#pragma omp parallel for
      for (int64_t co = 0; co < c_out; ++co) {
        const int64_t ci = co / c_mul;
        float *gw_filter = gw_ptr + co * kh * kw;
        for (int64_t ky = 0; ky < kh; ++ky) {
          for (int64_t kx = 0; kx < kw; ++kx) {
            double sum = 0.0;
            for (int64_t n = 0; n < n_batch; ++n) {
              const float *im_channel = in_ptr + (n * c_in + ci) * in_hw;
              const float *go_channel = go_ptr + (n * c_out + co) * out_hw;
              for (int64_t oh = 0; oh < out_h; ++oh) {
                const int64_t ih = oh * params.stride_h - params.pad_h +
                                   ky * params.dilation_h;
                if (ih < 0 || ih >= in_h) {
                  continue;
                }
                for (int64_t ow = 0; ow < out_w; ++ow) {
                  const int64_t iw = ow * params.stride_w - params.pad_w +
                                     kx * params.dilation_w;
                  if (iw >= 0 && iw < in_w) {
                    sum += static_cast<double>(go_channel[oh * out_w + ow]) *
                           static_cast<double>(im_channel[ih * in_w + iw]);
                  }
                }
              }
            }
            gw_filter[ky * kw + kx] = static_cast<float>(sum);
          }
        }
      }
    }

    return {
        RestoreDtype(grad_input_f32, input ? input->Dtype() : orig_dtype),
        RestoreDtype(grad_weight_f32, weight ? weight->Dtype() : orig_dtype),
        RestoreDtype(grad_bias_f32, orig_dtype)};
  }

  const bool is_1x1_unit =
      (kh == 1 && kw == 1 && params.stride_h == 1 && params.stride_w == 1 &&
       params.pad_h == 0 && params.pad_w == 0 &&
       backend != ConvBackend::kIm2ColGemm);

  std::vector<float> col_buf;
  if (!is_1x1_unit && (need_input_grad || need_weight_grad)) {
    col_buf.resize(static_cast<size_t>(groups * k_dim * out_hw));
  }

  if (need_weight_grad) {
    CHECK_NE(in_f32, nullptr);
    const float *in_ptr = static_cast<const float *>(in_f32->DataPtr());
    float *gw_ptr = static_cast<float *>(grad_weight_f32->DataPtr());

    for (int64_t n = 0; n < n_batch; ++n) {
      const float *im_n = in_ptr + n * c_in * in_hw;
      const float *col_n = im_n;
      if (!is_1x1_unit) {
        Im2ColSingleSample(im_n, c_in, in_h, in_w, kh, kw, params.stride_h,
                           params.stride_w, params.pad_h, params.pad_w,
                           params.dilation_h, params.dilation_w, out_h, out_w,
                           col_buf.data());
        col_n = col_buf.data();
      }
      const float *go_n = go_ptr + n * c_out * out_hw;
      for (int64_t g = 0; g < groups; ++g) {
        ConstRowMajorMatrixMap go_mat(go_n + g * c_out_per_group * out_hw,
                                      c_out_per_group, out_hw);
        ConstRowMajorMatrixMap col_mat(col_n + g * k_dim * out_hw, k_dim,
                                       out_hw);
        RowMajorMatrixMap gw_mat(gw_ptr + g * c_out_per_group * k_dim,
                                 c_out_per_group, k_dim);
        gw_mat.noalias() += go_mat * col_mat.transpose();
      }
    }
  }

  if (need_input_grad) {
    CHECK_NE(w_f32, nullptr);
    const float *w_ptr = static_cast<const float *>(w_f32->DataPtr());
    float *gi_ptr = static_cast<float *>(grad_input_f32->DataPtr());

    for (int64_t n = 0; n < n_batch; ++n) {
      const float *go_n = go_ptr + n * c_out * out_hw;
      float *gi_n = gi_ptr + n * c_in * in_hw;
      float *dcol_n = is_1x1_unit ? gi_n : col_buf.data();

      for (int64_t g = 0; g < groups; ++g) {
        ConstRowMajorMatrixMap w_mat(w_ptr + g * c_out_per_group * k_dim,
                                     c_out_per_group, k_dim);
        ConstRowMajorMatrixMap go_mat(go_n + g * c_out_per_group * out_hw,
                                      c_out_per_group, out_hw);
        RowMajorMatrixMap dcol_mat(dcol_n + g * k_dim * out_hw, k_dim, out_hw);
        dcol_mat.noalias() = w_mat.transpose() * go_mat;
      }

      if (!is_1x1_unit) {
        Col2ImSingleSample(dcol_n, c_in, in_h, in_w, kh, kw, params.stride_h,
                           params.stride_w, params.pad_h, params.pad_w,
                           params.dilation_h, params.dilation_w, out_h, out_w,
                           gi_n);
      }
    }
  }

  return {RestoreDtype(grad_input_f32, input ? input->Dtype() : orig_dtype),
          RestoreDtype(grad_weight_f32, weight ? weight->Dtype() : orig_dtype),
          RestoreDtype(grad_bias_f32, orig_dtype)};
}

namespace {

std::shared_ptr<Tensor> Conv2dForwardDispatch(std::shared_ptr<Tensor> input,
                                              std::shared_ptr<Tensor> weight,
                                              std::shared_ptr<Tensor> bias,
                                              Conv2dParams params) {
  return Conv2dForward(input, weight, bias, params);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
Conv2dBackwardDispatch(std::shared_ptr<Tensor> input,
                       std::shared_ptr<Tensor> weight,
                       std::shared_ptr<Tensor> grad_output,
                       std::vector<int64_t> input_dims,
                       std::vector<int64_t> weight_dims, Conv2dParams params,
                       bool need_input_grad, bool need_weight_grad,
                       bool need_bias_grad) {
  return Conv2dBackward(input, weight, grad_output, input_dims, weight_dims,
                        params, need_input_grad, need_weight_grad,
                        need_bias_grad);
}

}  // namespace

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_CONV_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name##Dispatch)

REGISTER_CPU_CONV_KERNEL(Conv2dForward)
REGISTER_CPU_CONV_KERNEL(Conv2dBackward)

#undef REGISTER_CPU_CONV_KERNEL
