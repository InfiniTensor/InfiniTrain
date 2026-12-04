#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ostream>
#include <vector>

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/vision_utils.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

namespace {

using RowMatrixMap = Eigen::Map<
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
using ConstRowMatrixMap =
    Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic,
                                   Eigen::RowMajor>>;

void Im2ColCpu(const float *data_im, int64_t channels, int64_t in_h,
               int64_t in_w, int64_t kernel_h, int64_t kernel_w,
               int64_t stride_h, int64_t stride_w, int64_t padding_h,
               int64_t padding_w, int64_t out_h, int64_t out_w,
               float *data_col) {
  const int64_t out_hw = out_h * out_w;
  const int64_t in_hw = in_h * in_w;
  for (int64_t c = 0; c < channels; ++c) {
    const float *im_c = data_im + c * in_hw;
    for (int64_t kh = 0; kh < kernel_h; ++kh) {
      for (int64_t kw = 0; kw < kernel_w; ++kw) {
        const int64_t col_row = (c * kernel_h + kh) * kernel_w + kw;
        float *col_ptr = data_col + col_row * out_hw;
        for (int64_t oh = 0; oh < out_h; ++oh) {
          const int64_t ih = oh * stride_h - padding_h + kh;
          if (ih < 0 || ih >= in_h) {
            std::fill(col_ptr + oh * out_w, col_ptr + (oh + 1) * out_w, 0.0f);
            continue;
          }
          const float *im_row = im_c + ih * in_w;
          float *out_row = col_ptr + oh * out_w;
          for (int64_t ow = 0; ow < out_w; ++ow) {
            const int64_t iw = ow * stride_w - padding_w + kw;
            out_row[ow] = (iw >= 0 && iw < in_w) ? im_row[iw] : 0.0f;
          }
        }
      }
    }
  }
}

void Col2ImCpu(const float *data_col, int64_t channels, int64_t in_h,
               int64_t in_w, int64_t kernel_h, int64_t kernel_w,
               int64_t stride_h, int64_t stride_w, int64_t padding_h,
               int64_t padding_w, int64_t out_h, int64_t out_w,
               float *data_im) {
  const int64_t out_hw = out_h * out_w;
  const int64_t in_hw = in_h * in_w;
  std::fill(data_im, data_im + channels * in_hw, 0.0f);

  for (int64_t c = 0; c < channels; ++c) {
    float *im_c = data_im + c * in_hw;
    for (int64_t kh = 0; kh < kernel_h; ++kh) {
      for (int64_t kw = 0; kw < kernel_w; ++kw) {
        const int64_t col_row = (c * kernel_h + kh) * kernel_w + kw;
        const float *col_ptr = data_col + col_row * out_hw;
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

  // Path B: dedicated direct depthwise kernel (groups == in_c == out_c).
  if (groups == in_c && out_c == in_c) {
#pragma omp parallel for collapse(2)
    for (int64_t ni = 0; ni < n; ++ni) {
      for (int64_t c = 0; c < out_c; ++c) {
        const float *x_nc = x_ptr + (ni * in_c + c) * in_hw;
        const float *w_c = w_ptr + c * kh * kw;
        float *y_nc = y_ptr + (ni * out_c + c) * out_hw;
        const float b_val = b_ptr != nullptr ? b_ptr[c] : 0.0f;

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

  // Path A: 1x1 pointwise zero-copy GEMM fast path.
  const bool is_1x1_direct =
      (kh == 1 && kw == 1 && stride_h == 1 && stride_w == 1 && padding_h == 0 &&
       padding_w == 0);
  const int64_t k_per_g = in_c_per_g * kh * kw;

#pragma omp parallel
  {
    std::vector<float> col_buf;
    if (!is_1x1_direct) {
      col_buf.resize(static_cast<size_t>(k_per_g * out_hw));
    }
#pragma omp for schedule(static)
    for (int64_t ni = 0; ni < n; ++ni) {
      for (int64_t g = 0; g < groups; ++g) {
        const float *x_ng = x_ptr + (ni * in_c + g * in_c_per_g) * in_hw;
        const float *w_g = w_ptr + g * out_c_per_g * k_per_g;
        float *y_ng = y_ptr + (ni * out_c + g * out_c_per_g) * out_hw;

        const float *col_ptr = x_ng;
        if (!is_1x1_direct) {
          Im2ColCpu(x_ng, in_c_per_g, in_h, in_w, kh, kw, stride_h, stride_w,
                    padding_h, padding_w, out_h, out_w, col_buf.data());
          col_ptr = col_buf.data();
        }

        ConstRowMatrixMap w_mat(w_g, out_c_per_g, k_per_g);
        ConstRowMatrixMap col_mat(col_ptr, k_per_g, out_hw);
        RowMatrixMap y_mat(y_ng, out_c_per_g, out_hw);
        y_mat.noalias() = w_mat * col_mat;

        if (b_ptr != nullptr) {
          const float *b_g = b_ptr + g * out_c_per_g;
          for (int64_t oc = 0; oc < out_c_per_g; ++oc) {
            const float bias_val = b_g[oc];
            float *y_row = y_ng + oc * out_hw;
            for (int64_t s = 0; s < out_hw; ++s) {
              y_row[s] += bias_val;
            }
          }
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

  // Path B: direct depthwise backward input.
  if (groups == in_c && out_c == in_c) {
#pragma omp parallel for collapse(2)
    for (int64_t ni = 0; ni < n; ++ni) {
      for (int64_t c = 0; c < in_c; ++c) {
        const float *dy_nc = dy_ptr + (ni * out_c + c) * out_hw;
        const float *w_c = w_ptr + c * kh * kw;
        float *dx_nc = dx_ptr + (ni * in_c + c) * in_hw;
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

#pragma omp parallel
  {
    std::vector<float> col_buf;
    if (!is_1x1_direct) {
      col_buf.resize(static_cast<size_t>(k_per_g * out_hw));
    }
#pragma omp for schedule(static)
    for (int64_t ni = 0; ni < n; ++ni) {
      for (int64_t g = 0; g < groups; ++g) {
        const float *w_g = w_ptr + g * out_c_per_g * k_per_g;
        const float *dy_ng = dy_ptr + (ni * out_c + g * out_c_per_g) * out_hw;
        float *dx_ng = dx_ptr + (ni * in_c + g * in_c_per_g) * in_hw;

        ConstRowMatrixMap w_mat(w_g, out_c_per_g, k_per_g);
        ConstRowMatrixMap dy_mat(dy_ng, out_c_per_g, out_hw);

        if (is_1x1_direct) {
          RowMatrixMap dx_mat(dx_ng, in_c_per_g, out_hw);
          dx_mat.noalias() = w_mat.transpose() * dy_mat;
        } else {
          RowMatrixMap col_mat(col_buf.data(), k_per_g, out_hw);
          col_mat.noalias() = w_mat.transpose() * dy_mat;
          Col2ImCpu(col_buf.data(), in_c_per_g, in_h, in_w, kh, kw, stride_h,
                    stride_w, padding_h, padding_w, out_h, out_w, dx_ng);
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

  // Path B: direct depthwise backward weight (parallel across channels).
  if (groups == in_c && out_c == in_c) {
#pragma omp parallel for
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
  std::vector<float> col_buf;
  if (!is_1x1_direct) {
    col_buf.resize(static_cast<size_t>(k_per_g * out_hw));
  }

  for (int64_t ni = 0; ni < n; ++ni) {
    for (int64_t g = 0; g < groups; ++g) {
      const float *x_ng = x_ptr + (ni * in_c + g * in_c_per_g) * in_hw;
      const float *dy_ng = dy_ptr + (ni * out_c + g * out_c_per_g) * out_hw;
      float *dw_g = dw_ptr + g * out_c_per_g * k_per_g;

      const float *col_ptr = x_ng;
      if (!is_1x1_direct) {
        Im2ColCpu(x_ng, in_c_per_g, in_h, in_w, kh, kw, stride_h, stride_w,
                  padding_h, padding_w, out_h, out_w, col_buf.data());
        col_ptr = col_buf.data();
      }

      ConstRowMatrixMap dy_mat(dy_ng, out_c_per_g, out_hw);
      ConstRowMatrixMap col_mat(col_ptr, k_per_g, out_hw);
      RowMatrixMap dw_mat(dw_g, out_c_per_g, k_per_g);
      dw_mat.noalias() += dy_mat * col_mat.transpose();
    }
  }

  return grad_weight;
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

#pragma omp parallel for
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
REGISTER_CPU_CONV2D_KERNEL(Conv2dBackwardBias)

#undef REGISTER_CPU_CONV2D_KERNEL
