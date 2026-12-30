#include <stdint.h>

#include <cstring>
#include <memory>
#include <vector>

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/layout_utils.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

namespace {
using RowMajorMat =
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

void Im2ColCpu(const float *data_im, int64_t channels, int64_t height,
               int64_t width, int64_t kernel_h, int64_t kernel_w,
               int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w,
               int64_t out_h, int64_t out_w, float *data_col) {
  const int64_t out_hw = out_h * out_w;
  const int64_t in_hw = height * width;
  for (int64_t c = 0; c < channels; ++c) {
    const float *im_c = data_im + c * in_hw;
    for (int64_t kh = 0; kh < kernel_h; ++kh) {
      for (int64_t kw = 0; kw < kernel_w; ++kw) {
        const int64_t col_row = (c * kernel_h + kh) * kernel_w + kw;
        float *col_ptr = data_col + col_row * out_hw;
        for (int64_t oh = 0; oh < out_h; ++oh) {
          const int64_t ih = oh * stride_h - pad_h + kh;
          if (ih < 0 || ih >= height) {
            std::memset(col_ptr + oh * out_w, 0,
                        static_cast<size_t>(out_w) * sizeof(float));
            continue;
          }
          const float *im_row = im_c + ih * width;
          float *out_row = col_ptr + oh * out_w;
          for (int64_t ow = 0; ow < out_w; ++ow) {
            const int64_t iw = ow * stride_w - pad_w + kw;
            out_row[ow] = (iw >= 0 && iw < width) ? im_row[iw] : 0.0f;
          }
        }
      }
    }
  }
}

void Col2ImCpu(const float *data_col, int64_t channels, int64_t height,
               int64_t width, int64_t kernel_h, int64_t kernel_w,
               int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w,
               int64_t out_h, int64_t out_w, float *data_im) {
  const int64_t out_hw = out_h * out_w;
  const int64_t in_hw = height * width;
  for (int64_t c = 0; c < channels; ++c) {
    float *im_c = data_im + c * in_hw;
    for (int64_t kh = 0; kh < kernel_h; ++kh) {
      for (int64_t kw = 0; kw < kernel_w; ++kw) {
        const int64_t col_row = (c * kernel_h + kh) * kernel_w + kw;
        const float *col_ptr = data_col + col_row * out_hw;
        for (int64_t oh = 0; oh < out_h; ++oh) {
          const int64_t ih = oh * stride_h - pad_h + kh;
          if (ih < 0 || ih >= height) {
            continue;
          }
          float *im_row = im_c + ih * width;
          const float *in_row = col_ptr + oh * out_w;
          for (int64_t ow = 0; ow < out_w; ++ow) {
            const int64_t iw = ow * stride_w - pad_w + kw;
            if (iw >= 0 && iw < width) {
              im_row[iw] += in_row[ow];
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
                                      int64_t pad_h, int64_t pad_w,
                                      int64_t groups) {
  CHECK_EQ(static_cast<int>(input->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  const auto in_shape = nn::ValidateNCHW(input, "CPU Conv2dForward");
  const auto &w_dims = weight->Dims();
  const int64_t n = in_shape.n;
  const int64_t c_in = in_shape.c;
  const int64_t h_in = in_shape.h;
  const int64_t w_in = in_shape.w;
  const int64_t c_out = w_dims[0];
  const int64_t c_in_g = w_dims[1];
  const int64_t k_h = w_dims[2];
  const int64_t k_w = w_dims[3];
  const int64_t c_out_g = c_out / groups;

  const int64_t h_out = nn::ComputeConv2dOutputSize(h_in, k_h, stride_h, pad_h);
  const int64_t w_out = nn::ComputeConv2dOutputSize(w_in, k_w, stride_w, pad_w);
  const int64_t out_hw = h_out * w_out;
  const int64_t in_hw = h_in * w_in;
  const int64_t k_dim = c_in_g * k_h * k_w;

  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{n, c_out, h_out, w_out}, DataType::kFLOAT32);

  const float *x_ptr = static_cast<const float *>(input->DataPtr());
  const float *w_ptr = static_cast<const float *>(weight->DataPtr());
  const float *b_ptr =
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  float *y_ptr = static_cast<float *>(output->DataPtr());

  // Fast direct path for depthwise convolution (groups == c_in == c_out).
  if (groups == c_in && c_out == c_in) {
    const int64_t nc = n * c_in;
#pragma omp parallel for
    for (int64_t plane = 0; plane < nc; ++plane) {
      const int64_t ch = plane % c_in;
      const float *x_p = x_ptr + plane * in_hw;
      const float *w_p = w_ptr + ch * k_h * k_w;
      float *y_p = y_ptr + plane * out_hw;
      const float b_val = b_ptr != nullptr ? b_ptr[ch] : 0.0f;
      for (int64_t oh = 0; oh < h_out; ++oh) {
        for (int64_t ow = 0; ow < w_out; ++ow) {
          float acc = b_val;
          for (int64_t kh = 0; kh < k_h; ++kh) {
            const int64_t ih = oh * stride_h - pad_h + kh;
            if (ih < 0 || ih >= h_in) {
              continue;
            }
            for (int64_t kw = 0; kw < k_w; ++kw) {
              const int64_t iw = ow * stride_w - pad_w + kw;
              if (iw >= 0 && iw < w_in) {
                acc += x_p[ih * w_in + iw] * w_p[kh * k_w + kw];
              }
            }
          }
          y_p[oh * w_out + ow] = acc;
        }
      }
    }
    return output;
  }

  const bool is_1x1_direct = (k_h == 1 && k_w == 1 && stride_h == 1 &&
                              stride_w == 1 && pad_h == 0 && pad_w == 0);

#pragma omp parallel for
  for (int64_t ni = 0; ni < n; ++ni) {
    std::vector<float> col_buf;
    if (!is_1x1_direct) {
      col_buf.resize(static_cast<size_t>(k_dim * out_hw));
    }
    for (int64_t g = 0; g < groups; ++g) {
      const float *x_ng = x_ptr + (ni * c_in + g * c_in_g) * in_hw;
      const float *w_g = w_ptr + g * c_out_g * k_dim;
      float *y_ng = y_ptr + (ni * c_out + g * c_out_g) * out_hw;

      Eigen::Map<const RowMajorMat> w_mat(w_g, c_out_g, k_dim);
      Eigen::Map<RowMajorMat> y_mat(y_ng, c_out_g, out_hw);

      if (is_1x1_direct) {
        Eigen::Map<const RowMajorMat> x_mat(x_ng, c_in_g, in_hw);
        y_mat.noalias() = w_mat * x_mat;
      } else {
        Im2ColCpu(x_ng, c_in_g, h_in, w_in, k_h, k_w, stride_h, stride_w, pad_h,
                  pad_w, h_out, w_out, col_buf.data());
        Eigen::Map<const RowMajorMat> col_mat(col_buf.data(), k_dim, out_hw);
        y_mat.noalias() = w_mat * col_mat;
      }

      if (b_ptr != nullptr) {
        Eigen::Map<const Eigen::VectorXf> b_vec(b_ptr + g * c_out_g, c_out_g);
        y_mat.colwise() += b_vec;
      }
    }
  }
  return output;
}

std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &weight,
    const std::vector<int64_t> &input_dims, int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w, int64_t groups) {
  CHECK_EQ(static_cast<int>(grad_output->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  const int64_t n = input_dims[0];
  const int64_t c_in = input_dims[1];
  const int64_t h_in = input_dims[2];
  const int64_t w_in = input_dims[3];
  const auto &w_dims = weight->Dims();
  const int64_t c_out = w_dims[0];
  const int64_t c_in_g = w_dims[1];
  const int64_t k_h = w_dims[2];
  const int64_t k_w = w_dims[3];
  const int64_t c_out_g = c_out / groups;
  const int64_t h_out = grad_output->Dims()[2];
  const int64_t w_out = grad_output->Dims()[3];
  const int64_t out_hw = h_out * w_out;
  const int64_t in_hw = h_in * w_in;
  const int64_t k_dim = c_in_g * k_h * k_w;

  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  std::memset(grad_input->DataPtr(), 0, grad_input->SizeInBytes());

  const float *dy_ptr = static_cast<const float *>(grad_output->DataPtr());
  const float *w_ptr = static_cast<const float *>(weight->DataPtr());
  float *dx_ptr = static_cast<float *>(grad_input->DataPtr());

  if (groups == c_in && c_out == c_in) {
    const int64_t nc = n * c_in;
#pragma omp parallel for
    for (int64_t plane = 0; plane < nc; ++plane) {
      const int64_t ch = plane % c_in;
      const float *dy_p = dy_ptr + plane * out_hw;
      const float *w_p = w_ptr + ch * k_h * k_w;
      float *dx_p = dx_ptr + plane * in_hw;
      for (int64_t oh = 0; oh < h_out; ++oh) {
        for (int64_t ow = 0; ow < w_out; ++ow) {
          const float dy_val = dy_p[oh * w_out + ow];
          for (int64_t kh = 0; kh < k_h; ++kh) {
            const int64_t ih = oh * stride_h - pad_h + kh;
            if (ih < 0 || ih >= h_in) {
              continue;
            }
            for (int64_t kw = 0; kw < k_w; ++kw) {
              const int64_t iw = ow * stride_w - pad_w + kw;
              if (iw >= 0 && iw < w_in) {
                dx_p[ih * w_in + iw] += dy_val * w_p[kh * k_w + kw];
              }
            }
          }
        }
      }
    }
    return grad_input;
  }

  const bool is_1x1_direct = (k_h == 1 && k_w == 1 && stride_h == 1 &&
                              stride_w == 1 && pad_h == 0 && pad_w == 0);

#pragma omp parallel for
  for (int64_t ni = 0; ni < n; ++ni) {
    std::vector<float> col_buf;
    if (!is_1x1_direct) {
      col_buf.resize(static_cast<size_t>(k_dim * out_hw));
    }
    for (int64_t g = 0; g < groups; ++g) {
      const float *dy_ng = dy_ptr + (ni * c_out + g * c_out_g) * out_hw;
      const float *w_g = w_ptr + g * c_out_g * k_dim;
      float *dx_ng = dx_ptr + (ni * c_in + g * c_in_g) * in_hw;

      Eigen::Map<const RowMajorMat> w_mat(w_g, c_out_g, k_dim);
      Eigen::Map<const RowMajorMat> dy_mat(dy_ng, c_out_g, out_hw);

      if (is_1x1_direct) {
        Eigen::Map<RowMajorMat> dx_mat(dx_ng, c_in_g, in_hw);
        dx_mat.noalias() = w_mat.transpose() * dy_mat;
      } else {
        Eigen::Map<RowMajorMat> col_mat(col_buf.data(), k_dim, out_hw);
        col_mat.noalias() = w_mat.transpose() * dy_mat;
        Col2ImCpu(col_buf.data(), c_in_g, h_in, w_in, k_h, k_w, stride_h,
                  stride_w, pad_h, pad_w, h_out, w_out, dx_ng);
      }
    }
  }
  return grad_input;
}

std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input,
    const std::vector<int64_t> &weight_dims, int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w, int64_t groups) {
  CHECK_EQ(static_cast<int>(input->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  const auto in_shape = nn::ValidateNCHW(input, "CPU Conv2dBackwardWeight");
  const int64_t n = in_shape.n;
  const int64_t c_in = in_shape.c;
  const int64_t h_in = in_shape.h;
  const int64_t w_in = in_shape.w;
  const int64_t c_out = weight_dims[0];
  const int64_t c_in_g = weight_dims[1];
  const int64_t k_h = weight_dims[2];
  const int64_t k_w = weight_dims[3];
  const int64_t c_out_g = c_out / groups;
  const int64_t h_out = grad_output->Dims()[2];
  const int64_t w_out = grad_output->Dims()[3];
  const int64_t out_hw = h_out * w_out;
  const int64_t in_hw = h_in * w_in;
  const int64_t k_dim = c_in_g * k_h * k_w;

  auto grad_weight = std::make_shared<Tensor>(weight_dims, DataType::kFLOAT32);
  std::memset(grad_weight->DataPtr(), 0, grad_weight->SizeInBytes());

  const float *x_ptr = static_cast<const float *>(input->DataPtr());
  const float *dy_ptr = static_cast<const float *>(grad_output->DataPtr());
  float *dw_ptr = static_cast<float *>(grad_weight->DataPtr());

  if (groups == c_in && c_out == c_in) {
#pragma omp parallel for
    for (int64_t ch = 0; ch < c_in; ++ch) {
      float *dw_c = dw_ptr + ch * k_h * k_w;
      for (int64_t kh = 0; kh < k_h; ++kh) {
        for (int64_t kw = 0; kw < k_w; ++kw) {
          double acc = 0.0;
          for (int64_t ni = 0; ni < n; ++ni) {
            const float *x_p = x_ptr + (ni * c_in + ch) * in_hw;
            const float *dy_p = dy_ptr + (ni * c_in + ch) * out_hw;
            for (int64_t oh = 0; oh < h_out; ++oh) {
              const int64_t ih = oh * stride_h - pad_h + kh;
              if (ih < 0 || ih >= h_in) {
                continue;
              }
              for (int64_t ow = 0; ow < w_out; ++ow) {
                const int64_t iw = ow * stride_w - pad_w + kw;
                if (iw >= 0 && iw < w_in) {
                  acc += static_cast<double>(dy_p[oh * w_out + ow]) *
                         static_cast<double>(x_p[ih * w_in + iw]);
                }
              }
            }
          }
          dw_c[kh * k_w + kw] = static_cast<float>(acc);
        }
      }
    }
    return grad_weight;
  }

  const bool is_1x1_direct = (k_h == 1 && k_w == 1 && stride_h == 1 &&
                              stride_w == 1 && pad_h == 0 && pad_w == 0);

  std::vector<float> col_buf;
  if (!is_1x1_direct) {
    col_buf.resize(static_cast<size_t>(k_dim * out_hw));
  }
  for (int64_t ni = 0; ni < n; ++ni) {
    for (int64_t g = 0; g < groups; ++g) {
      const float *x_ng = x_ptr + (ni * c_in + g * c_in_g) * in_hw;
      const float *dy_ng = dy_ptr + (ni * c_out + g * c_out_g) * out_hw;
      float *dw_g = dw_ptr + g * c_out_g * k_dim;

      Eigen::Map<const RowMajorMat> dy_mat(dy_ng, c_out_g, out_hw);
      Eigen::Map<RowMajorMat> dw_mat(dw_g, c_out_g, k_dim);

      if (is_1x1_direct) {
        Eigen::Map<const RowMajorMat> x_mat(x_ng, c_in_g, in_hw);
        dw_mat.noalias() += dy_mat * x_mat.transpose();
      } else {
        Im2ColCpu(x_ng, c_in_g, h_in, w_in, k_h, k_w, stride_h, stride_w, pad_h,
                  pad_w, h_out, w_out, col_buf.data());
        Eigen::Map<const RowMajorMat> col_mat(col_buf.data(), k_dim, out_hw);
        dw_mat.noalias() += dy_mat * col_mat.transpose();
      }
    }
  }
  return grad_weight;
}

std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output) {
  CHECK_EQ(static_cast<int>(grad_output->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  const auto shape = nn::ValidateNCHW(grad_output, "CPU Conv2dBackwardBias");
  const int64_t hw = shape.h * shape.w;
  auto grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{shape.c},
                                            DataType::kFLOAT32);

  const float *dy = static_cast<const float *>(grad_output->DataPtr());
  float *db = static_cast<float *>(grad_bias->DataPtr());

#pragma omp parallel for
  for (int64_t ch = 0; ch < shape.c; ++ch) {
    double sum = 0.0;
    for (int64_t ni = 0; ni < shape.n; ++ni) {
      const float *dy_nc = dy + (ni * shape.c + ch) * hw;
      for (int64_t s = 0; s < hw; ++s) {
        sum += static_cast<double>(dy_nc[s]);
      }
    }
    db[ch] = static_cast<float>(sum);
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
