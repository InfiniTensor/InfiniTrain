#include <cstdint>
#include <cstring>
#include <memory>
#include <ostream>
#include <vector>

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
namespace {
int64_t ComputeConvOutputDim(int64_t in_size, int64_t kernel_size,
                             int64_t stride, int64_t padding,
                             int64_t dilation) {
  const int64_t out_size =
      (in_size + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
  CHECK_GT(out_size, 0) << "Conv2d output spatial dimension must be positive";
  return out_size;
}

template <typename T>
void Im2ColCpu(const T *data_im, int64_t C_in, int64_t H_in, int64_t W_in,
               int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH,
               int64_t pW, int64_t dH, int64_t dW, int64_t H_out, int64_t W_out,
               float *data_col) {
  const int64_t HW_out = H_out * W_out;
  for (int64_t c = 0; c < C_in; ++c) {
    const T *im_c = data_im + c * H_in * W_in;
    for (int64_t kh = 0; kh < kH; ++kh) {
      for (int64_t kw = 0; kw < kW; ++kw) {
        const int64_t col_row = (c * kH + kh) * kW + kw;
        float *col_ptr = data_col + col_row * HW_out;
        for (int64_t oh = 0; oh < H_out; ++oh) {
          const int64_t ih = oh * sH - pH + kh * dH;
          if (ih < 0 || ih >= H_in) {
            std::memset(col_ptr + oh * W_out, 0,
                        static_cast<size_t>(W_out) * sizeof(float));
            continue;
          }
          for (int64_t ow = 0; ow < W_out; ++ow) {
            const int64_t iw = ow * sW - pW + kw * dW;
            col_ptr[oh * W_out + ow] =
                (iw >= 0 && iw < W_in)
                    ? common::cpu::Cast<float>(im_c[ih * W_in + iw])
                    : 0.0f;
          }
        }
      }
    }
  }
}

void Col2ImCpu(const float *data_col, int64_t C_in, int64_t H_in, int64_t W_in,
               int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH,
               int64_t pW, int64_t dH, int64_t dW, int64_t H_out, int64_t W_out,
               float *data_im) {
  const int64_t HW_out = H_out * W_out;
  std::memset(data_im, 0,
              static_cast<size_t>(C_in * H_in * W_in) * sizeof(float));
  for (int64_t c = 0; c < C_in; ++c) {
    float *im_c = data_im + c * H_in * W_in;
    for (int64_t kh = 0; kh < kH; ++kh) {
      for (int64_t kw = 0; kw < kW; ++kw) {
        const int64_t col_row = (c * kH + kh) * kW + kw;
        const float *col_ptr = data_col + col_row * HW_out;
        for (int64_t oh = 0; oh < H_out; ++oh) {
          const int64_t ih = oh * sH - pH + kh * dH;
          if (ih < 0 || ih >= H_in) {
            continue;
          }
          for (int64_t ow = 0; ow < W_out; ++ow) {
            const int64_t iw = ow * sW - pW + kw * dW;
            if (iw >= 0 && iw < W_in) {
              im_c[ih * W_in + iw] += col_ptr[oh * W_out + ow];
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
                                      int64_t sH, int64_t sW, int64_t pH,
                                      int64_t pW, int64_t dH, int64_t dW,
                                      int64_t groups) {
  const auto &in_dims = input->Dims();
  const auto &w_dims = weight->Dims();
  CHECK_EQ(in_dims.size(), 4);
  CHECK_EQ(w_dims.size(), 4);

  const int64_t N = in_dims[0];
  const int64_t C_in = in_dims[1];
  const int64_t H_in = in_dims[2];
  const int64_t W_in = in_dims[3];
  const int64_t C_out = w_dims[0];
  const int64_t C_in_g = w_dims[1];
  const int64_t kH = w_dims[2];
  const int64_t kW = w_dims[3];

  CHECK_GT(groups, 0);
  CHECK_EQ(C_in % groups, 0);
  CHECK_EQ(C_out % groups, 0);
  CHECK_EQ(C_in_g, C_in / groups);
  const int64_t C_out_g = C_out / groups;

  if (bias) {
    CHECK_EQ(bias->Dims().size(), 1);
    CHECK_EQ(bias->Dims()[0], C_out);
  }

  const int64_t H_out = ComputeConvOutputDim(H_in, kH, sH, pH, dH);
  const int64_t W_out = ComputeConvOutputDim(W_in, kW, sW, pW, dW);
  const int64_t HW_out = H_out * W_out;
  const int64_t K = C_in_g * kH * kW;

  auto output =
      std::make_shared<Tensor>(std::vector<int64_t>{N, C_out, H_out, W_out},
                               input->Dtype(), input->GetDevice());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        const T *in_ptr = static_cast<const T *>(input->DataPtr());
        const T *w_ptr = static_cast<const T *>(weight->DataPtr());
        const T *b_ptr =
            bias ? static_cast<const T *>(bias->DataPtr()) : nullptr;
        T *out_ptr = static_cast<T *>(output->DataPtr());

        if (groups == C_in && C_in == C_out) {
#pragma omp parallel for collapse(2)
          for (int64_t n = 0; n < N; ++n) {
            for (int64_t c = 0; c < C_out; ++c) {
              const T *x_nc = in_ptr + (n * C_in + c) * H_in * W_in;
              const T *w_c = w_ptr + c * kH * kW;
              T *y_nc = out_ptr + (n * C_out + c) * HW_out;
              const float bias_val =
                  b_ptr ? common::cpu::Cast<float>(b_ptr[c]) : 0.0f;
              for (int64_t oh = 0; oh < H_out; ++oh) {
                for (int64_t ow = 0; ow < W_out; ++ow) {
                  float acc = bias_val;
                  for (int64_t kh = 0; kh < kH; ++kh) {
                    const int64_t ih = oh * sH - pH + kh * dH;
                    if (ih < 0 || ih >= H_in) {
                      continue;
                    }
                    for (int64_t kw = 0; kw < kW; ++kw) {
                      const int64_t iw = ow * sW - pW + kw * dW;
                      if (iw >= 0 && iw < W_in) {
                        acc += common::cpu::Cast<float>(x_nc[ih * W_in + iw]) *
                               common::cpu::Cast<float>(w_c[kh * kW + kw]);
                      }
                    }
                  }
                  y_nc[oh * W_out + ow] = common::cpu::Cast<T>(acc);
                }
              }
            }
          }
          return;
        }

        std::vector<float> w_float(C_out * K);
        for (int64_t i = 0; i < C_out * K; ++i) {
          w_float[i] = common::cpu::Cast<float>(w_ptr[i]);
        }

        std::vector<float> col_buf(K * HW_out);
        std::vector<float> out_buf(C_out_g * HW_out);

        for (int64_t n = 0; n < N; ++n) {
          for (int64_t g = 0; g < groups; ++g) {
            const T *x_ng = in_ptr + (n * C_in + g * C_in_g) * H_in * W_in;
            Im2ColCpu(x_ng, C_in_g, H_in, W_in, kH, kW, sH, sW, pH, pW, dH, dW,
                      H_out, W_out, col_buf.data());

            Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic,
                                           Eigen::Dynamic, Eigen::RowMajor>>
                w_mat(w_float.data() + g * C_out_g * K, C_out_g, K);
            Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic,
                                           Eigen::Dynamic, Eigen::RowMajor>>
                col_mat(col_buf.data(), K, HW_out);
            Eigen::Map<Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic,
                                     Eigen::RowMajor>>
                out_mat(out_buf.data(), C_out_g, HW_out);
            out_mat.noalias() = w_mat * col_mat;

            for (int64_t c = 0; c < C_out_g; ++c) {
              const int64_t oc = g * C_out_g + c;
              const float bias_val =
                  b_ptr ? common::cpu::Cast<float>(b_ptr[oc]) : 0.0f;
              T *dst = out_ptr + (n * C_out + oc) * HW_out;
              const float *src = out_buf.data() + c * HW_out;
              for (int64_t hw = 0; hw < HW_out; ++hw) {
                dst[hw] = common::cpu::Cast<T>(src[hw] + bias_val);
              }
            }
          }
        }
      },
      "CPU Conv2dForward");

  return output;
}

std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t sH, int64_t sW, int64_t pH,
    int64_t pW, int64_t dH, int64_t dW, int64_t groups) {
  CHECK_EQ(input_dims.size(), 4);
  const auto &w_dims = weight->Dims();
  const auto &dy_dims = grad_output->Dims();
  const int64_t N = input_dims[0];
  const int64_t C_in = input_dims[1];
  const int64_t H_in = input_dims[2];
  const int64_t W_in = input_dims[3];
  const int64_t C_out = w_dims[0];
  const int64_t C_in_g = w_dims[1];
  const int64_t kH = w_dims[2];
  const int64_t kW = w_dims[3];
  const int64_t H_out = dy_dims[2];
  const int64_t W_out = dy_dims[3];
  const int64_t HW_out = H_out * W_out;
  const int64_t C_out_g = C_out / groups;
  const int64_t K = C_in_g * kH * kW;

  const auto compute_dtype = weight->Dtype();
  auto grad_out_casted =
      grad_output->Dtype() == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype,
                                             grad_output->GetDevice());

  core::cpu::DispatchCpuFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                             DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {compute_dtype, output_dtype},
      [=]<typename TIn, typename TOut>() {
        const TIn *w_ptr = static_cast<const TIn *>(weight->DataPtr());
        const TIn *dy_ptr =
            static_cast<const TIn *>(grad_out_casted->DataPtr());
        TOut *dx_ptr = static_cast<TOut *>(grad_input->DataPtr());

        if (groups == C_in && C_in == C_out) {
#pragma omp parallel for collapse(2)
          for (int64_t n = 0; n < N; ++n) {
            for (int64_t c = 0; c < C_in; ++c) {
              const TIn *dy_nc = dy_ptr + (n * C_out + c) * HW_out;
              const TIn *w_c = w_ptr + c * kH * kW;
              TOut *dx_nc = dx_ptr + (n * C_in + c) * H_in * W_in;
              for (int64_t ih = 0; ih < H_in; ++ih) {
                for (int64_t iw = 0; iw < W_in; ++iw) {
                  float acc = 0.0f;
                  for (int64_t kh = 0; kh < kH; ++kh) {
                    const int64_t h_off = ih + pH - kh * dH;
                    if (h_off >= 0 && (h_off % sH) == 0) {
                      const int64_t oh = h_off / sH;
                      if (oh < H_out) {
                        for (int64_t kw = 0; kw < kW; ++kw) {
                          const int64_t w_off = iw + pW - kw * dW;
                          if (w_off >= 0 && (w_off % sW) == 0) {
                            const int64_t ow = w_off / sW;
                            if (ow < W_out) {
                              acc +=
                                  common::cpu::Cast<float>(
                                      dy_nc[oh * W_out + ow]) *
                                  common::cpu::Cast<float>(w_c[kh * kW + kw]);
                            }
                          }
                        }
                      }
                    }
                  }
                  dx_nc[ih * W_in + iw] = common::cpu::Cast<TOut>(acc);
                }
              }
            }
          }
          return;
        }

        std::vector<float> w_float(C_out * K);
        for (int64_t i = 0; i < C_out * K; ++i) {
          w_float[i] = common::cpu::Cast<float>(w_ptr[i]);
        }
        std::vector<float> dy_buf(C_out_g * HW_out);
        std::vector<float> dcol_buf(K * HW_out);
        std::vector<float> dx_buf(C_in_g * H_in * W_in);

        for (int64_t n = 0; n < N; ++n) {
          for (int64_t g = 0; g < groups; ++g) {
            const TIn *dy_ng = dy_ptr + (n * C_out + g * C_out_g) * HW_out;
            for (int64_t i = 0; i < C_out_g * HW_out; ++i) {
              dy_buf[i] = common::cpu::Cast<float>(dy_ng[i]);
            }

            Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic,
                                           Eigen::Dynamic, Eigen::RowMajor>>
                w_mat(w_float.data() + g * C_out_g * K, C_out_g, K);
            Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic,
                                           Eigen::Dynamic, Eigen::RowMajor>>
                dy_mat(dy_buf.data(), C_out_g, HW_out);
            Eigen::Map<Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic,
                                     Eigen::RowMajor>>
                dcol_mat(dcol_buf.data(), K, HW_out);
            dcol_mat.noalias() = w_mat.transpose() * dy_mat;

            Col2ImCpu(dcol_buf.data(), C_in_g, H_in, W_in, kH, kW, sH, sW, pH,
                      pW, dH, dW, H_out, W_out, dx_buf.data());
            TOut *dx_ng = dx_ptr + (n * C_in + g * C_in_g) * H_in * W_in;
            for (int64_t i = 0; i < C_in_g * H_in * W_in; ++i) {
              dx_ng[i] = common::cpu::Cast<TOut>(dx_buf[i]);
            }
          }
        }
      },
      "CPU Conv2dBackwardInput");

  return grad_input;
}

std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &weight_dims, int64_t sH, int64_t sW, int64_t pH,
    int64_t pW, int64_t dH, int64_t dW, int64_t groups) {
  const auto &in_dims = input->Dims();
  const auto &dy_dims = grad_output->Dims();
  const int64_t N = in_dims[0];
  const int64_t C_in = in_dims[1];
  const int64_t H_in = in_dims[2];
  const int64_t W_in = in_dims[3];
  const int64_t C_out = weight_dims[0];
  const int64_t C_in_g = weight_dims[1];
  const int64_t kH = weight_dims[2];
  const int64_t kW = weight_dims[3];
  const int64_t H_out = dy_dims[2];
  const int64_t W_out = dy_dims[3];
  const int64_t HW_out = H_out * W_out;
  const int64_t C_out_g = C_out / groups;
  const int64_t K = C_in_g * kH * kW;

  const auto compute_dtype = input->Dtype();
  auto grad_out_casted =
      grad_output->Dtype() == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_weight = std::make_shared<Tensor>(weight_dims, output_dtype,
                                              grad_output->GetDevice());

  core::cpu::DispatchCpuFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                             DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {compute_dtype, output_dtype},
      [=]<typename TIn, typename TOut>() {
        const TIn *in_ptr = static_cast<const TIn *>(input->DataPtr());
        const TIn *dy_ptr =
            static_cast<const TIn *>(grad_out_casted->DataPtr());
        TOut *dw_ptr = static_cast<TOut *>(grad_weight->DataPtr());

        if (groups == C_in && C_in == C_out) {
#pragma omp parallel for
          for (int64_t c = 0; c < C_out; ++c) {
            TOut *dw_c = dw_ptr + c * kH * kW;
            for (int64_t kh = 0; kh < kH; ++kh) {
              for (int64_t kw = 0; kw < kW; ++kw) {
                float acc = 0.0f;
                for (int64_t n = 0; n < N; ++n) {
                  const TIn *x_nc = in_ptr + (n * C_in + c) * H_in * W_in;
                  const TIn *dy_nc = dy_ptr + (n * C_out + c) * HW_out;
                  for (int64_t oh = 0; oh < H_out; ++oh) {
                    const int64_t ih = oh * sH - pH + kh * dH;
                    if (ih < 0 || ih >= H_in) {
                      continue;
                    }
                    for (int64_t ow = 0; ow < W_out; ++ow) {
                      const int64_t iw = ow * sW - pW + kw * dW;
                      if (iw >= 0 && iw < W_in) {
                        acc +=
                            common::cpu::Cast<float>(dy_nc[oh * W_out + ow]) *
                            common::cpu::Cast<float>(x_nc[ih * W_in + iw]);
                      }
                    }
                  }
                }
                dw_c[kh * kW + kw] = common::cpu::Cast<TOut>(acc);
              }
            }
          }
          return;
        }

        std::vector<float> dw_float(C_out * K, 0.0f);
        std::vector<float> col_buf(K * HW_out);
        std::vector<float> dy_buf(C_out_g * HW_out);

        for (int64_t n = 0; n < N; ++n) {
          for (int64_t g = 0; g < groups; ++g) {
            const TIn *x_ng = in_ptr + (n * C_in + g * C_in_g) * H_in * W_in;
            Im2ColCpu(x_ng, C_in_g, H_in, W_in, kH, kW, sH, sW, pH, pW, dH, dW,
                      H_out, W_out, col_buf.data());

            const TIn *dy_ng = dy_ptr + (n * C_out + g * C_out_g) * HW_out;
            for (int64_t i = 0; i < C_out_g * HW_out; ++i) {
              dy_buf[i] = common::cpu::Cast<float>(dy_ng[i]);
            }

            Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic,
                                           Eigen::Dynamic, Eigen::RowMajor>>
                dy_mat(dy_buf.data(), C_out_g, HW_out);
            Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic,
                                           Eigen::Dynamic, Eigen::RowMajor>>
                col_mat(col_buf.data(), K, HW_out);
            Eigen::Map<Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic,
                                     Eigen::RowMajor>>
                dw_mat(dw_float.data() + g * C_out_g * K, C_out_g, K);
            dw_mat.noalias() += dy_mat * col_mat.transpose();
          }
        }

        for (int64_t i = 0; i < C_out * K; ++i) {
          dw_ptr[i] = common::cpu::Cast<TOut>(dw_float[i]);
        }
      },
      "CPU Conv2dBackwardWeight");

  return grad_weight;
}

std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output) {
  const auto &dims = grad_output->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0];
  const int64_t C_out = dims[1];
  const int64_t HW_out = dims[2] * dims[3];

  const auto compute_dtype = grad_output->Dtype();
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_bias = std::make_shared<Tensor>(
      std::vector<int64_t>{C_out}, output_dtype, grad_output->GetDevice());

  core::cpu::DispatchCpuFunc<DataTypeList<INFINI_ALL_FLOATING_TYPES>,
                             DataTypeList<INFINI_ALL_FLOATING_TYPES>>(
      {compute_dtype, output_dtype},
      [=]<typename TIn, typename TOut>() {
        const TIn *dy_ptr = static_cast<const TIn *>(grad_output->DataPtr());
        TOut *db_ptr = static_cast<TOut *>(grad_bias->DataPtr());
#pragma omp parallel for
        for (int64_t c = 0; c < C_out; ++c) {
          double sum = 0.0;
          for (int64_t n = 0; n < N; ++n) {
            const TIn *dy_nc = dy_ptr + (n * C_out + c) * HW_out;
            for (int64_t hw = 0; hw < HW_out; ++hw) {
              sum += static_cast<double>(common::cpu::Cast<float>(dy_nc[hw]));
            }
          }
          db_ptr[c] = common::cpu::Cast<TOut>(static_cast<float>(sum));
        }
      },
      "CPU Conv2dBackwardBias");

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
