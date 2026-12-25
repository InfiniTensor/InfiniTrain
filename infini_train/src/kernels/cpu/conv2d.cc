// CPU kernel for Conv2d: im2col + Eigen GEMM.
//
// Layout: NCHW, FP32. dilation fixed to 1 (MVP scope).
// input:  (N, C_in, H, W)
// weight: (C_out, C_in/groups, kH, kW)
// bias:   (C_out,) or nullptr
// output: (N, C_out, H_out, W_out), H_out=(H+2p-kH)/s+1, W_out=(W+2p-kW)/s+1
//
// Forward  per group g:  col_g (M,K) @ w_g^T (K,Cout_pg)  -> out_col
// (M,Cout_pg) BackwardInput  per g:  grad_out_g (M,Cout_pg) @ w_g (Cout_pg,K)
// -> col_grad (M,K) -> col2im BackwardWeight per g:  grad_out_g^T (Cout_pg,M) @
// col_g (M,K) -> grad_w_g (Cout_pg,K) BackwardBias:          grad_output summed
// over (N,H_out,W_out) -> (C_out,)
//
// Eigen GEMM is reused the same way as kernels/cpu/linear.cc.

#include <cstdint>
#include <cstring>
#include <memory>
#include <ostream>
#include <vector>

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

namespace {
// Build the im2col matrix for one group's input channels.
//   input channels for this group: [g*Cin_pg, (g+1)*Cin_pg)
//   col shape: (M, K), M = N*Hout*Wout, K = Cin_pg*kH*kW
//   col[m, (cic*kH+kh)*kW+kw] = input[n, g*Cin_pg+cic, oh*s-p+kh, ow*s-p+kw]
//                               if (ih,iw) in bounds, else 0.
std::shared_ptr<Tensor> Im2ColGroup(const float *input, int64_t N, int64_t C,
                                    int64_t H, int64_t W, int64_t g,
                                    int64_t Cin_pg, int64_t kH, int64_t kW,
                                    int64_t stride, int64_t padding,
                                    int64_t Hout, int64_t Wout) {
  const int64_t M = N * Hout * Wout;
  const int64_t K = Cin_pg * kH * kW;
  auto col =
      std::make_shared<Tensor>(std::vector<int64_t>{M, K}, DataType::kFLOAT32);
  col->Fill(0.0f);
  float *col_data = static_cast<float *>(col->DataPtr());
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t oh = 0; oh < Hout; ++oh) {
      for (int64_t ow = 0; ow < Wout; ++ow) {
        const int64_t m = (n * Hout + oh) * Wout + ow;
        for (int64_t cic = 0; cic < Cin_pg; ++cic) {
          const int64_t c = g * Cin_pg + cic;
          const float *in_ch =
              input + ((n * C + c) * H) * W;  // base of input[n,c,*,*]
          for (int64_t kh = 0; kh < kH; ++kh) {
            const int64_t ih = oh * stride - padding + kh;
            if (ih < 0 || ih >= H) {
              continue;
            }
            for (int64_t kw = 0; kw < kW; ++kw) {
              const int64_t iw = ow * stride - padding + kw;
              if (iw < 0 || iw >= W) {
                continue;
              }
              const int64_t kidx = (cic * kH + kh) * kW + kw;
              col_data[m * K + kidx] = in_ch[ih * W + iw];
            }
          }
        }
      }
    }
  }
  return col;
}

// Scatter-add a (M,K) col gradient back into grad_input for one group (col2im).
void Col2ImGroupAdd(const float *col_grad, float *grad_input, int64_t N,
                    int64_t C, int64_t H, int64_t W, int64_t g, int64_t Cin_pg,
                    int64_t kH, int64_t kW, int64_t stride, int64_t padding,
                    int64_t Hout, int64_t Wout) {
  const int64_t K = Cin_pg * kH * kW;
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t oh = 0; oh < Hout; ++oh) {
      for (int64_t ow = 0; ow < Wout; ++ow) {
        const int64_t m = (n * Hout + oh) * Wout + ow;
        for (int64_t cic = 0; cic < Cin_pg; ++cic) {
          const int64_t c = g * Cin_pg + cic;
          float *gi_ch = grad_input + ((n * C + c) * H) * W;
          for (int64_t kh = 0; kh < kH; ++kh) {
            const int64_t ih = oh * stride - padding + kh;
            if (ih < 0 || ih >= H) {
              continue;
            }
            for (int64_t kw = 0; kw < kW; ++kw) {
              const int64_t iw = ow * stride - padding + kw;
              if (iw < 0 || iw >= W) {
                continue;
              }
              const int64_t kidx = (cic * kH + kh) * kW + kw;
              gi_ch[ih * W + iw] += col_grad[m * K + kidx];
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
                                      int64_t stride, int64_t padding,
                                      int64_t groups,
                                      const std::shared_ptr<Tensor> &bias) {
  const auto &idims = input->Dims();
  CHECK_EQ(idims.size(), 4);
  const int64_t N = idims[0], C = idims[1], H = idims[2], W = idims[3];

  const auto &wdims = weight->Dims();
  CHECK_EQ(wdims.size(), 4);
  const int64_t Cout = wdims[0];
  const int64_t Cin_g = wdims[1];  // in channels per group
  const int64_t kH = wdims[2], kW = wdims[3];
  CHECK_EQ(C, Cin_g * groups) << "in_channels must equal (in/groups)*groups";
  CHECK_EQ(Cout % groups, 0);
  CHECK_GT(stride, 0);

  const int64_t Hout = (H + 2 * padding - kH) / stride + 1;
  const int64_t Wout = (W + 2 * padding - kW) / stride + 1;
  CHECK_GT(Hout, 0);
  CHECK_GT(Wout, 0);

  const int64_t Cin_pg = C / groups;
  const int64_t Cout_pg = Cout / groups;
  const int64_t K = Cin_pg * kH * kW;  // == Cin_g*kH*kW
  const int64_t M = N * Hout * Wout;

  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{N, Cout, Hout, Wout}, DataType::kFLOAT32);
  output->Fill(0.0f);
  float *out_data = static_cast<float *>(output->DataPtr());
  const float *in_data = static_cast<const float *>(input->DataPtr());
  const float *w_data = static_cast<const float *>(weight->DataPtr());

  for (int64_t g = 0; g < groups; ++g) {
    // im2col for this group's input channels
    auto col = Im2ColGroup(in_data, N, C, H, W, g, Cin_pg, kH, kW, stride,
                           padding, Hout, Wout);
    // weight group g: (Cout_pg, K), contiguous slice in flat weight memory
    auto w_g = std::make_shared<Tensor>(std::vector<int64_t>{Cout_pg, K},
                                        DataType::kFLOAT32);
    std::memcpy(w_g->DataPtr(), w_data + g * Cout_pg * K,
                sizeof(float) * Cout_pg * K);
    // GEMM: out_col (M, Cout_pg) = col (M,K) * w_g^T (K, Cout_pg)
    auto out_col = std::make_shared<Tensor>(std::vector<int64_t>{M, Cout_pg},
                                            DataType::kFLOAT32);
    out_col->EigenMatrix() =
        col->EigenMatrix() * w_g->EigenMatrix().transpose();
    const float *oc_data = static_cast<const float *>(out_col->DataPtr());
    // scatter into output[n, g*Cout_pg+oc, oh, ow]
    for (int64_t n = 0; n < N; ++n) {
      for (int64_t oh = 0; oh < Hout; ++oh) {
        for (int64_t ow = 0; ow < Wout; ++ow) {
          const int64_t m = (n * Hout + oh) * Wout + ow;
          for (int64_t oc = 0; oc < Cout_pg; ++oc) {
            const int64_t goc = g * Cout_pg + oc;
            out_data[((n * Cout + goc) * Hout + oh) * Wout + ow] =
                oc_data[m * Cout_pg + oc];
          }
        }
      }
    }
  }

  if (bias) {
    const float *b_data = static_cast<const float *>(bias->DataPtr());
    for (int64_t n = 0; n < N; ++n) {
      for (int64_t oc = 0; oc < Cout; ++oc) {
        const float b = b_data[oc];
        float *o_ch = out_data + ((n * Cout + oc) * Hout) * Wout;
        for (int64_t i = 0; i < Hout * Wout; ++i) {
          o_ch[i] += b;
        }
      }
    }
  }
  return output;
}

std::shared_ptr<Tensor> Conv2dBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, int64_t stride, int64_t padding,
    int64_t groups, const std::vector<int64_t> &input_dims) {
  CHECK_EQ(input_dims.size(), 4);
  const int64_t N = input_dims[0], C = input_dims[1], H = input_dims[2],
                W = input_dims[3];
  const auto &wdims = weight->Dims();
  const int64_t Cout = wdims[0], kH = wdims[2], kW = wdims[3];
  const int64_t Cin_pg = C / groups, Cout_pg = Cout / groups;
  const int64_t K = Cin_pg * kH * kW;
  const auto &gdims = grad_output->Dims();
  CHECK_EQ(gdims.size(), 4);
  const int64_t Hout = gdims[2], Wout = gdims[3];
  const int64_t M = N * Hout * Wout;

  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  grad_input->Fill(0.0f);
  float *gi_data = static_cast<float *>(grad_input->DataPtr());
  const float *go_data = static_cast<const float *>(grad_output->DataPtr());
  const float *w_data = static_cast<const float *>(weight->DataPtr());

  for (int64_t g = 0; g < groups; ++g) {
    // gather grad_output group g into out_col (M, Cout_pg)
    auto out_col = std::make_shared<Tensor>(std::vector<int64_t>{M, Cout_pg},
                                            DataType::kFLOAT32);
    float *oc_data = static_cast<float *>(out_col->DataPtr());
    for (int64_t n = 0; n < N; ++n) {
      for (int64_t oh = 0; oh < Hout; ++oh) {
        for (int64_t ow = 0; ow < Wout; ++ow) {
          const int64_t m = (n * Hout + oh) * Wout + ow;
          for (int64_t oc = 0; oc < Cout_pg; ++oc) {
            const int64_t goc = g * Cout_pg + oc;
            oc_data[m * Cout_pg + oc] =
                go_data[((n * Cout + goc) * Hout + oh) * Wout + ow];
          }
        }
      }
    }
    // weight group g: (Cout_pg, K)
    auto w_g = std::make_shared<Tensor>(std::vector<int64_t>{Cout_pg, K},
                                        DataType::kFLOAT32);
    std::memcpy(w_g->DataPtr(), w_data + g * Cout_pg * K,
                sizeof(float) * Cout_pg * K);
    // col_grad (M, K) = out_col (M, Cout_pg) * w_g (Cout_pg, K)
    auto col_grad = std::make_shared<Tensor>(std::vector<int64_t>{M, K},
                                             DataType::kFLOAT32);
    col_grad->EigenMatrix() = out_col->EigenMatrix() * w_g->EigenMatrix();
    // col2im scatter-add into grad_input
    Col2ImGroupAdd(static_cast<const float *>(col_grad->DataPtr()), gi_data, N,
                   C, H, W, g, Cin_pg, kH, kW, stride, padding, Hout, Wout);
  }
  return grad_input;
}

std::shared_ptr<Tensor> Conv2dBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, int64_t stride, int64_t padding,
    int64_t groups, const std::vector<int64_t> &weight_dims) {
  CHECK_EQ(weight_dims.size(), 4);
  const int64_t Cout = weight_dims[0], Cin_g = weight_dims[1],
                kH = weight_dims[2], kW = weight_dims[3];
  const auto &idims = input->Dims();
  CHECK_EQ(idims.size(), 4);
  const int64_t N = idims[0], C = idims[1], H = idims[2], W = idims[3];
  CHECK_EQ(C, Cin_g * groups);
  const int64_t Cin_pg = C / groups, Cout_pg = Cout / groups;
  const int64_t K = Cin_pg * kH * kW;
  const auto &gdims = grad_output->Dims();
  const int64_t Hout = gdims[2], Wout = gdims[3];
  const int64_t M = N * Hout * Wout;

  auto grad_weight = std::make_shared<Tensor>(weight_dims, DataType::kFLOAT32);
  grad_weight->Fill(0.0f);
  float *gw_data = static_cast<float *>(grad_weight->DataPtr());
  const float *in_data = static_cast<const float *>(input->DataPtr());
  const float *go_data = static_cast<const float *>(grad_output->DataPtr());

  for (int64_t g = 0; g < groups; ++g) {
    // im2col input group g -> col (M, K)
    auto col = Im2ColGroup(in_data, N, C, H, W, g, Cin_pg, kH, kW, stride,
                           padding, Hout, Wout);
    // gather grad_output group g -> out_col (M, Cout_pg)
    auto out_col = std::make_shared<Tensor>(std::vector<int64_t>{M, Cout_pg},
                                            DataType::kFLOAT32);
    float *oc_data = static_cast<float *>(out_col->DataPtr());
    for (int64_t n = 0; n < N; ++n) {
      for (int64_t oh = 0; oh < Hout; ++oh) {
        for (int64_t ow = 0; ow < Wout; ++ow) {
          const int64_t m = (n * Hout + oh) * Wout + ow;
          for (int64_t oc = 0; oc < Cout_pg; ++oc) {
            const int64_t goc = g * Cout_pg + oc;
            oc_data[m * Cout_pg + oc] =
                go_data[((n * Cout + goc) * Hout + oh) * Wout + ow];
          }
        }
      }
    }
    // grad_w_g (Cout_pg, K) = out_col^T (Cout_pg, M) * col (M, K)
    auto gw_g = std::make_shared<Tensor>(std::vector<int64_t>{Cout_pg, K},
                                         DataType::kFLOAT32);
    gw_g->EigenMatrix() =
        out_col->EigenMatrix().transpose() * col->EigenMatrix();
    std::memcpy(gw_data + g * Cout_pg * K, gw_g->DataPtr(),
                sizeof(float) * Cout_pg * K);
  }
  return grad_weight;
}

std::shared_ptr<Tensor> Conv2dBackwardBias(
    const std::shared_ptr<Tensor> &grad_output, int64_t out_channels) {
  const auto &gdims = grad_output->Dims();
  CHECK_EQ(gdims.size(), 4);
  CHECK_EQ(gdims[1], out_channels);
  const int64_t N = gdims[0], Hout = gdims[2], Wout = gdims[3];
  auto grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{out_channels},
                                            DataType::kFLOAT32);
  grad_bias->Fill(0.0f);
  float *gb_data = static_cast<float *>(grad_bias->DataPtr());
  const float *go_data = static_cast<const float *>(grad_output->DataPtr());
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t oc = 0; oc < out_channels; ++oc) {
      const float *go_ch = go_data + ((n * out_channels + oc) * Hout) * Wout;
      for (int64_t i = 0; i < Hout * Wout; ++i) {
        gb_data[oc] += go_ch[i];
      }
    }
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
