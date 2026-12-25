// CPU kernel for MaxPool2d.
//
// Layout: NCHW, FP32. dilation fixed to 1 (MVP scope).
// input:  (N, C, H, W)
// output: (N, C, H_out, W_out), H_out=(H+2p-kH)/stride+1,
// W_out=(W+2p-kW)/stride+1
//
// Forward:  for each (n,c,oh,ow), iterate window (kh,kw), take max.
//           Only in-bounds positions contribute; out-of-bounds are ignored
//           (unlike avg-pool, padding does NOT add zero elements to the window,
//            it just shifts the window — consistent with PyTorch MaxPool2d
//            with padding, where padded values are -inf).
//
// Backward: recompute argmax from saved input, scatter grad_output to the
//           max position of each window. Non-max positions get 0.
//           If multiple positions tie for max, the first one (lowest kh, then
//           kw) receives the gradient — matching PyTorch's deterministic
//           argmax behaviour.

#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

std::shared_ptr<Tensor> MaxPool2dForward(const std::shared_ptr<Tensor> &input,
                                         int64_t kH, int64_t kW, int64_t stride,
                                         int64_t padding) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0], C = dims[1], H = dims[2], W = dims[3];
  CHECK_GT(stride, 0);
  CHECK_GE(kH, 1);
  CHECK_GE(kW, 1);

  const int64_t Hout = (H + 2 * padding - kH) / stride + 1;
  const int64_t Wout = (W + 2 * padding - kW) / stride + 1;
  CHECK_GT(Hout, 0);
  CHECK_GT(Wout, 0);

  auto output = std::make_shared<Tensor>(std::vector<int64_t>{N, C, Hout, Wout},
                                         DataType::kFLOAT32);
  output->Fill(0.0f);
  float *out_data = static_cast<float *>(output->DataPtr());
  const float *in_data = static_cast<const float *>(input->DataPtr());

  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      const float *in_ch =
          in_data + ((n * C + c) * H) * W;  // base of input[n,c,*,*]
      float *out_ch = out_data + ((n * C + c) * Hout) * Wout;
      for (int64_t oh = 0; oh < Hout; ++oh) {
        for (int64_t ow = 0; ow < Wout; ++ow) {
          float max_val = -1e30f;  // effectively -inf for valid FP32 inputs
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
              float val = in_ch[ih * W + iw];
              if (val > max_val) {
                max_val = val;
              }
            }
          }
          out_ch[oh * Wout + ow] = max_val;
        }
      }
    }
  }
  return output;
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, int64_t kH, int64_t kW,
    int64_t stride, int64_t padding) {
  const auto &idims = input->Dims();
  CHECK_EQ(idims.size(), 4);
  const int64_t N = idims[0], C = idims[1], H = idims[2], W = idims[3];

  const auto &gdims = grad_output->Dims();
  CHECK_EQ(gdims.size(), 4);
  const int64_t Hout = gdims[2], Wout = gdims[3];

  auto grad_input = std::make_shared<Tensor>(idims, DataType::kFLOAT32);
  grad_input->Fill(0.0f);
  float *gi_data = static_cast<float *>(grad_input->DataPtr());
  const float *go_data = static_cast<const float *>(grad_output->DataPtr());
  const float *in_data = static_cast<const float *>(input->DataPtr());

  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      const float *in_ch = in_data + ((n * C + c) * H) * W;
      float *gi_ch = gi_data + ((n * C + c) * H) * W;
      const float *go_ch = go_data + ((n * C + c) * Hout) * Wout;
      for (int64_t oh = 0; oh < Hout; ++oh) {
        for (int64_t ow = 0; ow < Wout; ++ow) {
          // Recompute argmax: find the (ih, iw) that gave the max value.
          float max_val = -1e30f;
          int64_t max_ih = -1, max_iw = -1;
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
              float val = in_ch[ih * W + iw];
              if (val > max_val) {
                max_val = val;
                max_ih = ih;
                max_iw = iw;
              }
            }
          }
          // Scatter grad_output to the argmax position.
          if (max_ih >= 0 && max_iw >= 0) {
            gi_ch[max_ih * W + max_iw] += go_ch[oh * Wout + ow];
          }
        }
      }
    }
  }
  return grad_input;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_MAXPOOL2D_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_MAXPOOL2D_KERNEL(MaxPool2dForward)
REGISTER_CPU_MAXPOOL2D_KERNEL(MaxPool2dBackward)

#undef REGISTER_CPU_MAXPOOL2D_KERNEL
