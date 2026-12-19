// CPU kernel for AdaptiveAvgPool2d.
//
// Layout: NCHW, FP32.
// input:  (N, C, H, W)
// output: (N, C, output_size, output_size)
//
// For output_size=1 (Global Average Pooling):
//   Forward:  out(n,c,0,0) = sum(input(n,c,*,*)) / (H*W)
//   Backward: grad_input(n,c,h,w) = grad_output(n,c,0,0) / (H*W)
//
// For general output_size, uses PyTorch adaptive pooling windows:
//   start_h = floor(i * H / output_size)
//   end_h   = ceil((i + 1) * H / output_size)
//   window_h = end_h - start_h  (analogous for W)
//   Forward:  out(n,c,oh,ow) = mean over [start_h,end_h) x [start_w,end_w)
//   Backward: grad_input(n,c,ih,iw) += grad_output(n,c,oh,ow) / (window_h*window_w)
//             for each (oh,ow) window that contains (ih,iw).

#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

namespace {
// PyTorch adaptive pooling index computation.
int64_t AdaptiveStart(int64_t i, int64_t in_size, int64_t out_size) {
  return (i * in_size) / out_size;
}
int64_t AdaptiveEnd(int64_t i, int64_t in_size, int64_t out_size) {
  return ((i + 1) * in_size + out_size - 1) / out_size;  // ceil
}
}  // namespace

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t output_size) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0], C = dims[1], H = dims[2], W = dims[3];
  CHECK_GT(output_size, 0);

  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C, output_size, output_size}, DataType::kFLOAT32);
  output->Fill(0.0f);
  float *out_data = static_cast<float *>(output->DataPtr());
  const float *in_data = static_cast<const float *>(input->DataPtr());

  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      const float *in_ch = in_data + ((n * C + c) * H) * W;
      float *out_ch = out_data + ((n * C + c) * output_size) * output_size;
      for (int64_t oh = 0; oh < output_size; ++oh) {
        const int64_t hs = AdaptiveStart(oh, H, output_size);
        const int64_t he = AdaptiveEnd(oh, H, output_size);
        for (int64_t ow = 0; ow < output_size; ++ow) {
          const int64_t ws = AdaptiveStart(ow, W, output_size);
          const int64_t we = AdaptiveEnd(ow, W, output_size);
          const int64_t window_h = he - hs;
          const int64_t window_w = we - ws;
          float sum = 0.0f;
          for (int64_t ih = hs; ih < he; ++ih) {
            for (int64_t iw = ws; iw < we; ++iw) {
              sum += in_ch[ih * W + iw];
            }
          }
          out_ch[oh * output_size + ow] =
              sum / static_cast<float>(window_h * window_w);
        }
      }
    }
  }
  return output;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t output_size) {
  CHECK_EQ(input_dims.size(), 4);
  const int64_t N = input_dims[0], C = input_dims[1], H = input_dims[2],
                W = input_dims[3];

  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  grad_input->Fill(0.0f);
  float *gi_data = static_cast<float *>(grad_input->DataPtr());
  const float *go_data = static_cast<const float *>(grad_output->DataPtr());

  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      float *gi_ch = gi_data + ((n * C + c) * H) * W;
      const float *go_ch =
          go_data + ((n * C + c) * output_size) * output_size;
      for (int64_t oh = 0; oh < output_size; ++oh) {
        const int64_t hs = AdaptiveStart(oh, H, output_size);
        const int64_t he = AdaptiveEnd(oh, H, output_size);
        for (int64_t ow = 0; ow < output_size; ++ow) {
          const int64_t ws = AdaptiveStart(ow, W, output_size);
          const int64_t we = AdaptiveEnd(ow, W, output_size);
          const int64_t window_h = he - hs;
          const int64_t window_w = we - ws;
          const float grad = go_ch[oh * output_size + ow] /
                             static_cast<float>(window_h * window_w);
          for (int64_t ih = hs; ih < he; ++ih) {
            for (int64_t iw = ws; iw < we; ++iw) {
              gi_ch[ih * W + iw] += grad;
            }
          }
        }
      }
    }
  }
  return grad_input;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_ADAPTIVE_AVG_POOL2D_KERNEL(kernel_name)            \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_ADAPTIVE_AVG_POOL2D_KERNEL(AdaptiveAvgPool2dForward)
REGISTER_CPU_ADAPTIVE_AVG_POOL2D_KERNEL(AdaptiveAvgPool2dBackward)

#undef REGISTER_CPU_ADAPTIVE_AVG_POOL2D_KERNEL
