#include <stdint.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/layout_utils.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

namespace {
inline int64_t AdaptiveStartIndex(int64_t out_idx, int64_t out_size,
                                  int64_t in_size) {
  return (out_idx * in_size) / out_size;
}

inline int64_t AdaptiveEndIndex(int64_t out_idx, int64_t out_size,
                                int64_t in_size) {
  return ((out_idx + 1) * in_size + out_size - 1) / out_size;
}
}  // namespace

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t pad_h, int64_t pad_w) {
  CHECK_EQ(static_cast<int>(input->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  const auto shape = nn::ValidateNCHW(input, "CPU MaxPool2dForward");
  const int64_t out_h =
      nn::ComputePool2dOutputSize(shape.h, kernel_h, stride_h, pad_h);
  const int64_t out_w =
      nn::ComputePool2dOutputSize(shape.w, kernel_w, stride_w, pad_w);

  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{shape.n, shape.c, out_h, out_w}, DataType::kFLOAT32);
  auto indices = std::make_shared<Tensor>(
      std::vector<int64_t>{shape.n, shape.c, out_h, out_w}, DataType::kINT64);

  const float *x = static_cast<const float *>(input->DataPtr());
  float *y = static_cast<float *>(output->DataPtr());
  int64_t *idx_ptr = static_cast<int64_t *>(indices->DataPtr());

  const int64_t nc = shape.n * shape.c;
  const int64_t in_hw = shape.h * shape.w;
  const int64_t out_hw = out_h * out_w;

#pragma omp parallel for
  for (int64_t plane = 0; plane < nc; ++plane) {
    const float *x_p = x + plane * in_hw;
    float *y_p = y + plane * out_hw;
    int64_t *idx_p = idx_ptr + plane * out_hw;
    for (int64_t oh = 0; oh < out_h; ++oh) {
      const int64_t h_start = std::max<int64_t>(0, oh * stride_h - pad_h);
      const int64_t h_end =
          std::min<int64_t>(shape.h, oh * stride_h - pad_h + kernel_h);
      for (int64_t ow = 0; ow < out_w; ++ow) {
        const int64_t w_start = std::max<int64_t>(0, ow * stride_w - pad_w);
        const int64_t w_end =
            std::min<int64_t>(shape.w, ow * stride_w - pad_w + kernel_w);
        float max_val = -std::numeric_limits<float>::infinity();
        int64_t max_idx = h_start * shape.w + w_start;
        for (int64_t ih = h_start; ih < h_end; ++ih) {
          for (int64_t iw = w_start; iw < w_end; ++iw) {
            const int64_t pos = ih * shape.w + iw;
            const float v = x_p[pos];
            if (v > max_val) {
              max_val = v;
              max_idx = pos;
            }
          }
        }
        const int64_t out_pos = oh * out_w + ow;
        y_p[out_pos] = max_val;
        idx_p[out_pos] = max_idx;
      }
    }
  }

  return {output, indices};
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims) {
  CHECK_EQ(static_cast<int>(grad_output->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  CHECK_EQ(input_dims.size(), 4U);
  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  std::memset(grad_input->DataPtr(), 0, grad_input->SizeInBytes());

  const int64_t nc = input_dims[0] * input_dims[1];
  const int64_t in_hw = input_dims[2] * input_dims[3];
  const int64_t out_hw = grad_output->Dims()[2] * grad_output->Dims()[3];

  const float *dy = static_cast<const float *>(grad_output->DataPtr());
  const int64_t *idx_ptr = static_cast<const int64_t *>(indices->DataPtr());
  float *dx = static_cast<float *>(grad_input->DataPtr());

#pragma omp parallel for
  for (int64_t plane = 0; plane < nc; ++plane) {
    const float *dy_p = dy + plane * out_hw;
    const int64_t *idx_p = idx_ptr + plane * out_hw;
    float *dx_p = dx + plane * in_hw;
    for (int64_t i = 0; i < out_hw; ++i) {
      dx_p[idx_p[i]] += dy_p[i];
    }
  }
  return grad_input;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t out_h, int64_t out_w) {
  CHECK_EQ(static_cast<int>(input->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  const auto shape = nn::ValidateNCHW(input, "CPU AdaptiveAvgPool2dForward");
  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{shape.n, shape.c, out_h, out_w}, DataType::kFLOAT32);

  const float *x = static_cast<const float *>(input->DataPtr());
  float *y = static_cast<float *>(output->DataPtr());
  const int64_t nc = shape.n * shape.c;
  const int64_t in_hw = shape.h * shape.w;
  const int64_t out_hw = out_h * out_w;

#pragma omp parallel for
  for (int64_t plane = 0; plane < nc; ++plane) {
    const float *x_p = x + plane * in_hw;
    float *y_p = y + plane * out_hw;
    for (int64_t oh = 0; oh < out_h; ++oh) {
      const int64_t h0 = AdaptiveStartIndex(oh, out_h, shape.h);
      const int64_t h1 = AdaptiveEndIndex(oh, out_h, shape.h);
      for (int64_t ow = 0; ow < out_w; ++ow) {
        const int64_t w0 = AdaptiveStartIndex(ow, out_w, shape.w);
        const int64_t w1 = AdaptiveEndIndex(ow, out_w, shape.w);
        double sum = 0.0;
        for (int64_t ih = h0; ih < h1; ++ih) {
          for (int64_t iw = w0; iw < w1; ++iw) {
            sum += static_cast<double>(x_p[ih * shape.w + iw]);
          }
        }
        const int64_t count = (h1 - h0) * (w1 - w0);
        y_p[oh * out_w + ow] =
            static_cast<float>(sum / static_cast<double>(count));
      }
    }
  }
  return output;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  CHECK_EQ(static_cast<int>(grad_output->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  CHECK_EQ(input_dims.size(), 4U);
  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  std::memset(grad_input->DataPtr(), 0, grad_input->SizeInBytes());

  const int64_t in_h = input_dims[2];
  const int64_t in_w = input_dims[3];
  const int64_t out_h = grad_output->Dims()[2];
  const int64_t out_w = grad_output->Dims()[3];
  const int64_t nc = input_dims[0] * input_dims[1];
  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_h * out_w;

  const float *dy = static_cast<const float *>(grad_output->DataPtr());
  float *dx = static_cast<float *>(grad_input->DataPtr());

#pragma omp parallel for
  for (int64_t plane = 0; plane < nc; ++plane) {
    const float *dy_p = dy + plane * out_hw;
    float *dx_p = dx + plane * in_hw;
    for (int64_t oh = 0; oh < out_h; ++oh) {
      const int64_t h0 = AdaptiveStartIndex(oh, out_h, in_h);
      const int64_t h1 = AdaptiveEndIndex(oh, out_h, in_h);
      for (int64_t ow = 0; ow < out_w; ++ow) {
        const int64_t w0 = AdaptiveStartIndex(ow, out_w, in_w);
        const int64_t w1 = AdaptiveEndIndex(ow, out_w, in_w);
        const float grad_val =
            dy_p[oh * out_w + ow] / static_cast<float>((h1 - h0) * (w1 - w0));
        for (int64_t ih = h0; ih < h1; ++ih) {
          for (int64_t iw = w0; iw < w1; ++iw) {
            dx_p[ih * in_w + iw] += grad_val;
          }
        }
      }
    }
  }
  return grad_input;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_POOLING_KERNEL(kernel_name)                       \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_POOLING_KERNEL(MaxPool2dForward)
REGISTER_CPU_POOLING_KERNEL(MaxPool2dBackward)
REGISTER_CPU_POOLING_KERNEL(AdaptiveAvgPool2dForward)
REGISTER_CPU_POOLING_KERNEL(AdaptiveAvgPool2dBackward)

#undef REGISTER_CPU_POOLING_KERNEL
