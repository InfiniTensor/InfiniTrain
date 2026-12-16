#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <ostream>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/vision_utils.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

namespace {

inline int64_t AdaptiveStartIndex(int64_t out_idx, int64_t in_size,
                                  int64_t out_size) {
  return (out_idx * in_size) / out_size;
}

inline int64_t AdaptiveEndIndex(int64_t out_idx, int64_t in_size,
                                int64_t out_size) {
  return ((out_idx + 1) * in_size + out_size - 1) / out_size;
}

}  // namespace

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w, int64_t padding_h, int64_t padding_w) {
  CHECK_EQ(static_cast<int>(input->Dtype()),
           static_cast<int>(DataType::kFLOAT32))
      << "CPU MaxPool2dForward currently supports FP32";
  const auto in_shape = nn::vision::ValidateNCHWInput(input, "MaxPool2d");
  const auto [out_h, out_w] = nn::vision::ComputePool2dOutputHW(
      in_shape.h, in_shape.w, kernel_h, kernel_w, stride_h, stride_w, padding_h,
      padding_w, "MaxPool2d");

  const std::vector<int64_t> out_dims{in_shape.n, in_shape.c, out_h, out_w};
  auto output = std::make_shared<Tensor>(out_dims, DataType::kFLOAT32);
  auto indices = std::make_shared<Tensor>(out_dims, DataType::kINT64);

  const float *in_ptr = static_cast<const float *>(input->DataPtr());
  float *out_ptr = static_cast<float *>(output->DataPtr());
  int64_t *idx_ptr = static_cast<int64_t *>(indices->DataPtr());

  const int64_t nc = in_shape.n * in_shape.c;
  const int64_t in_hw = in_shape.h * in_shape.w;
  const int64_t out_hw = out_h * out_w;

#pragma omp parallel for
  for (int64_t plane = 0; plane < nc; ++plane) {
    const float *x_plane = in_ptr + plane * in_hw;
    float *y_plane = out_ptr + plane * out_hw;
    int64_t *i_plane = idx_ptr + plane * out_hw;

    for (int64_t oh = 0; oh < out_h; ++oh) {
      const int64_t h_start_raw = oh * stride_h - padding_h;
      const int64_t h_end_raw = h_start_raw + kernel_h;
      const int64_t h_start = std::max<int64_t>(0, h_start_raw);
      const int64_t h_end = std::min<int64_t>(in_shape.h, h_end_raw);

      for (int64_t ow = 0; ow < out_w; ++ow) {
        const int64_t w_start_raw = ow * stride_w - padding_w;
        const int64_t w_end_raw = w_start_raw + kernel_w;
        const int64_t w_start = std::max<int64_t>(0, w_start_raw);
        const int64_t w_end = std::min<int64_t>(in_shape.w, w_end_raw);

        float max_val = -std::numeric_limits<float>::infinity();
        int64_t max_idx = h_start * in_shape.w + w_start;
        for (int64_t ih = h_start; ih < h_end; ++ih) {
          for (int64_t iw = w_start; iw < w_end; ++iw) {
            const int64_t offset = ih * in_shape.w + iw;
            const float val = x_plane[offset];
            if (val > max_val) {
              max_val = val;
              max_idx = offset;
            }
          }
        }
        const int64_t out_offset = oh * out_w + ow;
        y_plane[out_offset] = max_val;
        i_plane[out_offset] = max_idx;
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
           static_cast<int>(DataType::kFLOAT32))
      << "CPU MaxPool2dBackward currently supports FP32";
  CHECK_EQ(static_cast<int>(indices->Dtype()),
           static_cast<int>(DataType::kINT64));
  CHECK_EQ(input_dims.size(), 4U);
  const auto out_shape =
      nn::vision::ValidateNCHWInput(grad_output, "MaxPool2dBackward");
  CHECK(indices->Dims() == grad_output->Dims())
      << "MaxPool2dBackward: indices and grad_output shapes must match";

  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);
  grad_input->Fill(0.0);

  const float *dy_ptr = static_cast<const float *>(grad_output->DataPtr());
  const int64_t *idx_ptr = static_cast<const int64_t *>(indices->DataPtr());
  float *dx_ptr = static_cast<float *>(grad_input->DataPtr());

  const int64_t nc = input_dims[0] * input_dims[1];
  const int64_t in_hw = input_dims[2] * input_dims[3];
  const int64_t out_hw = out_shape.h * out_shape.w;

#pragma omp parallel for
  for (int64_t plane = 0; plane < nc; ++plane) {
    const float *dy_plane = dy_ptr + plane * out_hw;
    const int64_t *i_plane = idx_ptr + plane * out_hw;
    float *dx_plane = dx_ptr + plane * in_hw;
    for (int64_t o = 0; o < out_hw; ++o) {
      dx_plane[i_plane[o]] += dy_plane[o];
    }
  }

  return grad_input;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t output_h, int64_t output_w) {
  CHECK_EQ(static_cast<int>(input->Dtype()),
           static_cast<int>(DataType::kFLOAT32))
      << "CPU AdaptiveAvgPool2dForward currently supports FP32";
  const auto in_shape =
      nn::vision::ValidateNCHWInput(input, "AdaptiveAvgPool2d");
  nn::vision::ValidateAdaptivePool2dOutputSize(output_h, output_w);

  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{in_shape.n, in_shape.c, output_h, output_w},
      DataType::kFLOAT32);

  const float *in_ptr = static_cast<const float *>(input->DataPtr());
  float *out_ptr = static_cast<float *>(output->DataPtr());

  const int64_t nc = in_shape.n * in_shape.c;
  const int64_t in_hw = in_shape.h * in_shape.w;
  const int64_t out_hw = output_h * output_w;

#pragma omp parallel for
  for (int64_t plane = 0; plane < nc; ++plane) {
    const float *x_plane = in_ptr + plane * in_hw;
    float *y_plane = out_ptr + plane * out_hw;

    if (output_h == 1 && output_w == 1) {
      float sum = 0.0f;
#ifdef USE_ONEDNN_VISION
      constexpr int kLanes = 8;
      if (in_hw % kLanes == 0) {
        float partial[4][kLanes] = {};
        for (int64_t i = 0; i < in_hw; i += kLanes) {
          float *block = partial[i / kLanes % 4];
          for (int j = 0; j < kLanes; ++j) block[j] += x_plane[i + j];
        }
        for (int j = 0; j < kLanes; ++j) {
          sum += partial[0][j] + partial[1][j] + partial[2][j] + partial[3][j];
        }
        y_plane[0] = sum / static_cast<float>(in_hw);
        continue;
      }
#endif
      for (int64_t i = 0; i < in_hw; ++i) {
        sum += x_plane[i];
      }
      y_plane[0] = sum / static_cast<float>(in_hw);
      continue;
    }

    for (int64_t oh = 0; oh < output_h; ++oh) {
      const int64_t h_start = AdaptiveStartIndex(oh, in_shape.h, output_h);
      const int64_t h_end = AdaptiveEndIndex(oh, in_shape.h, output_h);
      for (int64_t ow = 0; ow < output_w; ++ow) {
        const int64_t w_start = AdaptiveStartIndex(ow, in_shape.w, output_w);
        const int64_t w_end = AdaptiveEndIndex(ow, in_shape.w, output_w);
        float sum = 0.0f;
        for (int64_t ih = h_start; ih < h_end; ++ih) {
          for (int64_t iw = w_start; iw < w_end; ++iw) {
            sum += x_plane[ih * in_shape.w + iw];
          }
        }
        const float denom =
            static_cast<float>((h_end - h_start) * (w_end - w_start));
        y_plane[oh * output_w + ow] = sum / denom;
      }
    }
  }

  return output;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  CHECK_EQ(static_cast<int>(grad_output->Dtype()),
           static_cast<int>(DataType::kFLOAT32))
      << "CPU AdaptiveAvgPool2dBackward currently supports FP32";
  CHECK_EQ(input_dims.size(), 4U);
  const auto out_shape =
      nn::vision::ValidateNCHWInput(grad_output, "AdaptiveAvgPool2dBackward");

  const int64_t in_h = input_dims[2];
  const int64_t in_w = input_dims[3];
  auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32);

  const float *dy_ptr = static_cast<const float *>(grad_output->DataPtr());
  float *dx_ptr = static_cast<float *>(grad_input->DataPtr());

  const int64_t nc = input_dims[0] * input_dims[1];
  const int64_t in_hw = in_h * in_w;
  const int64_t out_hw = out_shape.h * out_shape.w;

  if (out_shape.h == 1 && out_shape.w == 1) {
    const float scale = 1.0f / static_cast<float>(in_hw);
#pragma omp parallel for
    for (int64_t plane = 0; plane < nc; ++plane) {
      const float val = dy_ptr[plane] * scale;
      float *dx_plane = dx_ptr + plane * in_hw;
      std::fill(dx_plane, dx_plane + in_hw, val);
    }
    return grad_input;
  }

  grad_input->Fill(0.0);
#pragma omp parallel for
  for (int64_t plane = 0; plane < nc; ++plane) {
    const float *dy_plane = dy_ptr + plane * out_hw;
    float *dx_plane = dx_ptr + plane * in_hw;
    for (int64_t oh = 0; oh < out_shape.h; ++oh) {
      const int64_t h_start = AdaptiveStartIndex(oh, in_h, out_shape.h);
      const int64_t h_end = AdaptiveEndIndex(oh, in_h, out_shape.h);
      for (int64_t ow = 0; ow < out_shape.w; ++ow) {
        const int64_t w_start = AdaptiveStartIndex(ow, in_w, out_shape.w);
        const int64_t w_end = AdaptiveEndIndex(ow, in_w, out_shape.w);
        const float val =
            dy_plane[oh * out_shape.w + ow] /
            static_cast<float>((h_end - h_start) * (w_end - w_start));
        for (int64_t ih = h_start; ih < h_end; ++ih) {
          for (int64_t iw = w_start; iw < w_end; ++iw) {
            dx_plane[ih * in_w + iw] += val;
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
