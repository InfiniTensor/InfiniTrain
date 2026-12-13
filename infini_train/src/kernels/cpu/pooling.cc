#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <ostream>
#include <utility>
#include <vector>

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
int64_t ComputePoolOutputDim(int64_t in_size, int64_t kernel_size,
                             int64_t stride, int64_t padding, int64_t dilation,
                             bool ceil_mode) {
  const int64_t effective_k = dilation * (kernel_size - 1) + 1;
  const int64_t num = in_size + 2 * padding - effective_k;
  int64_t out_size = 0;
  if (ceil_mode) {
    out_size =
        (num >= 0) ? ((num + stride - 1) / stride + 1) : (num / stride + 1);
    if ((out_size - 1) * stride >= in_size + padding) {
      --out_size;
    }
  } else {
    CHECK_GE(num, 0) << "Pool output size would be negative";
    out_size = num / stride + 1;
  }
  CHECK_GT(out_size, 0) << "Pool output size must be positive";
  return out_size;
}
}  // namespace

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t kH, int64_t kW, int64_t sH,
    int64_t sW, int64_t pH, int64_t pW, int64_t dH, int64_t dW,
    bool ceil_mode) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H_in = dims[2];
  const int64_t W_in = dims[3];

  const int64_t H_out = ComputePoolOutputDim(H_in, kH, sH, pH, dH, ceil_mode);
  const int64_t W_out = ComputePoolOutputDim(W_in, kW, sW, pW, dW, ceil_mode);

  auto output =
      std::make_shared<Tensor>(std::vector<int64_t>{N, C, H_out, W_out},
                               input->Dtype(), input->GetDevice());
  auto indices =
      std::make_shared<Tensor>(std::vector<int64_t>{N, C, H_out, W_out},
                               DataType::kINT64, input->GetDevice());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        const T *in_ptr = static_cast<const T *>(input->DataPtr());
        T *out_ptr = static_cast<T *>(output->DataPtr());
        int64_t *idx_ptr = static_cast<int64_t *>(indices->DataPtr());

#pragma omp parallel for collapse(2)
        for (int64_t n = 0; n < N; ++n) {
          for (int64_t c = 0; c < C; ++c) {
            const T *x_nc = in_ptr + (n * C + c) * H_in * W_in;
            T *y_nc = out_ptr + (n * C + c) * H_out * W_out;
            int64_t *i_nc = idx_ptr + (n * C + c) * H_out * W_out;

            for (int64_t oh = 0; oh < H_out; ++oh) {
              for (int64_t ow = 0; ow < W_out; ++ow) {
                float max_val = -std::numeric_limits<float>::infinity();
                int64_t max_idx = -1;
                const int64_t h_start = oh * sH - pH;
                const int64_t w_start = ow * sW - pW;
                for (int64_t kh = 0; kh < kH; ++kh) {
                  const int64_t ih = h_start + kh * dH;
                  if (ih < 0 || ih >= H_in) {
                    continue;
                  }
                  for (int64_t kw = 0; kw < kW; ++kw) {
                    const int64_t iw = w_start + kw * dW;
                    if (iw < 0 || iw >= W_in) {
                      continue;
                    }
                    const int64_t flat_hw = ih * W_in + iw;
                    const float val = common::cpu::Cast<float>(x_nc[flat_hw]);
                    if (max_idx == -1 || val > max_val) {
                      max_val = val;
                      max_idx = flat_hw;
                    }
                  }
                }
                y_nc[oh * W_out + ow] = common::cpu::Cast<T>(max_val);
                i_nc[oh * W_out + ow] = max_idx;
              }
            }
          }
        }
      },
      "CPU MaxPool2dForward");

  return {output, indices};
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims, int64_t kH, int64_t kW, int64_t sH,
    int64_t sW, int64_t pH, int64_t pW, int64_t dH, int64_t dW) {
  CHECK_EQ(input_dims.size(), 4);
  const int64_t N = input_dims[0];
  const int64_t C = input_dims[1];
  const int64_t H_in = input_dims[2];
  const int64_t W_in = input_dims[3];
  const int64_t H_out = grad_output->Dims()[2];
  const int64_t W_out = grad_output->Dims()[3];

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        const T *dy_ptr = static_cast<const T *>(grad_output->DataPtr());
        const int64_t *idx_ptr =
            static_cast<const int64_t *>(indices->DataPtr());
        T *dx_ptr = static_cast<T *>(grad_input->DataPtr());

#pragma omp parallel for collapse(2)
        for (int64_t n = 0; n < N; ++n) {
          for (int64_t c = 0; c < C; ++c) {
            const T *dy_nc = dy_ptr + (n * C + c) * H_out * W_out;
            const int64_t *i_nc = idx_ptr + (n * C + c) * H_out * W_out;
            T *dx_nc = dx_ptr + (n * C + c) * H_in * W_in;

            for (int64_t ih = 0; ih < H_in; ++ih) {
              const int64_t h_span = dH * (kH - 1);
              const int64_t oh_min =
                  (ih + pH >= h_span) ? ((ih + pH - h_span + sH - 1) / sH) : 0;
              const int64_t oh_max = std::min(H_out - 1, (ih + pH) / sH);
              for (int64_t iw = 0; iw < W_in; ++iw) {
                const int64_t w_span = dW * (kW - 1);
                const int64_t ow_min = (iw + pW >= w_span)
                                           ? ((iw + pW - w_span + sW - 1) / sW)
                                           : 0;
                const int64_t ow_max = std::min(W_out - 1, (iw + pW) / sW);
                const int64_t flat_hw = ih * W_in + iw;
                float acc = 0.0f;
                for (int64_t oh = oh_min; oh <= oh_max; ++oh) {
                  for (int64_t ow = ow_min; ow <= ow_max; ++ow) {
                    const int64_t out_hw = oh * W_out + ow;
                    if (i_nc[out_hw] == flat_hw) {
                      acc += common::cpu::Cast<float>(dy_nc[out_hw]);
                    }
                  }
                }
                dx_nc[flat_hw] = common::cpu::Cast<T>(acc);
              }
            }
          }
        }
      },
      "CPU MaxPool2dBackward");

  return grad_input;
}

std::shared_ptr<Tensor> AvgPool2dForward(const std::shared_ptr<Tensor> &input,
                                         int64_t kH, int64_t kW, int64_t sH,
                                         int64_t sW, int64_t pH, int64_t pW,
                                         bool ceil_mode,
                                         bool count_include_pad) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H_in = dims[2];
  const int64_t W_in = dims[3];

  const int64_t H_out = ComputePoolOutputDim(H_in, kH, sH, pH, 1, ceil_mode);
  const int64_t W_out = ComputePoolOutputDim(W_in, kW, sW, pW, 1, ceil_mode);

  auto output =
      std::make_shared<Tensor>(std::vector<int64_t>{N, C, H_out, W_out},
                               input->Dtype(), input->GetDevice());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        const T *in_ptr = static_cast<const T *>(input->DataPtr());
        T *out_ptr = static_cast<T *>(output->DataPtr());

#pragma omp parallel for collapse(2)
        for (int64_t n = 0; n < N; ++n) {
          for (int64_t c = 0; c < C; ++c) {
            const T *x_nc = in_ptr + (n * C + c) * H_in * W_in;
            T *y_nc = out_ptr + (n * C + c) * H_out * W_out;
            for (int64_t oh = 0; oh < H_out; ++oh) {
              const int64_t h0_raw = oh * sH - pH;
              const int64_t h1_raw = std::min(h0_raw + kH, H_in + pH);
              const int64_t h0 = std::max<int64_t>(0, h0_raw);
              const int64_t h1 = std::min(H_in, h1_raw);
              for (int64_t ow = 0; ow < W_out; ++ow) {
                const int64_t w0_raw = ow * sW - pW;
                const int64_t w1_raw = std::min(w0_raw + kW, W_in + pW);
                const int64_t w0 = std::max<int64_t>(0, w0_raw);
                const int64_t w1 = std::min(W_in, w1_raw);
                const int64_t pool_size =
                    count_include_pad ? ((h1_raw - h0_raw) * (w1_raw - w0_raw))
                                      : ((h1 - h0) * (w1 - w0));
                float sum = 0.0f;
                for (int64_t ih = h0; ih < h1; ++ih) {
                  for (int64_t iw = w0; iw < w1; ++iw) {
                    sum += common::cpu::Cast<float>(x_nc[ih * W_in + iw]);
                  }
                }
                y_nc[oh * W_out + ow] = common::cpu::Cast<T>(
                    pool_size > 0 ? (sum / pool_size) : 0.0f);
              }
            }
          }
        }
      },
      "CPU AvgPool2dForward");

  return output;
}

std::shared_ptr<Tensor> AvgPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t kH, int64_t kW, int64_t sH,
    int64_t sW, int64_t pH, int64_t pW, bool /*ceil_mode*/,
    bool count_include_pad) {
  CHECK_EQ(input_dims.size(), 4);
  const int64_t N = input_dims[0];
  const int64_t C = input_dims[1];
  const int64_t H_in = input_dims[2];
  const int64_t W_in = input_dims[3];
  const int64_t H_out = grad_output->Dims()[2];
  const int64_t W_out = grad_output->Dims()[3];

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        const T *dy_ptr = static_cast<const T *>(grad_output->DataPtr());
        T *dx_ptr = static_cast<T *>(grad_input->DataPtr());

#pragma omp parallel for collapse(2)
        for (int64_t n = 0; n < N; ++n) {
          for (int64_t c = 0; c < C; ++c) {
            const T *dy_nc = dy_ptr + (n * C + c) * H_out * W_out;
            T *dx_nc = dx_ptr + (n * C + c) * H_in * W_in;
            for (int64_t ih = 0; ih < H_in; ++ih) {
              const int64_t oh_min = (ih + pH >= kH - 1)
                                         ? ((ih + pH - (kH - 1) + sH - 1) / sH)
                                         : 0;
              const int64_t oh_max = std::min(H_out - 1, (ih + pH) / sH);
              for (int64_t iw = 0; iw < W_in; ++iw) {
                const int64_t ow_min =
                    (iw + pW >= kW - 1) ? ((iw + pW - (kW - 1) + sW - 1) / sW)
                                        : 0;
                const int64_t ow_max = std::min(W_out - 1, (iw + pW) / sW);
                float acc = 0.0f;
                for (int64_t oh = oh_min; oh <= oh_max; ++oh) {
                  const int64_t h0_raw = oh * sH - pH;
                  const int64_t h1_raw = std::min(h0_raw + kH, H_in + pH);
                  const int64_t h0 = std::max<int64_t>(0, h0_raw);
                  const int64_t h1 = std::min(H_in, h1_raw);
                  for (int64_t ow = ow_min; ow <= ow_max; ++ow) {
                    const int64_t w0_raw = ow * sW - pW;
                    const int64_t w1_raw = std::min(w0_raw + kW, W_in + pW);
                    const int64_t w0 = std::max<int64_t>(0, w0_raw);
                    const int64_t w1 = std::min(W_in, w1_raw);
                    const int64_t pool_size =
                        count_include_pad
                            ? ((h1_raw - h0_raw) * (w1_raw - w0_raw))
                            : ((h1 - h0) * (w1 - w0));
                    if (pool_size > 0) {
                      acc += common::cpu::Cast<float>(dy_nc[oh * W_out + ow]) /
                             static_cast<float>(pool_size);
                    }
                  }
                }
                dx_nc[ih * W_in + iw] = common::cpu::Cast<T>(acc);
              }
            }
          }
        }
      },
      "CPU AvgPool2dBackward");

  return grad_input;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t out_h, int64_t out_w) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H_in = dims[2];
  const int64_t W_in = dims[3];
  CHECK_GT(out_h, 0);
  CHECK_GT(out_w, 0);

  auto output =
      std::make_shared<Tensor>(std::vector<int64_t>{N, C, out_h, out_w},
                               input->Dtype(), input->GetDevice());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        const T *in_ptr = static_cast<const T *>(input->DataPtr());
        T *out_ptr = static_cast<T *>(output->DataPtr());

#pragma omp parallel for collapse(2)
        for (int64_t n = 0; n < N; ++n) {
          for (int64_t c = 0; c < C; ++c) {
            const T *x_nc = in_ptr + (n * C + c) * H_in * W_in;
            T *y_nc = out_ptr + (n * C + c) * out_h * out_w;
            for (int64_t oh = 0; oh < out_h; ++oh) {
              const int64_t h0 = (oh * H_in) / out_h;
              const int64_t h1 = ((oh + 1) * H_in + out_h - 1) / out_h;
              for (int64_t ow = 0; ow < out_w; ++ow) {
                const int64_t w0 = (ow * W_in) / out_w;
                const int64_t w1 = ((ow + 1) * W_in + out_w - 1) / out_w;
                const int64_t count = (h1 - h0) * (w1 - w0);
                float sum = 0.0f;
                for (int64_t ih = h0; ih < h1; ++ih) {
                  for (int64_t iw = w0; iw < w1; ++iw) {
                    sum += common::cpu::Cast<float>(x_nc[ih * W_in + iw]);
                  }
                }
                y_nc[oh * out_w + ow] =
                    common::cpu::Cast<T>(sum / static_cast<float>(count));
              }
            }
          }
        }
      },
      "CPU AdaptiveAvgPool2dForward");

  return output;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  CHECK_EQ(input_dims.size(), 4);
  const int64_t N = input_dims[0];
  const int64_t C = input_dims[1];
  const int64_t H_in = input_dims[2];
  const int64_t W_in = input_dims[3];
  const int64_t out_h = grad_output->Dims()[2];
  const int64_t out_w = grad_output->Dims()[3];

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        const T *dy_ptr = static_cast<const T *>(grad_output->DataPtr());
        T *dx_ptr = static_cast<T *>(grad_input->DataPtr());

#pragma omp parallel for collapse(2)
        for (int64_t n = 0; n < N; ++n) {
          for (int64_t c = 0; c < C; ++c) {
            const T *dy_nc = dy_ptr + (n * C + c) * out_h * out_w;
            T *dx_nc = dx_ptr + (n * C + c) * H_in * W_in;
            if (out_h == 1 && out_w == 1) {
              const float val = common::cpu::Cast<float>(dy_nc[0]) /
                                static_cast<float>(H_in * W_in);
              const T casted = common::cpu::Cast<T>(val);
              for (int64_t hw = 0; hw < H_in * W_in; ++hw) {
                dx_nc[hw] = casted;
              }
              continue;
            }
            for (int64_t ih = 0; ih < H_in; ++ih) {
              const int64_t oh_min = (ih * out_h) / H_in;
              const int64_t oh_max = ((ih + 1) * out_h - 1) / H_in;
              for (int64_t iw = 0; iw < W_in; ++iw) {
                const int64_t ow_min = (iw * out_w) / W_in;
                const int64_t ow_max = ((iw + 1) * out_w - 1) / W_in;
                float acc = 0.0f;
                for (int64_t oh = oh_min; oh <= oh_max; ++oh) {
                  const int64_t h0 = (oh * H_in) / out_h;
                  const int64_t h1 = ((oh + 1) * H_in + out_h - 1) / out_h;
                  for (int64_t ow = ow_min; ow <= ow_max; ++ow) {
                    const int64_t w0 = (ow * W_in) / out_w;
                    const int64_t w1 = ((ow + 1) * W_in + out_w - 1) / out_w;
                    const int64_t count = (h1 - h0) * (w1 - w0);
                    acc += common::cpu::Cast<float>(dy_nc[oh * out_w + ow]) /
                           static_cast<float>(count);
                  }
                }
                dx_nc[ih * W_in + iw] = common::cpu::Cast<T>(acc);
              }
            }
          }
        }
      },
      "CPU AdaptiveAvgPool2dBackward");

  return grad_input;
}
}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_POOLING_KERNEL(kernel_name)                       \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_POOLING_KERNEL(MaxPool2dForward)
REGISTER_CPU_POOLING_KERNEL(MaxPool2dBackward)
REGISTER_CPU_POOLING_KERNEL(AvgPool2dForward)
REGISTER_CPU_POOLING_KERNEL(AvgPool2dBackward)
REGISTER_CPU_POOLING_KERNEL(AdaptiveAvgPool2dForward)
REGISTER_CPU_POOLING_KERNEL(AdaptiveAvgPool2dBackward)

#undef REGISTER_CPU_POOLING_KERNEL
