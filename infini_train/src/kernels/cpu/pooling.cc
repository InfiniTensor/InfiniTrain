#include "infini_train/include/autograd/pooling.h"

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

int64_t ComputePoolOutDim(int64_t in_dim, int64_t kernel, int64_t stride,
                          int64_t pad, int64_t dilation, bool ceil_mode) {
  const int64_t numer = in_dim + 2 * pad - dilation * (kernel - 1) - 1;
  CHECK_GE(numer, 0) << "Pooling window exceeds padded input size";
  int64_t out_dim =
      ceil_mode ? ((numer + stride - 1) / stride + 1) : (numer / stride + 1);
  if (ceil_mode && (out_dim - 1) * stride >= in_dim + pad) {
    --out_dim;
  }
  CHECK_GT(out_dim, 0);
  return out_dim;
}

inline int64_t AdaptiveStartIndex(int64_t o, int64_t out_sz, int64_t in_sz) {
  return (o * in_sz) / out_sz;
}

inline int64_t AdaptiveEndIndex(int64_t o, int64_t out_sz, int64_t in_sz) {
  return ((o + 1) * in_sz + out_sz - 1) / out_sz;
}

}  // namespace

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, Pool2dParams params) {
  const auto &in_dims = input->Dims();
  CHECK_EQ(in_dims.size(), 4);
  const int64_t n_batch = in_dims[0];
  const int64_t channels = in_dims[1];
  const int64_t in_h = in_dims[2];
  const int64_t in_w = in_dims[3];

  const int64_t out_h =
      ComputePoolOutDim(in_h, params.kernel_h, params.stride_h, params.pad_h,
                        params.dilation_h, params.ceil_mode);
  const int64_t out_w =
      ComputePoolOutDim(in_w, params.kernel_w, params.stride_w, params.pad_w,
                        params.dilation_w, params.ceil_mode);

  const std::vector<int64_t> out_dims = {n_batch, channels, out_h, out_w};
  auto output =
      std::make_shared<Tensor>(out_dims, input->Dtype(), input->GetDevice());
  auto indices =
      std::make_shared<Tensor>(out_dims, DataType::kINT64, input->GetDevice());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        const T *in_ptr = static_cast<const T *>(input->DataPtr());
        T *out_ptr = static_cast<T *>(output->DataPtr());
        int64_t *idx_ptr = static_cast<int64_t *>(indices->DataPtr());
        const int64_t nc = n_batch * channels;
        const int64_t in_hw = in_h * in_w;
        const int64_t out_hw = out_h * out_w;

#pragma omp parallel for
        for (int64_t plane = 0; plane < nc; ++plane) {
          const T *in_plane = in_ptr + plane * in_hw;
          T *out_plane = out_ptr + plane * out_hw;
          int64_t *idx_plane = idx_ptr + plane * out_hw;
          for (int64_t oh = 0; oh < out_h; ++oh) {
            for (int64_t ow = 0; ow < out_w; ++ow) {
              float max_val = -std::numeric_limits<float>::infinity();
              int64_t max_idx = -1;
              for (int64_t kh = 0; kh < params.kernel_h; ++kh) {
                const int64_t ih = oh * params.stride_h - params.pad_h +
                                   kh * params.dilation_h;
                if (ih < 0 || ih >= in_h) {
                  continue;
                }
                for (int64_t kw = 0; kw < params.kernel_w; ++kw) {
                  const int64_t iw = ow * params.stride_w - params.pad_w +
                                     kw * params.dilation_w;
                  if (iw < 0 || iw >= in_w) {
                    continue;
                  }
                  const int64_t cur_idx = ih * in_w + iw;
                  const float val = common::cpu::Cast<float>(in_plane[cur_idx]);
                  if (val > max_val || max_idx < 0) {
                    max_val = val;
                    max_idx = cur_idx;
                  }
                }
              }
              out_plane[oh * out_w + ow] = common::cpu::Cast<T>(max_val);
              idx_plane[oh * out_w + ow] = max_idx;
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
    const std::vector<int64_t> &input_dims, Pool2dParams params) {
  CHECK_EQ(input_dims.size(), 4);
  CHECK_EQ(grad_output->Dims().size(), 4);
  CHECK_EQ(static_cast<int>(indices->Dtype()),
           static_cast<int>(DataType::kINT64));

  const int64_t n_batch = input_dims[0];
  const int64_t channels = input_dims[1];
  const int64_t in_h = input_dims[2];
  const int64_t in_w = input_dims[3];
  const int64_t out_h = grad_output->Dims()[2];
  const int64_t out_w = grad_output->Dims()[3];

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        const T *go_ptr = static_cast<const T *>(grad_output->DataPtr());
        const int64_t *idx_ptr =
            static_cast<const int64_t *>(indices->DataPtr());
        T *gi_ptr = static_cast<T *>(grad_input->DataPtr());
        const int64_t nc = n_batch * channels;
        const int64_t in_hw = in_h * in_w;
        const int64_t out_hw = out_h * out_w;
        const int64_t eff_kh = (params.kernel_h - 1) * params.dilation_h + 1;
        const int64_t eff_kw = (params.kernel_w - 1) * params.dilation_w + 1;

#pragma omp parallel for
        for (int64_t plane = 0; plane < nc; ++plane) {
          const T *go_plane = go_ptr + plane * out_hw;
          const int64_t *idx_plane = idx_ptr + plane * out_hw;
          T *gi_plane = gi_ptr + plane * in_hw;

          for (int64_t ih = 0; ih < in_h; ++ih) {
            const int64_t oh_start =
                (ih + params.pad_h < eff_kh)
                    ? 0
                    : ((ih + params.pad_h - eff_kh) / params.stride_h + 1);
            const int64_t oh_end =
                std::min(out_h, (ih + params.pad_h) / params.stride_h + 1);
            for (int64_t iw = 0; iw < in_w; ++iw) {
              const int64_t ow_start =
                  (iw + params.pad_w < eff_kw)
                      ? 0
                      : ((iw + params.pad_w - eff_kw) / params.stride_w + 1);
              const int64_t ow_end =
                  std::min(out_w, (iw + params.pad_w) / params.stride_w + 1);
              const int64_t target_idx = ih * in_w + iw;
              double sum = 0.0;
              for (int64_t oh = oh_start; oh < oh_end; ++oh) {
                for (int64_t ow = ow_start; ow < ow_end; ++ow) {
                  const int64_t out_offset = oh * out_w + ow;
                  if (idx_plane[out_offset] == target_idx) {
                    sum += static_cast<double>(
                        common::cpu::Cast<float>(go_plane[out_offset]));
                  }
                }
              }
              gi_plane[target_idx] =
                  common::cpu::Cast<T>(static_cast<float>(sum));
            }
          }
        }
      },
      "CPU MaxPool2dBackward");

  return grad_input;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t output_h, int64_t output_w) {
  const auto &in_dims = input->Dims();
  CHECK_EQ(in_dims.size(), 4);
  const int64_t n_batch = in_dims[0];
  const int64_t channels = in_dims[1];
  const int64_t in_h = in_dims[2];
  const int64_t in_w = in_dims[3];

  const std::vector<int64_t> out_dims = {n_batch, channels, output_h, output_w};
  auto output =
      std::make_shared<Tensor>(out_dims, input->Dtype(), input->GetDevice());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        const T *in_ptr = static_cast<const T *>(input->DataPtr());
        T *out_ptr = static_cast<T *>(output->DataPtr());
        const int64_t nc = n_batch * channels;
        const int64_t in_hw = in_h * in_w;
        const int64_t out_hw = output_h * output_w;

        if (output_h == 1 && output_w == 1) {
          const double inv_area = 1.0 / static_cast<double>(in_hw);
#pragma omp parallel for
          for (int64_t plane = 0; plane < nc; ++plane) {
            const T *in_plane = in_ptr + plane * in_hw;
            double acc = 0.0;
            for (int64_t i = 0; i < in_hw; ++i) {
              acc += static_cast<double>(common::cpu::Cast<float>(in_plane[i]));
            }
            out_ptr[plane] =
                common::cpu::Cast<T>(static_cast<float>(acc * inv_area));
          }
          return;
        }

#pragma omp parallel for
        for (int64_t plane = 0; plane < nc; ++plane) {
          const T *in_plane = in_ptr + plane * in_hw;
          T *out_plane = out_ptr + plane * out_hw;
          for (int64_t oh = 0; oh < output_h; ++oh) {
            const int64_t ih0 = AdaptiveStartIndex(oh, output_h, in_h);
            const int64_t ih1 = AdaptiveEndIndex(oh, output_h, in_h);
            const int64_t kh = ih1 - ih0;
            for (int64_t ow = 0; ow < output_w; ++ow) {
              const int64_t iw0 = AdaptiveStartIndex(ow, output_w, in_w);
              const int64_t iw1 = AdaptiveEndIndex(ow, output_w, in_w);
              const int64_t kw = iw1 - iw0;
              double acc = 0.0;
              for (int64_t ih = ih0; ih < ih1; ++ih) {
                for (int64_t iw = iw0; iw < iw1; ++iw) {
                  acc += static_cast<double>(
                      common::cpu::Cast<float>(in_plane[ih * in_w + iw]));
                }
              }
              const double mean = acc / static_cast<double>(kh * kw);
              out_plane[oh * output_w + ow] =
                  common::cpu::Cast<T>(static_cast<float>(mean));
            }
          }
        }
      },
      "CPU AdaptiveAvgPool2dForward");

  return output;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, int64_t output_h,
    int64_t output_w) {
  CHECK_EQ(input_dims.size(), 4);
  const int64_t n_batch = input_dims[0];
  const int64_t channels = input_dims[1];
  const int64_t in_h = input_dims[2];
  const int64_t in_w = input_dims[3];

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        const T *go_ptr = static_cast<const T *>(grad_output->DataPtr());
        T *gi_ptr = static_cast<T *>(grad_input->DataPtr());
        const int64_t nc = n_batch * channels;
        const int64_t in_hw = in_h * in_w;
        const int64_t out_hw = output_h * output_w;

        if (output_h == 1 && output_w == 1) {
          const float inv_area = 1.0f / static_cast<float>(in_hw);
#pragma omp parallel for
          for (int64_t plane = 0; plane < nc; ++plane) {
            const T scaled = common::cpu::Cast<T>(
                common::cpu::Cast<float>(go_ptr[plane]) * inv_area);
            T *gi_plane = gi_ptr + plane * in_hw;
            for (int64_t i = 0; i < in_hw; ++i) {
              gi_plane[i] = scaled;
            }
          }
          return;
        }

#pragma omp parallel for
        for (int64_t plane = 0; plane < nc; ++plane) {
          const T *go_plane = go_ptr + plane * out_hw;
          T *gi_plane = gi_ptr + plane * in_hw;
          for (int64_t ih = 0; ih < in_h; ++ih) {
            const int64_t oh0 = AdaptiveStartIndex(ih, in_h, output_h);
            const int64_t oh1 = AdaptiveEndIndex(ih, in_h, output_h);
            for (int64_t iw = 0; iw < in_w; ++iw) {
              const int64_t ow0 = AdaptiveStartIndex(iw, in_w, output_w);
              const int64_t ow1 = AdaptiveEndIndex(iw, in_w, output_w);
              double acc = 0.0;
              for (int64_t oh = oh0; oh < oh1; ++oh) {
                const int64_t kh = AdaptiveEndIndex(oh, output_h, in_h) -
                                   AdaptiveStartIndex(oh, output_h, in_h);
                for (int64_t ow = ow0; ow < ow1; ++ow) {
                  const int64_t kw = AdaptiveEndIndex(ow, output_w, in_w) -
                                     AdaptiveStartIndex(ow, output_w, in_w);
                  const double dy = static_cast<double>(
                      common::cpu::Cast<float>(go_plane[oh * output_w + ow]));
                  acc += dy / static_cast<double>(kh * kw);
                }
              }
              gi_plane[ih * in_w + iw] =
                  common::cpu::Cast<T>(static_cast<float>(acc));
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
REGISTER_CPU_POOLING_KERNEL(AdaptiveAvgPool2dForward)
REGISTER_CPU_POOLING_KERNEL(AdaptiveAvgPool2dBackward)

#undef REGISTER_CPU_POOLING_KERNEL
