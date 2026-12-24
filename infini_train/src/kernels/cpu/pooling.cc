#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
namespace {

template <typename T>
using ComputeT = std::conditional_t<std::is_same_v<T, double>, double, float>;

inline int64_t AdaptiveStartIndex(int64_t out_idx, int64_t out_size,
                                  int64_t in_size) {
  return (out_idx * in_size) / out_size;
}

inline int64_t AdaptiveEndIndex(int64_t out_idx, int64_t out_size,
                                int64_t in_size) {
  return ((out_idx + 1) * in_size + out_size - 1) / out_size;
}

template <typename T, typename OutIdxT>
void MaxPool2dForwardImpl(const T *in_ptr, T *out_ptr, OutIdxT *idx_ptr,
                          int64_t nc_total, int64_t h_in, int64_t w_in,
                          int64_t h_out, int64_t w_out, int64_t k_h,
                          int64_t k_w, int64_t s_h, int64_t s_w, int64_t p_h,
                          int64_t p_w) {
  const int64_t in_plane = h_in * w_in;
  const int64_t out_plane = h_out * w_out;

#pragma omp parallel for
  for (int64_t nc = 0; nc < nc_total; ++nc) {
    const T *in_nc = in_ptr + nc * in_plane;
    T *out_nc = out_ptr + nc * out_plane;
    OutIdxT *idx_nc = idx_ptr + nc * out_plane;

    for (int64_t oh = 0; oh < h_out; ++oh) {
      const int64_t ih_base = oh * s_h - p_h;
      const int64_t ih_start = std::max<int64_t>(ih_base, 0);
      const int64_t ih_end = std::min<int64_t>(ih_base + k_h, h_in);
      for (int64_t ow = 0; ow < w_out; ++ow) {
        const int64_t iw_base = ow * s_w - p_w;
        const int64_t iw_start = std::max<int64_t>(iw_base, 0);
        const int64_t iw_end = std::min<int64_t>(iw_base + k_w, w_in);

        // Padding is treated as -inf; because padding <= kernel_size / 2,
        // every window contains at least one valid pixel. Strict `>` breaks
        // ties in favor of the smallest flat index.
        int64_t best_idx = ih_start * w_in + iw_start;
        ComputeT<T> best_val = static_cast<ComputeT<T>>(in_nc[best_idx]);
        for (int64_t ih = ih_start; ih < ih_end; ++ih) {
          const int64_t row_off = ih * w_in;
          for (int64_t iw = iw_start; iw < iw_end; ++iw) {
            const int64_t flat_idx = row_off + iw;
            const ComputeT<T> val = static_cast<ComputeT<T>>(in_nc[flat_idx]);
            // Propagate NaN while preserving first-index tie-breaking.
            if (val > best_val || (std::isnan(val) && !std::isnan(best_val))) {
              best_val = val;
              best_idx = flat_idx;
            }
          }
        }

        const int64_t out_off = oh * w_out + ow;
        out_nc[out_off] = in_nc[best_idx];
        idx_nc[out_off] = static_cast<OutIdxT>(best_idx);
      }
    }
  }
}

template <typename T, typename IdxT>
void MaxPool2dBackwardImpl(const T *go_ptr, const IdxT *idx_ptr, T *gi_ptr,
                           int64_t nc_total, int64_t h_in, int64_t w_in,
                           int64_t h_out, int64_t w_out, int64_t k_h,
                           int64_t k_w, int64_t s_h, int64_t s_w, int64_t p_h,
                           int64_t p_w) {
  const int64_t in_plane = h_in * w_in;
  const int64_t out_plane = h_out * w_out;

  // Gather-style backward matches the CUDA kernel's exact summation order
  // without temporary buffers.
#pragma omp parallel for
  for (int64_t nc = 0; nc < nc_total; ++nc) {
    const T *go_nc = go_ptr + nc * out_plane;
    const IdxT *idx_nc = idx_ptr + nc * out_plane;
    T *gi_nc = gi_ptr + nc * in_plane;

    for (int64_t ih = 0; ih < h_in; ++ih) {
      const int64_t oh_start =
          (ih + p_h < k_h) ? 0 : (ih + p_h - k_h) / s_h + 1;
      const int64_t oh_end = std::min((ih + p_h) / s_h + 1, h_out);
      for (int64_t iw = 0; iw < w_in; ++iw) {
        const int64_t ow_start =
            (iw + p_w < k_w) ? 0 : (iw + p_w - k_w) / s_w + 1;
        const int64_t ow_end = std::min((iw + p_w) / s_w + 1, w_out);
        const int64_t flat_in = ih * w_in + iw;

        ComputeT<T> sum = ComputeT<T>(0);
        for (int64_t oh = oh_start; oh < oh_end; ++oh) {
          const int64_t row_off = oh * w_out;
          for (int64_t ow = ow_start; ow < ow_end; ++ow) {
            const int64_t out_off = row_off + ow;
            if (static_cast<int64_t>(idx_nc[out_off]) == flat_in) {
              sum += static_cast<ComputeT<T>>(go_nc[out_off]);
            }
          }
        }
        gi_nc[flat_in] = static_cast<T>(sum);
      }
    }
  }
}

}  // namespace

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t k_h, int64_t k_w, int64_t s_h,
    int64_t s_w, int64_t p_h, int64_t p_w) {
  CHECK_EQ(input->Dims().size(), 4u);
  CHECK_GT(k_h, 0);
  CHECK_GT(k_w, 0);
  CHECK_GT(s_h, 0);
  CHECK_GT(s_w, 0);
  CHECK_GE(p_h, 0);
  CHECK_GE(p_w, 0);
  CHECK_LE(p_h, k_h / 2);
  CHECK_LE(p_w, k_w / 2);
  const int64_t n = input->Dims()[0];
  const int64_t c = input->Dims()[1];
  const int64_t h_in = input->Dims()[2];
  const int64_t w_in = input->Dims()[3];
  const int64_t h_out = (h_in + 2 * p_h - k_h) / s_h + 1;
  const int64_t w_out = (w_in + 2 * p_w - k_w) / s_w + 1;
  CHECK_GT(h_out, 0);
  CHECK_GT(w_out, 0);
  const std::vector<int64_t> out_dims{n, c, h_out, w_out};

  // Indices are intra-plane offsets in [0, h_in * w_in).
  const int64_t in_plane = h_in * w_in;
  const DataType idx_dtype = (in_plane <= std::numeric_limits<int32_t>::max())
                                 ? DataType::kINT32
                                 : DataType::kINT64;
  auto output =
      std::make_shared<Tensor>(out_dims, input->Dtype(), input->GetDevice());
  auto indices =
      std::make_shared<Tensor>(out_dims, idx_dtype, input->GetDevice());

  const int64_t nc_total = n * c;

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [&]<typename T>() {
        const auto *in_ptr = static_cast<const T *>(input->DataPtr());
        auto *out_ptr = static_cast<T *>(output->DataPtr());
        if (idx_dtype == DataType::kINT32) {
          MaxPool2dForwardImpl<T, int32_t>(
              in_ptr, out_ptr, static_cast<int32_t *>(indices->DataPtr()),
              nc_total, h_in, w_in, h_out, w_out, k_h, k_w, s_h, s_w, p_h, p_w);
        } else {
          MaxPool2dForwardImpl<T, int64_t>(
              in_ptr, out_ptr, static_cast<int64_t *>(indices->DataPtr()),
              nc_total, h_in, w_in, h_out, w_out, k_h, k_w, s_h, s_w, p_h, p_w);
        }
      },
      "CPU MaxPool2dForward");

  return {output, indices};
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims, int64_t k_h, int64_t k_w,
    int64_t s_h, int64_t s_w, int64_t p_h, int64_t p_w) {
  CHECK_EQ(input_dims.size(), 4u);
  CHECK_EQ(grad_output->Dims().size(), 4u);
  CHECK_GT(k_h, 0);
  CHECK_GT(k_w, 0);
  CHECK_GT(s_h, 0);
  CHECK_GT(s_w, 0);
  CHECK_GE(p_h, 0);
  CHECK_GE(p_w, 0);
  CHECK_LE(p_h, k_h / 2);
  CHECK_LE(p_w, k_w / 2);
  const int64_t n = input_dims[0];
  const int64_t c = input_dims[1];
  const int64_t h_in = input_dims[2];
  const int64_t w_in = input_dims[3];
  const int64_t h_out = grad_output->Dims()[2];
  const int64_t w_out = grad_output->Dims()[3];
  CHECK(indices->Dims() == grad_output->Dims());
  CHECK(indices->GetDevice() == grad_output->GetDevice());
  CHECK(indices->Dtype() == DataType::kINT32 ||
        indices->Dtype() == DataType::kINT64);

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  const int64_t nc_total = n * c;

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [&]<typename T>() {
        const auto *go_ptr = static_cast<const T *>(grad_output->DataPtr());
        auto *gi_ptr = static_cast<T *>(grad_input->DataPtr());
        if (indices->Dtype() == DataType::kINT32) {
          MaxPool2dBackwardImpl<T, int32_t>(
              go_ptr, static_cast<const int32_t *>(indices->DataPtr()), gi_ptr,
              nc_total, h_in, w_in, h_out, w_out, k_h, k_w, s_h, s_w, p_h, p_w);
        } else {
          MaxPool2dBackwardImpl<T, int64_t>(
              go_ptr, static_cast<const int64_t *>(indices->DataPtr()), gi_ptr,
              nc_total, h_in, w_in, h_out, w_out, k_h, k_w, s_h, s_w, p_h, p_w);
        }
      },
      "CPU MaxPool2dBackward");

  return grad_input;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, int64_t h_out, int64_t w_out) {
  CHECK_EQ(input->Dims().size(), 4u);
  const int64_t n = input->Dims()[0];
  const int64_t c = input->Dims()[1];
  const int64_t h_in = input->Dims()[2];
  const int64_t w_in = input->Dims()[3];
  CHECK_GT(h_out, 0);
  CHECK_GT(w_out, 0);

  auto output =
      std::make_shared<Tensor>(std::vector<int64_t>{n, c, h_out, w_out},
                               input->Dtype(), input->GetDevice());

  const int64_t nc_total = n * c;
  const int64_t in_plane = h_in * w_in;
  const int64_t out_plane = h_out * w_out;

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [&]<typename T>() {
        const auto *in_ptr = static_cast<const T *>(input->DataPtr());
        auto *out_ptr = static_cast<T *>(output->DataPtr());

        if (h_out == 1 && w_out == 1) {
          const double denom = static_cast<double>(in_plane);
#pragma omp parallel for
          for (int64_t nc = 0; nc < nc_total; ++nc) {
            const T *in_nc = in_ptr + nc * in_plane;
            double sum = 0.0;
            for (int64_t i = 0; i < in_plane; ++i) {
              sum += static_cast<double>(in_nc[i]);
            }
            out_ptr[nc] = static_cast<T>(sum / denom);
          }
          return;
        }

#pragma omp parallel for
        for (int64_t nc = 0; nc < nc_total; ++nc) {
          const T *in_nc = in_ptr + nc * in_plane;
          T *out_nc = out_ptr + nc * out_plane;
          for (int64_t oh = 0; oh < h_out; ++oh) {
            const int64_t ih0 = AdaptiveStartIndex(oh, h_out, h_in);
            const int64_t ih1 = AdaptiveEndIndex(oh, h_out, h_in);
            for (int64_t ow = 0; ow < w_out; ++ow) {
              const int64_t iw0 = AdaptiveStartIndex(ow, w_out, w_in);
              const int64_t iw1 = AdaptiveEndIndex(ow, w_out, w_in);
              double sum = 0.0;
              for (int64_t ih = ih0; ih < ih1; ++ih) {
                const int64_t row_off = ih * w_in;
                for (int64_t iw = iw0; iw < iw1; ++iw) {
                  sum += static_cast<double>(in_nc[row_off + iw]);
                }
              }
              const int64_t count = (ih1 - ih0) * (iw1 - iw0);
              out_nc[oh * w_out + ow] =
                  static_cast<T>(sum / static_cast<double>(count));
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
  CHECK_EQ(grad_output->Dims().size(), 4u);
  CHECK_EQ(input_dims.size(), 4u);
  CHECK_EQ(grad_output->Dims()[0], input_dims[0]);
  CHECK_EQ(grad_output->Dims()[1], input_dims[1]);

  const int64_t n = input_dims[0];
  const int64_t c = input_dims[1];
  const int64_t h_in = input_dims[2];
  const int64_t w_in = input_dims[3];
  const int64_t h_out = grad_output->Dims()[2];
  const int64_t w_out = grad_output->Dims()[3];

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  const int64_t nc_total = n * c;
  const int64_t in_plane = h_in * w_in;
  const int64_t out_plane = h_out * w_out;

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [&]<typename T>() {
        const auto *go_ptr = static_cast<const T *>(grad_output->DataPtr());
        auto *gi_ptr = static_cast<T *>(grad_input->DataPtr());

        if (h_out == 1 && w_out == 1) {
          const ComputeT<T> denom = static_cast<ComputeT<T>>(in_plane);
#pragma omp parallel for
          for (int64_t nc = 0; nc < nc_total; ++nc) {
            const T val =
                static_cast<T>(static_cast<ComputeT<T>>(go_ptr[nc]) / denom);
            T *gi_nc = gi_ptr + nc * in_plane;
            std::fill(gi_nc, gi_nc + in_plane, val);
          }
          return;
        }

#pragma omp parallel for
        for (int64_t nc = 0; nc < nc_total; ++nc) {
          const T *go_nc = go_ptr + nc * out_plane;
          T *gi_nc = gi_ptr + nc * in_plane;
          for (int64_t ih = 0; ih < h_in; ++ih) {
            // Exact inverse of [AdaptiveStartIndex(o), AdaptiveEndIndex(o)):
            // output bin o covers input pixel i iff floor(i*O/I) <= o <=
            // floor(((i+1)*O - 1)/I).
            const int64_t oh_start = (ih * h_out) / h_in;
            const int64_t oh_end = ((ih + 1) * h_out - 1) / h_in + 1;
            for (int64_t iw = 0; iw < w_in; ++iw) {
              const int64_t ow_start = (iw * w_out) / w_in;
              const int64_t ow_end = ((iw + 1) * w_out - 1) / w_in + 1;

              double sum = 0.0;
              for (int64_t oh = oh_start; oh < oh_end; ++oh) {
                const int64_t kh = AdaptiveEndIndex(oh, h_out, h_in) -
                                   AdaptiveStartIndex(oh, h_out, h_in);
                const int64_t row_off = oh * w_out;
                for (int64_t ow = ow_start; ow < ow_end; ++ow) {
                  const int64_t kw = AdaptiveEndIndex(ow, w_out, w_in) -
                                     AdaptiveStartIndex(ow, w_out, w_in);
                  sum += static_cast<double>(go_nc[row_off + ow]) /
                         static_cast<double>(kh * kw);
                }
              }
              gi_nc[ih * w_in + iw] = static_cast<T>(sum);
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
