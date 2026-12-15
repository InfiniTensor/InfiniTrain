#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/common/conv2d.h"
#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::kernels::cuda {
namespace {
constexpr int kThreads = 256;
constexpr int kMaxGridYZ = 65535;

template <typename T>
__device__ float ConvToFloat(T value) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return __bfloat162float(value);
  } else {
    return value;
  }
}

template <typename T>
__device__ T ConvFromFloat(float value) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return __float2bfloat16(value);
  } else {
    return value;
  }
}

cudaStream_t ConvStream(Device device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

int SpatialThreads(int64_t spatial) {
  if (spatial <= 32) return 32;
  if (spatial <= 64) return 64;
  if (spatial <= 128) return 128;
  return kThreads;
}

int Blocks1D(int64_t count, int max_blocks = 4096, int threads = kThreads) {
  return static_cast<int>(
      std::min<int64_t>((count + threads - 1) / threads, max_blocks));
}

// The public Conv2d API currently fixes dilation to one.
bool IsDense3x3S1P1(const Conv2dGeometry &s) {
  return s.kernel_h == 3 && s.kernel_w == 3 && s.stride_h == 1 &&
         s.stride_w == 1 && s.pad_h == 1 && s.pad_w == 1 && s.groups == 1;
}

// Columns are [C * 9, N * H * W], including the batch dimension in each row.
template <typename T>
__global__ void Im2Col3x3S1P1Kernel(const T *__restrict__ input,
                                    T *__restrict__ columns, Conv2dGeometry s) {
  const int height = static_cast<int>(s.height);
  const int width = static_cast<int>(s.width);
  for (int64_t batch = blockIdx.z; batch < s.batch; batch += gridDim.z) {
    for (int64_t channel = blockIdx.y; channel < s.in_channels;
         channel += gridDim.y) {
      const T *source = input + (batch * s.in_channels + channel) * s.spatial;
      for (int64_t pos =
               static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           pos < s.spatial;
           pos += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int h = static_cast<int>(pos) / width;
        const int w = static_cast<int>(pos) - h * width;
#pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
          const int ih = h + kh - 1;
#pragma unroll
          for (int kw = 0; kw < 3; ++kw) {
            const int iw = w + kw - 1;
            const int64_t row = channel * 9 + kh * 3 + kw;
            columns[row * s.columns + batch * s.spatial + pos] =
                (static_cast<unsigned>(ih) < static_cast<unsigned>(height) &&
                 static_cast<unsigned>(iw) < static_cast<unsigned>(width))
                    ? source[static_cast<int64_t>(ih) * width + iw]
                    : ConvFromFloat<T>(0.0f);
          }
        }
      }
    }
  }
}

template <typename T>
__global__ void Col2Im3x3S1P1Kernel(const T *__restrict__ columns,
                                    T *__restrict__ input, Conv2dGeometry s) {
  const int height = static_cast<int>(s.height);
  const int width = static_cast<int>(s.width);
  for (int64_t batch = blockIdx.z; batch < s.batch; batch += gridDim.z) {
    for (int64_t channel = blockIdx.y; channel < s.in_channels;
         channel += gridDim.y) {
      T *destination = input + (batch * s.in_channels + channel) * s.spatial;
      for (int64_t pos =
               static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           pos < s.spatial;
           pos += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int h = static_cast<int>(pos) / width;
        const int w = static_cast<int>(pos) - h * width;
        float sum = 0.0f;
#pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
          const int oh = h + 1 - kh;
#pragma unroll
          for (int kw = 0; kw < 3; ++kw) {
            const int ow = w + 1 - kw;
            if (static_cast<unsigned>(oh) < static_cast<unsigned>(height) &&
                static_cast<unsigned>(ow) < static_cast<unsigned>(width)) {
              const int64_t row = channel * 9 + kh * 3 + kw;
              sum +=
                  ConvToFloat(columns[row * s.columns + batch * s.spatial +
                                      static_cast<int64_t>(oh) * width + ow]);
            }
          }
        }
        destination[pos] = ConvFromFloat<T>(sum);
      }
    }
  }
}

// 3D-grid Im2Col: x over columns (batch * spatial), y over receptive, z over
// groups. Uses 32-bit integer arithmetic where safe to avoid expensive 64-bit
// integer divisions per element.
template <typename T>
__global__ void Im2ColKernel(const T *__restrict__ input,
                             T *__restrict__ columns, Conv2dGeometry s) {
  const int spatial = static_cast<int>(s.spatial);
  const int output_w = static_cast<int>(s.output_w);
  const int height = static_cast<int>(s.height);
  const int width = static_cast<int>(s.width);
  const int stride_h = static_cast<int>(s.stride_h);
  const int stride_w = static_cast<int>(s.stride_w);
  const int pad_h = static_cast<int>(s.pad_h);
  const int pad_w = static_cast<int>(s.pad_w);
  const int kernel_h = static_cast<int>(s.kernel_h);
  const int kernel_w = static_cast<int>(s.kernel_w);
  const int k_hw = kernel_h * kernel_w;
  const int in_channels = static_cast<int>(s.in_channels);
  const int channels_per_group = static_cast<int>(s.channels_per_group);
  const int64_t hw = static_cast<int64_t>(height) * width;

  for (int64_t group = blockIdx.z; group < s.groups; group += gridDim.z) {
    for (int64_t row = blockIdx.y; row < s.receptive; row += gridDim.y) {
      const int row_i = static_cast<int>(row);
      const int c_in_group = row_i / k_hw;
      const int k_rem = row_i - c_in_group * k_hw;
      const int kh = k_rem / kernel_w;
      const int kw = k_rem - kh * kernel_w;
      const int channel =
          static_cast<int>(group) * channels_per_group + c_in_group;
      T *dst_row = columns + (group * s.receptive + row) * s.columns;

      for (int64_t col =
               static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           col < s.columns;
           col += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const int col_i = static_cast<int>(col);
        const int batch = col_i / spatial;
        const int pos = col_i - batch * spatial;
        const int oh = pos / output_w;
        const int ow = pos - oh * output_w;
        const int ih = oh * stride_h - pad_h + kh;
        const int iw = ow * stride_w - pad_w + kw;
        dst_row[col] =
            (static_cast<unsigned>(ih) < static_cast<unsigned>(height) &&
             static_cast<unsigned>(iw) < static_cast<unsigned>(width))
                ? input[(static_cast<int64_t>(batch) * in_channels + channel) *
                            hw +
                        static_cast<int64_t>(ih) * width + iw]
                : T(0.0f);
      }
    }
  }
}

// 3D-grid Col2Im: x over input H*W, y over in_channels, z over batch.
template <typename T>
__global__ void Col2ImKernel(const T *__restrict__ columns,
                             T *__restrict__ input, Conv2dGeometry s) {
  const int height = static_cast<int>(s.height);
  const int width = static_cast<int>(s.width);
  const int hw = height * width;
  const int output_h = static_cast<int>(s.output_h);
  const int output_w = static_cast<int>(s.output_w);
  const int spatial = static_cast<int>(s.spatial);
  const int stride_h = static_cast<int>(s.stride_h);
  const int stride_w = static_cast<int>(s.stride_w);
  const int pad_h = static_cast<int>(s.pad_h);
  const int pad_w = static_cast<int>(s.pad_w);
  const int kernel_h = static_cast<int>(s.kernel_h);
  const int kernel_w = static_cast<int>(s.kernel_w);
  const int channels_per_group = static_cast<int>(s.channels_per_group);
  const bool unit_stride = (stride_h == 1 && stride_w == 1);

  for (int64_t batch = blockIdx.z; batch < s.batch; batch += gridDim.z) {
    for (int64_t channel = blockIdx.y; channel < s.in_channels;
         channel += gridDim.y) {
      const int ch_i = static_cast<int>(channel);
      const int group = ch_i / channels_per_group;
      const int c_in_group = ch_i - group * channels_per_group;
      const int64_t base_row =
          static_cast<int64_t>(group) * s.receptive +
          static_cast<int64_t>(c_in_group) * kernel_h * kernel_w;
      const int64_t batch_col_offset = batch * spatial;
      T *dst = input + (batch * s.in_channels + channel) * hw;

      for (int pos = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
           pos < hw; pos += static_cast<int>(blockDim.x) * gridDim.x) {
        const int ih = pos / width;
        const int iw = pos - ih * width;
        float sum = 0.0f;
        if (unit_stride) {
          for (int kh = 0; kh < kernel_h; ++kh) {
            const int oh = ih + pad_h - kh;
            if (static_cast<unsigned>(oh) >= static_cast<unsigned>(output_h)) {
              continue;
            }
            const int64_t row_h =
                base_row + static_cast<int64_t>(kh) * kernel_w;
            const int64_t col_h =
                batch_col_offset + static_cast<int64_t>(oh) * output_w;
            for (int kw = 0; kw < kernel_w; ++kw) {
              const int ow = iw + pad_w - kw;
              if (static_cast<unsigned>(ow) < static_cast<unsigned>(output_w)) {
                sum += static_cast<float>(
                    columns[(row_h + kw) * s.columns + col_h + ow]);
              }
            }
          }
        } else {
          for (int kh = 0; kh < kernel_h; ++kh) {
            const int h = ih + pad_h - kh;
            if (h < 0 || h % stride_h != 0) {
              continue;
            }
            const int oh = h / stride_h;
            if (oh >= output_h) {
              continue;
            }
            const int64_t row_h =
                base_row + static_cast<int64_t>(kh) * kernel_w;
            const int64_t col_h =
                batch_col_offset + static_cast<int64_t>(oh) * output_w;
            for (int kw = 0; kw < kernel_w; ++kw) {
              const int w = iw + pad_w - kw;
              if (w < 0 || w % stride_w != 0) {
                continue;
              }
              const int ow = w / stride_w;
              if (ow < output_w) {
                sum += static_cast<float>(
                    columns[(row_h + kw) * s.columns + col_h + ow]);
              }
            }
          }
        }
        dst[pos] = ConvFromFloat<T>(sum);
      }
    }
  }
}

// 3D-grid ReorderOutput: x over spatial, y over out_channels, z over batch.
// Zero integer divisions per element.
template <bool Pack, typename T>
__global__ void ReorderOutputKernel(const T *__restrict__ source,
                                    T *__restrict__ destination,
                                    const T *__restrict__ bias,
                                    Conv2dGeometry s) {
  for (int64_t batch = blockIdx.z; batch < s.batch; batch += gridDim.z) {
    for (int64_t channel = blockIdx.y; channel < s.out_channels;
         channel += gridDim.y) {
      const float b_val =
          (!Pack && bias) ? static_cast<float>(bias[channel]) : 0.0f;
      const int64_t nchw_base = (batch * s.out_channels + channel) * s.spatial;
      const int64_t packed_base = channel * s.columns + batch * s.spatial;
      for (int64_t pos =
               static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           pos < s.spatial;
           pos += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        if constexpr (Pack) {
          destination[packed_base + pos] = source[nchw_base + pos];
        } else {
          destination[nchw_base + pos] =
              ConvFromFloat<T>(ConvToFloat(source[packed_base + pos]) + b_val);
        }
      }
    }
  }
}

template <typename T>
__global__ void AddBiasNCHWKernel(T *__restrict__ output,
                                  const T *__restrict__ bias,
                                  int64_t out_channels, int64_t spatial,
                                  int64_t batch) {
  for (int64_t n = blockIdx.z; n < batch; n += gridDim.z) {
    for (int64_t c = blockIdx.y; c < out_channels; c += gridDim.y) {
      const float b_val = static_cast<float>(bias[c]);
      T *row = output + (n * out_channels + c) * spatial;
      for (int64_t pos =
               static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           pos < spatial; pos += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        row[pos] = ConvFromFloat<T>(ConvToFloat(row[pos]) + b_val);
      }
    }
  }
}

template <typename T>
__global__ void BiasGradientKernel(const T *gradient, T *bias,
                                   int64_t columns) {
  float sum = 0.0f;
  for (int64_t index = threadIdx.x; index < columns; index += blockDim.x) {
    sum += static_cast<float>(
        gradient[static_cast<int64_t>(blockIdx.x) * columns + index]);
  }
  using Reduction = cub::BlockReduce<float, kThreads>;
  __shared__ typename Reduction::TempStorage temporary;
  const float reduced = Reduction(temporary).Sum(sum);
  if (threadIdx.x == 0) {
    bias[blockIdx.x] = ConvFromFloat<T>(reduced);
  }
}

template <typename T>
__global__ void PackPointwiseInputKernel(const T *input, T *packed,
                                         int64_t channels, int64_t spatial,
                                         int64_t batch) {
  for (int64_t n = blockIdx.z; n < batch; n += gridDim.z) {
    for (int64_t c = blockIdx.y; c < channels; c += gridDim.y) {
      const T *source = input + (n * channels + c) * spatial;
      T *destination = packed + c * (batch * spatial) + n * spatial;
      for (int64_t position =
               static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           position < spatial;
           position += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        destination[position] = source[position];
      }
    }
  }
}

template <typename T>
std::shared_ptr<Tensor> MakeColumns(const std::shared_ptr<Tensor> &input,
                                    const Conv2dGeometry &s) {
  auto columns = std::make_shared<Tensor>(
      std::vector<int64_t>{s.groups, s.receptive, s.columns}, input->Dtype(),
      input->GetDevice());
  if (IsDense3x3S1P1(s)) {
    const int threads = SpatialThreads(s.spatial);
    const dim3 grid(
        Blocks1D(s.spatial, 1024, threads),
        static_cast<unsigned>(std::min<int64_t>(s.in_channels, kMaxGridYZ)),
        static_cast<unsigned>(std::min<int64_t>(s.batch, kMaxGridYZ)));
    Im2Col3x3S1P1Kernel<<<grid, threads, 0, ConvStream(input->GetDevice())>>>(
        static_cast<const T *>(input->DataPtr()),
        static_cast<T *>(columns->DataPtr()), s);
  } else {
    const dim3 grid(
        Blocks1D(s.columns, 1024),
        static_cast<unsigned>(std::min<int64_t>(s.receptive, kMaxGridYZ)),
        static_cast<unsigned>(std::min<int64_t>(s.groups, kMaxGridYZ)));
    Im2ColKernel<<<grid, kThreads, 0, ConvStream(input->GetDevice())>>>(
        static_cast<const T *>(input->DataPtr()),
        static_cast<T *>(columns->DataPtr()), s);
  }
  CUDA_CHECK(cudaGetLastError());
  return columns;
}

// Row-major C = op(A) * op(B), with one contiguous matrix per group.
void GroupedMatmul(const std::shared_ptr<Tensor> &a,
                   const std::shared_ptr<Tensor> &b,
                   const std::shared_ptr<Tensor> &output, bool transpose_a,
                   bool transpose_b, int64_t m, int64_t n, int64_t k,
                   int64_t groups) {
  const auto device = output->GetDevice();
  Dispatcher::Instance().Call<void>(
      {device.type(), "Gemm"}, device,
      GemmParams{
          .trans_a = transpose_b ? GemmTranspose::kTranspose
                                 : GemmTranspose::kNoTranspose,
          .trans_b = transpose_a ? GemmTranspose::kTranspose
                                 : GemmTranspose::kNoTranspose,
          .m = static_cast<int>(n),
          .n = static_cast<int>(m),
          .k = static_cast<int>(k),
          .A = b->DataPtr(),
          .lda = static_cast<int>(transpose_b ? k : n),
          .B = a->DataPtr(),
          .ldb = static_cast<int>(transpose_a ? m : k),
          .C = output->DataPtr(),
          .ldc = static_cast<int>(n),
          .alpha = 1.0f,
          .beta = 0.0f,
          .batch_count = static_cast<int>(groups),
          .stride_a = groups > 1 ? k * n : 0,
          .stride_b = groups > 1 ? m * k : 0,
          .stride_c = groups > 1 ? m * n : 0,
          .input_dtype = a->Dtype(),
          .output_dtype = output->Dtype(),
      });
}

bool IsPointwise1x1(const Conv2dGeometry &s, int64_t groups) {
  return groups == 1 && s.kernel_h == 1 && s.kernel_w == 1 && s.stride_h == 1 &&
         s.stride_w == 1 && s.pad_h == 0 && s.pad_w == 0;
}

}  // namespace

template <typename T>
std::shared_ptr<Tensor> Conv2dForwardImpl(const std::shared_ptr<Tensor> &input,
                                          const std::shared_ptr<Tensor> &weight,
                                          const std::shared_ptr<Tensor> &bias,
                                          std::array<int64_t, 2> stride,
                                          std::array<int64_t, 2> padding,
                                          int64_t groups) {
  const Conv2dGeometry s(input, weight, stride, padding, groups);
  ValidateConv2dBias(input, bias, s.out_channels);
  const auto device = input->GetDevice();
  const auto stream = ConvStream(device);

  if (IsPointwise1x1(s, groups)) {
    auto output =
        std::make_shared<Tensor>(s.OutputDims(), input->Dtype(), device);
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = GemmTranspose::kNoTranspose,
            .trans_b = GemmTranspose::kNoTranspose,
            .m = static_cast<int>(s.spatial),
            .n = static_cast<int>(s.out_channels),
            .k = static_cast<int>(s.in_channels),
            .A = input->DataPtr(),
            .lda = static_cast<int>(s.spatial),
            .B = weight->DataPtr(),
            .ldb = static_cast<int>(s.in_channels),
            .C = output->DataPtr(),
            .ldc = static_cast<int>(s.spatial),
            .alpha = 1.0f,
            .beta = 0.0f,
            .batch_count = static_cast<int>(s.batch),
            .stride_a = s.batch > 1 ? s.in_channels * s.spatial : 0,
            .stride_b = 0,
            .stride_c = s.batch > 1 ? s.out_channels * s.spatial : 0,
            .input_dtype = input->Dtype(),
            .output_dtype = input->Dtype(),
        });
    if (bias) {
      const dim3 grid(
          Blocks1D(s.spatial, 1024),
          static_cast<unsigned>(std::min<int64_t>(s.out_channels, kMaxGridYZ)),
          static_cast<unsigned>(std::min<int64_t>(s.batch, kMaxGridYZ)));
      AddBiasNCHWKernel<<<grid, kThreads, 0, stream>>>(
          static_cast<T *>(output->DataPtr()),
          static_cast<const T *>(bias->DataPtr()), s.out_channels, s.spatial,
          s.batch);
      CUDA_CHECK(cudaGetLastError());
    }
    return output;
  }

  const auto columns = MakeColumns<T>(input, s);
  auto packed = std::make_shared<Tensor>(
      std::vector<int64_t>{s.out_channels, s.columns}, input->Dtype(), device);
  GroupedMatmul(weight, columns, packed, false, false, s.outputs_per_group,
                s.columns, s.receptive, groups);
  auto output =
      std::make_shared<Tensor>(s.OutputDims(), input->Dtype(), device);
  const int r_threads = SpatialThreads(s.spatial);
  const dim3 reorder_grid(
      Blocks1D(s.spatial, 1024, r_threads),
      static_cast<unsigned>(std::min<int64_t>(s.out_channels, kMaxGridYZ)),
      static_cast<unsigned>(std::min<int64_t>(s.batch, kMaxGridYZ)));
  ReorderOutputKernel<false, T><<<reorder_grid, r_threads, 0, stream>>>(
      static_cast<const T *>(packed->DataPtr()),
      static_cast<T *>(output->DataPtr()),
      bias ? static_cast<const T *>(bias->DataPtr()) : nullptr, s);
  CUDA_CHECK(cudaGetLastError());
  return output;
}

template <typename T>
std::vector<std::shared_ptr<Tensor>> Conv2dBackwardImpl(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, std::array<int64_t, 2> stride,
    std::array<int64_t, 2> padding, int64_t groups,
    std::array<bool, 3> requested) {
  const Conv2dGeometry s(input, weight, stride, padding, groups);
  ValidateConv2dGradient(input, grad_output, s);
  const auto device = input->GetDevice();
  const auto stream = ConvStream(device);
  std::vector<std::shared_ptr<Tensor>> result(3);

  const bool is_1x1 = IsPointwise1x1(s, groups);

  if (is_1x1 && requested[0]) {
    auto grad_input =
        std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = GemmTranspose::kNoTranspose,
            .trans_b = GemmTranspose::kTranspose,
            .m = static_cast<int>(s.spatial),
            .n = static_cast<int>(s.in_channels),
            .k = static_cast<int>(s.out_channels),
            .A = grad_output->DataPtr(),
            .lda = static_cast<int>(s.spatial),
            .B = weight->DataPtr(),
            .ldb = static_cast<int>(s.in_channels),
            .C = grad_input->DataPtr(),
            .ldc = static_cast<int>(s.spatial),
            .alpha = 1.0f,
            .beta = 0.0f,
            .batch_count = static_cast<int>(s.batch),
            .stride_a = s.batch > 1 ? s.out_channels * s.spatial : 0,
            .stride_b = 0,
            .stride_c = s.batch > 1 ? s.in_channels * s.spatial : 0,
            .input_dtype = input->Dtype(),
            .output_dtype = input->Dtype(),
        });
    result[0] = grad_input;
  }

  const bool need_packed =
      (!is_1x1 && requested[0]) || requested[1] || requested[2];
  std::shared_ptr<Tensor> packed;
  if (need_packed) {
    packed = std::make_shared<Tensor>(
        std::vector<int64_t>{s.out_channels, s.columns}, input->Dtype(),
        device);
    const int p_threads = SpatialThreads(s.spatial);
    const dim3 pack_grid(
        Blocks1D(s.spatial, 1024, p_threads),
        static_cast<unsigned>(std::min<int64_t>(s.out_channels, kMaxGridYZ)),
        static_cast<unsigned>(std::min<int64_t>(s.batch, kMaxGridYZ)));
    ReorderOutputKernel<true, T><<<pack_grid, p_threads, 0, stream>>>(
        static_cast<const T *>(grad_output->DataPtr()),
        static_cast<T *>(packed->DataPtr()), nullptr, s);
    CUDA_CHECK(cudaGetLastError());
  }

  if (!is_1x1 && requested[0]) {
    auto grad_columns = std::make_shared<Tensor>(
        std::vector<int64_t>{s.groups, s.receptive, s.columns}, input->Dtype(),
        device);
    GroupedMatmul(weight, packed, grad_columns, true, false, s.receptive,
                  s.columns, s.outputs_per_group, groups);
    auto grad_input =
        std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
    const int c_threads = SpatialThreads(s.height * s.width);
    const dim3 col2im_grid(
        Blocks1D(s.height * s.width, 1024, c_threads),
        static_cast<unsigned>(std::min<int64_t>(s.in_channels, kMaxGridYZ)),
        static_cast<unsigned>(std::min<int64_t>(s.batch, kMaxGridYZ)));
    if (IsDense3x3S1P1(s)) {
      Col2Im3x3S1P1Kernel<<<col2im_grid, c_threads, 0, stream>>>(
          static_cast<const T *>(grad_columns->DataPtr()),
          static_cast<T *>(grad_input->DataPtr()), s);
    } else {
      Col2ImKernel<<<col2im_grid, c_threads, 0, stream>>>(
          static_cast<const T *>(grad_columns->DataPtr()),
          static_cast<T *>(grad_input->DataPtr()), s);
    }
    CUDA_CHECK(cudaGetLastError());
    result[0] = grad_input;
  }
  if (requested[1]) {
    std::shared_ptr<Tensor> columns;
    if (is_1x1) {
      columns = std::make_shared<Tensor>(
          std::vector<int64_t>{s.in_channels, s.columns}, input->Dtype(),
          device);
      const int p_threads = SpatialThreads(s.spatial);
      const dim3 pack_grid(
          Blocks1D(s.spatial, 1024, p_threads),
          static_cast<unsigned>(std::min<int64_t>(s.in_channels, kMaxGridYZ)),
          static_cast<unsigned>(std::min<int64_t>(s.batch, kMaxGridYZ)));
      PackPointwiseInputKernel<<<pack_grid, p_threads, 0, stream>>>(
          static_cast<const T *>(input->DataPtr()),
          static_cast<T *>(columns->DataPtr()), s.in_channels, s.spatial,
          s.batch);
      CUDA_CHECK(cudaGetLastError());
    } else {
      columns = MakeColumns<T>(input, s);
    }
    auto grad_weight =
        std::make_shared<Tensor>(weight->Dims(), input->Dtype(), device);
    GroupedMatmul(packed, columns, grad_weight, false, true,
                  s.outputs_per_group, s.receptive, s.columns, groups);
    result[1] = grad_weight;
  }
  if (requested[2]) {
    auto grad_bias = std::make_shared<Tensor>(
        std::vector<int64_t>{s.out_channels}, input->Dtype(), device);
    BiasGradientKernel<<<s.out_channels, kThreads, 0, stream>>>(
        static_cast<const T *>(packed->DataPtr()),
        static_cast<T *>(grad_bias->DataPtr()), s.columns);
    CUDA_CHECK(cudaGetLastError());
    result[2] = grad_bias;
  }
  return result;
}
std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      std::array<int64_t, 2> stride,
                                      std::array<int64_t, 2> padding,
                                      int64_t groups) {
  if (input->Dtype() == DataType::kBFLOAT16) {
    return Conv2dForwardImpl<__nv_bfloat16>(input, weight, bias, stride,
                                            padding, groups);
  }
  return Conv2dForwardImpl<float>(input, weight, bias, stride, padding, groups);
}

std::vector<std::shared_ptr<Tensor>> Conv2dBackward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, std::array<int64_t, 2> stride,
    std::array<int64_t, 2> padding, int64_t groups,
    std::array<bool, 3> requested) {
  if (input->Dtype() == DataType::kBFLOAT16) {
    return Conv2dBackwardImpl<__nv_bfloat16>(input, weight, grad_output, stride,
                                             padding, groups, requested);
  }
  return Conv2dBackwardImpl<float>(input, weight, grad_output, stride, padding,
                                   groups, requested);
}

}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, Conv2dForward,
                infini_train::kernels::cuda::Conv2dForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, Conv2dBackward,
                infini_train::kernels::cuda::Conv2dBackward)
