#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "infini_train/include/common/common.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/strided_index.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

namespace {

constexpr int kMaxDims = 8;

__device__ __forceinline__ int64_t DecomposeOffset(int64_t linear,
                                                   const int64_t *dims,
                                                   const int64_t *strides,
                                                   int ndim) {
  int64_t offset = 0;
  for (int d = ndim - 1; d >= 0; --d) {
    const int64_t i = linear % dims[d];
    linear /= dims[d];
    offset += i * strides[d];
  }
  return offset;
}

// 逐元素跨步拷贝：T 为与元素等宽的整数类型（1/2/4/8/16 字节），因此每个元素
// 只需一次对齐访问，而不是按字节循环。
// kSrcContiguous / kDstContiguous 为真时可省掉对应一侧的下标分解。
template <typename T, bool kSrcContiguous, bool kDstContiguous>
__global__ void StridedCopyKernel(const char *src, char *dst,
                                  common::cuda::StridedMeta src_meta,
                                  common::cuda::StridedMeta dst_meta,
                                  int64_t numel) {
  constexpr int64_t kItemSize = static_cast<int64_t>(sizeof(T));
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < numel; i += step) {
    const int64_t s_off =
        kSrcContiguous ? i : common::cuda::StridedOffset(i, src_meta);
    const int64_t d_off =
        kDstContiguous ? i : common::cuda::StridedOffset(i, dst_meta);
    *reinterpret_cast<T *>(dst + d_off * kItemSize) =
        *reinterpret_cast<const T *>(src + s_off * kItemSize);
  }
}

template <typename T>
void LaunchStridedCopy(const char *src, char *dst,
                       const common::cuda::StridedMeta &src_meta,
                       const common::cuda::StridedMeta &dst_meta, int64_t numel,
                       bool src_contiguous, bool dst_contiguous,
                       cudaStream_t stream) {
  constexpr int kThreads = 256;
  const dim3 block_dims(kThreads);
  const dim3 grid_dims(std::min<int64_t>(CEIL_DIV(numel, kThreads), 65535));
  if (src_contiguous) {
    StridedCopyKernel<T, true, false><<<grid_dims, block_dims, 0, stream>>>(
        src, dst, src_meta, dst_meta, numel);
  } else if (dst_contiguous) {
    StridedCopyKernel<T, false, true><<<grid_dims, block_dims, 0, stream>>>(
        src, dst, src_meta, dst_meta, numel);
  } else {
    StridedCopyKernel<T, false, false><<<grid_dims, block_dims, 0, stream>>>(
        src, dst, src_meta, dst_meta, numel);
  }
  CUDA_CHECK(cudaGetLastError());
}

// 每个线程负责一个输入元素，累加所有被广播到的输出位置（确定性、无需原子操作）
template <typename T>
__global__ void ExpandBackwardKernel(const T *grad_output, T *grad_input,
                                     int64_t in_numel, int ndim,
                                     const int64_t *in_dims,
                                     const int64_t *out_dims,
                                     const int64_t *out_strides,
                                     const int64_t *in_linear_strides) {
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < in_numel; i += step) {
    int64_t in_idx[kMaxDims] = {0};
    int64_t linear = i;
    int64_t base_off = 0;
    int64_t repeats = 1;
    for (int d = ndim - 1; d >= 0; --d) {
      const int64_t idx = in_dims[d] == 0 ? 0 : linear % in_dims[d];
      linear /= in_dims[d] == 0 ? 1 : in_dims[d];
      base_off += idx * out_strides[d];
      const int64_t factor = in_dims[d] == 0 ? 1 : out_dims[d] / in_dims[d];
      repeats *= factor;
    }
    (void)in_linear_strides;

    float acc = 0.f;
    int64_t rep_idx[kMaxDims] = {0};
    for (int64_t r = 0; r < repeats; ++r) {
      int64_t off = base_off;
      for (int d = 0; d < ndim; ++d) {
        if (in_dims[d] != 1) {
          continue;
        }
        off += rep_idx[d] * out_strides[d];
      }
      acc += static_cast<float>(grad_output[off]);
      for (int d = ndim - 1; d >= 0; --d) {
        if (in_dims[d] != 1) {
          continue;
        }
        ++rep_idx[d];
        if (rep_idx[d] < out_dims[d]) {
          break;
        }
        rep_idx[d] = 0;
      }
    }
    // 输入张量连续，线性下标即 i
    grad_input[i] = static_cast<T>(acc);
  }
}

int64_t GetNumElements(const std::vector<int64_t> &dims) {
  int64_t numel = 1;
  for (auto d : dims) {
    numel *= d;
  }
  return dims.empty() ? 1 : numel;
}

}  // namespace

void StridedCopy(const std::shared_ptr<Tensor> &src,
                 const std::shared_ptr<Tensor> &dst) {
  CHECK(src->Dims() == dst->Dims()) << "StridedCopy: shape mismatch";
  CHECK(src->Dtype() == dst->Dtype()) << "StridedCopy: dtype mismatch";
  CHECK(src->GetDevice() == dst->GetDevice()) << "StridedCopy: device mismatch";
  const int64_t numel = static_cast<int64_t>(src->NumElements());
  if (numel == 0) {
    return;
  }
  const auto device = src->GetDevice();
  core::DeviceGuard guard(device);
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  // 两侧都连续：退化为一次 D2D 拷贝。
  if (src->IsContiguous() && dst->IsContiguous()) {
    auto *impl = core::GetDeviceGuardImpl(device.type());
    impl->MemcpyAsync(dst->DataPtr(), src->DataPtr(), src->SizeInBytes(),
                      core::MemcpyKind::kD2D, impl->GetStream(device));
    return;
  }

  CHECK_LE(src->Dims().size(), kMaxDims) << "StridedCopy: too many dims";
  const auto src_meta =
      common::cuda::MakeStridedMeta(src->Dims(), src->Strides());
  const auto dst_meta =
      common::cuda::MakeStridedMeta(dst->Dims(), dst->Strides());
  const bool src_contiguous = src->IsContiguous();
  const bool dst_contiguous = dst->IsContiguous();
  const char *src_ptr = static_cast<const char *>(src->DataPtr());
  char *dst_ptr = static_cast<char *>(dst->DataPtr());

  // 按元素宽度选择等宽整数类型，避免逐字节循环。
  switch (static_cast<int>(src->ItemSize())) {
    case 1:
      LaunchStridedCopy<uint8_t>(src_ptr, dst_ptr, src_meta, dst_meta, numel,
                                 src_contiguous, dst_contiguous, cuda_stream);
      break;
    case 2:
      LaunchStridedCopy<uint16_t>(src_ptr, dst_ptr, src_meta, dst_meta, numel,
                                  src_contiguous, dst_contiguous, cuda_stream);
      break;
    case 4:
      LaunchStridedCopy<uint32_t>(src_ptr, dst_ptr, src_meta, dst_meta, numel,
                                  src_contiguous, dst_contiguous, cuda_stream);
      break;
    case 8:
      LaunchStridedCopy<uint64_t>(src_ptr, dst_ptr, src_meta, dst_meta, numel,
                                  src_contiguous, dst_contiguous, cuda_stream);
      break;
    case 16:
      LaunchStridedCopy<uint4>(src_ptr, dst_ptr, src_meta, dst_meta, numel,
                               src_contiguous, dst_contiguous, cuda_stream);
      break;
    default:
      LOG(FATAL) << "StridedCopy: unsupported item size " << src->ItemSize();
  }
}

std::shared_ptr<Tensor> ExpandBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  const auto &out_dims = grad_output->Dims();
  CHECK_GE(out_dims.size(), input_dims.size())
      << "ExpandBackward: output ndim must be >= input ndim";

  const size_t pad = out_dims.size() - input_dims.size();
  std::vector<int64_t> padded_in_dims(out_dims.size(), 1);
  for (size_t i = 0; i < input_dims.size(); ++i) {
    padded_in_dims[pad + i] = input_dims[i];
  }

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  if (grad_output->NumElements() == 0) {
    grad_input->Fill(0.0);
    return grad_input;
  }

  const int ndim = static_cast<int>(out_dims.size());
  CHECK_LE(ndim, kMaxDims) << "ExpandBackward: too many dims";

  int64_t h_in_dims[kMaxDims] = {0};
  int64_t h_out_dims[kMaxDims] = {0};
  int64_t h_out_strides[kMaxDims] = {0};
  int64_t h_in_lin[kMaxDims] = {0};
  for (int d = 0; d < ndim; ++d) {
    h_in_dims[d] = padded_in_dims[d];
    h_out_dims[d] = out_dims[d];
    h_out_strides[d] = grad_output->Strides()[d];
  }
  int64_t acc = 1;
  for (int d = ndim - 1; d >= 0; --d) {
    h_in_lin[d] = acc;
    acc *= padded_in_dims[d];
  }

  int64_t *d_in_dims = nullptr;
  int64_t *d_out_dims = nullptr;
  int64_t *d_out_strides = nullptr;
  int64_t *d_in_lin = nullptr;
  cudaMalloc(&d_in_dims, sizeof(int64_t) * kMaxDims);
  cudaMalloc(&d_out_dims, sizeof(int64_t) * kMaxDims);
  cudaMalloc(&d_out_strides, sizeof(int64_t) * kMaxDims);
  cudaMalloc(&d_in_lin, sizeof(int64_t) * kMaxDims);

  const auto device = grad_output->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  cudaMemcpyAsync(d_in_dims, h_in_dims, sizeof(int64_t) * kMaxDims,
                  cudaMemcpyHostToDevice, cuda_stream);
  cudaMemcpyAsync(d_out_dims, h_out_dims, sizeof(int64_t) * kMaxDims,
                  cudaMemcpyHostToDevice, cuda_stream);
  cudaMemcpyAsync(d_out_strides, h_out_strides, sizeof(int64_t) * kMaxDims,
                  cudaMemcpyHostToDevice, cuda_stream);
  cudaMemcpyAsync(d_in_lin, h_in_lin, sizeof(int64_t) * kMaxDims,
                  cudaMemcpyHostToDevice, cuda_stream);

  const int64_t in_numel = GetNumElements(input_dims);
  dim3 block_dims(256);
  dim3 grid_dims(std::min<int64_t>(CEIL_DIV(in_numel, block_dims.x), 65535));

  switch (grad_output->Dtype()) {
    case DataType::kFLOAT32:
      ExpandBackwardKernel<float><<<grid_dims, block_dims, 0, cuda_stream>>>(
          static_cast<const float *>(grad_output->DataPtr()),
          static_cast<float *>(grad_input->DataPtr()), in_numel, ndim,
          d_in_dims, d_out_dims, d_out_strides, d_in_lin);
      break;
    case DataType::kBFLOAT16:
      ExpandBackwardKernel<__nv_bfloat16>
          <<<grid_dims, block_dims, 0, cuda_stream>>>(
              static_cast<const __nv_bfloat16 *>(grad_output->DataPtr()),
              static_cast<__nv_bfloat16 *>(grad_input->DataPtr()), in_numel,
              ndim, d_in_dims, d_out_dims, d_out_strides, d_in_lin);
      break;
    case DataType::kFLOAT16:
      ExpandBackwardKernel<__half><<<grid_dims, block_dims, 0, cuda_stream>>>(
          static_cast<const __half *>(grad_output->DataPtr()),
          static_cast<__half *>(grad_input->DataPtr()), in_numel, ndim,
          d_in_dims, d_out_dims, d_out_strides, d_in_lin);
      break;
    default:
      LOG(FATAL) << "ExpandBackward: unsupported dtype "
                 << kDataTypeToDesc.at(grad_output->Dtype());
  }
  CUDA_CHECK(cudaGetLastError());
  cudaFreeAsync(d_in_dims, cuda_stream);
  cudaFreeAsync(d_out_dims, cuda_stream);
  cudaFreeAsync(d_out_strides, cuda_stream);
  cudaFreeAsync(d_in_lin, cuda_stream);
  return grad_input;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_VIEW_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_VIEW_KERNEL(StridedCopy)
REGISTER_CUDA_VIEW_KERNEL(ExpandBackward)

#undef REGISTER_CUDA_VIEW_KERNEL
