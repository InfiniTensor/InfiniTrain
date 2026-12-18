#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include <cub/block/block_reduce.cuh>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

using infini_train::common::cuda::AlignedVector;
using infini_train::common::cuda::Cast;
using infini_train::common::cuda::ChooseBlockSize;
using infini_train::common::cuda::ComputeGrid1D;
using infini_train::common::cuda::DispatchIndexType;
using infini_train::common::cuda::IsAligned16;
using infini_train::common::cuda::kVecSize;
using infini_train::core::cuda::GetCudaStream;

template <typename T>
using ComputeT = std::conditional_t<std::is_same_v<T, double>, double, float>;

template <typename IndexT>
__device__ __forceinline__ IndexT AdaptiveStartIndex(IndexT out_idx,
                                                     IndexT out_size,
                                                     IndexT in_size) {
  return (out_idx * in_size) / out_size;
}

template <typename IndexT>
__device__ __forceinline__ IndexT AdaptiveEndIndex(IndexT out_idx,
                                                   IndexT out_size,
                                                   IndexT in_size) {
  return ((out_idx + 1) * in_size + out_size - 1) / out_size;
}

template <typename T, typename IndexT, typename OutIdxT>
__global__ void MaxPool2dForwardKernel(const T *__restrict__ input,
                                       T *__restrict__ output,
                                       OutIdxT *__restrict__ indices,
                                       IndexT total_out, IndexT h_in,
                                       IndexT w_in, IndexT h_out, IndexT w_out,
                                       IndexT k_h, IndexT k_w, IndexT s_h,
                                       IndexT s_w, IndexT p_h, IndexT p_w) {
  const IndexT out_plane = h_out * w_out;
  const IndexT in_plane = h_in * w_in;
  const IndexT grid_stride = static_cast<IndexT>(gridDim.x) * blockDim.x;

  for (IndexT idx = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_out; idx += grid_stride) {
    const IndexT nc = idx / out_plane;
    const IndexT rem = idx % out_plane;
    const IndexT oh = rem / w_out;
    const IndexT ow = rem % w_out;

    const IndexT ih_base = oh * s_h - p_h;
    const IndexT iw_base = ow * s_w - p_w;
    const IndexT ih_start = ih_base > 0 ? ih_base : 0;
    const IndexT iw_start = iw_base > 0 ? iw_base : 0;
    const IndexT ih_end = (ih_base + k_h) < h_in ? (ih_base + k_h) : h_in;
    const IndexT iw_end = (iw_base + k_w) < w_in ? (iw_base + k_w) : w_in;

    const T *in_nc = input + nc * in_plane;
    IndexT best_idx = ih_start * w_in + iw_start;
    ComputeT<T> best_val = Cast<ComputeT<T>>(in_nc[best_idx]);

    for (IndexT ih = ih_start; ih < ih_end; ++ih) {
      const IndexT row_off = ih * w_in;
      for (IndexT iw = iw_start; iw < iw_end; ++iw) {
        const IndexT flat_idx = row_off + iw;
        const ComputeT<T> val = Cast<ComputeT<T>>(in_nc[flat_idx]);
        // Propagate NaN while preserving first-index tie-breaking.
        if (val > best_val || (isnan(val) && !isnan(best_val))) {
          best_val = val;
          best_idx = flat_idx;
        }
      }
    }

    output[idx] = in_nc[best_idx];
    indices[idx] = static_cast<OutIdxT>(best_idx);
  }
}

// Deterministic gather-style backward: each input pixel loops over the output
// positions whose pooling window covers it, avoiding floating-point atomicAdd.
template <typename T, typename IndexT, typename IdxT>
__global__ void MaxPool2dBackwardGatherKernel(
    const T *__restrict__ grad_output, const IdxT *__restrict__ indices,
    T *__restrict__ grad_input, IndexT total_in, IndexT h_in, IndexT w_in,
    IndexT h_out, IndexT w_out, IndexT k_h, IndexT k_w, IndexT s_h, IndexT s_w,
    IndexT p_h, IndexT p_w) {
  const IndexT in_plane = h_in * w_in;
  const IndexT out_plane = h_out * w_out;
  const IndexT grid_stride = static_cast<IndexT>(gridDim.x) * blockDim.x;

  for (IndexT idx = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_in; idx += grid_stride) {
    const IndexT nc = idx / in_plane;
    const IndexT flat_in = idx % in_plane;
    const IndexT ih = flat_in / w_in;
    const IndexT iw = flat_in % w_in;

    const IndexT oh_start = (ih + p_h < k_h) ? 0 : (ih + p_h - k_h) / s_h + 1;
    const IndexT oh_end_raw = (ih + p_h) / s_h + 1;
    const IndexT oh_end = oh_end_raw < h_out ? oh_end_raw : h_out;

    const IndexT ow_start = (iw + p_w < k_w) ? 0 : (iw + p_w - k_w) / s_w + 1;
    const IndexT ow_end_raw = (iw + p_w) / s_w + 1;
    const IndexT ow_end = ow_end_raw < w_out ? ow_end_raw : w_out;

    const T *go_nc = grad_output + nc * out_plane;
    const IdxT *idx_nc = indices + nc * out_plane;

    ComputeT<T> sum = ComputeT<T>(0);
    for (IndexT oh = oh_start; oh < oh_end; ++oh) {
      const IndexT row_off = oh * w_out;
      for (IndexT ow = ow_start; ow < ow_end; ++ow) {
        const IndexT out_off = row_off + ow;
        if (static_cast<IndexT>(idx_nc[out_off]) == flat_in) {
          sum += Cast<ComputeT<T>>(go_nc[out_off]);
        }
      }
    }
    grad_input[idx] = Cast<T>(sum);
  }
}

template <int kBlockSize, int kSubWarpSize, typename T>
__global__ void GlobalAvgPool2dForwardSubWarpKernel(const T *__restrict__ input,
                                                    T *__restrict__ output,
                                                    int64_t nc_total,
                                                    int64_t in_plane) {
  static_assert(kBlockSize % kSubWarpSize == 0);
  static_assert(kSubWarpSize <= 32 && (kSubWarpSize & (kSubWarpSize - 1)) == 0);
  constexpr int kPlanesPerBlock = kBlockSize / kSubWarpSize;

  const int local_plane = threadIdx.x / kSubWarpSize;
  const int lane = threadIdx.x % kSubWarpSize;
  const int64_t total_groups =
      (nc_total + kPlanesPerBlock - 1) / kPlanesPerBlock;
  const ComputeT<T> denom = static_cast<ComputeT<T>>(in_plane);

  for (int64_t grp = blockIdx.x; grp < total_groups; grp += gridDim.x) {
    const int64_t nc = grp * kPlanesPerBlock + local_plane;
    ComputeT<T> val = ComputeT<T>(0);
    if (nc < nc_total && lane < in_plane) {
      val = Cast<ComputeT<T>>(input[nc * in_plane + lane]);
    }
#pragma unroll
    for (int offset = kSubWarpSize / 2; offset > 0; offset >>= 1) {
      val += __shfl_down_sync(0xffffffffu, val, offset, kSubWarpSize);
    }
    if (nc < nc_total && lane == 0) {
      output[nc] = Cast<T>(val / denom);
    }
  }
}

template <int kBlockSize, typename T>
__global__ void GlobalAvgPool2dForwardKernel(const T *__restrict__ input,
                                             T *__restrict__ output,
                                             int64_t nc_total,
                                             int64_t in_plane) {
  using BlockReduce = cub::BlockReduce<ComputeT<T>, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  for (int64_t nc = blockIdx.x; nc < nc_total; nc += gridDim.x) {
    const T *in_nc = input + nc * in_plane;
    ComputeT<T> local_sum = ComputeT<T>(0);
    for (int64_t i = threadIdx.x; i < in_plane; i += kBlockSize) {
      local_sum += Cast<ComputeT<T>>(in_nc[i]);
    }
    const ComputeT<T> total_sum = BlockReduce(temp_storage).Sum(local_sum);
    if (threadIdx.x == 0) {
      output[nc] = Cast<T>(total_sum / static_cast<ComputeT<T>>(in_plane));
    }
    __syncthreads();
  }
}

template <typename T, typename IndexT>
__global__ void GlobalAvgPool2dBackwardKernel(const T *__restrict__ grad_output,
                                              T *__restrict__ grad_input,
                                              IndexT total_in,
                                              IndexT in_plane) {
  const ComputeT<T> denom = static_cast<ComputeT<T>>(in_plane);
  const IndexT grid_stride = static_cast<IndexT>(gridDim.x) * blockDim.x;
  for (IndexT idx = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_in; idx += grid_stride) {
    const IndexT nc = idx / in_plane;
    grad_input[idx] = Cast<T>(Cast<ComputeT<T>>(grad_output[nc]) / denom);
  }
}

template <typename T, typename IndexT, int VecSize>
__global__ void GlobalAvgPool2dBackwardVectorizedKernel(
    const T *__restrict__ grad_output, T *__restrict__ grad_input,
    IndexT total_vecs, IndexT in_plane_vec, int64_t in_plane) {
  using VecT = AlignedVector<T, VecSize>;
  auto *out_vecs = reinterpret_cast<VecT *>(grad_input);
  const ComputeT<T> denom = static_cast<ComputeT<T>>(in_plane);
  const IndexT grid_stride = static_cast<IndexT>(gridDim.x) * blockDim.x;

  for (IndexT vid = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       vid < total_vecs; vid += grid_stride) {
    const IndexT nc = vid / in_plane_vec;
    const T val = Cast<T>(Cast<ComputeT<T>>(grad_output[nc]) / denom);
    VecT out_v;
#pragma unroll
    for (int i = 0; i < VecSize; ++i) {
      out_v.val[i] = val;
    }
    out_vecs[vid] = out_v;
  }
}

template <typename T, typename IndexT>
__global__ void AdaptiveAvgPool2dForwardKernel(const T *__restrict__ input,
                                               T *__restrict__ output,
                                               IndexT total_out, IndexT h_in,
                                               IndexT w_in, IndexT h_out,
                                               IndexT w_out) {
  const IndexT in_plane = h_in * w_in;
  const IndexT out_plane = h_out * w_out;
  const IndexT grid_stride = static_cast<IndexT>(gridDim.x) * blockDim.x;

  for (IndexT idx = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_out; idx += grid_stride) {
    const IndexT nc = idx / out_plane;
    const IndexT rem = idx % out_plane;
    const IndexT oh = rem / w_out;
    const IndexT ow = rem % w_out;

    const IndexT ih0 = AdaptiveStartIndex(oh, h_out, h_in);
    const IndexT ih1 = AdaptiveEndIndex(oh, h_out, h_in);
    const IndexT iw0 = AdaptiveStartIndex(ow, w_out, w_in);
    const IndexT iw1 = AdaptiveEndIndex(ow, w_out, w_in);

    const T *in_nc = input + nc * in_plane;
    ComputeT<T> sum = ComputeT<T>(0);
    for (IndexT ih = ih0; ih < ih1; ++ih) {
      const IndexT row_off = ih * w_in;
      for (IndexT iw = iw0; iw < iw1; ++iw) {
        sum += Cast<ComputeT<T>>(in_nc[row_off + iw]);
      }
    }
    const IndexT count = (ih1 - ih0) * (iw1 - iw0);
    output[idx] = Cast<T>(sum / static_cast<ComputeT<T>>(count));
  }
}

// Deterministic gather-style backward for general AdaptiveAvgPool2d (without
// atomics).
template <typename T, typename IndexT>
__global__ void AdaptiveAvgPool2dBackwardGatherKernel(
    const T *__restrict__ grad_output, T *__restrict__ grad_input,
    IndexT total_in, IndexT h_in, IndexT w_in, IndexT h_out, IndexT w_out) {
  const IndexT in_plane = h_in * w_in;
  const IndexT out_plane = h_out * w_out;
  const IndexT grid_stride = static_cast<IndexT>(gridDim.x) * blockDim.x;

  for (IndexT idx = static_cast<IndexT>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_in; idx += grid_stride) {
    const IndexT nc = idx / in_plane;
    const IndexT flat_in = idx % in_plane;
    const IndexT ih = flat_in / w_in;
    const IndexT iw = flat_in % w_in;

    // Exact inverse of [AdaptiveStartIndex(o), AdaptiveEndIndex(o)): output bin
    // o covers input pixel i iff floor(i*O/I) <= o <= floor(((i+1)*O - 1)/I).
    const IndexT oh_start = (ih * h_out) / h_in;
    const IndexT oh_end = ((ih + 1) * h_out - 1) / h_in + 1;
    const IndexT ow_start = (iw * w_out) / w_in;
    const IndexT ow_end = ((iw + 1) * w_out - 1) / w_in + 1;

    const T *go_nc = grad_output + nc * out_plane;
    ComputeT<T> sum = ComputeT<T>(0);
    for (IndexT oh = oh_start; oh < oh_end; ++oh) {
      const IndexT kh = AdaptiveEndIndex(oh, h_out, h_in) -
                        AdaptiveStartIndex(oh, h_out, h_in);
      const IndexT row_off = oh * w_out;
      for (IndexT ow = ow_start; ow < ow_end; ++ow) {
        const IndexT kw = AdaptiveEndIndex(ow, w_out, w_in) -
                          AdaptiveStartIndex(ow, w_out, w_in);
        sum += Cast<ComputeT<T>>(go_nc[row_off + ow]) /
               static_cast<ComputeT<T>>(kh * kw);
      }
    }
    grad_input[idx] = Cast<T>(sum);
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

  const int64_t total_in = static_cast<int64_t>(input->NumElements());
  const int64_t total_out = static_cast<int64_t>(output->NumElements());
  const dim3 block(ChooseBlockSize(static_cast<size_t>(total_out)));
  const dim3 grid(ComputeGrid1D(static_cast<size_t>(total_out), block.x));
  const cudaStream_t stream = GetCudaStream(input->GetDevice());

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [&]<typename T>() {
        const auto *in_ptr = static_cast<const T *>(input->DataPtr());
        auto *out_ptr = static_cast<T *>(output->DataPtr());
        auto launch = [&]<typename IdxT>() {
          auto *idx_ptr = static_cast<IdxT *>(indices->DataPtr());
          DispatchIndexType(
              std::max(total_in, total_out), [&]<typename IndexT>() {
                MaxPool2dForwardKernel<T, IndexT, IdxT>
                    <<<grid, block, 0, stream>>>(
                        in_ptr, out_ptr, idx_ptr,
                        static_cast<IndexT>(total_out),
                        static_cast<IndexT>(h_in), static_cast<IndexT>(w_in),
                        static_cast<IndexT>(h_out), static_cast<IndexT>(w_out),
                        static_cast<IndexT>(k_h), static_cast<IndexT>(k_w),
                        static_cast<IndexT>(s_h), static_cast<IndexT>(s_w),
                        static_cast<IndexT>(p_h), static_cast<IndexT>(p_w));
              });
        };
        if (idx_dtype == DataType::kINT32) {
          launch.template operator()<int32_t>();
        } else {
          launch.template operator()<int64_t>();
        }
      },
      "CUDA MaxPool2dForward");
  CUDA_CHECK(cudaGetLastError());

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
  CHECK(indices->Dims() == grad_output->Dims());
  CHECK(indices->GetDevice() == grad_output->GetDevice());
  CHECK(indices->Dtype() == DataType::kINT32 ||
        indices->Dtype() == DataType::kINT64);

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  const int64_t total_in = static_cast<int64_t>(grad_input->NumElements());
  const int64_t total_out = static_cast<int64_t>(grad_output->NumElements());
  const int64_t h_in = input_dims[2];
  const int64_t w_in = input_dims[3];
  const int64_t h_out = grad_output->Dims()[2];
  const int64_t w_out = grad_output->Dims()[3];
  const dim3 block(ChooseBlockSize(static_cast<size_t>(total_in)));
  const dim3 grid(ComputeGrid1D(static_cast<size_t>(total_in), block.x));
  const cudaStream_t stream = GetCudaStream(grad_output->GetDevice());

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [&]<typename T>() {
        const auto *go_ptr = static_cast<const T *>(grad_output->DataPtr());
        auto *gi_ptr = static_cast<T *>(grad_input->DataPtr());
        auto launch = [&]<typename IdxT>() {
          const auto *idx_ptr = static_cast<const IdxT *>(indices->DataPtr());
          DispatchIndexType(
              std::max(total_in, total_out), [&]<typename IndexT>() {
                MaxPool2dBackwardGatherKernel<T, IndexT, IdxT>
                    <<<grid, block, 0, stream>>>(
                        go_ptr, idx_ptr, gi_ptr, static_cast<IndexT>(total_in),
                        static_cast<IndexT>(h_in), static_cast<IndexT>(w_in),
                        static_cast<IndexT>(h_out), static_cast<IndexT>(w_out),
                        static_cast<IndexT>(k_h), static_cast<IndexT>(k_w),
                        static_cast<IndexT>(s_h), static_cast<IndexT>(s_w),
                        static_cast<IndexT>(p_h), static_cast<IndexT>(p_w));
              });
        };
        if (indices->Dtype() == DataType::kINT32) {
          launch.template operator()<int32_t>();
        } else {
          launch.template operator()<int64_t>();
        }
      },
      "CUDA MaxPool2dBackward");
  CUDA_CHECK(cudaGetLastError());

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
  const cudaStream_t stream = GetCudaStream(input->GetDevice());

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [&]<typename T>() {
        const auto *in_ptr = static_cast<const T *>(input->DataPtr());
        auto *out_ptr = static_cast<T *>(output->DataPtr());
        if (h_out == 1 && w_out == 1) {
          constexpr int kBlockSize = 256;
          const int64_t nc_total = n * c;
          const int64_t in_plane = h_in * w_in;
          auto launch_subwarp = [&]<int kSubWarpSize>() {
            constexpr int kPlanesPerBlock = kBlockSize / kSubWarpSize;
            const int64_t total_groups =
                (nc_total + kPlanesPerBlock - 1) / kPlanesPerBlock;
            const int64_t grid_x = std::min<int64_t>(total_groups, 65535);
            GlobalAvgPool2dForwardSubWarpKernel<kBlockSize, kSubWarpSize, T>
                <<<static_cast<unsigned int>(grid_x), kBlockSize, 0, stream>>>(
                    in_ptr, out_ptr, nc_total, in_plane);
          };
          if (in_plane <= 4) {
            launch_subwarp.template operator()<4>();
          } else if (in_plane <= 8) {
            launch_subwarp.template operator()<8>();
          } else if (in_plane <= 16) {
            launch_subwarp.template operator()<16>();
          } else if (in_plane <= 32) {
            launch_subwarp.template operator()<32>();
          } else {
            const int64_t grid_x = std::min<int64_t>(nc_total, 65535);
            GlobalAvgPool2dForwardKernel<kBlockSize, T>
                <<<static_cast<unsigned int>(grid_x), kBlockSize, 0, stream>>>(
                    in_ptr, out_ptr, nc_total, in_plane);
          }
          return;
        }

        const int64_t total_in = static_cast<int64_t>(input->NumElements());
        const int64_t total_out = static_cast<int64_t>(output->NumElements());
        const int64_t max_idx =
            std::max({total_in, total_out, (h_out + 1) * h_in + h_out,
                      (w_out + 1) * w_in + w_out});
        const dim3 block(ChooseBlockSize(static_cast<size_t>(total_out)));
        const dim3 grid(ComputeGrid1D(static_cast<size_t>(total_out), block.x));
        DispatchIndexType(max_idx, [&]<typename IndexT>() {
          AdaptiveAvgPool2dForwardKernel<T, IndexT><<<grid, block, 0, stream>>>(
              in_ptr, out_ptr, static_cast<IndexT>(total_out),
              static_cast<IndexT>(h_in), static_cast<IndexT>(w_in),
              static_cast<IndexT>(h_out), static_cast<IndexT>(w_out));
        });
      },
      "CUDA AdaptiveAvgPool2dForward");
  CUDA_CHECK(cudaGetLastError());

  return output;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  CHECK_EQ(grad_output->Dims().size(), 4u);
  CHECK_EQ(input_dims.size(), 4u);
  CHECK_EQ(grad_output->Dims()[0], input_dims[0]);
  CHECK_EQ(grad_output->Dims()[1], input_dims[1]);

  const int64_t h_in = input_dims[2];
  const int64_t w_in = input_dims[3];
  const int64_t h_out = grad_output->Dims()[2];
  const int64_t w_out = grad_output->Dims()[3];

  auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(),
                                             grad_output->GetDevice());
  const int64_t total_in = static_cast<int64_t>(grad_input->NumElements());
  const int64_t total_out = static_cast<int64_t>(grad_output->NumElements());
  const cudaStream_t stream = GetCudaStream(grad_output->GetDevice());

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [&]<typename T>() {
        const auto *go_ptr = static_cast<const T *>(grad_output->DataPtr());
        auto *gi_ptr = static_cast<T *>(grad_input->DataPtr());
        if (h_out == 1 && w_out == 1) {
          const int64_t in_plane = h_in * w_in;
          constexpr int VecSize = kVecSize<T>;
          if ((in_plane % VecSize == 0) && IsAligned16(gi_ptr)) {
            const int64_t in_plane_vec = in_plane / VecSize;
            const int64_t total_vecs = total_in / VecSize;
            const dim3 block(ChooseBlockSize(static_cast<size_t>(total_vecs)));
            const dim3 grid(
                ComputeGrid1D(static_cast<size_t>(total_vecs), block.x));
            DispatchIndexType(total_vecs, [&]<typename IndexT>() {
              GlobalAvgPool2dBackwardVectorizedKernel<T, IndexT, VecSize>
                  <<<grid, block, 0, stream>>>(
                      go_ptr, gi_ptr, static_cast<IndexT>(total_vecs),
                      static_cast<IndexT>(in_plane_vec), in_plane);
            });
          } else {
            const dim3 block(ChooseBlockSize(static_cast<size_t>(total_in)));
            const dim3 grid(
                ComputeGrid1D(static_cast<size_t>(total_in), block.x));
            DispatchIndexType(total_in, [&]<typename IndexT>() {
              GlobalAvgPool2dBackwardKernel<T, IndexT>
                  <<<grid, block, 0, stream>>>(go_ptr, gi_ptr,
                                               static_cast<IndexT>(total_in),
                                               static_cast<IndexT>(in_plane));
            });
          }
          return;
        }
        const int64_t max_idx =
            std::max({total_in, total_out, (h_out + 1) * h_in + h_out,
                      (w_out + 1) * w_in + w_out});
        const dim3 block(ChooseBlockSize(static_cast<size_t>(total_in)));
        const dim3 grid(ComputeGrid1D(static_cast<size_t>(total_in), block.x));
        DispatchIndexType(max_idx, [&]<typename IndexT>() {
          AdaptiveAvgPool2dBackwardGatherKernel<T, IndexT>
              <<<grid, block, 0, stream>>>(
                  go_ptr, gi_ptr, static_cast<IndexT>(total_in),
                  static_cast<IndexT>(h_in), static_cast<IndexT>(w_in),
                  static_cast<IndexT>(h_out), static_cast<IndexT>(w_out));
        });
      },
      "CUDA AdaptiveAvgPool2dBackward");
  CUDA_CHECK(cudaGetLastError());

  return grad_input;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_POOLING_KERNEL(kernel_name)                       \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_POOLING_KERNEL(MaxPool2dForward)
REGISTER_CUDA_POOLING_KERNEL(MaxPool2dBackward)
REGISTER_CUDA_POOLING_KERNEL(AdaptiveAvgPool2dForward)
REGISTER_CUDA_POOLING_KERNEL(AdaptiveAvgPool2dBackward)

#undef REGISTER_CUDA_POOLING_KERNEL
