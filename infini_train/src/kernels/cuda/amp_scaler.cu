#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ostream>
#include <type_traits>
#include <vector>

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
using infini_train::common::cuda::IsAligned16;
using infini_train::common::cuda::kVecSize;

constexpr int kMaxMultiTensorAmp = 160;
constexpr int kAmpMaskWords = (kMaxMultiTensorAmp + 63) / 64;
constexpr int kMultiTensorAmpBlockSize = 256;
constexpr size_t kMultiTensorAmpChunkElems = 16384;
constexpr size_t kMaxBlocksPerAmpTensor = 1024;

template <typename T>
struct MultiTensorAmpUnscaleMeta {
  int num_tensors;
  uint64_t aligned_mask[kAmpMaskWords];
  T *grads[kMaxMultiTensorAmp];
  size_t num_elements[kMaxMultiTensorAmp];
  uint32_t block_offsets[kMaxMultiTensorAmp + 1];
};
static_assert(sizeof(MultiTensorAmpUnscaleMeta<float>) < 4096);
static_assert(kMaxMultiTensorAmp <= kAmpMaskWords * 64);

// When overflow/NaN sets found_inf, finite elements are unscaled in-place while
// non-finite elements stay untouched (safe as skipped steps call ZeroGrad;
// differs from PyTorch writing Inf back).
template <typename T, typename ComputeT>
__device__ __forceinline__ void UnscaleElement(T *dst, ComputeT inv_scale,
                                               int *local_found_inf) {
  const ComputeT unscaled = Cast<ComputeT>(*dst) * inv_scale;
  const T out = Cast<T>(unscaled);
  if (!isfinite(Cast<ComputeT>(out))) {
    *local_found_inf = 1;
  } else {
    *dst = out;
  }
}

template <typename T, int VecSize>
__global__ void AmpUnscaleAndCheckFiniteMultiTensorKernel(
    MultiTensorAmpUnscaleMeta<T> meta, int32_t *__restrict__ found_inf,
    float inv_scale) {
  using ComputeT = std::conditional_t<std::is_same_v<T, double>, double, float>;

  const uint32_t bid = blockIdx.x;
  int lo = 0;
  int hi = meta.num_tensors - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (meta.block_offsets[mid] <= bid) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }

  const int t_idx = lo;
  const uint32_t local_block = bid - meta.block_offsets[t_idx];
  const uint32_t tensor_blocks =
      meta.block_offsets[t_idx + 1] - meta.block_offsets[t_idx];
  const size_t stride =
      static_cast<size_t>(tensor_blocks) * kMultiTensorAmpBlockSize;

  T *__restrict__ grad_data = meta.grads[t_idx];
  const size_t num_elements = meta.num_elements[t_idx];
  const size_t tid_base =
      static_cast<size_t>(local_block) * kMultiTensorAmpBlockSize + threadIdx.x;
  const ComputeT inv_scale_c = static_cast<ComputeT>(inv_scale);

  int local_found_inf = 0;

  if (((meta.aligned_mask[t_idx >> 6] >> (t_idx & 63)) & 1ULL) != 0ULL) {
    using VecT = AlignedVector<T, VecSize>;
    auto *g_vecs = reinterpret_cast<VecT *>(grad_data);
    const size_t num_vecs = num_elements / VecSize;

    for (size_t vid = tid_base; vid < num_vecs; vid += stride) {
      VecT g_vec = g_vecs[vid];
#pragma unroll
      for (int i = 0; i < VecSize; ++i) {
        UnscaleElement(&g_vec.val[i], inv_scale_c, &local_found_inf);
      }
      g_vecs[vid] = g_vec;
    }

    const size_t tail_start = num_vecs * VecSize;
    for (size_t idx = tail_start + tid_base; idx < num_elements;
         idx += stride) {
      UnscaleElement(&grad_data[idx], inv_scale_c, &local_found_inf);
    }
  } else {
    for (size_t idx = tid_base; idx < num_elements; idx += stride) {
      UnscaleElement(&grad_data[idx], inv_scale_c, &local_found_inf);
    }
  }

  if (__any_sync(0xffffffffu, local_found_inf != 0)) {
    if ((threadIdx.x & 31) == 0) {
      atomicOr(found_inf, 1);
    }
  }
}

}  // namespace

void AmpUnscaleAndCheckFinite(const std::vector<std::shared_ptr<Tensor>> &grads,
                              const std::shared_ptr<Tensor> &found_inf,
                              float inv_scale) {
  CHECK(found_inf != nullptr);
  CHECK(found_inf->Dtype() == DataType::kINT32);
  CHECK_EQ(found_inf->NumElements(), 1u);
  if (grads.empty()) {
    return;
  }

  const Device device = found_inf->GetDevice();
  const DataType dtype = grads[0]->Dtype();
  const auto cuda_stream = core::cuda::GetCudaStream(device);
  auto *found_inf_ptr = static_cast<int32_t *>(found_inf->DataPtr());

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [&]<typename T>() {
        constexpr int VecSize = kVecSize<T>;
        MultiTensorAmpUnscaleMeta<T> meta{};
        auto reset_meta = [&]() {
          meta.num_tensors = 0;
          std::fill_n(meta.aligned_mask, kAmpMaskWords, 0ULL);
          meta.block_offsets[0] = 0u;
        };
        auto launch_batch = [&]() {
          if (meta.num_tensors == 0) {
            return;
          }
          const uint32_t total_blocks = meta.block_offsets[meta.num_tensors];
          AmpUnscaleAndCheckFiniteMultiTensorKernel<T, VecSize>
              <<<total_blocks, kMultiTensorAmpBlockSize, 0, cuda_stream>>>(
                  meta, found_inf_ptr, inv_scale);
          CUDA_CHECK(cudaGetLastError());
          reset_meta();
        };

        reset_meta();

        for (const auto &grad : grads) {
          CHECK(grad != nullptr);
          CHECK(grad->GetDevice() == device);
          CHECK(grad->Dtype() == dtype);
          const size_t numel = grad->NumElements();
          if (numel == 0) {
            continue;
          }

          auto *g_typed = static_cast<T *>(grad->DataPtr());
          const bool aligned =
              (numel >= static_cast<size_t>(VecSize)) && IsAligned16(g_typed);
          const size_t blocks =
              std::clamp<size_t>((numel + kMultiTensorAmpChunkElems - 1) /
                                     kMultiTensorAmpChunkElems,
                                 size_t{1}, kMaxBlocksPerAmpTensor);

          const int slot = meta.num_tensors;
          meta.grads[slot] = g_typed;
          meta.num_elements[slot] = numel;
          if (aligned) {
            meta.aligned_mask[slot >> 6] |= (uint64_t{1} << (slot & 63));
          }
          meta.block_offsets[slot + 1] =
              meta.block_offsets[slot] + static_cast<uint32_t>(blocks);
          meta.num_tensors = slot + 1;

          if (meta.num_tensors == kMaxMultiTensorAmp) {
            launch_batch();
          }
        }
        launch_batch();
      },
      "CUDA AmpUnscaleAndCheckFinite");
}

}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA,
                AmpUnscaleAndCheckFinite,
                infini_train::kernels::cuda::AmpUnscaleAndCheckFinite)
