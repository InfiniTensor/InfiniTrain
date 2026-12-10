#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

constexpr int kMaxSplits = 32;

template <typename T>
struct Vec128 {
  static constexpr int kElems = 16 / sizeof(T);
  union Storage {
    uint4 raw;
    T vals[kElems];
  };
};

// Per-thread, per-device reusable CUDA scratch buffer for 2-stage deterministic
// BatchNorm reductions (avoids per-call cudaMalloc/cudaFree).
float *GetBNScratchBuffer(const Device &device, size_t num_floats) {
  struct Buf {
    float *ptr = nullptr;
    size_t capacity = 0;
    int dev_idx = -1;
    ~Buf() {
      if (ptr != nullptr) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(dev_idx);
        cudaFree(ptr);
        cudaSetDevice(prev_dev);
      }
    }
  };
  thread_local std::unordered_map<int, Buf> cache;
  auto &entry = cache[device.index()];
  if (num_floats > entry.capacity) {
    if (entry.ptr != nullptr) {
      CUDA_CHECK(cudaFree(entry.ptr));
      entry.ptr = nullptr;
      entry.capacity = 0;
    }
    const size_t alloc_floats = std::max<size_t>(num_floats, 16384);
    CUDA_CHECK(cudaMalloc(&entry.ptr, alloc_floats * sizeof(float)));
    entry.capacity = alloc_floats;
    entry.dev_idx = device.index();
  }
  return entry.ptr;
}

template <int BLOCK_SIZE, typename T, bool kVec128>
__global__ void BatchNorm2dStatsStage1Kernel(const T *__restrict__ input,
                                             float *__restrict__ partial_out,
                                             int N, int C, int HW, int splits) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int c = blockIdx.x;
  const int s = blockIdx.y;
  if (c >= C || s >= splits) {
    return;
  }

  const int n_start = (s * N) / splits;
  const int n_end = ((s + 1) * N) / splits;
  const int n_cnt = n_end - n_start;
  const int count = n_cnt * HW;

  // Shift by the first value in this slice so sum/sum_sq stays accurate in
  // FP32.
  const float ref = common::cuda::Cast<float>(
      input[(static_cast<int64_t>(n_start) * C + c) * HW]);

  float sum = 0.0f;
  float sum_sq = 0.0f;

  if constexpr (kVec128) {
    constexpr int kElems = Vec128<T>::kElems;
    const int HW_vec = HW / kElems;
    for (int n = n_start; n < n_end; ++n) {
      const uint4 *row = reinterpret_cast<const uint4 *>(
          input + (static_cast<int64_t>(n) * C + c) * HW);
      for (int v = threadIdx.x; v < HW_vec; v += BLOCK_SIZE) {
        typename Vec128<T>::Storage st;
        st.raw = row[v];
#pragma unroll
        for (int i = 0; i < kElems; ++i) {
          const float d = common::cuda::Cast<float>(st.vals[i]) - ref;
          sum += d;
          sum_sq = fmaf(d, d, sum_sq);
        }
      }
    }
  } else {
    for (int n = n_start; n < n_end; ++n) {
      const T *row = input + (static_cast<int64_t>(n) * C + c) * HW;
      for (int hw = threadIdx.x; hw < HW; hw += BLOCK_SIZE) {
        const float d = common::cuda::Cast<float>(row[hw]) - ref;
        sum += d;
        sum_sq = fmaf(d, d, sum_sq);
      }
    }
  }

  const float block_sum = BlockReduce(temp_storage).Sum(sum);
  __syncthreads();
  const float block_sum_sq = BlockReduce(temp_storage).Sum(sum_sq);

  if (threadIdx.x == 0) {
    const double cnt_d = static_cast<double>(count);
    const double mean_d =
        static_cast<double>(ref) + static_cast<double>(block_sum) / cnt_d;
    const double m2_d = std::max(0.0, static_cast<double>(block_sum_sq) -
                                          (static_cast<double>(block_sum) *
                                           static_cast<double>(block_sum)) /
                                              cnt_d);
    const int out_idx = (c * splits + s) * 3;
    partial_out[out_idx + 0] = static_cast<float>(count);
    partial_out[out_idx + 1] = static_cast<float>(mean_d);
    partial_out[out_idx + 2] = static_cast<float>(m2_d);
  }
}

__global__ void BatchNorm2dStatsStage2Kernel(
    const float *__restrict__ partial_in, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, float *__restrict__ running_mean,
    float *__restrict__ running_var, int C, int splits, float momentum,
    float eps) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) {
    return;
  }

  double acc_cnt = 0.0;
  double acc_mean = 0.0;
  double acc_m2 = 0.0;
  const float *base = partial_in + c * splits * 3;
  for (int s = 0; s < splits; ++s) {
    const double cnt_k = static_cast<double>(base[s * 3 + 0]);
    const double mean_k = static_cast<double>(base[s * 3 + 1]);
    const double m2_k = static_cast<double>(base[s * 3 + 2]);
    if (acc_cnt == 0.0) {
      acc_cnt = cnt_k;
      acc_mean = mean_k;
      acc_m2 = m2_k;
    } else {
      const double delta = mean_k - acc_mean;
      const double new_cnt = acc_cnt + cnt_k;
      acc_mean += delta * (cnt_k / new_cnt);
      acc_m2 += m2_k + delta * delta * (acc_cnt * cnt_k / new_cnt);
      acc_cnt = new_cnt;
    }
  }

  const double var_biased = acc_m2 / acc_cnt;
  const double invstd = 1.0 / sqrt(var_biased + static_cast<double>(eps));
  save_mean[c] = static_cast<float>(acc_mean);
  save_invstd[c] = static_cast<float>(invstd);
  if (running_mean != nullptr && running_var != nullptr) {
    const double var_unbiased =
        acc_cnt > 1.0 ? acc_m2 / (acc_cnt - 1.0) : var_biased;
    const double mom = static_cast<double>(momentum);
    running_mean[c] =
        static_cast<float>((1.0 - mom) * running_mean[c] + mom * acc_mean);
    running_var[c] =
        static_cast<float>((1.0 - mom) * running_var[c] + mom * var_unbiased);
  }
}

__global__ void BatchNorm2dEvalStatsKernel(
    const float *__restrict__ running_mean,
    const float *__restrict__ running_var, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, int64_t C, float eps) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c < C) {
    save_mean[c] = running_mean[c];
    save_invstd[c] =
        static_cast<float>(1.0 / sqrt(static_cast<double>(running_var[c]) +
                                      static_cast<double>(eps)));
  }
}

template <typename T, bool kVec128>
__global__ void BatchNorm2dNormalizeWarpKernel(
    const T *__restrict__ input, const float *__restrict__ weight,
    const float *__restrict__ bias, const float *__restrict__ save_mean,
    const float *__restrict__ save_invstd, T *__restrict__ output, int NC,
    int C, int HW) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps_per_block = blockDim.x >> 5;
  const int nc = blockIdx.x * warps_per_block + warp_in_block;
  if (nc >= NC) {
    return;
  }

  const int c = nc % C;
  const float scale = weight[c] * save_invstd[c];
  const float shift = bias[c] - save_mean[c] * scale;
  const int64_t base = static_cast<int64_t>(nc) * HW;

  if constexpr (kVec128) {
    constexpr int kElems = Vec128<T>::kElems;
    const int HW_vec = HW / kElems;
    const uint4 *in_v = reinterpret_cast<const uint4 *>(input + base);
    uint4 *out_v = reinterpret_cast<uint4 *>(output + base);
    for (int v = lane; v < HW_vec; v += 32) {
      typename Vec128<T>::Storage st;
      st.raw = in_v[v];
#pragma unroll
      for (int i = 0; i < kElems; ++i) {
        const float y =
            fmaf(common::cuda::Cast<float>(st.vals[i]), scale, shift);
        st.vals[i] = common::cuda::Cast<T>(y);
      }
      out_v[v] = st.raw;
    }
  } else {
    const T *in_row = input + base;
    T *out_row = output + base;
    for (int hw = lane; hw < HW; hw += 32) {
      const float y = fmaf(common::cuda::Cast<float>(in_row[hw]), scale, shift);
      out_row[hw] = common::cuda::Cast<T>(y);
    }
  }
}

template <typename T, bool kVec128>
__global__ void BatchNorm2dNormalizeBlockKernel(
    const T *__restrict__ input, const float *__restrict__ weight,
    const float *__restrict__ bias, const float *__restrict__ save_mean,
    const float *__restrict__ save_invstd, T *__restrict__ output, int NC,
    int C, int HW) {
  const int nc = blockIdx.x;
  if (nc >= NC) {
    return;
  }
  const int c = nc % C;
  const float scale = weight[c] * save_invstd[c];
  const float shift = bias[c] - save_mean[c] * scale;
  const int64_t base = static_cast<int64_t>(nc) * HW;

  if constexpr (kVec128) {
    constexpr int kElems = Vec128<T>::kElems;
    const int HW_vec = HW / kElems;
    const uint4 *in_v = reinterpret_cast<const uint4 *>(input + base);
    uint4 *out_v = reinterpret_cast<uint4 *>(output + base);
    for (int v = threadIdx.x; v < HW_vec; v += blockDim.x) {
      typename Vec128<T>::Storage st;
      st.raw = in_v[v];
#pragma unroll
      for (int i = 0; i < kElems; ++i) {
        const float y =
            fmaf(common::cuda::Cast<float>(st.vals[i]), scale, shift);
        st.vals[i] = common::cuda::Cast<T>(y);
      }
      out_v[v] = st.raw;
    }
  } else {
    const T *in_row = input + base;
    T *out_row = output + base;
    for (int hw = threadIdx.x; hw < HW; hw += blockDim.x) {
      const float y = fmaf(common::cuda::Cast<float>(in_row[hw]), scale, shift);
      out_row[hw] = common::cuda::Cast<T>(y);
    }
  }
}

template <int BLOCK_SIZE, typename T, bool kVec128>
__global__ void BatchNorm2dBackwardReduceStage1Kernel(
    const T *__restrict__ grad_output, const T *__restrict__ input,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    float *__restrict__ partial_out, int N, int C, int HW, int splits) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int c = blockIdx.x;
  const int s = blockIdx.y;
  if (c >= C || s >= splits) {
    return;
  }

  const int n_start = (s * N) / splits;
  const int n_end = ((s + 1) * N) / splits;
  const float mean = save_mean[c];
  const float invstd = save_invstd[c];

  float sum_dy = 0.0f;
  float sum_dy_xhat = 0.0f;

  if constexpr (kVec128) {
    constexpr int kElems = Vec128<T>::kElems;
    const int HW_vec = HW / kElems;
    for (int n = n_start; n < n_end; ++n) {
      const int64_t offset = (static_cast<int64_t>(n) * C + c) * HW;
      const uint4 *go_v = reinterpret_cast<const uint4 *>(grad_output + offset);
      const uint4 *in_v = reinterpret_cast<const uint4 *>(input + offset);
      for (int v = threadIdx.x; v < HW_vec; v += BLOCK_SIZE) {
        typename Vec128<T>::Storage go_st, in_st;
        go_st.raw = go_v[v];
        in_st.raw = in_v[v];
#pragma unroll
        for (int i = 0; i < kElems; ++i) {
          const float dy = common::cuda::Cast<float>(go_st.vals[i]);
          const float xhat =
              (common::cuda::Cast<float>(in_st.vals[i]) - mean) * invstd;
          sum_dy += dy;
          sum_dy_xhat = fmaf(dy, xhat, sum_dy_xhat);
        }
      }
    }
  } else {
    for (int n = n_start; n < n_end; ++n) {
      const int64_t offset = (static_cast<int64_t>(n) * C + c) * HW;
      const T *go_row = grad_output + offset;
      const T *in_row = input + offset;
      for (int hw = threadIdx.x; hw < HW; hw += BLOCK_SIZE) {
        const float dy = common::cuda::Cast<float>(go_row[hw]);
        const float xhat =
            (common::cuda::Cast<float>(in_row[hw]) - mean) * invstd;
        sum_dy += dy;
        sum_dy_xhat = fmaf(dy, xhat, sum_dy_xhat);
      }
    }
  }

  const float reduced_dy = BlockReduce(temp_storage).Sum(sum_dy);
  __syncthreads();
  const float reduced_dy_xhat = BlockReduce(temp_storage).Sum(sum_dy_xhat);

  if (threadIdx.x == 0) {
    const int out_idx = (c * splits + s) * 2;
    partial_out[out_idx + 0] = reduced_dy;
    partial_out[out_idx + 1] = reduced_dy_xhat;
  }
}

__global__ void BatchNorm2dBackwardReduceStage2Kernel(
    const float *__restrict__ partial_in, float *__restrict__ grad_weight,
    float *__restrict__ grad_bias, int C, int splits) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) {
    return;
  }
  double sum_dy = 0.0;
  double sum_dy_xhat = 0.0;
  const float *base = partial_in + c * splits * 2;
  for (int s = 0; s < splits; ++s) {
    sum_dy += static_cast<double>(base[s * 2 + 0]);
    sum_dy_xhat += static_cast<double>(base[s * 2 + 1]);
  }
  grad_bias[c] = static_cast<float>(sum_dy);
  grad_weight[c] = static_cast<float>(sum_dy_xhat);
}

template <typename T, bool kVec128>
__global__ void BatchNorm2dBackwardInputWarpKernel(
    const T *__restrict__ grad_output, const T *__restrict__ input,
    const float *__restrict__ weight, const float *__restrict__ save_mean,
    const float *__restrict__ save_invstd,
    const float *__restrict__ grad_weight, const float *__restrict__ grad_bias,
    T *__restrict__ grad_input, int NC, int C, int HW, float inv_m,
    bool training) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps_per_block = blockDim.x >> 5;
  const int nc = blockIdx.x * warps_per_block + warp_in_block;
  if (nc >= NC) {
    return;
  }

  const int c = nc % C;
  const float invstd = save_invstd[c];
  const float w_invstd = weight[c] * invstd;
  const float mean = save_mean[c];
  const float mean_dy = training ? grad_bias[c] * inv_m : 0.0f;
  const float mean_dy_xhat = training ? grad_weight[c] * inv_m : 0.0f;
  const float x_coeff = -mean_dy_xhat * invstd;
  const float c_shift = -mean_dy - x_coeff * mean;
  const int64_t base = static_cast<int64_t>(nc) * HW;

  if constexpr (kVec128) {
    constexpr int kElems = Vec128<T>::kElems;
    const int HW_vec = HW / kElems;
    const uint4 *go_v = reinterpret_cast<const uint4 *>(grad_output + base);
    const uint4 *in_v = reinterpret_cast<const uint4 *>(input + base);
    uint4 *gi_v = reinterpret_cast<uint4 *>(grad_input + base);
    for (int v = lane; v < HW_vec; v += 32) {
      typename Vec128<T>::Storage go_st, in_st, gi_st;
      go_st.raw = go_v[v];
      if (training) {
        in_st.raw = in_v[v];
      }
#pragma unroll
      for (int i = 0; i < kElems; ++i) {
        const float dy = common::cuda::Cast<float>(go_st.vals[i]);
        const float dx =
            training ? w_invstd *
                           (dy + fmaf(common::cuda::Cast<float>(in_st.vals[i]),
                                      x_coeff, c_shift))
                     : dy * w_invstd;
        gi_st.vals[i] = common::cuda::Cast<T>(dx);
      }
      gi_v[v] = gi_st.raw;
    }
  } else {
    const T *go_row = grad_output + base;
    const T *in_row = input + base;
    T *gi_row = grad_input + base;
    for (int hw = lane; hw < HW; hw += 32) {
      const float dy = common::cuda::Cast<float>(go_row[hw]);
      const float dx =
          training
              ? w_invstd * (dy + fmaf(common::cuda::Cast<float>(in_row[hw]),
                                      x_coeff, c_shift))
              : dy * w_invstd;
      gi_row[hw] = common::cuda::Cast<T>(dx);
    }
  }
}

template <typename T, bool kVec128>
__global__ void BatchNorm2dBackwardInputBlockKernel(
    const T *__restrict__ grad_output, const T *__restrict__ input,
    const float *__restrict__ weight, const float *__restrict__ save_mean,
    const float *__restrict__ save_invstd,
    const float *__restrict__ grad_weight, const float *__restrict__ grad_bias,
    T *__restrict__ grad_input, int NC, int C, int HW, float inv_m,
    bool training) {
  const int nc = blockIdx.x;
  if (nc >= NC) {
    return;
  }

  const int c = nc % C;
  const float invstd = save_invstd[c];
  const float w_invstd = weight[c] * invstd;
  const float mean = save_mean[c];
  const float mean_dy = training ? grad_bias[c] * inv_m : 0.0f;
  const float mean_dy_xhat = training ? grad_weight[c] * inv_m : 0.0f;
  const float x_coeff = -mean_dy_xhat * invstd;
  const float c_shift = -mean_dy - x_coeff * mean;
  const int64_t base = static_cast<int64_t>(nc) * HW;

  if constexpr (kVec128) {
    constexpr int kElems = Vec128<T>::kElems;
    const int HW_vec = HW / kElems;
    const uint4 *go_v = reinterpret_cast<const uint4 *>(grad_output + base);
    const uint4 *in_v = reinterpret_cast<const uint4 *>(input + base);
    uint4 *gi_v = reinterpret_cast<uint4 *>(grad_input + base);
    for (int v = threadIdx.x; v < HW_vec; v += blockDim.x) {
      typename Vec128<T>::Storage go_st, in_st, gi_st;
      go_st.raw = go_v[v];
      if (training) {
        in_st.raw = in_v[v];
      }
#pragma unroll
      for (int i = 0; i < kElems; ++i) {
        const float dy = common::cuda::Cast<float>(go_st.vals[i]);
        const float dx =
            training ? w_invstd *
                           (dy + fmaf(common::cuda::Cast<float>(in_st.vals[i]),
                                      x_coeff, c_shift))
                     : dy * w_invstd;
        gi_st.vals[i] = common::cuda::Cast<T>(dx);
      }
      gi_v[v] = gi_st.raw;
    }
  } else {
    const T *go_row = grad_output + base;
    const T *in_row = input + base;
    T *gi_row = grad_input + base;
    for (int hw = threadIdx.x; hw < HW; hw += blockDim.x) {
      const float dy = common::cuda::Cast<float>(go_row[hw]);
      const float dx =
          training
              ? w_invstd * (dy + fmaf(common::cuda::Cast<float>(in_row[hw]),
                                      x_coeff, c_shift))
              : dy * w_invstd;
      gi_row[hw] = common::cuda::Cast<T>(dx);
    }
  }
}

cudaStream_t GetCudaStream(const Device &device) {
  return dynamic_cast<infini_train::core::cuda::CudaStream *>(
             infini_train::core::GetDeviceGuardImpl(device.type())
                 ->GetStream(device))
      ->cuda_stream();
}

int ChooseSplits(int64_t N, int64_t C, int64_t HW) {
  // Aim for >= 256 blocks total so both 84-SM A40 and 170-SM RTX 5090 stay
  // saturated, while keeping enough work per split.
  const int64_t M = N * HW;
  int by_work = static_cast<int>(std::max<int64_t>(1, M / 4096));
  int by_sm = static_cast<int>(std::max<int64_t>(1, (512 + C - 1) / C));
  int splits = std::min(std::max(by_work, by_sm), kMaxSplits);
  splits = std::min(splits, static_cast<int>(N));
  return std::max(1, splits);
}

}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                   const std::shared_ptr<Tensor> &weight,
                   const std::shared_ptr<Tensor> &bias,
                   const std::shared_ptr<Tensor> &running_mean,
                   const std::shared_ptr<Tensor> &running_var, bool training,
                   float momentum, float eps) {
  CHECK_EQ(input->Dims().size(), 4);
  const int64_t N = input->Dims()[0];
  const int64_t C = input->Dims()[1];
  const int64_t H = input->Dims()[2];
  const int64_t W = input->Dims()[3];
  const int64_t HW = H * W;
  const int64_t NC = N * C;

  auto device = input->GetDevice();
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  auto save_mean = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                            DataType::kFLOAT32, device);
  auto save_invstd = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                              DataType::kFLOAT32, device);
  const auto stream = GetCudaStream(device);

  constexpr int kBlockSize = 256;
  const size_t elem_size = kDataTypeToSize.at(input->Dtype());
  const bool can_vec128 =
      ((static_cast<size_t>(HW) * elem_size) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(input->DataPtr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(output->DataPtr()) % 16 == 0);

  if (training) {
    float *rm_ptr =
        running_mean ? static_cast<float *>(running_mean->DataPtr()) : nullptr;
    float *rv_ptr =
        running_var ? static_cast<float *>(running_var->DataPtr()) : nullptr;
    const int splits = ChooseSplits(N, C, HW);
    float *scratch =
        GetBNScratchBuffer(device, static_cast<size_t>(C) * splits * 3);
    const dim3 grid(static_cast<unsigned int>(C),
                    static_cast<unsigned int>(splits));

    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
          if (can_vec128) {
            BatchNorm2dStatsStage1Kernel<kBlockSize, T, true>
                <<<grid, kBlockSize, 0, stream>>>(
                    static_cast<const T *>(input->DataPtr()), scratch,
                    static_cast<int>(N), static_cast<int>(C),
                    static_cast<int>(HW), splits);
          } else {
            BatchNorm2dStatsStage1Kernel<kBlockSize, T, false>
                <<<grid, kBlockSize, 0, stream>>>(
                    static_cast<const T *>(input->DataPtr()), scratch,
                    static_cast<int>(N), static_cast<int>(C),
                    static_cast<int>(HW), splits);
          }
        },
        "CUDA BatchNorm2dStatsStage1");

    const int s2_blocks = static_cast<int>((C + kBlockSize - 1) / kBlockSize);
    BatchNorm2dStatsStage2Kernel<<<s2_blocks, kBlockSize, 0, stream>>>(
        scratch, static_cast<float *>(save_mean->DataPtr()),
        static_cast<float *>(save_invstd->DataPtr()), rm_ptr, rv_ptr,
        static_cast<int>(C), splits, momentum, eps);
  } else {
    CHECK(running_mean != nullptr && running_var != nullptr);
    const int c_blocks = static_cast<int>((C + kBlockSize - 1) / kBlockSize);
    BatchNorm2dEvalStatsKernel<<<c_blocks, kBlockSize, 0, stream>>>(
        static_cast<const float *>(running_mean->DataPtr()),
        static_cast<const float *>(running_var->DataPtr()),
        static_cast<float *>(save_mean->DataPtr()),
        static_cast<float *>(save_invstd->DataPtr()), C, eps);
  }

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        if (HW <= 256) {
          constexpr int kWarpsPerBlock = 8;
          constexpr int kThreads = kWarpsPerBlock * 32;
          const int blocks =
              static_cast<int>((NC + kWarpsPerBlock - 1) / kWarpsPerBlock);
          if (can_vec128) {
            BatchNorm2dNormalizeWarpKernel<T, true>
                <<<blocks, kThreads, 0, stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<const float *>(weight->DataPtr()),
                    static_cast<const float *>(bias->DataPtr()),
                    static_cast<const float *>(save_mean->DataPtr()),
                    static_cast<const float *>(save_invstd->DataPtr()),
                    static_cast<T *>(output->DataPtr()), static_cast<int>(NC),
                    static_cast<int>(C), static_cast<int>(HW));
          } else {
            BatchNorm2dNormalizeWarpKernel<T, false>
                <<<blocks, kThreads, 0, stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<const float *>(weight->DataPtr()),
                    static_cast<const float *>(bias->DataPtr()),
                    static_cast<const float *>(save_mean->DataPtr()),
                    static_cast<const float *>(save_invstd->DataPtr()),
                    static_cast<T *>(output->DataPtr()), static_cast<int>(NC),
                    static_cast<int>(C), static_cast<int>(HW));
          }
        } else {
          if (can_vec128) {
            BatchNorm2dNormalizeBlockKernel<T, true>
                <<<static_cast<int>(NC), kBlockSize, 0, stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<const float *>(weight->DataPtr()),
                    static_cast<const float *>(bias->DataPtr()),
                    static_cast<const float *>(save_mean->DataPtr()),
                    static_cast<const float *>(save_invstd->DataPtr()),
                    static_cast<T *>(output->DataPtr()), static_cast<int>(NC),
                    static_cast<int>(C), static_cast<int>(HW));
          } else {
            BatchNorm2dNormalizeBlockKernel<T, false>
                <<<static_cast<int>(NC), kBlockSize, 0, stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<const float *>(weight->DataPtr()),
                    static_cast<const float *>(bias->DataPtr()),
                    static_cast<const float *>(save_mean->DataPtr()),
                    static_cast<const float *>(save_invstd->DataPtr()),
                    static_cast<T *>(output->DataPtr()), static_cast<int>(NC),
                    static_cast<int>(C), static_cast<int>(HW));
          }
        }
      },
      "CUDA BatchNorm2dNormalize");

  return {output, save_mean, save_invstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dBackward(const std::shared_ptr<Tensor> &grad_output,
                    const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &weight,
                    const std::shared_ptr<Tensor> &save_mean,
                    const std::shared_ptr<Tensor> &save_invstd, bool training) {
  CHECK_EQ(input->Dims().size(), 4);
  const int64_t N = input->Dims()[0];
  const int64_t C = input->Dims()[1];
  const int64_t H = input->Dims()[2];
  const int64_t W = input->Dims()[3];
  const int64_t HW = H * W;
  const int64_t NC = N * C;

  auto device = input->GetDevice();
  const auto go =
      (grad_output->Dtype() == input->Dtype())
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(input->Dtype()));
  auto grad_input =
      std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  auto grad_weight = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                              DataType::kFLOAT32, device);
  auto grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                            DataType::kFLOAT32, device);
  const auto stream = GetCudaStream(device);

  constexpr int kBlockSize = 256;
  const size_t elem_size = kDataTypeToSize.at(input->Dtype());
  const bool can_vec128 =
      ((static_cast<size_t>(HW) * elem_size) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(input->DataPtr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(go->DataPtr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(grad_input->DataPtr()) % 16 == 0);

  const int splits = ChooseSplits(N, C, HW);
  float *scratch =
      GetBNScratchBuffer(device, static_cast<size_t>(C) * splits * 2);
  const dim3 grid(static_cast<unsigned int>(C),
                  static_cast<unsigned int>(splits));

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        if (can_vec128) {
          BatchNorm2dBackwardReduceStage1Kernel<kBlockSize, T, true>
              <<<grid, kBlockSize, 0, stream>>>(
                  static_cast<const T *>(go->DataPtr()),
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const float *>(save_mean->DataPtr()),
                  static_cast<const float *>(save_invstd->DataPtr()), scratch,
                  static_cast<int>(N), static_cast<int>(C),
                  static_cast<int>(HW), splits);
        } else {
          BatchNorm2dBackwardReduceStage1Kernel<kBlockSize, T, false>
              <<<grid, kBlockSize, 0, stream>>>(
                  static_cast<const T *>(go->DataPtr()),
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const float *>(save_mean->DataPtr()),
                  static_cast<const float *>(save_invstd->DataPtr()), scratch,
                  static_cast<int>(N), static_cast<int>(C),
                  static_cast<int>(HW), splits);
        }
      },
      "CUDA BatchNorm2dBackwardReduceStage1");

  const int s2_blocks = static_cast<int>((C + kBlockSize - 1) / kBlockSize);
  BatchNorm2dBackwardReduceStage2Kernel<<<s2_blocks, kBlockSize, 0, stream>>>(
      scratch, static_cast<float *>(grad_weight->DataPtr()),
      static_cast<float *>(grad_bias->DataPtr()), static_cast<int>(C), splits);

  const float inv_m = 1.0f / static_cast<float>(N * HW);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        if (HW <= 256) {
          constexpr int kWarpsPerBlock = 8;
          constexpr int kThreads = kWarpsPerBlock * 32;
          const int blocks =
              static_cast<int>((NC + kWarpsPerBlock - 1) / kWarpsPerBlock);
          if (can_vec128) {
            BatchNorm2dBackwardInputWarpKernel<T, true>
                <<<blocks, kThreads, 0, stream>>>(
                    static_cast<const T *>(go->DataPtr()),
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<const float *>(weight->DataPtr()),
                    static_cast<const float *>(save_mean->DataPtr()),
                    static_cast<const float *>(save_invstd->DataPtr()),
                    static_cast<const float *>(grad_weight->DataPtr()),
                    static_cast<const float *>(grad_bias->DataPtr()),
                    static_cast<T *>(grad_input->DataPtr()),
                    static_cast<int>(NC), static_cast<int>(C),
                    static_cast<int>(HW), inv_m, training);
          } else {
            BatchNorm2dBackwardInputWarpKernel<T, false>
                <<<blocks, kThreads, 0, stream>>>(
                    static_cast<const T *>(go->DataPtr()),
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<const float *>(weight->DataPtr()),
                    static_cast<const float *>(save_mean->DataPtr()),
                    static_cast<const float *>(save_invstd->DataPtr()),
                    static_cast<const float *>(grad_weight->DataPtr()),
                    static_cast<const float *>(grad_bias->DataPtr()),
                    static_cast<T *>(grad_input->DataPtr()),
                    static_cast<int>(NC), static_cast<int>(C),
                    static_cast<int>(HW), inv_m, training);
          }
        } else {
          if (can_vec128) {
            BatchNorm2dBackwardInputBlockKernel<T, true>
                <<<static_cast<int>(NC), kBlockSize, 0, stream>>>(
                    static_cast<const T *>(go->DataPtr()),
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<const float *>(weight->DataPtr()),
                    static_cast<const float *>(save_mean->DataPtr()),
                    static_cast<const float *>(save_invstd->DataPtr()),
                    static_cast<const float *>(grad_weight->DataPtr()),
                    static_cast<const float *>(grad_bias->DataPtr()),
                    static_cast<T *>(grad_input->DataPtr()),
                    static_cast<int>(NC), static_cast<int>(C),
                    static_cast<int>(HW), inv_m, training);
          } else {
            BatchNorm2dBackwardInputBlockKernel<T, false>
                <<<static_cast<int>(NC), kBlockSize, 0, stream>>>(
                    static_cast<const T *>(go->DataPtr()),
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<const float *>(weight->DataPtr()),
                    static_cast<const float *>(save_mean->DataPtr()),
                    static_cast<const float *>(save_invstd->DataPtr()),
                    static_cast<const float *>(grad_weight->DataPtr()),
                    static_cast<const float *>(grad_bias->DataPtr()),
                    static_cast<T *>(grad_input->DataPtr()),
                    static_cast<int>(NC), static_cast<int>(C),
                    static_cast<int>(HW), inv_m, training);
          }
        }
      },
      "CUDA BatchNorm2dBackwardInput");

  return {grad_input, grad_weight, grad_bias};
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_BATCHNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dForward)
REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dBackward)

#undef REGISTER_CUDA_BATCHNORM_KERNEL
