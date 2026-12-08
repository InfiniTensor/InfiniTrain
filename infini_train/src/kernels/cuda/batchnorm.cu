#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

#include <cub/block/block_reduce.cuh>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

using TensorPtr = std::shared_ptr<Tensor>;
using Triple = std::tuple<TensorPtr, TensorPtr, TensorPtr>;

constexpr int kReduceBlockSize = 256;
constexpr int64_t kMaxBlocksPerChannel = 32;

cudaStream_t GetCudaStream(Device device) {
  return dynamic_cast<core::cuda::CudaStream *>(
             core::GetDeviceGuardImpl(device.type())->GetStream(device))
      ->cuda_stream();
}

void CheckChannelVector(const TensorPtr &tensor, Device device, DataType dtype,
                        int64_t channels, const char *name) {
  if (!tensor) {
    return;
  }
  DCHECK(tensor->GetDevice() == device) << name << ": device mismatch";
  DCHECK(tensor->IsContiguous()) << name << ": expected contiguous tensor";
  CHECK(tensor->Dtype() == dtype) << name << ": dtype mismatch";
  CHECK_EQ(tensor->Dims().size(), 1) << name << ": expected a 1-D tensor";
  CHECK_EQ(tensor->Dims()[0], channels) << name << ": channel count mismatch";
}

int64_t ChooseBlocksPerChannel(int64_t channels, int64_t count) {
  if (count < 4096 || channels >= 256) {
    return 1;
  }
  const int64_t work_blocks =
      (count + kReduceBlockSize * 4 - 1) / (kReduceBlockSize * 4);
  const int64_t max_for_grid = std::max<int64_t>(1, 4096 / channels);
  return std::min<int64_t>({kMaxBlocksPerChannel, work_blocks, max_for_grid});
}

__device__ __forceinline__ int64_t ChannelElementOffset(int64_t idx, int64_t c,
                                                        int64_t channels,
                                                        int64_t hw) {
  return ((idx / hw) * channels + c) * hw + (idx % hw);
}

struct WelfordData {
  double mean;
  double m2;
  int64_t count;
};

struct WelfordCombine {
  __device__ __forceinline__ WelfordData
  operator()(const WelfordData &a, const WelfordData &b) const {
    if (a.count == 0) {
      return b;
    }
    if (b.count == 0) {
      return a;
    }
    const int64_t total = a.count + b.count;
    const double delta = b.mean - a.mean;
    const double weight_b =
        static_cast<double>(b.count) / static_cast<double>(total);
    WelfordData out;
    out.count = total;
    out.mean = a.mean + delta * weight_b;
    out.m2 =
        a.m2 + b.m2 + delta * delta * static_cast<double>(a.count) * weight_b;
    return out;
  }
};

template <int kBlockSize, typename T>
__global__ void BatchNorm2dForwardStatsSingleKernel(
    const T *__restrict__ x, T *__restrict__ running_mean,
    T *__restrict__ running_var, T *__restrict__ save_mean,
    T *__restrict__ save_invstd, int64_t channels, int64_t hw, int64_t count,
    float momentum, float eps) {
  using BlockReduce = cub::BlockReduce<double, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ double shared_mean;

  const int64_t c = blockIdx.x;
  double sum = 0.0;
  for (int64_t i = threadIdx.x; i < count; i += kBlockSize) {
    sum +=
        common::cuda::Cast<double>(x[ChannelElementOffset(i, c, channels, hw)]);
  }
  const double total_sum = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) {
    shared_mean = total_sum / static_cast<double>(count);
  }
  __syncthreads();

  const double mean = shared_mean;
  double sq_sum = 0.0;
  for (int64_t i = threadIdx.x; i < count; i += kBlockSize) {
    const double diff = common::cuda::Cast<double>(
                            x[ChannelElementOffset(i, c, channels, hw)]) -
                        mean;
    sq_sum += diff * diff;
  }
  const double total_sq = BlockReduce(temp_storage).Sum(sq_sum);

  if (threadIdx.x == 0) {
    const double var = total_sq / static_cast<double>(count);
    const double invstd = 1.0 / sqrt(var + static_cast<double>(eps));
    save_mean[c] = common::cuda::Cast<T>(mean);
    save_invstd[c] = common::cuda::Cast<T>(invstd);
    if (running_mean != nullptr) {
      const double unbiased = total_sq / static_cast<double>(count - 1);
      const double m_coef = static_cast<double>(momentum);
      const double prev_mean = common::cuda::Cast<double>(running_mean[c]);
      const double prev_var = common::cuda::Cast<double>(running_var[c]);
      running_mean[c] =
          common::cuda::Cast<T>((1.0 - m_coef) * prev_mean + m_coef * mean);
      running_var[c] =
          common::cuda::Cast<T>((1.0 - m_coef) * prev_var + m_coef * unbiased);
    }
  }
}

template <int kBlockSize, typename T>
__global__ void BatchNorm2dWelfordPartialKernel(const T *__restrict__ x,
                                                double *__restrict__ partials,
                                                int64_t channels, int64_t hw,
                                                int64_t count,
                                                int64_t blocks_per_channel) {
  using BlockReduce = cub::BlockReduce<WelfordData, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t bx = blockIdx.x;
  const int64_t c = blockIdx.y;
  const int64_t chunk = (count + blocks_per_channel - 1) / blocks_per_channel;
  const int64_t start = bx * chunk;
  const int64_t end = start + chunk < count ? start + chunk : count;

  WelfordData local{0.0, 0.0, 0};
  for (int64_t i = start + threadIdx.x; i < end; i += kBlockSize) {
    const double val =
        common::cuda::Cast<double>(x[ChannelElementOffset(i, c, channels, hw)]);
    local.count += 1;
    const double delta = val - local.mean;
    local.mean += delta / static_cast<double>(local.count);
    const double delta2 = val - local.mean;
    local.m2 += delta * delta2;
  }

  const WelfordData reduced =
      BlockReduce(temp_storage).Reduce(local, WelfordCombine{});
  if (threadIdx.x == 0) {
    const int64_t slot = (c * blocks_per_channel + bx) * 3;
    partials[slot + 0] = reduced.mean;
    partials[slot + 1] = reduced.m2;
    partials[slot + 2] = static_cast<double>(reduced.count);
  }
}

template <typename T>
__global__ void BatchNorm2dWelfordFinalizeKernel(
    const double *__restrict__ partials, T *__restrict__ running_mean,
    T *__restrict__ running_var, T *__restrict__ save_mean,
    T *__restrict__ save_invstd, int64_t channels, int64_t count,
    int64_t blocks_per_channel, float momentum, float eps) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  WelfordData acc{0.0, 0.0, 0};
  const WelfordCombine combine{};
  for (int64_t bx = 0; bx < blocks_per_channel; ++bx) {
    const int64_t slot = (c * blocks_per_channel + bx) * 3;
    const WelfordData item{partials[slot + 0], partials[slot + 1],
                           static_cast<int64_t>(partials[slot + 2])};
    acc = combine(acc, item);
  }
  const double mean = acc.mean;
  const double var = acc.m2 / static_cast<double>(count);
  const double invstd = 1.0 / sqrt(var + static_cast<double>(eps));
  save_mean[c] = common::cuda::Cast<T>(mean);
  save_invstd[c] = common::cuda::Cast<T>(invstd);
  if (running_mean != nullptr) {
    const double unbiased = acc.m2 / static_cast<double>(count - 1);
    const double m_coef = static_cast<double>(momentum);
    const double prev_mean = common::cuda::Cast<double>(running_mean[c]);
    const double prev_var = common::cuda::Cast<double>(running_var[c]);
    running_mean[c] =
        common::cuda::Cast<T>((1.0 - m_coef) * prev_mean + m_coef * mean);
    running_var[c] =
        common::cuda::Cast<T>((1.0 - m_coef) * prev_var + m_coef * unbiased);
  }
}

template <typename T>
__global__ void BatchNorm2dEvalStatsKernel(const T *__restrict__ running_mean,
                                           const T *__restrict__ running_var,
                                           T *__restrict__ save_mean,
                                           T *__restrict__ save_invstd,
                                           int64_t channels, float eps) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  const double var = common::cuda::Cast<double>(running_var[c]);
  save_mean[c] = running_mean[c];
  save_invstd[c] =
      common::cuda::Cast<T>(1.0 / sqrt(var + static_cast<double>(eps)));
}

template <typename T>
__global__ void BatchNorm2dForwardApplyKernel(
    const T *__restrict__ x, const T *__restrict__ weight,
    const T *__restrict__ bias, const T *__restrict__ save_mean,
    const T *__restrict__ save_invstd, T *__restrict__ y, int64_t channels,
    int64_t hw, int64_t total) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t c = (idx / hw) % channels;
  const float mean = common::cuda::Cast<float>(save_mean[c]);
  const float invstd = common::cuda::Cast<float>(save_invstd[c]);
  const float norm = (common::cuda::Cast<float>(x[idx]) - mean) * invstd;
  const float val = weight != nullptr
                        ? norm * common::cuda::Cast<float>(weight[c]) +
                              common::cuda::Cast<float>(bias[c])
                        : norm;
  y[idx] = common::cuda::Cast<T>(val);
}

template <int kBlockSize, typename T>
__global__ void BatchNorm2dBackwardReduceSingleKernel(
    const T *__restrict__ dy, const T *__restrict__ x,
    const T *__restrict__ save_mean, const T *__restrict__ save_invstd,
    double *__restrict__ sum_dy_out, double *__restrict__ sum_dy_xhat_out,
    T *__restrict__ dw, T *__restrict__ db, int64_t channels, int64_t hw,
    int64_t count) {
  using BlockReduce = cub::BlockReduce<double, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage_dy;
  __shared__ typename BlockReduce::TempStorage temp_storage_dy_xhat;

  const int64_t c = blockIdx.x;
  const double mean = common::cuda::Cast<double>(save_mean[c]);
  const double invstd = common::cuda::Cast<double>(save_invstd[c]);

  double sum_dy = 0.0;
  double sum_dy_xhat = 0.0;
  for (int64_t i = threadIdx.x; i < count; i += kBlockSize) {
    const int64_t off = ChannelElementOffset(i, c, channels, hw);
    const double grad = common::cuda::Cast<double>(dy[off]);
    const double xhat = (common::cuda::Cast<double>(x[off]) - mean) * invstd;
    sum_dy += grad;
    sum_dy_xhat += grad * xhat;
  }

  const double total_dy = BlockReduce(temp_storage_dy).Sum(sum_dy);
  const double total_dy_xhat =
      BlockReduce(temp_storage_dy_xhat).Sum(sum_dy_xhat);

  if (threadIdx.x == 0) {
    if (sum_dy_out != nullptr) {
      sum_dy_out[c] = total_dy;
      sum_dy_xhat_out[c] = total_dy_xhat;
    }
    if (dw != nullptr) {
      dw[c] = common::cuda::Cast<T>(total_dy_xhat);
      db[c] = common::cuda::Cast<T>(total_dy);
    }
  }
}

template <int kBlockSize, typename T>
__global__ void BatchNorm2dBackwardReducePartialKernel(
    const T *__restrict__ dy, const T *__restrict__ x,
    const T *__restrict__ save_mean, const T *__restrict__ save_invstd,
    double *__restrict__ partials, int64_t channels, int64_t hw, int64_t count,
    int64_t blocks_per_channel) {
  using BlockReduce = cub::BlockReduce<double, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage_dy;
  __shared__ typename BlockReduce::TempStorage temp_storage_dy_xhat;

  const int64_t bx = blockIdx.x;
  const int64_t c = blockIdx.y;
  const int64_t chunk = (count + blocks_per_channel - 1) / blocks_per_channel;
  const int64_t start = bx * chunk;
  const int64_t end = start + chunk < count ? start + chunk : count;

  const double mean = common::cuda::Cast<double>(save_mean[c]);
  const double invstd = common::cuda::Cast<double>(save_invstd[c]);

  double sum_dy = 0.0;
  double sum_dy_xhat = 0.0;
  for (int64_t i = start + threadIdx.x; i < end; i += kBlockSize) {
    const int64_t off = ChannelElementOffset(i, c, channels, hw);
    const double grad = common::cuda::Cast<double>(dy[off]);
    const double xhat = (common::cuda::Cast<double>(x[off]) - mean) * invstd;
    sum_dy += grad;
    sum_dy_xhat += grad * xhat;
  }

  const double total_dy = BlockReduce(temp_storage_dy).Sum(sum_dy);
  const double total_dy_xhat =
      BlockReduce(temp_storage_dy_xhat).Sum(sum_dy_xhat);

  if (threadIdx.x == 0) {
    const int64_t slot = (c * blocks_per_channel + bx) * 2;
    partials[slot + 0] = total_dy;
    partials[slot + 1] = total_dy_xhat;
  }
}

template <typename T>
__global__ void BatchNorm2dBackwardReduceFinalizeKernel(
    const double *__restrict__ partials, double *__restrict__ sum_dy_out,
    double *__restrict__ sum_dy_xhat_out, T *__restrict__ dw,
    T *__restrict__ db, int64_t channels, int64_t blocks_per_channel) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  double total_dy = 0.0;
  double total_dy_xhat = 0.0;
  for (int64_t bx = 0; bx < blocks_per_channel; ++bx) {
    const int64_t slot = (c * blocks_per_channel + bx) * 2;
    total_dy += partials[slot + 0];
    total_dy_xhat += partials[slot + 1];
  }
  if (sum_dy_out != nullptr) {
    sum_dy_out[c] = total_dy;
    sum_dy_xhat_out[c] = total_dy_xhat;
  }
  if (dw != nullptr) {
    dw[c] = common::cuda::Cast<T>(total_dy_xhat);
    db[c] = common::cuda::Cast<T>(total_dy);
  }
}

template <typename T>
__global__ void BatchNorm2dBackwardInputKernel(
    const T *__restrict__ dy, const T *__restrict__ x,
    const T *__restrict__ weight, const T *__restrict__ save_mean,
    const T *__restrict__ save_invstd, const double *__restrict__ sum_dy,
    const double *__restrict__ sum_dy_xhat, T *__restrict__ dx,
    int64_t channels, int64_t hw, int64_t count, int64_t total, bool training) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t c = (idx / hw) % channels;
  const double invstd = common::cuda::Cast<double>(save_invstd[c]);
  const double scale =
      invstd *
      (weight != nullptr ? common::cuda::Cast<double>(weight[c]) : 1.0);
  const double grad = common::cuda::Cast<double>(dy[idx]);
  double value = grad;
  if (training) {
    const double inv_count = 1.0 / static_cast<double>(count);
    const double mean = common::cuda::Cast<double>(save_mean[c]);
    const double xhat = (common::cuda::Cast<double>(x[idx]) - mean) * invstd;
    value = grad - sum_dy[c] * inv_count - xhat * (sum_dy_xhat[c] * inv_count);
  }
  dx[idx] = common::cuda::Cast<T>(scale * value);
}

__global__ void IncrementNumBatchesTrackedKernel(int64_t *value) {
  *value += 1;
}

}  // namespace

Triple BatchNorm2dForward(const TensorPtr &x, const TensorPtr &weight,
                          const TensorPtr &bias, const TensorPtr &running_mean,
                          const TensorPtr &running_var, bool training,
                          float momentum, float eps) {
  DCHECK(x != nullptr);
  const auto device = x->GetDevice();
  DCHECK(device.IsCUDA());
  DCHECK(x->IsContiguous());
  DCHECK_EQ(x->Dims().size(), 4);
  const auto dtype = x->Dtype();

  const auto &dims = x->Dims();
  const int64_t batch = dims[0];
  const int64_t channels = dims[1];
  const int64_t hw = dims[2] * dims[3];
  const int64_t count = batch * hw;
  const int64_t total = count * channels;
  CHECK_GT(channels, 0);
  CHECK_GT(count, 0);
  CHECK_EQ(weight != nullptr, bias != nullptr);
  CHECK_EQ(running_mean != nullptr, running_var != nullptr);
  if (training) {
    CHECK_GT(count, 1);
  } else {
    CHECK(running_mean != nullptr);
  }
  CheckChannelVector(weight, device, dtype, channels, "weight");
  CheckChannelVector(bias, device, dtype, channels, "bias");
  CheckChannelVector(running_mean, device, dtype, channels, "running_mean");
  CheckChannelVector(running_var, device, dtype, channels, "running_var");

  core::DeviceGuard guard(device);
  const cudaStream_t stream = GetCudaStream(device);

  auto y = std::make_shared<Tensor>(dims, dtype, device);
  auto save_mean =
      std::make_shared<Tensor>(std::vector<int64_t>{channels}, dtype, device);
  auto save_invstd =
      std::make_shared<Tensor>(std::vector<int64_t>{channels}, dtype, device);

  const int64_t blocks_per_channel =
      training ? ChooseBlocksPerChannel(channels, count) : 1;
  TensorPtr partials;
  if (training && blocks_per_channel > 1) {
    partials = std::make_shared<Tensor>(
        std::vector<int64_t>{channels, blocks_per_channel, 3},
        DataType::kFLOAT64, device);
  }

  const size_t apply_threads =
      common::cuda::ChooseBlockSize(static_cast<size_t>(total));
  const size_t apply_blocks =
      (static_cast<size_t>(total) + apply_threads - 1) / apply_threads;

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        const auto *x_ptr = static_cast<const T *>(x->DataPtr());
        const auto *w_ptr =
            weight ? static_cast<const T *>(weight->DataPtr()) : nullptr;
        const auto *b_ptr =
            bias ? static_cast<const T *>(bias->DataPtr()) : nullptr;
        auto *rm_ptr =
            running_mean ? static_cast<T *>(running_mean->DataPtr()) : nullptr;
        auto *rv_ptr =
            running_var ? static_cast<T *>(running_var->DataPtr()) : nullptr;
        auto *y_ptr = static_cast<T *>(y->DataPtr());
        auto *mean_ptr = static_cast<T *>(save_mean->DataPtr());
        auto *inv_ptr = static_cast<T *>(save_invstd->DataPtr());

        if (training) {
          if (blocks_per_channel == 1) {
            BatchNorm2dForwardStatsSingleKernel<kReduceBlockSize, T>
                <<<static_cast<unsigned int>(channels), kReduceBlockSize, 0,
                   stream>>>(x_ptr, rm_ptr, rv_ptr, mean_ptr, inv_ptr, channels,
                             hw, count, momentum, eps);
            CUDA_CHECK(cudaGetLastError());
          } else {
            auto *partials_ptr = static_cast<double *>(partials->DataPtr());
            const dim3 grid(static_cast<unsigned int>(blocks_per_channel),
                            static_cast<unsigned int>(channels));
            BatchNorm2dWelfordPartialKernel<kReduceBlockSize, T>
                <<<grid, kReduceBlockSize, 0, stream>>>(x_ptr, partials_ptr,
                                                        channels, hw, count,
                                                        blocks_per_channel);
            CUDA_CHECK(cudaGetLastError());

            const size_t fin_threads =
                common::cuda::ChooseBlockSize(static_cast<size_t>(channels));
            const size_t fin_blocks =
                (static_cast<size_t>(channels) + fin_threads - 1) / fin_threads;
            BatchNorm2dWelfordFinalizeKernel<T>
                <<<fin_blocks, fin_threads, 0, stream>>>(
                    partials_ptr, rm_ptr, rv_ptr, mean_ptr, inv_ptr, channels,
                    count, blocks_per_channel, momentum, eps);
            CUDA_CHECK(cudaGetLastError());
          }
        } else {
          const size_t stats_threads =
              common::cuda::ChooseBlockSize(static_cast<size_t>(channels));
          const size_t stats_blocks =
              (static_cast<size_t>(channels) + stats_threads - 1) /
              stats_threads;
          BatchNorm2dEvalStatsKernel<T>
              <<<stats_blocks, stats_threads, 0, stream>>>(
                  rm_ptr, rv_ptr, mean_ptr, inv_ptr, channels, eps);
          CUDA_CHECK(cudaGetLastError());
        }

        BatchNorm2dForwardApplyKernel<T>
            <<<apply_blocks, apply_threads, 0, stream>>>(
                x_ptr, w_ptr, b_ptr, mean_ptr, inv_ptr, y_ptr, channels, hw,
                total);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA BatchNorm2dForward");

  return {y, save_mean, save_invstd};
}

Triple BatchNorm2dBackward(const TensorPtr &dy, const TensorPtr &x,
                           const TensorPtr &weight, const TensorPtr &bias,
                           const TensorPtr &save_mean,
                           const TensorPtr &save_invstd, bool training,
                           float /*eps*/) {
  DCHECK(x != nullptr && dy != nullptr);
  const auto device = x->GetDevice();
  DCHECK(device.IsCUDA());
  DCHECK(dy->GetDevice() == device);
  DCHECK(x->IsContiguous() && dy->IsContiguous());
  DCHECK_EQ(x->Dims().size(), 4);
  CHECK(dy->Dims() == x->Dims());
  const auto dtype = x->Dtype();
  CHECK(dy->Dtype() == dtype);

  const auto &dims = x->Dims();
  const int64_t batch = dims[0];
  const int64_t channels = dims[1];
  const int64_t hw = dims[2] * dims[3];
  const int64_t count = batch * hw;
  const int64_t total = count * channels;
  CHECK_GT(channels, 0);
  CHECK_GT(count, 0);
  CHECK(save_mean != nullptr && save_invstd != nullptr);
  CHECK_EQ(weight != nullptr, bias != nullptr);
  CheckChannelVector(weight, device, dtype, channels, "weight");
  CheckChannelVector(bias, device, dtype, channels, "bias");
  CheckChannelVector(save_mean, device, dtype, channels, "save_mean");
  CheckChannelVector(save_invstd, device, dtype, channels, "save_invstd");

  core::DeviceGuard guard(device);
  const cudaStream_t stream = GetCudaStream(device);

  auto dx = std::make_shared<Tensor>(dims, dtype, device);
  TensorPtr dw;
  TensorPtr db;
  if (weight != nullptr) {
    dw =
        std::make_shared<Tensor>(std::vector<int64_t>{channels}, dtype, device);
    db =
        std::make_shared<Tensor>(std::vector<int64_t>{channels}, dtype, device);
  }

  const bool need_reduce = training || weight != nullptr;
  const int64_t blocks_per_channel =
      need_reduce ? ChooseBlocksPerChannel(channels, count) : 1;
  TensorPtr sum_dy_buf;
  TensorPtr sum_dy_xhat_buf;
  TensorPtr partials;
  if (training) {
    sum_dy_buf = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                          DataType::kFLOAT64, device);
    sum_dy_xhat_buf = std::make_shared<Tensor>(std::vector<int64_t>{channels},
                                               DataType::kFLOAT64, device);
  }
  if (need_reduce && blocks_per_channel > 1) {
    partials = std::make_shared<Tensor>(
        std::vector<int64_t>{channels, blocks_per_channel, 2},
        DataType::kFLOAT64, device);
  }

  const size_t dx_threads =
      common::cuda::ChooseBlockSize(static_cast<size_t>(total));
  const size_t dx_blocks =
      (static_cast<size_t>(total) + dx_threads - 1) / dx_threads;

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        const auto *dy_ptr = static_cast<const T *>(dy->DataPtr());
        const auto *x_ptr = static_cast<const T *>(x->DataPtr());
        const auto *w_ptr =
            weight ? static_cast<const T *>(weight->DataPtr()) : nullptr;
        const auto *mean_ptr = static_cast<const T *>(save_mean->DataPtr());
        const auto *inv_ptr = static_cast<const T *>(save_invstd->DataPtr());
        auto *dx_ptr = static_cast<T *>(dx->DataPtr());
        auto *dw_ptr = dw ? static_cast<T *>(dw->DataPtr()) : nullptr;
        auto *db_ptr = db ? static_cast<T *>(db->DataPtr()) : nullptr;
        auto *sum_dy_ptr =
            sum_dy_buf ? static_cast<double *>(sum_dy_buf->DataPtr()) : nullptr;
        auto *sum_dy_xhat_ptr =
            sum_dy_xhat_buf ? static_cast<double *>(sum_dy_xhat_buf->DataPtr())
                            : nullptr;

        if (need_reduce) {
          if (blocks_per_channel == 1) {
            BatchNorm2dBackwardReduceSingleKernel<kReduceBlockSize, T>
                <<<static_cast<unsigned int>(channels), kReduceBlockSize, 0,
                   stream>>>(dy_ptr, x_ptr, mean_ptr, inv_ptr, sum_dy_ptr,
                             sum_dy_xhat_ptr, dw_ptr, db_ptr, channels, hw,
                             count);
            CUDA_CHECK(cudaGetLastError());
          } else {
            auto *partials_ptr = static_cast<double *>(partials->DataPtr());
            const dim3 grid(static_cast<unsigned int>(blocks_per_channel),
                            static_cast<unsigned int>(channels));
            BatchNorm2dBackwardReducePartialKernel<kReduceBlockSize, T>
                <<<grid, kReduceBlockSize, 0, stream>>>(
                    dy_ptr, x_ptr, mean_ptr, inv_ptr, partials_ptr, channels,
                    hw, count, blocks_per_channel);
            CUDA_CHECK(cudaGetLastError());

            const size_t fin_threads =
                common::cuda::ChooseBlockSize(static_cast<size_t>(channels));
            const size_t fin_blocks =
                (static_cast<size_t>(channels) + fin_threads - 1) / fin_threads;
            BatchNorm2dBackwardReduceFinalizeKernel<T>
                <<<fin_blocks, fin_threads, 0, stream>>>(
                    partials_ptr, sum_dy_ptr, sum_dy_xhat_ptr, dw_ptr, db_ptr,
                    channels, blocks_per_channel);
            CUDA_CHECK(cudaGetLastError());
          }
        }

        BatchNorm2dBackwardInputKernel<T><<<dx_blocks, dx_threads, 0, stream>>>(
            dy_ptr, x_ptr, w_ptr, mean_ptr, inv_ptr, sum_dy_ptr,
            sum_dy_xhat_ptr, dx_ptr, channels, hw, count, total, training);
        CUDA_CHECK(cudaGetLastError());
      },
      "CUDA BatchNorm2dBackward");

  return {dx, dw, db};
}

// num_batches_tracked is an integer scalar buffer updated once per training
// forward; it has no gradient, so it is a plain kernel rather than a Function.
void IncrementNumBatchesTracked(
    const std::shared_ptr<Tensor> &num_batches_tracked) {
  CHECK(num_batches_tracked != nullptr)
      << "IncrementNumBatchesTracked: buffer must not be null";
  CHECK(num_batches_tracked->Dtype() == DataType::kINT64)
      << "IncrementNumBatchesTracked: buffer must be int64";
  CHECK_EQ(num_batches_tracked->NumElements(), 1)
      << "IncrementNumBatchesTracked: buffer must hold exactly one value";

  const auto device = num_batches_tracked->GetDevice();
  core::DeviceGuard guard(device);
  const cudaStream_t stream = GetCudaStream(device);
  IncrementNumBatchesTrackedKernel<<<1, 1, 0, stream>>>(
      static_cast<int64_t *>(num_batches_tracked->DataPtr()));
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_BATCHNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dForward)
REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dBackward)
REGISTER_CUDA_BATCHNORM_KERNEL(IncrementNumBatchesTracked)

#undef REGISTER_CUDA_BATCHNORM_KERNEL
