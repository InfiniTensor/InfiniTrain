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
#include "infini_train/include/nn/layout_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

namespace {
constexpr int kBlockSize = 256;

template <int BLOCK_SIZE, typename T>
__global__ void BatchNorm2dStatsKernel(
    const T *__restrict__ x, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, float *__restrict__ running_mean,
    float *__restrict__ running_var, int64_t n, int64_t c, int64_t hw,
    float momentum, float eps) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ float shared_mean;

  const int64_t ch = blockIdx.x;
  const int64_t m = n * hw;

  // Pass 1: mean
  float local_sum = 0.0f;
  for (int64_t idx = threadIdx.x; idx < m; idx += BLOCK_SIZE) {
    const int64_t ni = idx / hw;
    const int64_t s = idx % hw;
    local_sum += common::cuda::Cast<float>(x[(ni * c + ch) * hw + s]);
  }
  const float total_sum = BlockReduce(temp_storage).Sum(local_sum);
  if (threadIdx.x == 0) {
    shared_mean = total_sum / static_cast<float>(m);
  }
  __syncthreads();

  // Pass 2: variance (two-pass for numerical stability)
  const float mean = shared_mean;
  float local_var = 0.0f;
  for (int64_t idx = threadIdx.x; idx < m; idx += BLOCK_SIZE) {
    const int64_t ni = idx / hw;
    const int64_t s = idx % hw;
    const float diff = common::cuda::Cast<float>(x[(ni * c + ch) * hw + s]) - mean;
    local_var += diff * diff;
  }
  const float total_var = BlockReduce(temp_storage).Sum(local_var);
  if (threadIdx.x == 0) {
    const float biased_var = total_var / static_cast<float>(m);
    const float invstd = rsqrtf(biased_var + eps);
    save_mean[ch] = mean;
    save_invstd[ch] = invstd;
    if (running_mean != nullptr && running_var != nullptr) {
      const float unbiased_var =
          m > 1 ? total_var / static_cast<float>(m - 1) : 0.0f;
      running_mean[ch] = (1.0f - momentum) * running_mean[ch] + momentum * mean;
      running_var[ch] =
          (1.0f - momentum) * running_var[ch] + momentum * unbiased_var;
    }
  }
}

__global__ void BatchNorm2dEvalStatsKernel(const float *__restrict__ r_mean,
                                           const float *__restrict__ r_var,
                                           float *__restrict__ save_mean,
                                           float *__restrict__ save_invstd,
                                           int64_t c, float eps) {
  const int64_t ch =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ch < c) {
    save_mean[ch] = r_mean[ch];
    save_invstd[ch] = rsqrtf(r_var[ch] + eps);
  }
}

template <typename T, typename TParam>
__global__ void BatchNorm2dApplyKernel(
    const T *__restrict__ x, const TParam *__restrict__ gamma,
    const TParam *__restrict__ beta, const float *__restrict__ mean,
    const float *__restrict__ invstd, T *__restrict__ y, int64_t total,
    int64_t c, int64_t hw) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t ch = (idx / hw) % c;
  const float norm =
      (common::cuda::Cast<float>(x[idx]) - mean[ch]) * invstd[ch];
  const float g = gamma != nullptr ? common::cuda::Cast<float>(gamma[ch]) : 1.0f;
  const float b = beta != nullptr ? common::cuda::Cast<float>(beta[ch]) : 0.0f;
  y[idx] = common::cuda::Cast<T>(norm * g + b);
}

template <int BLOCK_SIZE, typename T>
__global__ void BatchNorm2dBackwardReduceKernel(
    const T *__restrict__ dy, const T *__restrict__ x,
    const float *__restrict__ mean, const float *__restrict__ invstd,
    float *__restrict__ sum_dy_out, float *__restrict__ sum_dy_xhat_out,
    int64_t n, int64_t c, int64_t hw) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_sum_dy;
  __shared__ typename BlockReduce::TempStorage temp_sum_dy_xhat;

  const int64_t ch = blockIdx.x;
  const int64_t m = n * hw;
  const float mean_val = mean[ch];
  const float invstd_val = invstd[ch];

  float local_dy = 0.0f;
  float local_dy_xhat = 0.0f;
  for (int64_t idx = threadIdx.x; idx < m; idx += BLOCK_SIZE) {
    const int64_t ni = idx / hw;
    const int64_t s = idx % hw;
    const int64_t off = (ni * c + ch) * hw + s;
    const float dy_v = common::cuda::Cast<float>(dy[off]);
    const float xhat = (common::cuda::Cast<float>(x[off]) - mean_val) * invstd_val;
    local_dy += dy_v;
    local_dy_xhat += dy_v * xhat;
  }

  const float total_dy = BlockReduce(temp_sum_dy).Sum(local_dy);
  const float total_dy_xhat = BlockReduce(temp_sum_dy_xhat).Sum(local_dy_xhat);
  if (threadIdx.x == 0) {
    sum_dy_out[ch] = total_dy;
    sum_dy_xhat_out[ch] = total_dy_xhat;
  }
}

template <typename T, typename TParam>
__global__ void BatchNorm2dBackwardInputKernel(
    const T *__restrict__ dy, const T *__restrict__ x,
    const TParam *__restrict__ gamma, const float *__restrict__ mean,
    const float *__restrict__ invstd, const float *__restrict__ sum_dy,
    const float *__restrict__ sum_dy_xhat, T *__restrict__ dx, int64_t total,
    int64_t c, int64_t hw, int64_t m, bool training) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int64_t ch = (idx / hw) % c;
  const float g = gamma != nullptr ? common::cuda::Cast<float>(gamma[ch]) : 1.0f;
  const float invstd_val = invstd[ch];
  const float dy_v = common::cuda::Cast<float>(dy[idx]);
  if (training) {
    const float inv_m = 1.0f / static_cast<float>(m);
    const float xhat =
        (common::cuda::Cast<float>(x[idx]) - mean[ch]) * invstd_val;
    const float dx_v =
        g * invstd_val *
        (dy_v - sum_dy[ch] * inv_m - xhat * sum_dy_xhat[ch] * inv_m);
    dx[idx] = common::cuda::Cast<T>(dx_v);
  } else {
    dx[idx] = common::cuda::Cast<T>(dy_v * g * invstd_val);
  }
}

template <typename TParam>
__global__ void CopyFloatToParamKernel(const float *__restrict__ src,
                                       TParam *__restrict__ dst, int64_t c) {
  const int64_t ch =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ch < c) {
    dst[ch] = common::cuda::Cast<TParam>(src[ch]);
  }
}

cudaStream_t GetCurrentCudaStream(const Device &device) {
  return dynamic_cast<infini_train::core::cuda::CudaStream *>(
             infini_train::core::GetDeviceGuardImpl(device.type())
                 ->GetStream(device))
      ->cuda_stream();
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
  const auto shape = nn::ValidateNCHW(input, "CUDA BatchNorm2dForward");
  auto device = input->GetDevice();
  auto dtype = input->Dtype();
  const cudaStream_t stream = GetCurrentCudaStream(device);

  const int64_t n = shape.n;
  const int64_t c = shape.c;
  const int64_t hw = shape.h * shape.w;
  const int64_t total = n * c * hw;

  auto output = std::make_shared<Tensor>(input->Dims(), dtype, device);
  auto save_mean =
      std::make_shared<Tensor>(std::vector<int64_t>{c}, DataType::kFLOAT32,
                               device);
  auto save_invstd =
      std::make_shared<Tensor>(std::vector<int64_t>{c}, DataType::kFLOAT32,
                               device);

  // Ensure running stats are FP32 on device.
  std::shared_ptr<Tensor> r_mean_fp32 = running_mean;
  std::shared_ptr<Tensor> r_var_fp32 = running_var;
  if (running_mean != nullptr && running_mean->Dtype() != DataType::kFLOAT32) {
    r_mean_fp32 =
        std::make_shared<Tensor>(running_mean->To(DataType::kFLOAT32));
  }
  if (running_var != nullptr && running_var->Dtype() != DataType::kFLOAT32) {
    r_var_fp32 = std::make_shared<Tensor>(running_var->To(DataType::kFLOAT32));
  }

  if (training) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          BatchNorm2dStatsKernel<kBlockSize, T>
              <<<static_cast<int>(c), kBlockSize, 0, stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<float *>(save_mean->DataPtr()),
                  static_cast<float *>(save_invstd->DataPtr()),
                  r_mean_fp32 ? static_cast<float *>(r_mean_fp32->DataPtr())
                              : nullptr,
                  r_var_fp32 ? static_cast<float *>(r_var_fp32->DataPtr())
                             : nullptr,
                  n, c, hw, momentum, eps);
        },
        "CUDA BatchNorm2dStats");
    if (running_mean != nullptr && r_mean_fp32.get() != running_mean.get()) {
      running_mean->CopyFrom(r_mean_fp32->To(running_mean->Dtype()));
    }
    if (running_var != nullptr && r_var_fp32.get() != running_var.get()) {
      running_var->CopyFrom(r_var_fp32->To(running_var->Dtype()));
    }
  } else {
    CHECK(r_mean_fp32 != nullptr && r_var_fp32 != nullptr);
    const int c_blocks = static_cast<int>((c + kBlockSize - 1) / kBlockSize);
    BatchNorm2dEvalStatsKernel<<<c_blocks, kBlockSize, 0, stream>>>(
        static_cast<const float *>(r_mean_fp32->DataPtr()),
        static_cast<const float *>(r_var_fp32->DataPtr()),
        static_cast<float *>(save_mean->DataPtr()),
        static_cast<float *>(save_invstd->DataPtr()), c, eps);
  }

  const int apply_blocks =
      static_cast<int>((total + kBlockSize - 1) / kBlockSize);
  const DataType param_dtype =
      weight != nullptr ? weight->Dtype() : DataType::kFLOAT32;

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
            param_dtype,
            [=]<typename TParam>() {
              BatchNorm2dApplyKernel<T, TParam>
                  <<<apply_blocks, kBlockSize, 0, stream>>>(
                      static_cast<const T *>(input->DataPtr()),
                      weight ? static_cast<const TParam *>(weight->DataPtr())
                             : nullptr,
                      bias ? static_cast<const TParam *>(bias->DataPtr())
                           : nullptr,
                      static_cast<const float *>(save_mean->DataPtr()),
                      static_cast<const float *>(save_invstd->DataPtr()),
                      static_cast<T *>(output->DataPtr()), total, c, hw);
            },
            "CUDA BatchNorm2dApply Param");
      },
      "CUDA BatchNorm2dApply");

  return {output, save_mean, save_invstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dBackward(const std::shared_ptr<Tensor> &grad_output,
                    const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &weight,
                    const std::shared_ptr<Tensor> &save_mean,
                    const std::shared_ptr<Tensor> &save_invstd, bool training) {
  const auto shape = nn::ValidateNCHW(input, "CUDA BatchNorm2dBackward");
  auto device = input->GetDevice();
  auto dtype = input->Dtype();
  const cudaStream_t stream = GetCurrentCudaStream(device);

  const int64_t n = shape.n;
  const int64_t c = shape.c;
  const int64_t hw = shape.h * shape.w;
  const int64_t m = n * hw;
  const int64_t total = n * c * hw;

  auto dy_match =
      grad_output->Dtype() == dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(dtype));

  auto sum_dy =
      std::make_shared<Tensor>(std::vector<int64_t>{c}, DataType::kFLOAT32,
                               device);
  auto sum_dy_xhat =
      std::make_shared<Tensor>(std::vector<int64_t>{c}, DataType::kFLOAT32,
                               device);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        BatchNorm2dBackwardReduceKernel<kBlockSize, T>
            <<<static_cast<int>(c), kBlockSize, 0, stream>>>(
                static_cast<const T *>(dy_match->DataPtr()),
                static_cast<const T *>(input->DataPtr()),
                static_cast<const float *>(save_mean->DataPtr()),
                static_cast<const float *>(save_invstd->DataPtr()),
                static_cast<float *>(sum_dy->DataPtr()),
                static_cast<float *>(sum_dy_xhat->DataPtr()), n, c, hw);
      },
      "CUDA BatchNorm2dBackwardReduce");

  auto grad_input = std::make_shared<Tensor>(input->Dims(), dtype, device);
  const DataType param_dtype =
      weight != nullptr ? weight->Dtype() : DataType::kFLOAT32;
  const int apply_blocks =
      static_cast<int>((total + kBlockSize - 1) / kBlockSize);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
            param_dtype,
            [=]<typename TParam>() {
              BatchNorm2dBackwardInputKernel<T, TParam>
                  <<<apply_blocks, kBlockSize, 0, stream>>>(
                      static_cast<const T *>(dy_match->DataPtr()),
                      static_cast<const T *>(input->DataPtr()),
                      weight ? static_cast<const TParam *>(weight->DataPtr())
                             : nullptr,
                      static_cast<const float *>(save_mean->DataPtr()),
                      static_cast<const float *>(save_invstd->DataPtr()),
                      static_cast<const float *>(sum_dy->DataPtr()),
                      static_cast<const float *>(sum_dy_xhat->DataPtr()),
                      static_cast<T *>(grad_input->DataPtr()), total, c, hw, m,
                      training);
            },
            "CUDA BatchNorm2dBackwardInput Param");
      },
      "CUDA BatchNorm2dBackwardInput");

  std::shared_ptr<Tensor> grad_weight = nullptr;
  std::shared_ptr<Tensor> grad_bias = nullptr;
  if (weight != nullptr) {
    if (param_dtype == DataType::kFLOAT32) {
      grad_weight = sum_dy_xhat;
      grad_bias = sum_dy;
    } else {
      grad_weight =
          std::make_shared<Tensor>(std::vector<int64_t>{c}, param_dtype, device);
      grad_bias =
          std::make_shared<Tensor>(std::vector<int64_t>{c}, param_dtype, device);
      const int c_blocks = static_cast<int>((c + kBlockSize - 1) / kBlockSize);
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          param_dtype,
          [=]<typename TParam>() {
            CopyFloatToParamKernel<TParam>
                <<<c_blocks, kBlockSize, 0, stream>>>(
                    static_cast<const float *>(sum_dy_xhat->DataPtr()),
                    static_cast<TParam *>(grad_weight->DataPtr()), c);
            CopyFloatToParamKernel<TParam>
                <<<c_blocks, kBlockSize, 0, stream>>>(
                    static_cast<const float *>(sum_dy->DataPtr()),
                    static_cast<TParam *>(grad_bias->DataPtr()), c);
          },
          "CUDA BatchNorm2dBackward ParamCast");
    }
  }

  return {grad_input, grad_weight, grad_bias};
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_BATCHNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dForward)
REGISTER_CUDA_BATCHNORM_KERNEL(BatchNorm2dBackward)

#undef REGISTER_CUDA_BATCHNORM_KERNEL
