#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <cub/block/block_reduce.cuh>

#ifdef USE_CUDNN
#include <cudnn.h>
#endif

#include "glog/logging.h"

#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

constexpr int kBlockSize = 256;

// Number of blocks per channel used to parallelise the per-channel reductions.
// One block per channel leaves most SMs idle for small C (ResNet C=64..512).
inline int ChooseChannelSplit(int64_t N, int64_t C) {
  constexpr int64_t kTargetBlocks = 680;  // ~4 blocks per SM on a 170-SM GPU
  int64_t s = (kTargetBlocks + C - 1) / C;
  if (s < 1) {
    s = 1;
  }
  if (s > N) {
    s = N;
  }
  return static_cast<int>(s);
}

template <int BLOCK_SIZE, typename T>
__global__ void BatchNorm2dStatsPartialKernel(const T *__restrict__ input,
                                              float *__restrict__ partial,
                                              int N, int C, int HW, int S) {
  using BlockReduce = cub::BlockReduce<double, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ double shared_sum;
  __shared__ double shared_sumsq;

  const int c = blockIdx.x;
  const int s = blockIdx.y;
  if (c >= C || s >= S) {
    return;
  }
  const int M = N * HW;

  double sum = 0.0;
  double sumsq = 0.0;
  if (HW >= BLOCK_SIZE) {
    for (int n = s; n < N; n += S) {
      const int base = (n * C + c) * HW;
      for (int hw = threadIdx.x; hw < HW; hw += BLOCK_SIZE) {
        const double x =
            static_cast<double>(common::cuda::Cast<float>(input[base + hw]));
        sum += x;
        sumsq += x * x;
      }
    }
  } else {
    for (int idx = s * BLOCK_SIZE + threadIdx.x; idx < M;
         idx += S * BLOCK_SIZE) {
      const int n = idx / HW;
      const int hw = idx - n * HW;
      const double x = static_cast<double>(
          common::cuda::Cast<float>(input[(n * C + c) * HW + hw]));
      sum += x;
      sumsq += x * x;
    }
  }

  const double block_sum = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) {
    shared_sum = block_sum;
  }
  __syncthreads();
  const double block_sumsq = BlockReduce(temp_storage).Sum(sumsq);
  if (threadIdx.x == 0) {
    shared_sumsq = block_sumsq;
    partial[(c * S + s) * 2 + 0] = static_cast<float>(shared_sum);
    partial[(c * S + s) * 2 + 1] = static_cast<float>(shared_sumsq);
  }
}

template <int BLOCK_SIZE>
__global__ void BatchNorm2dStatsFinalizeKernel(
    const float *__restrict__ partial, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, float *__restrict__ running_mean,
    float *__restrict__ running_var, int C, int S, int64_t M, float momentum,
    float eps) {
  const int c = blockIdx.x * BLOCK_SIZE + threadIdx.x;
  if (c >= C) {
    return;
  }
  double sum = 0.0;
  double sumsq = 0.0;
  for (int s = 0; s < S; ++s) {
    sum += static_cast<double>(partial[(c * S + s) * 2 + 0]);
    sumsq += static_cast<double>(partial[(c * S + s) * 2 + 1]);
  }
  const double inv_m = 1.0 / static_cast<double>(M);
  const double mean = sum * inv_m;
  double var_biased = sumsq * inv_m - mean * mean;
  if (var_biased < 0.0) {
    var_biased = 0.0;
  }
  const double invstd = 1.0 / sqrt(var_biased + static_cast<double>(eps));
  save_mean[c] = static_cast<float>(mean);
  save_invstd[c] = static_cast<float>(invstd);
  if (running_mean != nullptr && running_var != nullptr) {
    const double var_unbiased =
        M > 1 ? var_biased * static_cast<double>(M) / static_cast<double>(M - 1)
              : var_biased;
    const double mom = static_cast<double>(momentum);
    running_mean[c] =
        static_cast<float>((1.0 - mom) * running_mean[c] + mom * mean);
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

// One block per (n, c) plane when HW is large enough to fill the block; avoids
// the per-element 64-bit division of the generic path.
template <typename T>
__global__ void BatchNorm2dNormalizePlaneKernel(
    const T *__restrict__ input, const float *__restrict__ weight,
    const float *__restrict__ bias, const float *__restrict__ save_mean,
    const float *__restrict__ save_invstd, T *__restrict__ output, int C,
    int HW) {
  const int c = blockIdx.x;
  const int n = blockIdx.y;
  const float scale = weight[c] * save_invstd[c];
  const float mean = save_mean[c];
  const float b = bias[c];
  const int64_t base = (static_cast<int64_t>(n) * C + c) * HW;
  for (int hw = threadIdx.x; hw < HW; hw += blockDim.x) {
    const float x = common::cuda::Cast<float>(input[base + hw]);
    output[base + hw] = common::cuda::Cast<T>((x - mean) * scale + b);
  }
}

template <typename T>
__global__ void BatchNorm2dNormalizeKernel(
    const T *__restrict__ input, const float *__restrict__ weight,
    const float *__restrict__ bias, const float *__restrict__ save_mean,
    const float *__restrict__ save_invstd, T *__restrict__ output,
    int64_t total, int64_t C, int64_t HW) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t c = (idx / HW) % C;
    const float x = common::cuda::Cast<float>(input[idx]);
    const float y = (x - save_mean[c]) * (weight[c] * save_invstd[c]) + bias[c];
    output[idx] = common::cuda::Cast<T>(y);
  }
}

template <int BLOCK_SIZE, typename T>
__global__ void BatchNorm2dBackwardReducePartialKernel(
    const T *__restrict__ grad_output, const T *__restrict__ input,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    float *__restrict__ partial, int N, int C, int HW, int S) {
  using BlockReduce = cub::BlockReduce<double, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ double shared_dy;
  __shared__ double shared_dy_xhat;

  const int c = blockIdx.x;
  const int s = blockIdx.y;
  if (c >= C || s >= S) {
    return;
  }
  const int M = N * HW;
  const double mean = static_cast<double>(save_mean[c]);
  const double invstd = static_cast<double>(save_invstd[c]);

  double sum_dy = 0.0;
  double sum_dy_xhat = 0.0;
  if (HW >= BLOCK_SIZE) {
    for (int n = s; n < N; n += S) {
      const int base = (n * C + c) * HW;
      for (int hw = threadIdx.x; hw < HW; hw += BLOCK_SIZE) {
        const double dy = static_cast<double>(
            common::cuda::Cast<float>(grad_output[base + hw]));
        const double xhat =
            (static_cast<double>(common::cuda::Cast<float>(input[base + hw])) -
             mean) *
            invstd;
        sum_dy += dy;
        sum_dy_xhat += dy * xhat;
      }
    }
  } else {
    for (int idx = s * BLOCK_SIZE + threadIdx.x; idx < M;
         idx += S * BLOCK_SIZE) {
      const int n = idx / HW;
      const int hw = idx - n * HW;
      const int offset = (n * C + c) * HW + hw;
      const double dy =
          static_cast<double>(common::cuda::Cast<float>(grad_output[offset]));
      const double xhat =
          (static_cast<double>(common::cuda::Cast<float>(input[offset])) -
           mean) *
          invstd;
      sum_dy += dy;
      sum_dy_xhat += dy * xhat;
    }
  }

  const double block_dy = BlockReduce(temp_storage).Sum(sum_dy);
  if (threadIdx.x == 0) {
    shared_dy = block_dy;
  }
  __syncthreads();
  const double block_dy_xhat = BlockReduce(temp_storage).Sum(sum_dy_xhat);
  if (threadIdx.x == 0) {
    shared_dy_xhat = block_dy_xhat;
    partial[(c * S + s) * 2 + 0] = static_cast<float>(shared_dy);
    partial[(c * S + s) * 2 + 1] = static_cast<float>(shared_dy_xhat);
  }
}

template <int BLOCK_SIZE>
__global__ void BatchNorm2dBackwardReduceFinalizeKernel(
    const float *__restrict__ partial, float *__restrict__ grad_weight,
    float *__restrict__ grad_bias, int C, int S) {
  const int c = blockIdx.x * BLOCK_SIZE + threadIdx.x;
  if (c >= C) {
    return;
  }
  double sum_dy = 0.0;
  double sum_dy_xhat = 0.0;
  for (int s = 0; s < S; ++s) {
    sum_dy += static_cast<double>(partial[(c * S + s) * 2 + 0]);
    sum_dy_xhat += static_cast<double>(partial[(c * S + s) * 2 + 1]);
  }
  grad_bias[c] = static_cast<float>(sum_dy);
  grad_weight[c] = static_cast<float>(sum_dy_xhat);
}

template <typename T>
__global__ void BatchNorm2dBackwardInputKernel(
    const T *__restrict__ grad_output, const T *__restrict__ input,
    const float *__restrict__ weight, const float *__restrict__ save_mean,
    const float *__restrict__ save_invstd,
    const float *__restrict__ grad_weight, const float *__restrict__ grad_bias,
    T *__restrict__ grad_input, int64_t total, int64_t N, int64_t C, int64_t HW,
    bool training) {
  const int64_t M = N * HW;
  const float inv_m = 1.0f / static_cast<float>(M);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const int64_t c = (idx / HW) % C;
    const float dy = common::cuda::Cast<float>(grad_output[idx]);
    const float w_invstd = weight[c] * save_invstd[c];
    if (training) {
      const float xhat =
          (common::cuda::Cast<float>(input[idx]) - save_mean[c]) *
          save_invstd[c];
      const float dx =
          w_invstd * (dy - (grad_bias[c] + xhat * grad_weight[c]) * inv_m);
      grad_input[idx] = common::cuda::Cast<T>(dx);
    } else {
      grad_input[idx] = common::cuda::Cast<T>(dy * w_invstd);
    }
  }
}

template <typename T>
__global__ void BatchNorm2dBackwardInputPlaneKernel(
    const T *__restrict__ grad_output, const T *__restrict__ input,
    const float *__restrict__ weight, const float *__restrict__ save_mean,
    const float *__restrict__ save_invstd,
    const float *__restrict__ grad_weight, const float *__restrict__ grad_bias,
    T *__restrict__ grad_input, int64_t N, int64_t C, int64_t HW,
    bool training) {
  const int64_t M = N * HW;
  const float inv_m = 1.0f / static_cast<float>(M);
  const int c = blockIdx.x;
  const int n = blockIdx.y;
  const int64_t base = (static_cast<int64_t>(n) * C + c) * HW;
  const float w_invstd = weight[c] * save_invstd[c];
  const float mean = save_mean[c];
  const float invstd = save_invstd[c];
  const float gb = grad_bias[c];
  const float gw = grad_weight[c];
  for (int hw = threadIdx.x; hw < HW; hw += blockDim.x) {
    const float dy = common::cuda::Cast<float>(grad_output[base + hw]);
    if (training) {
      const float xhat =
          (common::cuda::Cast<float>(input[base + hw]) - mean) * invstd;
      const float dx = w_invstd * (dy - (gb + xhat * gw) * inv_m);
      grad_input[base + hw] = common::cuda::Cast<T>(dx);
    } else {
      grad_input[base + hw] = common::cuda::Cast<T>(dy * w_invstd);
    }
  }
}

#ifdef USE_CUDNN

#define CUDNN_BN_CHECK(call)                               \
  do {                                                     \
    cudnnStatus_t status = (call);                         \
    CHECK_EQ(status, CUDNN_STATUS_SUCCESS)                 \
        << "cuDNN error: " << cudnnGetErrorString(status); \
  } while (0)

cudnnHandle_t GetCudnnHandle(const Device &device, cudaStream_t stream) {
  struct HandleHolder {
    cudnnHandle_t handle = nullptr;
    int dev_idx = -1;
    ~HandleHolder() {
      if (handle != nullptr) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        cudaSetDevice(dev_idx);
        cudnnDestroy(handle);
        cudaSetDevice(prev_dev);
      }
    }
  };
  thread_local std::unordered_map<int, HandleHolder> handles;
  auto &holder = handles[device.index()];
  if (holder.handle == nullptr) {
    CUDNN_BN_CHECK(cudnnCreate(&holder.handle));
    holder.dev_idx = device.index();
  }
  CUDNN_BN_CHECK(cudnnSetStream(holder.handle, stream));
  return holder.handle;
}

#endif

cudaStream_t GetCudaStream(const Device &device) {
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
  CHECK_EQ(input->Dims().size(), 4);
  const int64_t N = input->Dims()[0];
  const int64_t C = input->Dims()[1];
  const int64_t H = input->Dims()[2];
  const int64_t W = input->Dims()[3];
  const int64_t HW = H * W;
  const int64_t total = N * C * HW;

  auto device = input->GetDevice();
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  auto save_mean = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                            DataType::kFLOAT32, device);
  auto save_invstd = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                              DataType::kFLOAT32, device);
  const auto stream = GetCudaStream(device);

#ifdef USE_CUDNN
  if (training && input->Dtype() == DataType::kFLOAT32 && N * HW >= 8192 &&
      running_mean != nullptr && running_var != nullptr &&
      weight->Dtype() == DataType::kFLOAT32 &&
      bias->Dtype() == DataType::kFLOAT32) {
    cudnnHandle_t handle = GetCudnnHandle(device, stream);
    cudnnTensorDescriptor_t x_desc = nullptr;
    cudnnTensorDescriptor_t y_desc = nullptr;
    cudnnTensorDescriptor_t p_desc = nullptr;
    CUDNN_BN_CHECK(cudnnCreateTensorDescriptor(&x_desc));
    CUDNN_BN_CHECK(cudnnSetTensor4dDescriptor(
        x_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, static_cast<int>(N),
        static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)));
    CUDNN_BN_CHECK(cudnnCreateTensorDescriptor(&y_desc));
    CUDNN_BN_CHECK(cudnnSetTensor4dDescriptor(
        y_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, static_cast<int>(N),
        static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)));
    CUDNN_BN_CHECK(cudnnCreateTensorDescriptor(&p_desc));
    CUDNN_BN_CHECK(cudnnSetTensor4dDescriptor(p_desc, CUDNN_TENSOR_NCHW,
                                              CUDNN_DATA_FLOAT, 1,
                                              static_cast<int>(C), 1, 1));
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUDNN_BN_CHECK(cudnnBatchNormalizationForwardTraining(
        handle, CUDNN_BATCHNORM_SPATIAL, &alpha, &beta, x_desc,
        input->DataPtr(), y_desc, output->DataPtr(), p_desc, weight->DataPtr(),
        bias->DataPtr(), momentum,
        static_cast<float *>(running_mean->DataPtr()),
        static_cast<float *>(running_var->DataPtr()), eps,
        static_cast<float *>(save_mean->DataPtr()),
        static_cast<float *>(save_invstd->DataPtr())));
    CUDNN_BN_CHECK(cudnnDestroyTensorDescriptor(x_desc));
    CUDNN_BN_CHECK(cudnnDestroyTensorDescriptor(y_desc));
    CUDNN_BN_CHECK(cudnnDestroyTensorDescriptor(p_desc));
    return {output, save_mean, save_invstd};
  }
#endif

  if (training) {
    float *rm_ptr =
        running_mean ? static_cast<float *>(running_mean->DataPtr()) : nullptr;
    float *rv_ptr =
        running_var ? static_cast<float *>(running_var->DataPtr()) : nullptr;
    const int split = ChooseChannelSplit(N, C);
    auto partial = std::make_shared<Tensor>(std::vector<int64_t>{C * split * 2},
                                            DataType::kFLOAT32, device);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
          const dim3 grid(static_cast<unsigned>(C),
                          static_cast<unsigned>(split));
          BatchNorm2dStatsPartialKernel<kBlockSize>
              <<<grid, kBlockSize, 0, stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<float *>(partial->DataPtr()), static_cast<int>(N),
                  static_cast<int>(C), static_cast<int>(HW), split);
          const int fin_blocks =
              static_cast<int>((C + kBlockSize - 1) / kBlockSize);
          BatchNorm2dStatsFinalizeKernel<kBlockSize>
              <<<fin_blocks, kBlockSize, 0, stream>>>(
                  static_cast<const float *>(partial->DataPtr()),
                  static_cast<float *>(save_mean->DataPtr()),
                  static_cast<float *>(save_invstd->DataPtr()), rm_ptr, rv_ptr,
                  static_cast<int>(C), split, N * HW, momentum, eps);
        },
        "CUDA BatchNorm2dStats");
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
        if (HW >= kBlockSize && N <= 65535 && C <= 65535) {
          const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(N));
          BatchNorm2dNormalizePlaneKernel<<<grid, kBlockSize, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const float *>(weight->DataPtr()),
              static_cast<const float *>(bias->DataPtr()),
              static_cast<const float *>(save_mean->DataPtr()),
              static_cast<const float *>(save_invstd->DataPtr()),
              static_cast<T *>(output->DataPtr()), static_cast<int>(C),
              static_cast<int>(HW));
        } else {
          const int norm_blocks = static_cast<int>(
              std::min<int64_t>((total + kBlockSize - 1) / kBlockSize, 65535));
          BatchNorm2dNormalizeKernel<<<norm_blocks, kBlockSize, 0, stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const float *>(weight->DataPtr()),
              static_cast<const float *>(bias->DataPtr()),
              static_cast<const float *>(save_mean->DataPtr()),
              static_cast<const float *>(save_invstd->DataPtr()),
              static_cast<T *>(output->DataPtr()), total, C, HW);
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
                    const std::shared_ptr<Tensor> &save_invstd, bool training,
                    float eps) {
  CHECK_EQ(input->Dims().size(), 4);
  const int64_t N = input->Dims()[0];
  const int64_t C = input->Dims()[1];
  const int64_t H = input->Dims()[2];
  const int64_t W = input->Dims()[3];
  const int64_t HW = H * W;
  const int64_t total = N * C * HW;

  auto device = input->GetDevice();
  auto grad_input =
      std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  auto grad_weight = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                              DataType::kFLOAT32, device);
  auto grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                            DataType::kFLOAT32, device);
  const auto stream = GetCudaStream(device);

#ifdef USE_CUDNN
  if (training && input->Dtype() == DataType::kFLOAT32 && N * HW >= 8192) {
    cudnnHandle_t handle = GetCudnnHandle(device, stream);
    cudnnTensorDescriptor_t x_desc = nullptr;
    cudnnTensorDescriptor_t dy_desc = nullptr;
    cudnnTensorDescriptor_t dx_desc = nullptr;
    cudnnTensorDescriptor_t p_desc = nullptr;
    CUDNN_BN_CHECK(cudnnCreateTensorDescriptor(&x_desc));
    CUDNN_BN_CHECK(cudnnSetTensor4dDescriptor(
        x_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, static_cast<int>(N),
        static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)));
    CUDNN_BN_CHECK(cudnnCreateTensorDescriptor(&dy_desc));
    CUDNN_BN_CHECK(cudnnSetTensor4dDescriptor(
        dy_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, static_cast<int>(N),
        static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)));
    CUDNN_BN_CHECK(cudnnCreateTensorDescriptor(&dx_desc));
    CUDNN_BN_CHECK(cudnnSetTensor4dDescriptor(
        dx_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, static_cast<int>(N),
        static_cast<int>(C), static_cast<int>(H), static_cast<int>(W)));
    CUDNN_BN_CHECK(cudnnCreateTensorDescriptor(&p_desc));
    CUDNN_BN_CHECK(cudnnSetTensor4dDescriptor(p_desc, CUDNN_TENSOR_NCHW,
                                              CUDNN_DATA_FLOAT, 1,
                                              static_cast<int>(C), 1, 1));
    const float alpha_data_diff = 1.0f;
    const float beta_data_diff = 0.0f;
    const float alpha_param_diff = 1.0f;
    const float beta_param_diff = 0.0f;
    CUDNN_BN_CHECK(cudnnBatchNormalizationBackward(
        handle, CUDNN_BATCHNORM_SPATIAL, &alpha_data_diff, &beta_data_diff,
        &alpha_param_diff, &beta_param_diff, x_desc, input->DataPtr(), dy_desc,
        grad_output->DataPtr(), dx_desc, grad_input->DataPtr(), p_desc,
        weight->DataPtr(), static_cast<float *>(grad_weight->DataPtr()),
        static_cast<float *>(grad_bias->DataPtr()), eps,
        static_cast<const float *>(save_mean->DataPtr()),
        static_cast<const float *>(save_invstd->DataPtr())));
    CUDNN_BN_CHECK(cudnnDestroyTensorDescriptor(x_desc));
    CUDNN_BN_CHECK(cudnnDestroyTensorDescriptor(dy_desc));
    CUDNN_BN_CHECK(cudnnDestroyTensorDescriptor(dx_desc));
    CUDNN_BN_CHECK(cudnnDestroyTensorDescriptor(p_desc));
    return {grad_input, grad_weight, grad_bias};
  }
#endif

  const int split = ChooseChannelSplit(N, C);
  auto partial = std::make_shared<Tensor>(std::vector<int64_t>{C * split * 2},
                                          DataType::kFLOAT32, device);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(split));
        BatchNorm2dBackwardReducePartialKernel<kBlockSize>
            <<<grid, kBlockSize, 0, stream>>>(
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<const T *>(input->DataPtr()),
                static_cast<const float *>(save_mean->DataPtr()),
                static_cast<const float *>(save_invstd->DataPtr()),
                static_cast<float *>(partial->DataPtr()), static_cast<int>(N),
                static_cast<int>(C), static_cast<int>(HW), split);
        const int fin_blocks =
            static_cast<int>((C + kBlockSize - 1) / kBlockSize);
        BatchNorm2dBackwardReduceFinalizeKernel<kBlockSize>
            <<<fin_blocks, kBlockSize, 0, stream>>>(
                static_cast<const float *>(partial->DataPtr()),
                static_cast<float *>(grad_weight->DataPtr()),
                static_cast<float *>(grad_bias->DataPtr()), static_cast<int>(C),
                split);
      },
      "CUDA BatchNorm2dBackwardReduce");

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        if (HW >= kBlockSize && N <= 65535 && C <= 65535) {
          const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(N));
          BatchNorm2dBackwardInputPlaneKernel<<<grid, kBlockSize, 0, stream>>>(
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<const T *>(input->DataPtr()),
              static_cast<const float *>(weight->DataPtr()),
              static_cast<const float *>(save_mean->DataPtr()),
              static_cast<const float *>(save_invstd->DataPtr()),
              static_cast<const float *>(grad_weight->DataPtr()),
              static_cast<const float *>(grad_bias->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), N, C, HW, training);
        } else {
          const int dx_blocks = static_cast<int>(
              std::min<int64_t>((total + kBlockSize - 1) / kBlockSize, 65535));
          BatchNorm2dBackwardInputKernel<<<dx_blocks, kBlockSize, 0, stream>>>(
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<const T *>(input->DataPtr()),
              static_cast<const float *>(weight->DataPtr()),
              static_cast<const float *>(save_mean->DataPtr()),
              static_cast<const float *>(save_invstd->DataPtr()),
              static_cast<const float *>(grad_weight->DataPtr()),
              static_cast<const float *>(grad_bias->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), total, N, C, HW,
              training);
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
