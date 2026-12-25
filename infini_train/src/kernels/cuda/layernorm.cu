#include "infini_train/src/kernels/layernorm.h"

#include <float.h>

#include <cub/block/block_reduce.cuh>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/layout_dispatch.h"

namespace infini_train::kernels::cuda {
namespace {
struct RowLayout {
  int length;
  int64_t batch, token, feature;
};

RowLayout Rows(const Tensor &x) {
  if (x.IsContiguous()) return {0, 0, x.Dims()[2], 1};
  const auto &s = x.Strides();
  return {static_cast<int>(x.Dims()[1]), s[0], s[1], s[2]};
}

__device__ int64_t RowOffset(RowLayout layout, int r) {
  // Dense tokens don't need division or a batch lookup.
  if (!layout.length) return r * layout.token;
  return (r / layout.length) * layout.batch +
         (r % layout.length) * layout.token;
}
}  // namespace

template <int BLOCK_SIZE, int CacheSize, typename T>
__global__ void LayerNormForwardKernel(const T *input, const T *weight,
                                       const T *bias, float *mean_out,
                                       float *rstd_out, T *output, float eps,
                                       int embed_dim, RowLayout xs, int64_t ws,
                                       int64_t bs) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  using MeanReduce = cub::BlockReduce<double, BLOCK_SIZE>;
  __shared__ typename MeanReduce::TempStorage temp_storage_mean;
  __shared__ typename BlockReduce::TempStorage temp_storage_rstd;
  __shared__ float shared_mean;
  __shared__ float shared_rstd;

  const int token_idx = blockIdx.x;
  const T *x =
      input + (CacheSize ? token_idx * embed_dim : RowOffset(xs, token_idx));
  T *y = output + token_idx * embed_dim;

  // Keep the original reduction order for well-conditioned rows. Even
  // a one-ulp change in the statistics can cross a subsequent BF16 midpoint.
  __shared__ typename BlockReduce::TempStorage temp_storage_sum;
  __shared__ bool centered;
  // Reuse each lane's input values for centered variance and output.
  // Keep the same reduction order, including on short, partial rows.
  __shared__ float values[CacheSize ? CacheSize : 1];
  double precise_sum = 0.0;
  float sum = 0.f;
  float sqsum = 0.f;
  for (int i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
    float val = common::cuda::Cast<float>(x[CacheSize ? i : i * xs.feature]);
    if constexpr (CacheSize > 0) values[i] = val;
    precise_sum += val;
    sum += val;
    sqsum += val * val;
  }
  const double precise_total = MeanReduce(temp_storage_mean).Sum(precise_sum);
  const float total = BlockReduce(temp_storage_sum).Sum(sum);
  const float squares = BlockReduce(temp_storage_rstd).Sum(sqsum);
  if (threadIdx.x == 0) {
    const float mean = total / embed_dim;
    const float second = squares / embed_dim;
    // Limit cancellation: the variance must retain at least half the
    // second moment. Recompute near-constant and overflowing rows below.
    // Large opposite-signed values can also cancel in the mean itself.
    // Allow one FP32 epsilon per level of the block reduction tree.
    const float reference = precise_total / embed_dim;
    centered = !isfinite(second) || mean * mean > 0.5f * second ||
               fabsf(mean - reference) >
                   8.f * FLT_EPSILON * fmaxf(1.f, fabsf(reference));
    if (centered) shared_mean = reference;
    if (!centered) {
      shared_mean = mean;
      shared_rstd = rsqrtf((second - mean * mean) + eps);
    }
  }
  __syncthreads();

  if (centered) {
    float deviations = 0.f;
    for (int i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
      float d = (CacheSize ? values[i]
                           : common::cuda::Cast<float>(x[i * xs.feature])) -
                shared_mean;
      deviations += d * d;
    }
    const float variance_sum = BlockReduce(temp_storage_rstd).Sum(deviations);
    if (threadIdx.x == 0) shared_rstd = rsqrtf(variance_sum / embed_dim + eps);
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    mean_out[token_idx] = shared_mean;
    rstd_out[token_idx] = shared_rstd;
  }

  for (int i = threadIdx.x; i < embed_dim; i += BLOCK_SIZE) {
    float norm = ((CacheSize ? values[i]
                             : common::cuda::Cast<float>(x[i * xs.feature])) -
                  shared_mean) *
                 shared_rstd;
    y[i] = common::cuda::Cast<T>(
        norm * common::cuda::Cast<float>(weight[CacheSize ? i : i * ws]) +
        common::cuda::Cast<float>(bias[CacheSize ? i : i * bs]));
  }
}

NormTriple LayerNormForward(const NormTensor &input, const NormTensor &weight,
                            const NormTensor &bias, float eps) {
  LayoutPlan plan("LayerNorm");
  auto [x, w, b] = PrepareLayerNorm(plan, input, weight, bias);
  const auto &dims = x->Dims();
  const std::vector<int64_t> rows{dims[0], dims[1]};
  auto dtype = x->Dtype();
  auto output = std::make_shared<Tensor>(dims, dtype, x->GetDevice());
  auto mean =
      std::make_shared<Tensor>(rows, DataType::kFLOAT32, x->GetDevice());
  auto rstd =
      std::make_shared<Tensor>(rows, DataType::kFLOAT32, x->GetDevice());
  if (!x->NumElements()) {
    plan.Empty();
    plan.Output(*output);
    plan.Output(*mean);
    plan.Output(*rstd);
    return {output, mean, rstd};
  }
  LayoutRead rx(*x), rw(*w), rb(*b);
  auto write_y = output->BeginDenseWrite();
  auto write_m = mean->BeginDenseWrite();
  auto write_s = rstd->BeginDenseWrite();
  constexpr int BLOCK_SIZE = 256;
  const int num_blocks = dims[0] * dims[1];
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [&]<typename T>() {
        constexpr int kCacheSize = BLOCK_SIZE * 8;
        auto launch = [&]<int CacheSize>() {
          LayerNormForwardKernel<BLOCK_SIZE, CacheSize>
              <<<num_blocks, BLOCK_SIZE, 0, cuda_stream>>>(
                  static_cast<const T *>(rx.Data()),
                  static_cast<const T *>(rw.Data()),
                  static_cast<const T *>(rb.Data()),
                  static_cast<float *>(write_m.MutableDataPtr()),
                  static_cast<float *>(write_s.MutableDataPtr()),
                  static_cast<T *>(write_y.MutableDataPtr()), eps, dims[2],
                  Rows(*x), w->Strides()[0], b->Strides()[0]);
        };
        if (dims[2] <= kCacheSize && x->IsContiguous() && w->IsContiguous() &&
            b->IsContiguous())
          launch.template operator()<kCacheSize>();
        else
          launch.template operator()<0>();
      },
      "CUDA LayerNormForward");
  plan.Output(*output);
  plan.Output(*mean);
  plan.Output(*rstd);
  return {output, mean, rstd};
}

template <int BLOCK_SIZE, typename T>
__global__ void LayerNormInputGradKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ mean, const float *__restrict__ rstd,
    const T *__restrict__ weight, T *__restrict__ grad_input, int embed_dim,
    RowLayout xs, RowLayout gs, int64_t ws) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_mean;
  __shared__ typename BlockReduce::TempStorage temp_storage_norm;
  __shared__ float shared_mean;
  __shared__ float shared_norm;

  int tid = threadIdx.x;
  int token_idx = blockIdx.x;

  const T *input_ptr = input + RowOffset(xs, token_idx);
  const T *grad_output_ptr = grad_output + RowOffset(gs, token_idx);
  T *grad_input_ptr = grad_input + token_idx * embed_dim;

  float mean_val = mean[token_idx];
  float rstd_val = rstd[token_idx];

  float dnorm_mean = 0.f;
  float dnorm_norm_mean = 0.f;

  for (int i = tid; i < embed_dim; i += BLOCK_SIZE) {
    float dnorm = common::cuda::Cast<float>(weight[i * ws]) *
                  common::cuda::Cast<float>(grad_output_ptr[i * gs.feature]);
    float norm =
        (common::cuda::Cast<float>(input_ptr[i * xs.feature]) - mean_val) *
        rstd_val;
    dnorm_mean += dnorm;
    dnorm_norm_mean += dnorm * norm;
  }

  dnorm_mean = BlockReduce(temp_storage_mean).Sum(dnorm_mean);
  dnorm_norm_mean = BlockReduce(temp_storage_norm).Sum(dnorm_norm_mean);

  if (tid == 0) {
    float mean_d = dnorm_mean / embed_dim;
    float norm_d = dnorm_norm_mean / embed_dim;
    shared_mean = mean_d;
    shared_norm = norm_d;
  }
  __syncthreads();

  for (int i = tid; i < embed_dim; i += BLOCK_SIZE) {
    float norm =
        (common::cuda::Cast<float>(input_ptr[i * xs.feature]) - mean_val) *
        rstd_val;
    float grad_output_val =
        common::cuda::Cast<float>(grad_output_ptr[i * gs.feature]);

    grad_input_ptr[i] = common::cuda::Cast<T>(
        (common::cuda::Cast<float>(weight[i * ws]) * grad_output_val -
         shared_mean - norm * shared_norm) *
        rstd_val);
  }
}

template <int BLOCK_SIZE, typename T>
__global__ void LayerNormParameterGradKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ mean, const float *__restrict__ rstd,
    T *__restrict__ grad_weight, T *__restrict__ grad_bias, int64_t num_tokens,
    RowLayout xs, RowLayout gs) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage_weight;
  __shared__ typename BlockReduce::TempStorage temp_storage_bias;

  int feature_idx = blockIdx.x;
  float grad_weight_sum = 0.0f;
  float grad_bias_sum = 0.0f;

  for (int64_t token_idx = threadIdx.x; token_idx < num_tokens;
       token_idx += BLOCK_SIZE) {
    int64_t x_offset = RowOffset(xs, token_idx) + feature_idx * xs.feature;
    int64_t dy_offset = RowOffset(gs, token_idx) + feature_idx * gs.feature;
    float grad_output_val = common::cuda::Cast<float>(grad_output[dy_offset]);
    float norm =
        (common::cuda::Cast<float>(input[x_offset]) - mean[token_idx]) *
        rstd[token_idx];
    grad_weight_sum += grad_output_val * norm;
    grad_bias_sum += grad_output_val;
  }

  float grad_weight_reduced =
      BlockReduce(temp_storage_weight).Sum(grad_weight_sum);
  float grad_bias_reduced = BlockReduce(temp_storage_bias).Sum(grad_bias_sum);

  if (threadIdx.x == 0) {
    grad_weight[feature_idx] = common::cuda::Cast<T>(grad_weight_reduced);
    grad_bias[feature_idx] = common::cuda::Cast<T>(grad_bias_reduced);
  }
}

NormTriple LayerNormBackward(const NormTensor &input, const NormTensor &weight,
                             const NormTensor &bias, const NormTensor &mean,
                             const NormTensor &rstd,
                             const NormTensor &grad_output) {
  LayoutPlan plan("LayerNorm", true);
  auto [x, w, dy] = PrepareLayerNormBackward(plan, input, weight, bias, mean,
                                             rstd, grad_output);
  const auto &dims = x->Dims();
  auto dtype = x->Dtype();
  auto grad_input = std::make_shared<Tensor>(dims, dtype, x->GetDevice());
  auto grad_weight = std::make_shared<Tensor>(w->Dims(), dtype, x->GetDevice());
  auto grad_bias =
      std::make_shared<Tensor>(bias->Dims(), dtype, x->GetDevice());
  LayoutRead rx(*x), rw(*w), rg(*dy), rm(*mean), rs(*rstd);
  auto write_x = grad_input->BeginWrite();
  auto write_w = grad_weight->BeginWrite();
  auto write_b = grad_bias->BeginWrite();
  constexpr int BLOCK_SIZE = 256;
  const int num_blocks = dims[0] * dims[1];
  const int embed_dim = dims[2];
  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [&]<typename T>() {
        const auto *xp = static_cast<const T *>(rx.Data());
        const auto *gp = static_cast<const T *>(rg.Data());
        const auto *m = static_cast<const float *>(rm.Data());
        const auto *s = static_cast<const float *>(rs.Data());
        const auto xs = Rows(*x), gs = Rows(*dy);
        if (num_blocks)
          LayerNormInputGradKernel<BLOCK_SIZE>
              <<<num_blocks, BLOCK_SIZE, 0, cuda_stream>>>(
                  xp, gp, m, s, static_cast<const T *>(rw.Data()),
                  static_cast<T *>(write_x.MutableDataPtr()), embed_dim, xs, gs,
                  w->Strides()[0]);
        // One block overwrites each feature, including zero for empty batches.
        LayerNormParameterGradKernel<BLOCK_SIZE>
            <<<embed_dim, BLOCK_SIZE, 0, cuda_stream>>>(
                xp, gp, m, s, static_cast<T *>(write_w.MutableDataPtr()),
                static_cast<T *>(write_b.MutableDataPtr()), num_blocks, xs, gs);
      },
      "CUDA LayerNormBackward");
  plan.Output(*grad_input);
  plan.Output(*grad_weight);
  plan.Output(*grad_bias);
  return {grad_input, grad_weight, grad_bias};
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_LAYERNORM_KERNEL(kernel_name)                     \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_LAYERNORM_KERNEL(LayerNormForward)
REGISTER_CUDA_LAYERNORM_KERNEL(LayerNormBackward)

#undef REGISTER_CUDA_LAYERNORM_KERNEL
