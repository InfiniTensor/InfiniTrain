#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cublas_v2.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void BiasCopyKernel(T *output, const T *bias, int bs,
                               int out_features, int64_t bias_stride) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= bs * out_features) {
    return;
  }
  int j = idx % out_features;
  output[idx] = bias[j * bias_stride];
}

std::shared_ptr<Tensor> LinearForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      bool transpose,
                                      const std::shared_ptr<Tensor> &bias) {
  /*
      !transpose: output = input * weight + bias
      output[*, out_features] = input[*, in_features] * weight[in_features,
     out_features] + bias[out_features]

      transpose:  output = input * weight^T + bias
      output[*, out_features] = input[*, in_features] * weight[out_features,
     in_features]^T + bias[out_features]
  */

  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     1, std::multiplies<int64_t>{});
  const int64_t in_features = *input_dims.rbegin();

  const auto &weight_dims = weight->Dims();
  CHECK_EQ(weight_dims.size(), 2);
  CHECK_EQ(in_features, weight_dims[transpose ? 1 : 0]);

  // As for cublas:
  // C = alpha * op(B) * op(A) + beta * C
  // Dimensions:
  //   input:  (bs, in_features)
  //   weight: (in_features, out_features) or (out_features, in_features) if
  //   transposed output: (bs, out_features)
  const int64_t out_features = weight_dims[transpose ? 0 : 1];

  auto dtype = input->Dtype();
  auto output_dims = input_dims;
  *output_dims.rbegin() = out_features;
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

  auto device = input->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const float beta = bias ? 1.0f : 0.0f;
  if (bias) {
    CHECK_EQ(bias->Dims().size(), 1);
    CHECK_EQ(bias->Dims()[0], out_features);
    int threads_per_block = 256;
    int num_blocks =
        (bs * out_features + threads_per_block - 1) / threads_per_block;

    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          BiasCopyKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
              static_cast<T *>(output->DataPtr()),
              static_cast<const T *>(bias->DataPtr()), bs, out_features,
              bias->Strides().back());
        },
        "CUDA LinearForward");
  }
  // In the no-bias path, beta=0 makes cuBLAS fully overwrite output; no Fill is
  // needed.

  // When bs==1 and fp32, use cublasSgemv (more efficient than GEMM for
  // matrix-vector). cublasSgemv does not support bf16, so bf16 falls through to
  // Gemm.
  auto input_matrix = Matrix(__func__, input, true);
  auto weight_matrix = Matrix(__func__, weight, true);
  CHECK(output->IsContiguous()) << __func__;
  if (bs == 1 && weight->IsContiguous() && input->IsContiguous() &&
      dtype == DataType::kFLOAT32) {
    SgemvCuda(
        device,
        SgemvParams{
            .trans = transpose ? GemmTranspose::kTranspose
                               : GemmTranspose::kNoTranspose,
            .m = static_cast<int>(transpose ? in_features : out_features),
            .n = static_cast<int>(transpose ? out_features : in_features),
            .A = static_cast<const float *>(weight_matrix.tensor->DataPtr()),
            .lda = weight_matrix.ld,
            .x = static_cast<const float *>(input_matrix.tensor->DataPtr()),
            .y = static_cast<float *>(output->DataPtr()),
            .alpha = 1.0f,
            .beta = beta,
        });
  } else {
    // cuBLAS is colmun-major
    // - if a is transposed:
    // weight is [out_features, in_features] here
    // output = input * weight.T --> output.T = weight * input.T
    // C = output.T[out_features, bs]
    // A = weight.T[in_features, out_features]
    // B = input.T[in_features, bs]
    //
    // - if a is not transposed:
    // output = input * weight --> output.T =  weight.T * input.T
    // C = output.T[out_features, bs]
    // A = weight.T[out_features, in_features]
    // B = input.T[in_features, bs]
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = weight_matrix.Op(transpose),
            .trans_b = input_matrix.Op(false),
            .m = static_cast<int>(out_features),
            .n = static_cast<int>(bs),
            .k = static_cast<int>(in_features),
            .A = weight_matrix.tensor->DataPtr(),
            .lda = weight_matrix.ld,
            .B = input_matrix.tensor->DataPtr(),
            .ldb = input_matrix.ld,
            .C = output->DataPtr(),
            .ldc = static_cast<int>(out_features),
            .alpha = 1.0f,
            .beta = beta,
            .batch_count = 1,
            .input_dtype = dtype,
            .output_dtype = dtype,
        });
  }

  return output;
}

template <int BLOCK_SIZE, typename TIn, typename TOut>
__global__ void ReduceRowsKernel(const TIn *__restrict__ input,
                                 TOut *__restrict__ output, int64_t num_rows,
                                 int64_t row_stride, int64_t col_stride) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t col = blockIdx.x;
  float sum = 0.0f;

  for (int64_t row = threadIdx.x; row < num_rows; row += blockDim.x) {
    sum +=
        common::cuda::Cast<float>(input[row * row_stride + col * col_stride]);
  }

  float reduced = BlockReduce(temp_storage).Sum(sum);

  if (threadIdx.x == 0) {
    output[col] = common::cuda::Cast<TOut>(reduced);
  }
}

std::shared_ptr<Tensor> LinearBackwardInput(
    const std::shared_ptr<Tensor> &weight,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t> &input_dims) {
  CHECK_GE(input_dims.size(), 2);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     1, std::multiplies<int64_t>{});

  auto compute_dtype = weight->Dtype();
  auto grad_output_dtype = grad_output->Dtype();

  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  // FIXME(cx): output dtype promotion is a temporary hack; revisit when
  // autograd/autocast is fixed.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  // No Fill(0) needed: cuBLAS beta=0.0f fully overwrites output.
  auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype,
                                             grad_output->GetDevice());

  // When bs==1 and fp32, use cublasSgemv (more efficient than GEMM for
  // matrix-vector). cublasSgemv does not support bf16, so bf16 falls through to
  // Gemm.
  auto weight_matrix = Matrix(__func__, weight, true);
  auto grad_output_promoted_matrix =
      Matrix(__func__, grad_output_promoted, true);
  CHECK(grad_input->IsContiguous()) << __func__;
  if (bs == 1 && weight->IsContiguous() &&
      grad_output_promoted->IsContiguous() &&
      compute_dtype == DataType::kFLOAT32) {
    SgemvCuda(
        grad_output->GetDevice(),
        SgemvParams{
            .trans = transpose ? GemmTranspose::kNoTranspose
                               : GemmTranspose::kTranspose,
            .m = static_cast<int>(transpose ? in_features : out_features),
            .n = static_cast<int>(transpose ? out_features : in_features),
            .A = static_cast<const float *>(weight_matrix.tensor->DataPtr()),
            .lda = weight_matrix.ld,
            .x = static_cast<const float *>(
                grad_output_promoted_matrix.tensor->DataPtr()),
            .y = static_cast<float *>(grad_input->DataPtr()),
            .alpha = 1.0f,
            .beta = 0.0f,
        });
  } else {
    // - if transpose:
    // weight is [out_features, in_features] here
    // d_input = d_output * weight --> d_input.T = weight.T * d_output.T
    // C = d_input.T[in_features, bs]
    // A = weight.T[in_features, out_features]
    // B = d_output.T[out_features, bs]
    //
    // - if not transpose:
    // weight is [in_features, out_features] here
    // d_input = d_output * weight.T --> d_input.T = weight * d_output.T
    // C = d_input.T[in_features, bs]
    // A = weight.T[out_features, in_features]
    // B = d_output.T[out_features, bs]
    Dispatcher::Instance().Call<void>(
        {grad_output->GetDevice().type(), "Gemm"}, grad_output->GetDevice(),
        GemmParams{
            .trans_a = weight_matrix.Op(!transpose),
            .trans_b = grad_output_promoted_matrix.Op(false),
            .m = static_cast<int>(in_features),
            .n = static_cast<int>(bs),
            .k = static_cast<int>(out_features),
            .A = weight_matrix.tensor->DataPtr(),
            .lda = weight_matrix.ld,
            .B = grad_output_promoted_matrix.tensor->DataPtr(),
            .ldb = grad_output_promoted_matrix.ld,
            .C = grad_input->DataPtr(),
            .ldc = static_cast<int>(in_features),
            .alpha = 1.0f,
            .beta = 0.0f,
            .batch_count = 1,
            .input_dtype = compute_dtype,
            .output_dtype = output_dtype,
        });
  }

  return grad_input;
}

void LinearBackwardWeightInto(const std::shared_ptr<Tensor> &input,
                              const std::shared_ptr<Tensor> &grad_output,
                              const std::shared_ptr<Tensor> &grad_weight,
                              bool transpose, int64_t in_features,
                              int64_t out_features, float beta) {
  const auto &grad_output_dims = grad_output->Dims();
  CHECK_GE(grad_output_dims.size(), 2);
  const int64_t bs =
      std::accumulate(grad_output_dims.rbegin() + 1, grad_output_dims.rend(), 1,
                      std::multiplies<int64_t>{});

  auto compute_dtype = input->Dtype();
  auto grad_output_dtype = grad_output->Dtype();
  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  const std::vector<int64_t> weight_dims =
      transpose ? std::vector<int64_t>{out_features, in_features}
                : std::vector<int64_t>{in_features, out_features};
  CHECK(grad_weight->Dims() == weight_dims);
  CHECK(grad_weight->Dtype() == output_dtype);
  CHECK(grad_weight->GetDevice() == grad_output->GetDevice());
  CHECK(grad_weight->IsContiguous()) << __func__;

  // - if transpose:
  // d_weight = d_output.T * input --> d_weight.T = input.T * d_output
  // C = d_weight.T[in_features, out_features]
  // A = input.T[in_features, bs]
  // B = d_output.T[out_features, bs]
  //
  // - if not transpose:
  // d_weight = input.T * d_output --> d_weight.T = d_output.T * input
  // C = d_weight.T[out_features, in_features]
  // A = d_output.T[out_features, bs]
  // B = input.T[in_features, bs]
  auto input_matrix = Matrix(__func__, input, true);
  auto grad_output_promoted_matrix =
      Matrix(__func__, grad_output_promoted, true);
  const auto &left = transpose ? input_matrix : grad_output_promoted_matrix;
  const auto &right = transpose ? grad_output_promoted_matrix : input_matrix;

  Dispatcher::Instance().Call<void>(
      {grad_output->GetDevice().type(), "Gemm"}, grad_output->GetDevice(),
      GemmParams{
          .trans_a = left.Op(false),
          .trans_b = right.Op(true),
          .m = static_cast<int>(transpose ? in_features : out_features),
          .n = static_cast<int>(transpose ? out_features : in_features),
          .k = static_cast<int>(bs),
          .A = left.tensor->DataPtr(),
          .lda = left.ld,
          .B = right.tensor->DataPtr(),
          .ldb = right.ld,
          .C = grad_weight->DataPtr(),
          .ldc = static_cast<int>(transpose ? in_features : out_features),
          .alpha = 1.0f,
          .beta = beta,
          .batch_count = 1,
          .input_dtype = compute_dtype,
          .output_dtype = output_dtype,
      });
}

std::shared_ptr<Tensor> LinearBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features) {
  auto compute_dtype = input->Dtype();
  // FIXME(cx): output dtype promotion is a temporary hack; revisit when
  // autograd/autocast is fixed.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  const std::vector<int64_t> weight_dims =
      transpose ? std::vector<int64_t>{out_features, in_features}
                : std::vector<int64_t>{in_features, out_features};
  // No Fill(0) needed: cuBLAS beta=0.0f fully overwrites output.
  auto grad_weight = std::make_shared<Tensor>(weight_dims, output_dtype,
                                              grad_output->GetDevice());
  LinearBackwardWeightInto(input, grad_output, grad_weight, transpose,
                           in_features, out_features, /*beta=*/0.0f);
  return grad_weight;
}

std::shared_ptr<Tensor> LinearBackwardBias(
    const std::shared_ptr<Tensor> &grad_output, int64_t out_features) {
  const auto &dims = grad_output->Dims();
  CHECK_GE(dims.size(), 2);
  CHECK_EQ(dims.back(), out_features);
  const int64_t bs = std::accumulate(dims.rbegin() + 1, dims.rend(), int64_t{1},
                                     std::multiplies<int64_t>{});

  auto compute_dtype = grad_output->Dtype();
  // FIXME(cx): output dtype promotion is a temporary hack; revisit when
  // autograd/autocast is fixed.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{out_features}, output_dtype,
                               grad_output->GetDevice());

  auto matrix = Matrix(__func__, grad_output, true);
  const int64_t row_stride = matrix.swapped ? 1 : matrix.ld;
  const int64_t col_stride = matrix.swapped ? matrix.ld : 1;
  auto device = grad_output->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  // d_bias = \sum_i(i=0, bs-1) d_output[i]
  // TODO(dcj): use thrust::fill or reduce kernel do this
  constexpr int BLOCK_SIZE = 256;
  switch (compute_dtype) {
    DISPATCH_CASE(
        WRAP({
          ReduceRowsKernel<BLOCK_SIZE>
              <<<out_features, BLOCK_SIZE, 0, cuda_stream>>>(
                  static_cast<const float *>(matrix.tensor->DataPtr()),
                  static_cast<float *>(grad_bias->DataPtr()), bs, row_stride,
                  col_stride);
        }),
        DataType::kFLOAT32)
    DISPATCH_CASE(
        WRAP({
          ReduceRowsKernel<BLOCK_SIZE>
              <<<out_features, BLOCK_SIZE, 0, cuda_stream>>>(
                  static_cast<const nv_bfloat16 *>(matrix.tensor->DataPtr()),
                  static_cast<float *>(grad_bias->DataPtr()), bs, row_stride,
                  col_stride);
        }),
        DataType::kBFLOAT16)
  }

  return grad_bias;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_LINEAR_KERNEL(kernel_name)                              \
  REGISTER_STRIDE_AWARE(infini_train::Device::DeviceType::kCUDA, kernel_name) \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name,       \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_LINEAR_KERNEL(LinearForward)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardInput)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardWeight)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardWeightInto)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardBias)

#undef REGISTER_CUDA_LINEAR_KERNEL
