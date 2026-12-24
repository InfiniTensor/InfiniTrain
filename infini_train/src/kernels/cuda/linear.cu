#include <functional>
#include <limits>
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
                               int out_features) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<int64_t>(bs) * out_features) {
    return;
  }
  int j = idx % out_features;
  output[idx] = bias[j];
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

  const auto x_layout = GetLinearLayout(*input);
  const auto w_layout = GetLinearLayout(*weight);
  if (!w_layout.leading_dim && !weight->IsContiguous())
    return LinearForward(input, weight->Contiguous(), transpose, bias);
  if (!x_layout.leading_dim && !input->IsContiguous())
    return LinearForward(input->Contiguous(), weight, transpose, bias);
  CHECK_GT(x_layout.leading_dim, 0);
  CHECK_GT(w_layout.leading_dim, 0);
  const auto &input_dims = input->Dims();
  CHECK_GE(input_dims.size(), 2);
  const int64_t bs = MatrixBatchCount(input_dims, 1);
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
  CHECK_LE(out_features, std::numeric_limits<int>::max());
  // Shape checks use the logical transpose; cuBLAS sees physical storage.
  transpose = transpose != w_layout.column_major;
  VLOG_IF(2, x_layout.column_major || w_layout.column_major)
      << "Linear path=direct column_input=" << x_layout.column_major
      << " column_weight=" << w_layout.column_major
      << " ldx=" << x_layout.leading_dim << " ldw=" << w_layout.leading_dim;

  auto dtype = input->Dtype();
  auto output_dims = input_dims;
  *output_dims.rbegin() = out_features;
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

  if (!output->NumElements()) return output;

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
              static_cast<const T *>(bias->DataPtr()), bs, out_features);
        },
        "CUDA LinearForward");
  }
  if (!in_features) {
    if (!bias) output->Fill(0.f);
    return output;
  }
  // In the no-bias path, beta=0 makes cuBLAS fully overwrite output; no Fill is
  // needed.

  // When bs==1 and fp32, use cublasSgemv (more efficient than GEMM for
  // matrix-vector). cublasSgemv does not support bf16, so bf16 falls through to
  // Gemm.
  if (bs == 1 && dtype == DataType::kFLOAT32) {
    SgemvCuda(device,
              SgemvParams{
                  .trans = transpose ? GemmTranspose::kTranspose
                                     : GemmTranspose::kNoTranspose,
                  .m = static_cast<int>(transpose ? in_features : out_features),
                  .n = static_cast<int>(transpose ? out_features : in_features),
                  .A = static_cast<const float *>(weight->DataPtr()),
                  .lda = w_layout.leading_dim,
                  .x = static_cast<const float *>(input->DataPtr()),
                  .incx = x_layout.column_major ? x_layout.leading_dim : 1,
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
            .trans_a = transpose ? GemmTranspose::kTranspose
                                 : GemmTranspose::kNoTranspose,
            .trans_b = ResolveTranspose(x_layout, GemmTranspose::kNoTranspose),
            .m = static_cast<int>(out_features),
            .n = static_cast<int>(bs),
            .k = static_cast<int>(in_features),
            .A = weight->DataPtr(),
            .lda = w_layout.leading_dim,
            .B = input->DataPtr(),
            .ldb = x_layout.leading_dim,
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
  const auto w_layout = GetLinearLayout(*weight);
  if (!w_layout.leading_dim && !weight->IsContiguous())
    return LinearBackwardInput(weight->Contiguous(), grad_output, transpose,
                               in_features, out_features, input_dims);
  CHECK_GT(w_layout.leading_dim, 0);
  transpose = transpose != w_layout.column_major;
  CHECK_GE(input_dims.size(), 2);
  const int64_t bs = MatrixBatchCount(input_dims, 1);

  auto compute_dtype = weight->Dtype();
  auto grad_output_dtype = grad_output->Dtype();

  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  const auto dy_layout = GetLinearLayout(*grad_output_promoted);
  CHECK_GT(dy_layout.leading_dim, 0);
  // FIXME(cx): output dtype promotion is a temporary hack; revisit when
  // autograd/autocast is fixed.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  // No Fill(0) needed: cuBLAS beta=0.0f fully overwrites output.
  auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype,
                                             grad_output->GetDevice());

  if (!grad_input->NumElements()) return grad_input;
  if (!out_features) {
    grad_input->Fill(0.f);
    return grad_input;
  }
  // When bs==1 and fp32, use cublasSgemv (more efficient than GEMM for
  // matrix-vector). cublasSgemv does not support bf16, so bf16 falls through to
  // Gemm.
  if (bs == 1 && compute_dtype == DataType::kFLOAT32) {
    SgemvCuda(
        grad_output->GetDevice(),
        SgemvParams{
            .trans = transpose ? GemmTranspose::kNoTranspose
                               : GemmTranspose::kTranspose,
            .m = static_cast<int>(transpose ? in_features : out_features),
            .n = static_cast<int>(transpose ? out_features : in_features),
            .A = static_cast<const float *>(weight->DataPtr()),
            .lda = w_layout.leading_dim,
            .x = static_cast<const float *>(grad_output_promoted->DataPtr()),
            .incx = dy_layout.column_major ? dy_layout.leading_dim : 1,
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
            .trans_a = transpose ? GemmTranspose::kNoTranspose
                                 : GemmTranspose::kTranspose,
            .trans_b = ResolveTranspose(dy_layout, GemmTranspose::kNoTranspose),
            .m = static_cast<int>(in_features),
            .n = static_cast<int>(bs),
            .k = static_cast<int>(out_features),
            .A = weight->DataPtr(),
            .lda = w_layout.leading_dim,
            .B = grad_output_promoted->DataPtr(),
            .ldb = dy_layout.leading_dim,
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

static std::shared_ptr<Tensor> LinearBackwardWeightImpl(
    const std::shared_ptr<Tensor> &buffer, const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features) {
  const auto &grad_output_dims = grad_output->Dims();
  CHECK_GE(grad_output_dims.size(), 2);
  const int64_t bs = MatrixBatchCount(grad_output_dims, 1);

  auto compute_dtype = input->Dtype();
  auto grad_output_dtype = grad_output->Dtype();
  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  const auto dy_layout = GetLinearLayout(*grad_output_promoted);
  CHECK_GT(dy_layout.leading_dim, 0);
  // FIXME(cx): output dtype promotion is a temporary hack; revisit when
  // autograd/autocast is fixed.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  const std::vector<int64_t> weight_dims =
      transpose ? std::vector<int64_t>{out_features, in_features}
                : std::vector<int64_t>{in_features, out_features};
  auto grad_weight = buffer
                         ? buffer
                         : std::make_shared<Tensor>(weight_dims, output_dtype,
                                                    grad_output->GetDevice());

  if (!grad_weight->NumElements()) return grad_weight;
  if (!bs) {
    if (!buffer) grad_weight->Fill(0.f);
    return grad_weight;
  }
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
  const void *a =
      transpose ? input->DataPtr() : grad_output_promoted->DataPtr();
  const void *b =
      transpose ? grad_output_promoted->DataPtr() : input->DataPtr();
  const auto x_layout = GetLinearLayout(*input);
  CHECK_GT(x_layout.leading_dim, 0);
  const auto &a_layout = transpose ? x_layout : dy_layout;
  const auto &b_layout = transpose ? dy_layout : x_layout;

  Dispatcher::Instance().Call<void>(
      {grad_output->GetDevice().type(), "Gemm"}, grad_output->GetDevice(),
      GemmParams{
          .trans_a = ResolveTranspose(a_layout, GemmTranspose::kNoTranspose),
          .trans_b = ResolveTranspose(b_layout, GemmTranspose::kTranspose),
          .m = static_cast<int>(transpose ? in_features : out_features),
          .n = static_cast<int>(transpose ? out_features : in_features),
          .k = static_cast<int>(bs),
          .A = a,
          .lda = a_layout.leading_dim,
          .B = b,
          .ldb = b_layout.leading_dim,
          .C = grad_weight->DataPtr(),
          .ldc = static_cast<int>(transpose ? in_features : out_features),
          .alpha = 1.0f,
          .beta = buffer ? 1.0f : 0.0f,
          .batch_count = 1,
          .input_dtype = compute_dtype,
          .output_dtype = output_dtype,
      });

  return grad_weight;
}

std::shared_ptr<Tensor> LinearBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features) {
  return LinearBackwardWeightImpl(nullptr, input, grad_output, transpose,
                                  in_features, out_features);
}

void LinearAccumulateWeight(const std::shared_ptr<Tensor> &input,
                            const std::shared_ptr<Tensor> &grad_output,
                            const std::shared_ptr<Tensor> &buffer) {
  LinearBackwardWeightImpl(buffer, input, grad_output, true,
                           buffer->Dims().at(1), buffer->Dims().at(0));
}

std::shared_ptr<Tensor> LinearBackwardBias(
    const std::shared_ptr<Tensor> &grad_output, int64_t out_features) {
  const auto &dims = grad_output->Dims();
  CHECK_GE(dims.size(), 2);
  CHECK_EQ(dims.back(), out_features);
  const int64_t bs = MatrixBatchCount(dims, 1);

  auto compute_dtype = grad_output->Dtype();
  // FIXME(cx): output dtype promotion is a temporary hack; revisit when
  // autograd/autocast is fixed.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{out_features}, output_dtype,
                               grad_output->GetDevice());

  auto device = grad_output->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (!out_features) return grad_bias;
  const auto layout = GetLinearLayout(*grad_output);
  CHECK_GT(layout.leading_dim, 0);
  const int row_step = layout.column_major ? 1 : layout.leading_dim;
  const int col_step = layout.column_major ? layout.leading_dim : 1;
  // d_bias = \sum_i(i=0, bs-1) d_output[i]
  // TODO(dcj): use thrust::fill or reduce kernel do this
  constexpr int BLOCK_SIZE = 256;
  switch (compute_dtype) {
    DISPATCH_CASE(WRAP({
                    ReduceRowsKernel<BLOCK_SIZE>
                        <<<out_features, BLOCK_SIZE, 0, cuda_stream>>>(
                            static_cast<const float *>(grad_output->DataPtr()),
                            static_cast<float *>(grad_bias->DataPtr()), bs,
                            row_step, col_step);
                  }),
                  DataType::kFLOAT32)
    DISPATCH_CASE(
        WRAP({
          ReduceRowsKernel<BLOCK_SIZE>
              <<<out_features, BLOCK_SIZE, 0, cuda_stream>>>(
                  static_cast<const nv_bfloat16 *>(grad_output->DataPtr()),
                  static_cast<float *>(grad_bias->DataPtr()), bs, row_step,
                  col_step);
        }),
        DataType::kBFLOAT16)
  }

  return grad_bias;
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_LINEAR_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_LINEAR_KERNEL(LinearForward)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardInput)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardWeight)
REGISTER_CUDA_LINEAR_KERNEL(LinearAccumulateWeight)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardBias)

#undef REGISTER_CUDA_LINEAR_KERNEL
