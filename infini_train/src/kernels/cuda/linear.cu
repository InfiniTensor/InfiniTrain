#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cublas_v2.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/common/strided_gemm.h"
#include "infini_train/include/common/strided_layout.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/stride_feedback.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void BiasCopyKernel(T *output, const T *bias, int64_t bs,
                               int64_t out_features, int64_t bias_stride) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = bs * out_features;
  for (; idx < total; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int64_t j = idx % out_features;
    output[idx] = bias[j * bias_stride];
  }
}

namespace {

std::pair<std::shared_ptr<Tensor>, common::Matrix2DLayout>
EnsureLinearMatrix2D(std::shared_ptr<Tensor> t, const char *op_name) {
  auto layout = common::ResolveLinearMatrix2D(t->Dims(), t->Strides());
  if (!layout.Expressible()) {
    t = core::EnsureContiguous(t, op_name,
                               "linear_2d_or_leading_dims_not_expressible");
    layout = common::ResolveLinearMatrix2D(t->Dims(), t->Strides());
    CHECK(layout.Expressible());
  }
  return {std::move(t), layout};
}

}  // namespace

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
                                     1LL, std::multiplies<int64_t>{});
  const int64_t in_features = *input_dims.rbegin();

  const auto &weight_dims = weight->Dims();
  CHECK_EQ(weight_dims.size(), 2);
  CHECK_EQ(in_features, weight_dims[transpose ? 1 : 0]);

  const int64_t out_features = weight_dims[transpose ? 0 : 1];

  auto dtype = input->Dtype();
  auto output_dims = input_dims;
  *output_dims.rbegin() = out_features;
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

  if (bs == 0 || out_features == 0) {
    return output;
  }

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
    const int64_t total = bs * out_features;
    const int threads_per_block = 256;
    const int num_blocks = static_cast<int>(
        std::min<int64_t>((total + threads_per_block - 1) / threads_per_block,
                          65535));
    const int64_t bias_stride = bias->Strides()[0];

    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          BiasCopyKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
              static_cast<T *>(output->DataPtr()),
              static_cast<const T *>(bias->DataPtr()), bs, out_features,
              bias_stride);
        },
        "CUDA LinearForward");
  }
  if (in_features == 0) {
    if (!bias) {
      output->Fill(0.0f);
    }
    return output;
  }

  // Contiguous bs==1 FP32 SGEMV fast path (strictly guarded to contiguous).
  if (bs == 1 && dtype == DataType::kFLOAT32 && input->IsContiguous() &&
      weight->IsContiguous()) {
    SgemvCuda(
        device,
        SgemvParams{
            .trans = transpose ? GemmTranspose::kTranspose
                               : GemmTranspose::kNoTranspose,
            .m = static_cast<int>(transpose ? in_features : out_features),
            .n = static_cast<int>(transpose ? out_features : in_features),
            .A = static_cast<const float *>(weight->DataPtr()),
            .lda = static_cast<int>(transpose ? in_features : out_features),
            .x = static_cast<const float *>(input->DataPtr()),
            .y = static_cast<float *>(output->DataPtr()),
            .alpha = 1.0f,
            .beta = beta,
        });
    return output;
  }

  // Resolve 2D layouts for weight and input (zero-copy when expressible via
  // trans + ld; explicit Contiguous fallback with Feedback otherwise).
  auto [in_t, in_2d] = EnsureLinearMatrix2D(input, "LinearForward");
  auto [w_t, w_2d] = EnsureLinearMatrix2D(weight, "LinearForward");

  // Col-major:
  //   transpose:  output^T[out, bs] = weight[out, in] * input^T[in, bs]
  //               -> want weight (not transposed), want input^T (transposed)
  //  !transpose:  output^T[out, bs] = weight^T[out, in] * input^T[in, bs]
  //               -> want weight^T (transposed), want input^T (transposed)
  Dispatcher::Instance().Call<void>(
      {device.type(), "Gemm"}, device,
      GemmParams{
          .trans_a = w_2d.ResolveColMajorOp(!transpose),
          .trans_b = in_2d.ResolveColMajorOp(true),
          .m = static_cast<int>(out_features),
          .n = static_cast<int>(bs),
          .k = static_cast<int>(in_features),
          .A = w_t->DataPtr(),
          .lda = w_2d.ld,
          .B = in_t->DataPtr(),
          .ldb = in_2d.ld,
          .C = output->DataPtr(),
          .ldc = static_cast<int>(out_features),
          .alpha = 1.0f,
          .beta = beta,
          .batch_count = 1,
          .input_dtype = dtype,
          .output_dtype = dtype,
      });

  return output;
}

template <int BLOCK_SIZE, typename TIn, typename TOut>
__global__ void ReduceRowsKernel(const TIn *__restrict__ input,
                                 TOut *__restrict__ output, int64_t num_rows,
                                 int64_t num_cols) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t col = blockIdx.x;
  float sum = 0.0f;

  for (int64_t row = threadIdx.x; row < num_rows; row += blockDim.x) {
    sum += common::cuda::Cast<float>(input[row * num_cols + col]);
  }

  float reduced = BlockReduce(temp_storage).Sum(sum);

  if (threadIdx.x == 0) {
    output[col] = common::cuda::Cast<TOut>(reduced);
  }
}

template <int BLOCK_SIZE, typename TIn, typename TOut>
__global__ void ReduceRowsStridedKernel(const TIn *__restrict__ input,
                                        TOut *__restrict__ output,
                                        int64_t num_rows,
                                        common::StridedLayoutMeta row_meta,
                                        int64_t col_stride) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t col = blockIdx.x;
  const int64_t col_off = col * col_stride;
  float sum = 0.0f;

  for (int64_t row = threadIdx.x; row < num_rows; row += blockDim.x) {
    int64_t rem = row;
    int64_t row_off = 0;
    for (int d = 0; d < row_meta.ndim; ++d) {
      const int64_t coord = rem / row_meta.linear_strides[d];
      rem -= coord * row_meta.linear_strides[d];
      row_off += coord * row_meta.strides[d];
    }
    sum += common::cuda::Cast<float>(input[row_off + col_off]);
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
                                     1LL, std::multiplies<int64_t>{});

  auto compute_dtype = weight->Dtype();
  auto grad_output_dtype = grad_output->Dtype();

  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype,
                                             grad_output->GetDevice());
  if (bs == 0 || in_features == 0) {
    return grad_input;
  }
  if (out_features == 0) {
    grad_input->Fill(0.0f);
    return grad_input;
  }

  // Contiguous bs==1 FP32 SGEMV fast path.
  if (bs == 1 && compute_dtype == DataType::kFLOAT32 &&
      weight->IsContiguous() && grad_output_promoted->IsContiguous()) {
    SgemvCuda(
        grad_output->GetDevice(),
        SgemvParams{
            .trans = transpose ? GemmTranspose::kNoTranspose
                               : GemmTranspose::kTranspose,
            .m = static_cast<int>(transpose ? in_features : out_features),
            .n = static_cast<int>(transpose ? out_features : in_features),
            .A = static_cast<const float *>(weight->DataPtr()),
            .lda = static_cast<int>(transpose ? in_features : out_features),
            .x = static_cast<const float *>(grad_output_promoted->DataPtr()),
            .y = static_cast<float *>(grad_input->DataPtr()),
            .alpha = 1.0f,
            .beta = 0.0f,
        });
    return grad_input;
  }

  auto [w_t, w_2d] = EnsureLinearMatrix2D(weight, "LinearBackwardInput");
  auto [go_t, go_2d] =
      EnsureLinearMatrix2D(grad_output_promoted, "LinearBackwardInput");

  // Col-major:
  //   transpose:  d_in^T[in, bs] = weight^T[in, out] * d_out^T[out, bs]
  //               -> want weight^T (true), want d_out^T (true)
  //  !transpose:  d_in^T[in, bs] = weight[in, out] * d_out^T[out, bs]
  //               -> want weight (false), want d_out^T (true)
  Dispatcher::Instance().Call<void>(
      {grad_output->GetDevice().type(), "Gemm"}, grad_output->GetDevice(),
      GemmParams{
          .trans_a = w_2d.ResolveColMajorOp(transpose),
          .trans_b = go_2d.ResolveColMajorOp(true),
          .m = static_cast<int>(in_features),
          .n = static_cast<int>(bs),
          .k = static_cast<int>(out_features),
          .A = w_t->DataPtr(),
          .lda = w_2d.ld,
          .B = go_t->DataPtr(),
          .ldb = go_2d.ld,
          .C = grad_input->DataPtr(),
          .ldc = static_cast<int>(in_features),
          .alpha = 1.0f,
          .beta = 0.0f,
          .batch_count = 1,
          .input_dtype = compute_dtype,
          .output_dtype = output_dtype,
      });

  return grad_input;
}

std::shared_ptr<Tensor> LinearBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features) {
  const auto &grad_output_dims = grad_output->Dims();
  CHECK_GE(grad_output_dims.size(), 2);
  const int64_t bs =
      std::accumulate(grad_output_dims.rbegin() + 1, grad_output_dims.rend(),
                      1LL, std::multiplies<int64_t>{});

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
  auto grad_weight = std::make_shared<Tensor>(weight_dims, output_dtype,
                                              grad_output->GetDevice());
  if (in_features == 0 || out_features == 0) {
    return grad_weight;
  }
  if (bs == 0) {
    grad_weight->Fill(0.0f);
    return grad_weight;
  }

  auto [in_t, in_2d] = EnsureLinearMatrix2D(input, "LinearBackwardWeight");
  auto [go_t, go_2d] =
      EnsureLinearMatrix2D(grad_output_promoted, "LinearBackwardWeight");

  // Col-major:
  //   transpose:  d_w^T[in, out] = input^T[in, bs] * d_out[bs, out]
  //               -> A = input (want_T=true), B = d_out (want_T=false)
  //  !transpose:  d_w^T[out, in] = d_out^T[out, bs] * input[bs, in]
  //               -> A = d_out (want_T=true), B = input (want_T=false)
  const auto &a_t = transpose ? in_t : go_t;
  const auto &b_t = transpose ? go_t : in_t;
  const auto &a_2d = transpose ? in_2d : go_2d;
  const auto &b_2d = transpose ? go_2d : in_2d;

  Dispatcher::Instance().Call<void>(
      {grad_output->GetDevice().type(), "Gemm"}, grad_output->GetDevice(),
      GemmParams{
          .trans_a = a_2d.ResolveColMajorOp(true),
          .trans_b = b_2d.ResolveColMajorOp(false),
          .m = static_cast<int>(transpose ? in_features : out_features),
          .n = static_cast<int>(transpose ? out_features : in_features),
          .k = static_cast<int>(bs),
          .A = a_t->DataPtr(),
          .lda = a_2d.ld,
          .B = b_t->DataPtr(),
          .ldb = b_2d.ld,
          .C = grad_weight->DataPtr(),
          .ldc = static_cast<int>(transpose ? in_features : out_features),
          .alpha = 1.0f,
          .beta = 0.0f,
          .batch_count = 1,
          .input_dtype = compute_dtype,
          .output_dtype = output_dtype,
      });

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
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{out_features}, output_dtype,
                               grad_output->GetDevice());
  if (out_features == 0) {
    return grad_bias;
  }
  if (bs == 0) {
    grad_bias->Fill(0.0f);
    return grad_bias;
  }

  auto device = grad_output->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  constexpr int BLOCK_SIZE = 256;
  if (grad_output->IsContiguous()) {
    switch (compute_dtype) {
      DISPATCH_CASE(
          WRAP({
            ReduceRowsKernel<BLOCK_SIZE>
                <<<out_features, BLOCK_SIZE, 0, cuda_stream>>>(
                    static_cast<const float *>(grad_output->DataPtr()),
                    static_cast<float *>(grad_bias->DataPtr()), bs,
                    out_features);
          }),
          DataType::kFLOAT32)
      DISPATCH_CASE(
          WRAP({
            ReduceRowsKernel<BLOCK_SIZE>
                <<<out_features, BLOCK_SIZE, 0, cuda_stream>>>(
                    static_cast<const nv_bfloat16 *>(grad_output->DataPtr()),
                    static_cast<float *>(grad_bias->DataPtr()), bs,
                    out_features);
          }),
          DataType::kBFLOAT16)
    }
    return grad_bias;
  }

  std::shared_ptr<Tensor> go = grad_output;
  std::vector<int64_t> row_dims(go->Dims().begin(), go->Dims().end() - 1);
  std::vector<int64_t> row_strides(go->Strides().begin(),
                                   go->Strides().end() - 1);
  std::vector<int64_t> eff_dims;
  std::vector<int64_t> eff_strides;
  common::CollapseStridedDims(row_dims, row_strides, eff_dims, eff_strides);
  if (eff_dims.size() > static_cast<size_t>(common::kMaxStridedDims)) {
    go = core::EnsureContiguous(go, "LinearBackwardBias",
                                "linear_bias_rank_exceeds_max_dims");
    switch (compute_dtype) {
      DISPATCH_CASE(
          WRAP({
            ReduceRowsKernel<BLOCK_SIZE>
                <<<out_features, BLOCK_SIZE, 0, cuda_stream>>>(
                    static_cast<const float *>(go->DataPtr()),
                    static_cast<float *>(grad_bias->DataPtr()), bs,
                    out_features);
          }),
          DataType::kFLOAT32)
      DISPATCH_CASE(
          WRAP({
            ReduceRowsKernel<BLOCK_SIZE>
                <<<out_features, BLOCK_SIZE, 0, cuda_stream>>>(
                    static_cast<const nv_bfloat16 *>(go->DataPtr()),
                    static_cast<float *>(grad_bias->DataPtr()), bs,
                    out_features);
          }),
          DataType::kBFLOAT16)
    }
    return grad_bias;
  }

  const auto row_meta = common::MakeStridedLayoutMeta(eff_dims, eff_strides);

  const int64_t col_stride = go->Strides().back();
  switch (compute_dtype) {
    DISPATCH_CASE(
        WRAP({
          ReduceRowsStridedKernel<BLOCK_SIZE>
              <<<out_features, BLOCK_SIZE, 0, cuda_stream>>>(
                  static_cast<const float *>(go->DataPtr()),
                  static_cast<float *>(grad_bias->DataPtr()), bs, row_meta,
                  col_stride);
        }),
        DataType::kFLOAT32)
    DISPATCH_CASE(
        WRAP({
          ReduceRowsStridedKernel<BLOCK_SIZE>
              <<<out_features, BLOCK_SIZE, 0, cuda_stream>>>(
                  static_cast<const nv_bfloat16 *>(go->DataPtr()),
                  static_cast<float *>(grad_bias->DataPtr()), bs, row_meta,
                  col_stride);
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
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardBias)

#undef REGISTER_CUDA_LINEAR_KERNEL
