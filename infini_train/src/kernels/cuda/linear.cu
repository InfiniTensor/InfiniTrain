#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cublas_v2.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/common/cuda/strided_index.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/common/matmul.h"
#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void BiasCopyKernel(T *output, const T *bias, int bs,
                               int out_features) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= bs * out_features) {
    return;
  }
  int j = idx % out_features;
  output[idx] = bias[j];
}

namespace {

void RecordNativeLinear(const char *op, const Tensor &layout_source,
                        const char *reason = "native strided GEMM view") {
  auto &feedback = feedback::StrideFeedback::Instance();
  if (!feedback.enabled()) {
    return;
  }
  feedback.Record(op, feedback::StrideSupport::kNative, reason,
                  feedback::DescribeLayout(layout_source));
}

GemmParams ShiftGemmPointers(const GemmParams &p, int64_t b_shift,
                             int64_t c_shift) {
  GemmParams shifted = p;
  shifted.B = static_cast<const uint8_t *>(p.B) + b_shift;
  shifted.C = static_cast<uint8_t *>(p.C) + c_shift;
  return shifted;
}

GemmParams ShiftGemmABPointers(const GemmParams &p, int64_t a_shift,
                               int64_t b_shift) {
  GemmParams shifted = p;
  shifted.A = static_cast<const uint8_t *>(p.A) + a_shift;
  shifted.B = static_cast<const uint8_t *>(p.B) + b_shift;
  return shifted;
}

}  // namespace

std::shared_ptr<Tensor> LinearForward(const std::shared_ptr<Tensor> &input_raw,
                                      const std::shared_ptr<Tensor> &weight_raw,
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
  const auto &input_dims = input_raw->Dims();
  CHECK_GE(input_dims.size(), 2);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     1, std::multiplies<int64_t>{});
  const int64_t in_features = *input_dims.rbegin();

  const auto &weight_dims = weight_raw->Dims();
  CHECK_EQ(weight_dims.size(), 2);
  CHECK_EQ(in_features, weight_dims[transpose ? 1 : 0]);

  const int64_t out_features = weight_dims[transpose ? 0 : 1];
  auto dtype = input_raw->Dtype();

  std::optional<GemmMatrixView> input_view;
  std::optional<GemmMatrixView> weight_view;
  if (!input_raw->IsContiguous() || !weight_raw->IsContiguous()) {
    const auto batch_split = PlanGemmBatchSplit(*input_raw);
    if (batch_split.has_value()) {
      input_view = TryGetGemmMatrixView(*input_raw, /*want_transpose=*/true,
                                        *batch_split);
      weight_view = TryGetGemmMatrixView(*weight_raw, !transpose, 0);
    }
  }
  const bool native_gemm = input_view.has_value() && weight_view.has_value();

  std::shared_ptr<Tensor> input = input_raw;
  std::shared_ptr<Tensor> weight = weight_raw;
  if (!native_gemm) {
    input = input_raw->ContiguousForOp("LinearForward");
    weight = weight_raw->ContiguousForOp("LinearForward");
  }

  std::shared_ptr<Tensor> bias_tensor = bias;
  if (bias && !bias->IsContiguous()) {
    bias_tensor = bias->ContiguousForOp("LinearForward");
  }

  auto output_dims = input_dims;
  *output_dims.rbegin() = out_features;
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

  auto device = input->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const float beta = bias_tensor ? 1.0f : 0.0f;
  if (bias_tensor) {
    CHECK_EQ(bias_tensor->Dims().size(), 1);
    CHECK_EQ(bias_tensor->Dims()[0], out_features);
    int threads_per_block = 256;
    int num_blocks =
        (bs * out_features + threads_per_block - 1) / threads_per_block;
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          BiasCopyKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
              static_cast<T *>(output->DataPtr()),
              static_cast<const T *>(bias_tensor->DataPtr()), bs, out_features);
        },
        "CUDA LinearForward");
  }

  // Preserve the existing cublasSgemv fast path for contiguous fp32 vector
  // inputs. Native strided views use the general GEMM path below.
  if (bs == 1 && dtype == DataType::kFLOAT32 && !native_gemm) {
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
  } else if (native_gemm) {
    const int64_t rows = input_dims[input_dims.size() - 2];
    const int64_t batch_count = input_view->inner_count;
    CHECK_EQ(weight_view->outer_count, 1);
    CHECK_GT(batch_count, 0);
    const int64_t output_outer_stride =
        input_view->inner_count * rows * out_features;

    GemmParams params{
        .trans_a = weight_view->trans,
        .trans_b = input_view->trans,
        .m = static_cast<int>(out_features),
        .n = static_cast<int>(rows),
        .k = static_cast<int>(in_features),
        .A = weight->DataPtr(),
        .lda = weight_view->ld,
        .B = input->DataPtr(),
        .ldb = input_view->ld,
        .C = output->DataPtr(),
        .ldc = static_cast<int>(out_features),
        .alpha = 1.0f,
        .beta = beta,
        .batch_count = static_cast<int>(batch_count),
        .stride_a = 0,
        .stride_b = batch_count > 1 ? input_view->batch_stride : 0,
        .stride_c = batch_count > 1 ? rows * out_features : 0,
        .input_dtype = dtype,
        .output_dtype = dtype,
    };
    for (int64_t o = 0; o < input_view->outer_count; ++o) {
      const int64_t b_shift = o * input_view->outer_stride * input->ItemSize();
      const int64_t c_shift = o * output_outer_stride * output->ItemSize();
      Dispatcher::Instance().Call<void>(
          {device.type(), "Gemm"}, device,
          ShiftGemmPointers(params, b_shift, c_shift));
    }
    RecordNativeLinear("LinearForward", *input_raw);
  } else {
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = transpose ? GemmTranspose::kTranspose
                                 : GemmTranspose::kNoTranspose,
            .trans_b = GemmTranspose::kNoTranspose,
            .m = static_cast<int>(out_features),
            .n = static_cast<int>(bs),
            .k = static_cast<int>(in_features),
            .A = weight->DataPtr(),
            .lda = static_cast<int>(transpose ? in_features : out_features),
            .B = input->DataPtr(),
            .ldb = static_cast<int>(in_features),
            .C = output->DataPtr(),
            .ldc = static_cast<int>(out_features),
            .alpha = 1.0f,
            .beta = beta,
            .batch_count = 1,
            .stride_a = 0,
            .stride_b = 0,
            .stride_c = 0,
            .input_dtype = dtype,
            .output_dtype = dtype,
        });
  }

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
                                        int64_t num_rows, int64_t num_cols,
                                        common::cuda::StridedMeta meta) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t col = blockIdx.x;
  float sum = 0.0f;
  for (int64_t row = threadIdx.x; row < num_rows; row += blockDim.x) {
    const int64_t offset =
        common::cuda::StridedOffset(row * num_cols + col, meta);
    sum += common::cuda::Cast<float>(input[offset]);
  }
  const float reduced = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) {
    output[col] = common::cuda::Cast<TOut>(reduced);
  }
}

std::shared_ptr<Tensor> LinearBackwardInput(
    const std::shared_ptr<Tensor> &weight_raw,
    const std::shared_ptr<Tensor> &grad_output_raw, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t> &input_dims) {
  CHECK_GE(input_dims.size(), 2);
  const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(),
                                     1, std::multiplies<int64_t>{});

  auto compute_dtype = weight_raw->Dtype();
  auto grad_output_dtype = grad_output_raw->Dtype();
  std::shared_ptr<Tensor> grad_output = grad_output_raw;
  if (grad_output_dtype != compute_dtype) {
    grad_output = std::make_shared<Tensor>(grad_output->To(compute_dtype));
  }

  // FIXME(cx): output dtype promotion is a temporary hack; revisit when
  // autograd/autocast is fixed.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  // No Fill(0) needed: cuBLAS beta=0.0f fully overwrites output.
  auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype,
                                             grad_output->GetDevice());

  std::optional<GemmMatrixView> weight_view;
  std::optional<GemmMatrixView> grad_output_view;
  if (!weight_raw->IsContiguous() || !grad_output->IsContiguous()) {
    const auto batch_split = PlanGemmBatchSplit(*grad_output);
    if (batch_split.has_value()) {
      weight_view = TryGetGemmMatrixView(*weight_raw, transpose, 0);
      grad_output_view = TryGetGemmMatrixView(
          *grad_output, /*want_transpose=*/true, *batch_split);
    }
  }
  const bool native_gemm =
      weight_view.has_value() && grad_output_view.has_value();

  std::shared_ptr<Tensor> weight = weight_raw;
  if (!native_gemm) {
    weight = weight_raw->ContiguousForOp("LinearBackwardInput");
    grad_output = grad_output->ContiguousForOp("LinearBackwardInput");
  }

  // When bs==1 and fp32, use cublasSgemv (more efficient than GEMM for
  // matrix-vector). cublasSgemv does not support bf16, so bf16 falls through
  // to Gemm.
  if (bs == 1 && compute_dtype == DataType::kFLOAT32 && !native_gemm) {
    SgemvCuda(
        grad_output->GetDevice(),
        SgemvParams{
            .trans = transpose ? GemmTranspose::kNoTranspose
                               : GemmTranspose::kTranspose,
            .m = static_cast<int>(transpose ? in_features : out_features),
            .n = static_cast<int>(transpose ? out_features : in_features),
            .A = static_cast<const float *>(weight->DataPtr()),
            .lda = static_cast<int>(transpose ? in_features : out_features),
            .x = static_cast<const float *>(grad_output->DataPtr()),
            .y = static_cast<float *>(grad_input->DataPtr()),
            .alpha = 1.0f,
            .beta = 0.0f,
        });
  } else if (native_gemm) {
    const auto &go_dims = grad_output->Dims();
    CHECK_GE(go_dims.size(), 2);
    const int64_t rows = go_dims[go_dims.size() - 2];
    const int64_t batch_count = grad_output_view->inner_count;
    CHECK_EQ(weight_view->outer_count, 1);
    CHECK_GT(batch_count, 0);
    const int64_t output_outer_stride = batch_count * rows * in_features;

    GemmParams params{
        .trans_a = weight_view->trans,
        .trans_b = grad_output_view->trans,
        .m = static_cast<int>(in_features),
        .n = static_cast<int>(rows),
        .k = static_cast<int>(out_features),
        .A = weight->DataPtr(),
        .lda = weight_view->ld,
        .B = grad_output->DataPtr(),
        .ldb = grad_output_view->ld,
        .C = grad_input->DataPtr(),
        .ldc = static_cast<int>(in_features),
        .alpha = 1.0f,
        .beta = 0.0f,
        .batch_count = static_cast<int>(batch_count),
        .stride_a = 0,
        .stride_b = batch_count > 1 ? grad_output_view->batch_stride : 0,
        .stride_c = batch_count > 1 ? rows * in_features : 0,
        .input_dtype = compute_dtype,
        .output_dtype = output_dtype,
    };
    for (int64_t o = 0; o < grad_output_view->outer_count; ++o) {
      const int64_t b_shift =
          o * grad_output_view->outer_stride * grad_output->ItemSize();
      const int64_t c_shift = o * output_outer_stride * grad_input->ItemSize();
      Dispatcher::Instance().Call<void>(
          {grad_output->GetDevice().type(), "Gemm"}, grad_output->GetDevice(),
          ShiftGemmPointers(params, b_shift, c_shift));
    }
    RecordNativeLinear("LinearBackwardInput", *weight_raw);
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
            .trans_b = GemmTranspose::kNoTranspose,
            .m = static_cast<int>(in_features),
            .n = static_cast<int>(bs),
            .k = static_cast<int>(out_features),
            .A = weight->DataPtr(),
            .lda = static_cast<int>(transpose ? in_features : out_features),
            .B = grad_output->DataPtr(),
            .ldb = static_cast<int>(out_features),
            .C = grad_input->DataPtr(),
            .ldc = static_cast<int>(in_features),
            .alpha = 1.0f,
            .beta = 0.0f,
            .batch_count = 1,
            .stride_a = 0,
            .stride_b = 0,
            .stride_c = 0,
            .input_dtype = compute_dtype,
            .output_dtype = output_dtype,
        });
  }

  return grad_input;
}

std::shared_ptr<Tensor> LinearBackwardWeight(
    const std::shared_ptr<Tensor> &input_raw,
    const std::shared_ptr<Tensor> &grad_output_raw, bool transpose,
    int64_t in_features, int64_t out_features) {
  auto compute_dtype = input_raw->Dtype();
  auto grad_output_dtype = grad_output_raw->Dtype();
  std::shared_ptr<Tensor> grad_output = grad_output_raw;
  if (grad_output_dtype != compute_dtype) {
    grad_output = std::make_shared<Tensor>(grad_output->To(compute_dtype));
  }
  const auto &grad_output_dims = grad_output->Dims();
  CHECK_GE(grad_output_dims.size(), 2);
  const int64_t bs =
      std::accumulate(grad_output_dims.rbegin() + 1, grad_output_dims.rend(),
                      int64_t{1}, std::multiplies<int64_t>{});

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

  std::optional<GemmMatrixView> a_view;
  std::optional<GemmMatrixView> b_view;
  if (!input_raw->IsContiguous() || !grad_output->IsContiguous()) {
    const auto batch_split = PlanGemmBatchSplit(*input_raw, *grad_output);
    if (batch_split.has_value()) {
      if (transpose) {
        a_view = TryGetGemmMatrixView(*input_raw, /*want_transpose=*/true,
                                      *batch_split);
        b_view = TryGetGemmMatrixView(*grad_output, /*want_transpose=*/false,
                                      *batch_split);
      } else {
        a_view = TryGetGemmMatrixView(*grad_output, /*want_transpose=*/true,
                                      *batch_split);
        b_view = TryGetGemmMatrixView(*input_raw, /*want_transpose=*/false,
                                      *batch_split);
      }
    }
  }
  const bool native_gemm = a_view.has_value() && b_view.has_value();

  std::shared_ptr<Tensor> input = input_raw;
  if (!native_gemm) {
    input = input_raw->ContiguousForOp("LinearBackwardWeight");
    grad_output = grad_output->ContiguousForOp("LinearBackwardWeight");
  }

  if (native_gemm) {
    const auto &input_dims = input->Dims();
    const int64_t rows = input_dims[input_dims.size() - 2];
    CHECK_EQ(a_view->inner_count, b_view->inner_count);
    CHECK_EQ(a_view->outer_count, b_view->outer_count);
    std::shared_ptr<Tensor> a_tensor = transpose ? input : grad_output;
    std::shared_ptr<Tensor> b_tensor = transpose ? grad_output : input;
    const int64_t m = transpose ? in_features : out_features;
    const int64_t n = transpose ? out_features : in_features;
    GemmParams base{
        .trans_a = a_view->trans,
        .trans_b = b_view->trans,
        .m = static_cast<int>(m),
        .n = static_cast<int>(n),
        .k = static_cast<int>(rows),
        .A = a_tensor->DataPtr(),
        .lda = a_view->ld,
        .B = b_tensor->DataPtr(),
        .ldb = b_view->ld,
        .C = grad_weight->DataPtr(),
        .ldc = static_cast<int>(m),
        .alpha = 1.0f,
        .beta = 0.0f,
        .batch_count = 1,
        .stride_a = 0,
        .stride_b = 0,
        .stride_c = 0,
        .input_dtype = compute_dtype,
        .output_dtype = output_dtype,
    };
    int64_t call_idx = 0;
    for (int64_t o = 0; o < a_view->outer_count; ++o) {
      for (int64_t i = 0; i < a_view->inner_count; ++i) {
        const int64_t a_elem_offset =
            o * a_view->outer_stride +
            (a_view->inner_count > 1 ? i * a_view->batch_stride : 0);
        const int64_t b_elem_offset =
            o * b_view->outer_stride +
            (b_view->inner_count > 1 ? i * b_view->batch_stride : 0);
        GemmParams params =
            ShiftGemmABPointers(base, a_elem_offset * a_tensor->ItemSize(),
                                b_elem_offset * b_tensor->ItemSize());
        params.beta = call_idx == 0 ? 0.0f : 1.0f;
        Dispatcher::Instance().Call<void>(
            {grad_output->GetDevice().type(), "Gemm"}, grad_output->GetDevice(),
            params);
        ++call_idx;
      }
    }
    CHECK_GT(call_idx, 0);
    RecordNativeLinear("LinearBackwardWeight", *input_raw);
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
  const void *a = transpose ? input->DataPtr() : grad_output->DataPtr();
  const void *b = transpose ? grad_output->DataPtr() : input->DataPtr();
  const int lda = static_cast<int>(transpose ? in_features : out_features);
  const int ldb = static_cast<int>(transpose ? out_features : in_features);

  Dispatcher::Instance().Call<void>(
      {grad_output->GetDevice().type(), "Gemm"}, grad_output->GetDevice(),
      GemmParams{
          .trans_a = GemmTranspose::kNoTranspose,
          .trans_b = GemmTranspose::kTranspose,
          .m = static_cast<int>(transpose ? in_features : out_features),
          .n = static_cast<int>(transpose ? out_features : in_features),
          .k = static_cast<int>(bs),
          .A = a,
          .lda = lda,
          .B = b,
          .ldb = ldb,
          .C = grad_weight->DataPtr(),
          .ldc = static_cast<int>(transpose ? in_features : out_features),
          .alpha = 1.0f,
          .beta = 0.0f,
          .batch_count = 1,
          .stride_a = 0,
          .stride_b = 0,
          .stride_c = 0,
          .input_dtype = compute_dtype,
          .output_dtype = output_dtype,
      });

  return grad_weight;
}

std::shared_ptr<Tensor> LinearBackwardBias(
    const std::shared_ptr<Tensor> &grad_output_raw, int64_t out_features) {
  const auto &dims = grad_output_raw->Dims();
  CHECK_GE(dims.size(), 2);
  CHECK_EQ(dims.back(), out_features);
  const int64_t bs = std::accumulate(dims.rbegin() + 1, dims.rend(), int64_t{1},
                                     std::multiplies<int64_t>{});

  std::shared_ptr<Tensor> grad_output = grad_output_raw;
  const bool native_strided = !grad_output_raw->IsContiguous() &&
                              dims.size() <= common::cuda::kMaxStridedDims;
  if (!grad_output_raw->IsContiguous() && !native_strided) {
    grad_output = grad_output_raw->ContiguousForOp("LinearBackwardBias");
  }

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
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  // d_bias = \sum_i(i=0, bs-1) d_output[i]
  constexpr int BLOCK_SIZE = 256;
  if (native_strided) {
    const auto meta =
        common::cuda::MakeStridedMeta(dims, grad_output->Strides());
    switch (compute_dtype) {
      DISPATCH_CASE(
          WRAP({
            ReduceRowsStridedKernel<BLOCK_SIZE, float, float>
                <<<out_features, BLOCK_SIZE, 0, cuda_stream>>>(
                    static_cast<const float *>(grad_output->DataPtr()),
                    static_cast<float *>(grad_bias->DataPtr()), bs,
                    out_features, meta);
          }),
          DataType::kFLOAT32)
      DISPATCH_CASE(
          WRAP({
            ReduceRowsStridedKernel<BLOCK_SIZE, nv_bfloat16, float>
                <<<out_features, BLOCK_SIZE, 0, cuda_stream>>>(
                    static_cast<const nv_bfloat16 *>(grad_output->DataPtr()),
                    static_cast<float *>(grad_bias->DataPtr()), bs,
                    out_features, meta);
          }),
          DataType::kBFLOAT16)
    }
    RecordNativeLinear("LinearBackwardBias", *grad_output_raw,
                       "native strided bias reduction");
  } else {
    if (grad_output_raw->IsContiguous()) {
      RecordNativeLinear("LinearBackwardBias", *grad_output_raw,
                         "native contiguous bias reduction");
    }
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
