#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cublas_v2.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/strided_feedback.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/common/strided_helper.h"
#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {
namespace {

struct LinearBlasView {
  std::shared_ptr<Tensor> owner;
  const void *ptr = nullptr;
  bool physical_transposed = false;
  int ld = 1;
};

LinearBlasView PrepareLinearBlasMatrix(const std::shared_ptr<Tensor> &t,
                                       int64_t rows, int64_t cols,
                                       const std::string &op_name) {
  if (t->IsContiguous()) {
    return {t, t->DataPtr(), false, static_cast<int>(std::max<int64_t>(cols, 1))};
  }
  const auto &dims = t->Dims();
  const auto &strides = t->Strides();
  const size_t rank = dims.size();
  const int64_t s_row = strides[rank - 2];
  const int64_t s_col = strides[rank - 1];

  bool outer_contiguous = true;
  for (size_t d = 0; d + 2 < rank; ++d) {
    if (dims[d] > 1 && strides[d] != dims[d + 1] * strides[d + 1]) {
      outer_contiguous = false;
      break;
    }
  }

  const bool force_fallback = utils::StridedForceFallback();
  if (!force_fallback && outer_contiguous) {
    if (s_col == 1 && (rows <= 1 || s_row >= cols)) {
      utils::StridedFeedback::Instance().RecordHit(op_name, dims, strides);
      const int ld = static_cast<int>(
          rows > 1 ? s_row : std::max<int64_t>(cols, 1));
      return {t, t->DataPtr(), false, ld};
    }
    if (rank == 2 && s_row == 1 && (cols <= 1 || s_col >= rows)) {
      utils::StridedFeedback::Instance().RecordHit(op_name, dims, strides);
      const int ld = static_cast<int>(
          cols > 1 ? s_col : std::max<int64_t>(rows, 1));
      return {t, t->DataPtr(), true, ld};
    }
  }

  auto contig = common::EnsureContiguousWithFeedback(
      t, op_name,
      force_fallback ? "force_contiguous_fallback" : "non_blas_linear_layout");
  return {contig, contig->DataPtr(), false,
          static_cast<int>(std::max<int64_t>(cols, 1))};
}

}  // namespace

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

std::shared_ptr<Tensor> LinearForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      bool transpose,
                                      const std::shared_ptr<Tensor> &bias_in) {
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

  const float beta = bias_in ? 1.0f : 0.0f;
  if (bias_in) {
    auto bias = common::EnsureContiguousWithFeedback(
        bias_in, "CudaLinearForward", "non_contiguous_bias");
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
  // In the no-bias path, beta=0 makes cuBLAS fully overwrite output; no Fill is
  // needed.

  const auto w_view = PrepareLinearBlasMatrix(
      weight, weight_dims[0], weight_dims[1], "CudaLinearForward");
  const bool eff_w_trans = (transpose != w_view.physical_transposed);

  // When bs==1 and fp32, use cublasSgemv (more efficient than GEMM for
  // matrix-vector). cublasSgemv does not support bf16, so bf16 falls through to
  // Gemm.
  if (bs == 1 && dtype == DataType::kFLOAT32) {
    auto input_contig = common::EnsureContiguousWithFeedback(
        input, "CudaLinearForward", "non_contiguous_sgemv_input");
    SgemvCuda(
        device,
        SgemvParams{
            .trans = eff_w_trans ? GemmTranspose::kTranspose
                                 : GemmTranspose::kNoTranspose,
            .m = static_cast<int>(w_view.physical_transposed ? weight_dims[0]
                                                             : weight_dims[1]),
            .n = static_cast<int>(w_view.physical_transposed ? weight_dims[1]
                                                             : weight_dims[0]),
            .A = static_cast<const float *>(w_view.ptr),
            .lda = w_view.ld,
            .x = static_cast<const float *>(input_contig->DataPtr()),
            .y = static_cast<float *>(output->DataPtr()),
            .alpha = 1.0f,
            .beta = beta,
        });
  } else {
    const auto in_view = PrepareLinearBlasMatrix(
        input, bs, in_features, "CudaLinearForward");
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = eff_w_trans ? GemmTranspose::kTranspose
                                   : GemmTranspose::kNoTranspose,
            .trans_b = in_view.physical_transposed
                           ? GemmTranspose::kTranspose
                           : GemmTranspose::kNoTranspose,
            .m = static_cast<int>(out_features),
            .n = static_cast<int>(bs),
            .k = static_cast<int>(in_features),
            .A = w_view.ptr,
            .lda = w_view.ld,
            .B = in_view.ptr,
            .ldb = in_view.ld,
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

  const auto w_view = PrepareLinearBlasMatrix(
      weight, weight->Dims()[0], weight->Dims()[1], "CudaLinearBackwardInput");
  const bool eff_w_trans = (transpose == w_view.physical_transposed);

  // When bs==1 and fp32, use cublasSgemv (more efficient than GEMM for
  // matrix-vector). cublasSgemv does not support bf16, so bf16 falls through to
  // Gemm.
  if (bs == 1 && compute_dtype == DataType::kFLOAT32) {
    auto go_contig = common::EnsureContiguousWithFeedback(
        grad_output_promoted, "CudaLinearBackwardInput",
        "non_contiguous_sgemv_grad_output");
    SgemvCuda(
        grad_output->GetDevice(),
        SgemvParams{
            .trans = eff_w_trans ? GemmTranspose::kTranspose
                                 : GemmTranspose::kNoTranspose,
            .m = static_cast<int>(w_view.physical_transposed
                                      ? weight->Dims()[0]
                                      : weight->Dims()[1]),
            .n = static_cast<int>(w_view.physical_transposed
                                      ? weight->Dims()[1]
                                      : weight->Dims()[0]),
            .A = static_cast<const float *>(w_view.ptr),
            .lda = w_view.ld,
            .x = static_cast<const float *>(go_contig->DataPtr()),
            .y = static_cast<float *>(grad_input->DataPtr()),
            .alpha = 1.0f,
            .beta = 0.0f,
        });
  } else {
    const auto go_view = PrepareLinearBlasMatrix(
        grad_output_promoted, bs, out_features, "CudaLinearBackwardInput");
    Dispatcher::Instance().Call<void>(
        {grad_output->GetDevice().type(), "Gemm"}, grad_output->GetDevice(),
        GemmParams{
            .trans_a = eff_w_trans ? GemmTranspose::kTranspose
                                   : GemmTranspose::kNoTranspose,
            .trans_b = go_view.physical_transposed
                           ? GemmTranspose::kTranspose
                           : GemmTranspose::kNoTranspose,
            .m = static_cast<int>(in_features),
            .n = static_cast<int>(bs),
            .k = static_cast<int>(out_features),
            .A = w_view.ptr,
            .lda = w_view.ld,
            .B = go_view.ptr,
            .ldb = go_view.ld,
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

std::shared_ptr<Tensor> LinearBackwardWeight(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output, bool transpose,
    int64_t in_features, int64_t out_features) {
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
  const auto in_view = PrepareLinearBlasMatrix(
      input, bs, in_features, "CudaLinearBackwardWeight");
  const auto go_view = PrepareLinearBlasMatrix(
      grad_output_promoted, bs, out_features, "CudaLinearBackwardWeight");
  const auto &a_view = transpose ? in_view : go_view;
  const auto &b_view = transpose ? go_view : in_view;

  Dispatcher::Instance().Call<void>(
      {grad_output->GetDevice().type(), "Gemm"}, grad_output->GetDevice(),
      GemmParams{
          .trans_a = a_view.physical_transposed ? GemmTranspose::kTranspose
                                                : GemmTranspose::kNoTranspose,
          .trans_b = b_view.physical_transposed ? GemmTranspose::kNoTranspose
                                                : GemmTranspose::kTranspose,
          .m = static_cast<int>(transpose ? in_features : out_features),
          .n = static_cast<int>(transpose ? out_features : in_features),
          .k = static_cast<int>(bs),
          .A = a_view.ptr,
          .lda = a_view.ld,
          .B = b_view.ptr,
          .ldb = b_view.ld,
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
    const std::shared_ptr<Tensor> &grad_output_in, int64_t out_features) {
  auto grad_output = common::EnsureContiguousWithFeedback(
      grad_output_in, "CudaLinearBackwardBias", "non_contiguous_grad_output");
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
    DISPATCH_CASE(WRAP({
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
                  static_cast<float *>(grad_bias->DataPtr()), bs, out_features);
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
