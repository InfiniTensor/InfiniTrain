#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cublas_v2.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/gemm.cuh"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"

namespace infini_train::kernels::cuda {
namespace {

struct LinearMatrixLayout {
  std::shared_ptr<Tensor> tensor;
  GemmTranspose transpose;
  int leading_dim;
};

GemmTranspose Invert(GemmTranspose transpose) {
  return transpose == GemmTranspose::kTranspose ? GemmTranspose::kNoTranspose
                                                : GemmTranspose::kTranspose;
}

// Describe a tensor of logical shape [*, rows_collapsed, cols] as a 2D matrix
// compatible with cuBLAS GEMM without copying. Returns std::nullopt when the
// leading batch axes cannot collapse to a single uniform row stride or neither
// matrix axis has unit stride.
std::optional<LinearMatrixLayout> DescribeLinearMatrix(
    const std::shared_ptr<Tensor> &tensor) {
  const auto &sizes = tensor->Dims();
  const auto &strides = tensor->Strides();
  if (sizes.size() < 2) {
    return std::nullopt;
  }

  const int64_t cols = sizes.back();
  const int64_t col_stride = strides.back();

  int64_t rows = 1;
  int64_t row_stride = 0;
  for (size_t i = sizes.size() - 1; i > 0; --i) {
    const int64_t dim_size = sizes[i - 1];
    if (dim_size == 1) {
      continue;
    }
    if (rows == 1) {
      row_stride = strides[i - 1];
    } else if (strides[i - 1] % rows != 0 ||
               strides[i - 1] / rows != row_stride) {
      return std::nullopt;
    }
    rows *= dim_size;
  }

  // Row-major in C++ <=> column-major transpose X^T[cols, rows] in cuBLAS.
  auto transpose = GemmTranspose::kNoTranspose;
  int64_t leading_dim = rows == 1 ? cols : row_stride;
  if ((col_stride != 1 && cols > 1) || leading_dim < cols) {
    // Column-major in C++ <=> column-major X[rows, cols] in cuBLAS.
    transpose = GemmTranspose::kTranspose;
    leading_dim = cols == 1 ? rows : col_stride;
    if ((row_stride != 1 && rows > 1) || leading_dim < rows) {
      return std::nullopt;
    }
  }
  if (leading_dim <= 0 || leading_dim > std::numeric_limits<int>::max()) {
    return std::nullopt;
  }
  return LinearMatrixLayout{tensor, transpose, static_cast<int>(leading_dim)};
}

LinearMatrixLayout PrepareLinearMatrix(const std::shared_ptr<Tensor> &tensor,
                                       const char *phase) {
  if (auto layout = DescribeLinearMatrix(tensor)) {
    return *layout;
  }
  utils::StrideFeedback::Instance().Record(
      "LinearFunction", phase, Device::DeviceType::kCUDA,
      utils::StrideSupportStatus::kMaterializedFallback,
      "unsupported_gemm_layout", tensor->Dims(), tensor->Strides(),
      tensor->StorageOffset());
  auto layout = DescribeLinearMatrix(tensor->Detach()->Contiguous());
  CHECK(layout.has_value()) << "Unsupported CUDA Linear GEMM dimensions";
  return *layout;
}

}  // namespace

template <typename T>
__global__ void BiasCopyKernel(T *output, const T *bias, int64_t bs,
                               int64_t out_features, int64_t bias_stride) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= bs * out_features) {
    return;
  }
  int64_t j = idx % out_features;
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
                                     int64_t{1}, std::multiplies<int64_t>{});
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
  if (output->NumElements() == 0) {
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
    const int64_t bias_stride = bias->Strides()[0];
    constexpr int kThreadsPerBlock = 256;
    const int num_blocks = static_cast<int>(
        (bs * out_features + kThreadsPerBlock - 1) / kThreadsPerBlock);

    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kBFLOAT16>(
        dtype,
        [=]<typename T>() {
          BiasCopyKernel<<<num_blocks, kThreadsPerBlock, 0, cuda_stream>>>(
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

  // When bs==1, fp32, and both operands are contiguous, use cublasSgemv.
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
  } else {
    const auto weight_layout = PrepareLinearMatrix(weight, "forward");
    const auto input_layout = PrepareLinearMatrix(input, "forward");
    const auto trans_a =
        transpose ? Invert(weight_layout.transpose) : weight_layout.transpose;
    Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device,
                                      GemmParams{
                                          .trans_a = trans_a,
                                          .trans_b = input_layout.transpose,
                                          .m = static_cast<int>(out_features),
                                          .n = static_cast<int>(bs),
                                          .k = static_cast<int>(in_features),
                                          .A = weight_layout.tensor->DataPtr(),
                                          .lda = weight_layout.leading_dim,
                                          .B = input_layout.tensor->DataPtr(),
                                          .ldb = input_layout.leading_dim,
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
                                 int64_t num_cols, StridedIndex layout) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t col = blockIdx.x;
  float sum = 0.0f;

  for (int64_t row = threadIdx.x; row < num_rows; row += blockDim.x) {
    sum +=
        common::cuda::Cast<float>(input[layout.Offset(row * num_cols + col)]);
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
                                     int64_t{1}, std::multiplies<int64_t>{});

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
  auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype,
                                             grad_output->GetDevice());
  if (grad_input->NumElements() == 0) {
    return grad_input;
  }
  if (out_features == 0) {
    grad_input->Fill(0.0f);
    return grad_input;
  }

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
  } else {
    const auto weight_layout = PrepareLinearMatrix(weight, "backward_input");
    const auto grad_out_layout =
        PrepareLinearMatrix(grad_output_promoted, "backward_input");
    const auto trans_a =
        transpose ? weight_layout.transpose : Invert(weight_layout.transpose);
    Dispatcher::Instance().Call<void>(
        {grad_output->GetDevice().type(), "Gemm"}, grad_output->GetDevice(),
        GemmParams{
            .trans_a = trans_a,
            .trans_b = grad_out_layout.transpose,
            .m = static_cast<int>(in_features),
            .n = static_cast<int>(bs),
            .k = static_cast<int>(out_features),
            .A = weight_layout.tensor->DataPtr(),
            .lda = weight_layout.leading_dim,
            .B = grad_out_layout.tensor->DataPtr(),
            .ldb = grad_out_layout.leading_dim,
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
      std::accumulate(grad_output_dims.rbegin() + 1, grad_output_dims.rend(),
                      int64_t{1}, std::multiplies<int64_t>{});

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
  auto grad_weight = std::make_shared<Tensor>(weight_dims, output_dtype,
                                              grad_output->GetDevice());
  if (grad_weight->NumElements() == 0) {
    return grad_weight;
  }
  if (bs == 0) {
    grad_weight->Fill(0.0f);
    return grad_weight;
  }

  const auto input_layout = PrepareLinearMatrix(input, "backward_weight");
  const auto grad_out_layout =
      PrepareLinearMatrix(grad_output_promoted, "backward_weight");
  const auto &a_layout = transpose ? input_layout : grad_out_layout;
  const auto &b_layout = transpose ? grad_out_layout : input_layout;

  Dispatcher::Instance().Call<void>(
      {grad_output->GetDevice().type(), "Gemm"}, grad_output->GetDevice(),
      GemmParams{
          .trans_a = a_layout.transpose,
          .trans_b = Invert(b_layout.transpose),
          .m = static_cast<int>(transpose ? in_features : out_features),
          .n = static_cast<int>(transpose ? out_features : in_features),
          .k = static_cast<int>(bs),
          .A = a_layout.tensor->DataPtr(),
          .lda = a_layout.leading_dim,
          .B = b_layout.tensor->DataPtr(),
          .ldb = b_layout.leading_dim,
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
  // FIXME(cx): output dtype promotion is a temporary hack; revisit when
  // autograd/autocast is fixed.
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

  auto source = grad_output;
  const auto layout = PrepareStridedIndex(source, "LinearBackwardBias");
  auto device = source->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  constexpr int BLOCK_SIZE = 256;
  switch (compute_dtype) {
    DISPATCH_CASE(WRAP({
                    ReduceRowsKernel<BLOCK_SIZE>
                        <<<out_features, BLOCK_SIZE, 0, cuda_stream>>>(
                            static_cast<const float *>(source->DataPtr()),
                            static_cast<float *>(grad_bias->DataPtr()), bs,
                            out_features, layout);
                  }),
                  DataType::kFLOAT32)
    DISPATCH_CASE(WRAP({
                    ReduceRowsKernel<BLOCK_SIZE>
                        <<<out_features, BLOCK_SIZE, 0, cuda_stream>>>(
                            static_cast<const nv_bfloat16 *>(source->DataPtr()),
                            static_cast<float *>(grad_bias->DataPtr()), bs,
                            out_features, layout);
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
