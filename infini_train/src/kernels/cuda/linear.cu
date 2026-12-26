#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <type_traits>
#include <vector>

#include <cub/block/block_reduce.cuh>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
#include "infini_train/src/kernels/common/gemm.h"
#include "infini_train/src/kernels/common/linear_validation.h"
#include "infini_train/src/kernels/cuda/common/gemm.cuh"
#include "infini_train/src/kernels/cuda/common/index_math.cuh"
#include "infini_train/src/kernels/cuda/common/layout_cuda.cuh"
#include "infini_train/src/kernels/cuda/common/matrix_layout.cuh"
#include "infini_train/src/tensor_access.h"

namespace infini_train::kernels::cuda {

template <typename T>
__global__ void BiasCopyKernel(T* output, const T* bias, int64_t bs,
                               int64_t out_features, int64_t bias_stride) {
  const int64_t total = bs * out_features;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t j = idx % out_features;
  output[idx] = bias[j * bias_stride];
}

namespace {

struct LinearDims {
  int bs;
  int in_features;
  int out_features;
};

int CheckedLinearBatch(const std::vector<int64_t>& dims, const char* name) {
  const int64_t bs = CheckedProductInt64(dims, 0, dims.size() - 1, name);
  return CheckedInt32(bs, name);
}

LinearDims CheckedLinearForwardDims(const std::vector<int64_t>& input_dims,
                                    int64_t out_features) {
  return {CheckedLinearBatch(input_dims, "CUDA Linear bs"),
          CheckedInt32(input_dims.back(), "CUDA Linear in_features"),
          CheckedInt32(out_features, "CUDA Linear out_features")};
}

LinearDims CheckedLinearInputGradDims(const std::vector<int64_t>& input_dims,
                                      int64_t in_features,
                                      int64_t out_features) {
  return {CheckedLinearBatch(input_dims, "CUDA LinearBackwardInput bs"),
          CheckedInt32(in_features, "CUDA LinearBackwardInput in_features"),
          CheckedInt32(out_features, "CUDA LinearBackwardInput out_features")};
}

constexpr int kBiasThreads = 256;

int CheckedBiasBlocks(int64_t bs, int64_t out_features) {
  return CheckedGridBlocks(
      CheckedMulInt64(bs, out_features, "CUDA Linear bias elements"),
      kBiasThreads, "CUDA Linear bias blocks");
}

struct LinearRows {
  MatrixOperand matrix;
  int batch_count;
  int inner_rows;
};

// Check the same BLAS layouts as PrepareMatrix without packing the tensor.
std::optional<MatrixOperand> LinearMatrixView(
    const std::shared_ptr<Tensor>& tensor, size_t split, int64_t rows,
    int64_t batch_stride) {
  const auto& dims = tensor->Dims();
  const int64_t cols = dims.back();
  const int64_t rs = AffineStride(*tensor, split, dims.size() - 1, cols);
  const int64_t cs = tensor->Strides().back();
  constexpr auto kMaxLeading = std::numeric_limits<int>::max();
  const int64_t row_ld = rows <= 1 ? std::max<int64_t>(1, cols) : rs;
  if (rs >= 0 && (cols <= 1 || cs == 1) &&
      row_ld >= std::max<int64_t>(1, cols) && row_ld <= kMaxLeading)
    return MatrixOperand{tensor, static_cast<int>(row_ld), false, batch_stride};
  const int64_t col_ld = cols <= 1 ? std::max<int64_t>(1, rows) : cs;
  if ((rows <= 1 || rs == 1) && col_ld >= std::max<int64_t>(1, rows) &&
      col_ld <= kMaxLeading)
    return MatrixOperand{tensor, static_cast<int>(col_ld), true, batch_stride};
  return std::nullopt;
}

LinearRows PrepareLinearRows(const std::shared_ptr<Tensor>& tensor, int rows,
                             const char* op, unsigned arg) {
  const auto& dims = tensor->Dims();
  const size_t rank = dims.size();
  if (rank >= 3 && !tensor->IsContiguous()) {
    // Prefer a single GEMM, then split the row axes into batches of matrices.
    if (auto flat = LinearMatrixView(tensor, 0, rows, 0))
      return {*flat, 1, rows};
    for (size_t split = rank - 2; split > 0; --split) {
      const int64_t batch_stride = AffineStride(*tensor, 0, split, 0);
      if (batch_stride < 0) continue;
      const int batch_count = CheckedInt32(
          CheckedProductInt64(dims, 0, split, "CUDA Linear batch_count"),
          "CUDA Linear batch_count");
      const int64_t inner_rows_i64 =
          CheckedProductInt64(dims, split, rank - 1, "CUDA Linear inner_rows");
      const int inner_rows =
          CheckedInt32(inner_rows_i64, "CUDA Linear inner_rows");
      const auto matrix =
          LinearMatrixView(tensor, split, inner_rows_i64, batch_stride);
      if (matrix) return {*matrix, batch_count, inner_rows};
    }
  }
  return {PrepareMatrix(tensor, true, op, arg), 1, rows};
}

// cuBLAS computes the transposed output with shared weights across batches.
void LinearGemm(const std::shared_ptr<Tensor>& dest,
                const MatrixOperand& weights, const LinearRows& rows,
                bool transpose, int in_dim, int out_dim, float beta) {
  const auto device = dest->GetDevice();
  const bool batched = rows.batch_count > 1;
  const auto output_stride = static_cast<long long>(rows.inner_rows) * out_dim;
  Dispatcher::Instance().Call<void>(
      {device.type(), "Gemm"}, device,
      GemmParams{
          .trans_a = weights.Operation(transpose),
          .trans_b = rows.matrix.Operation(),
          .m = out_dim,
          .n = rows.inner_rows,
          .k = in_dim,
          .A = weights.tensor->DataPtr(),
          .lda = weights.leading,
          .B = rows.matrix.tensor->DataPtr(),
          .ldb = rows.matrix.leading,
          .C = dest->DataPtr(),
          .ldc = out_dim,
          .alpha = 1.0f,
          .beta = beta,
          .batch_count = rows.batch_count,
          .stride_a = 0,
          .stride_b = batched ? rows.matrix.batch_stride : 0,
          .stride_c = batched ? output_stride : 0,
          .input_dtype = weights.tensor->Dtype(),
          .output_dtype = dest->Dtype(),
      });
}

void LinearForwardInto(const std::shared_ptr<Tensor>& output,
                       const std::shared_ptr<Tensor>& input,
                       const std::shared_ptr<Tensor>& weight, bool transpose,
                       const std::shared_ptr<Tensor>& bias, bool bump_version,
                       const char* op, unsigned input_arg,
                       unsigned weight_arg) {
  const auto& input_dims = input->Dims();
  const auto dims = CheckedLinearForwardDims(input_dims, output->Dims().back());
  if (output->NumElements() && !dims.in_features && !bias) {
    output->Fill(0.f);
    return;
  }
  if (bump_version) TensorAccess::BumpVersion(*output);
  if (!output->NumElements()) return;

  const auto dtype = input->Dtype();
  auto device = input->GetDevice();
  const float beta = bias ? 1.0f : 0.0f;
  if (bias) {
    const auto cuda_stream =
        dynamic_cast<core::cuda::CudaStream*>(
            core::GetDeviceGuardImpl(device.type())->GetStream(device))
            ->cuda_stream();
    const int blocks = CheckedBiasBlocks(dims.bs, dims.out_features);
    core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kBFLOAT16,
                                 DataType::kFLOAT16>(
        dtype,
        [=]<typename T>() {
          BiasCopyKernel<T><<<blocks, kBiasThreads, 0, cuda_stream>>>(
              static_cast<T*>(output->DataPtr()),
              static_cast<const T*>(bias->DataPtr()), dims.bs,
              dims.out_features, bias->Strides().back());
          CUDA_CHECK(cudaGetLastError());
        },
        "CUDA LinearForward");
    if (!dims.in_features) return;
  }

  // When bs==1 and fp32, use cublasSgemv (more efficient than GEMM for
  // matrix-vector). FP16 and BF16 use Gemm.
  if (dims.bs == 1 && weight->IsContiguous() && input->IsContiguous() &&
      dtype == DataType::kFLOAT32) {
    SgemvCuda(device,
              SgemvParams{
                  .trans = transpose ? GemmTranspose::kTranspose
                                     : GemmTranspose::kNoTranspose,
                  .m = transpose ? dims.in_features : dims.out_features,
                  .n = transpose ? dims.out_features : dims.in_features,
                  .a = static_cast<const float*>(weight->DataPtr()),
                  .lda = transpose ? dims.in_features : dims.out_features,
                  .x = static_cast<const float*>(input->DataPtr()),
                  .y = static_cast<float*>(output->DataPtr()),
                  .alpha = 1.0f,
                  .beta = beta,
              });
  } else {
    auto weights = PrepareMatrix(weight, false, op, weight_arg);
    auto rows = PrepareLinearRows(input, dims.bs, op, input_arg);
    LinearGemm(output, weights, rows, transpose, dims.in_features,
               dims.out_features, beta);
  }
}

}  // namespace

void LinearForwardOut(const std::shared_ptr<Tensor>& output,
                      const std::shared_ptr<Tensor>& input,
                      const std::shared_ptr<Tensor>& weight, bool transpose,
                      const std::shared_ptr<Tensor>& bias) {
  const auto dims = detail::LinearOutputDims(input, weight, transpose, bias);
  detail::ValidateLinearDestination(output, dims, input->Dtype(), *input,
                                    {input.get(), weight.get(), bias.get()});
  LinearForwardInto(output, input, weight, transpose, bias,
                    /*bump_version=*/true, "LinearForwardOut", 1, 2);
}

std::shared_ptr<Tensor> LinearForward(const std::shared_ptr<Tensor>& input,
                                      const std::shared_ptr<Tensor>& weight,
                                      bool transpose,
                                      const std::shared_ptr<Tensor>& bias) {
  const auto dims = detail::LinearOutputDims(input, weight, transpose, bias);
  const auto gemm_dims = CheckedLinearForwardDims(input->Dims(), dims.back());
  if (bias) (void)CheckedBiasBlocks(gemm_dims.bs, gemm_dims.out_features);
  auto output =
      std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());
  LinearForwardInto(output, input, weight, transpose, bias,
                    /*bump_version=*/false, "LinearForward", 0, 1);
  return output;
}

namespace {

struct DenseRows {
  int64_t cols;

  __device__ int64_t operator()(int64_t row, int64_t col) const {
    return row * cols + col;
  }
};

struct StridedRows {
  CudaUnaryLayout layout;
  int64_t col_stride;

  __device__ int64_t operator()(int64_t row, int64_t col) const {
    return CudaOffset(row, layout.ndim, layout.out_strides, layout.in_strides) +
           col * col_stride;
  }
};

template <int BLOCK_SIZE, typename TIn, typename TOut, typename Rows>
__global__ void ReduceRowsKernel(const TIn* __restrict__ input,
                                 TOut* __restrict__ output, int64_t num_rows,
                                 const INFINITRAIN_GRID_CONSTANT Rows rows) {
  using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t col = blockIdx.x;
  float sum = 0.0f;

  for (int64_t row = threadIdx.x; row < num_rows; row += blockDim.x) {
    sum += common::cuda::Cast<float>(input[rows(row, col)]);
  }

  float reduced = BlockReduce(temp_storage).Sum(sum);

  if (threadIdx.x == 0) {
    output[col] = common::cuda::Cast<TOut>(reduced);
  }
}

void LinearBackwardInputInto(const std::shared_ptr<Tensor>& grad_input,
                             const std::shared_ptr<Tensor>& weight,
                             const std::shared_ptr<Tensor>& grad_output,
                             bool transpose, bool bump_version, const char* op,
                             unsigned weight_arg, unsigned grad_arg) {
  const auto& input_dims = grad_input->Dims();
  const auto dims = CheckedLinearInputGradDims(input_dims, input_dims.back(),
                                               grad_output->Dims().back());
  if (grad_input->NumElements() && !dims.out_features) {
    grad_input->Fill(0.f);
    return;
  }
  if (bump_version) TensorAccess::BumpVersion(*grad_input);
  if (!grad_input->NumElements()) return;

  auto compute_dtype = weight->Dtype();
  auto grad_output_dtype = grad_output->Dtype();

  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  // When bs==1 and fp32, use cublasSgemv (more efficient than GEMM for
  // matrix-vector). FP16 and BF16 use Gemm.
  if (dims.bs == 1 && weight->IsContiguous() &&
      grad_output_promoted->IsContiguous() &&
      compute_dtype == DataType::kFLOAT32) {
    SgemvCuda(
        grad_output->GetDevice(),
        SgemvParams{
            .trans = transpose ? GemmTranspose::kNoTranspose
                               : GemmTranspose::kTranspose,
            .m = transpose ? dims.in_features : dims.out_features,
            .n = transpose ? dims.out_features : dims.in_features,
            .a = static_cast<const float*>(weight->DataPtr()),
            .lda = transpose ? dims.in_features : dims.out_features,
            .x = static_cast<const float*>(grad_output_promoted->DataPtr()),
            .y = static_cast<float*>(grad_input->DataPtr()),
            .alpha = 1.0f,
            .beta = 0.0f,
        });
  } else {
    auto weights = PrepareMatrix(weight, false, op, weight_arg);
    auto rows = PrepareLinearRows(grad_output_promoted, dims.bs, op, grad_arg);
    LinearGemm(grad_input, weights, rows, !transpose, dims.out_features,
               dims.in_features, 0.0f);
  }
}

}  // namespace

void LinearBackwardInputOut(const std::shared_ptr<Tensor>& grad_input,
                            const std::shared_ptr<Tensor>& weight,
                            const std::shared_ptr<Tensor>& grad_output,
                            bool transpose, int64_t in_features,
                            int64_t out_features,
                            const std::vector<int64_t>& input_dims) {
  detail::ValidateLinearInputGrad(weight, grad_output, transpose, in_features,
                                  out_features, input_dims);
  detail::ValidateLinearDestination(
      grad_input, input_dims, detail::LinearInputGradDtype(weight),
      *grad_output, {weight.get(), grad_output.get()});
  LinearBackwardInputInto(grad_input, weight, grad_output, transpose,
                          /*bump_version=*/true, "LinearBackwardInputOut", 1,
                          2);
}

std::shared_ptr<Tensor> LinearBackwardInput(
    const std::shared_ptr<Tensor>& weight,
    const std::shared_ptr<Tensor>& grad_output, bool transpose,
    int64_t in_features, int64_t out_features,
    const std::vector<int64_t>& input_dims) {
  detail::ValidateLinearInputGrad(weight, grad_output, transpose, in_features,
                                  out_features, input_dims);
  (void)CheckedLinearInputGradDims(input_dims, in_features, out_features);
  auto grad_input =
      std::make_shared<Tensor>(input_dims, detail::LinearInputGradDtype(weight),
                               grad_output->GetDevice());
  LinearBackwardInputInto(grad_input, weight, grad_output, transpose,
                          /*bump_version=*/false, "LinearBackwardInput", 0, 1);
  return grad_input;
}

std::shared_ptr<Tensor> LinearBackwardWeight(
    const std::shared_ptr<Tensor>& input,
    const std::shared_ptr<Tensor>& grad_output, bool transpose,
    int64_t in_features, int64_t out_features) {
  const auto& grad_output_dims = grad_output->Dims();
  CHECK_GE(grad_output_dims.size(), 2);
  const LinearDims dims{
      CheckedLinearBatch(grad_output_dims, "CUDA LinearBackwardWeight bs"),
      CheckedInt32(in_features, "CUDA LinearBackwardWeight in_features"),
      CheckedInt32(out_features, "CUDA LinearBackwardWeight out_features")};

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
  if (!grad_weight->NumElements()) return grad_weight;
  if (!dims.bs) {
    grad_weight->Fill(0.f);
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
  auto input_matrix = PrepareMatrix(input, true, "LinearBackwardWeight", 0);
  auto grad_matrix =
      PrepareMatrix(grad_output_promoted, true, "LinearBackwardWeight", 1);
  const auto& left = transpose ? input_matrix : grad_matrix;
  const auto& right = transpose ? grad_matrix : input_matrix;
  Dispatcher::Instance().Call<void>(
      {grad_output->GetDevice().type(), "Gemm"}, grad_output->GetDevice(),
      GemmParams{
          .trans_a = left.Operation(),
          .trans_b = right.Operation(true),
          .m = transpose ? dims.in_features : dims.out_features,
          .n = transpose ? dims.out_features : dims.in_features,
          .k = dims.bs,
          .A = left.tensor->DataPtr(),
          .lda = left.leading,
          .B = right.tensor->DataPtr(),
          .ldb = right.leading,
          .C = grad_weight->DataPtr(),
          .ldc = transpose ? dims.in_features : dims.out_features,
          .alpha = 1.0f,
          .beta = 0.0f,
          .batch_count = 1,
          .input_dtype = compute_dtype,
          .output_dtype = output_dtype,
      });

  return grad_weight;
}

std::shared_ptr<Tensor> LinearBackwardBias(
    const std::shared_ptr<Tensor>& grad_output, int64_t out_features) {
  const auto& dims = grad_output->Dims();
  CHECK_GE(dims.size(), 2);
  CHECK_EQ(dims.back(), out_features);
  const int64_t bs = CheckedProductInt64(dims, 0, dims.size() - 1,
                                         "CUDA LinearBackwardBias bs");
  const int out_blocks =
      CheckedInt32(out_features, "CUDA LinearBackwardBias out_features");

  auto compute_dtype = grad_output->Dtype();
  // FIXME(cx): output dtype promotion is a temporary hack; revisit when
  // autograd/autocast is fixed.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{out_features}, output_dtype,
                               grad_output->GetDevice());
  if (!grad_bias->NumElements()) return grad_bias;
  if (!bs) {
    grad_bias->Fill(0.f);
    return grad_bias;
  }

  auto device = grad_output->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream*>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  constexpr int kBlockSize = 256;
  core::cuda::DispatchCudaFunc<DataType::kFLOAT32, DataType::kBFLOAT16,
                               DataType::kFLOAT16>(
      compute_dtype,
      [&]<typename T>() {
        using TOut =
            std::conditional_t<std::is_same_v<T, __half>, __half, float>;
        const auto launch = [&](const auto& rows) {
          ReduceRowsKernel<kBlockSize>
              <<<out_blocks, kBlockSize, 0, cuda_stream>>>(
                  static_cast<const T*>(grad_output->DataPtr()),
                  static_cast<TOut*>(grad_bias->DataPtr()), bs, rows);
          CUDA_CHECK(cudaGetLastError());
        };
        if (grad_output->IsContiguous()) {
          launch(DenseRows{out_features});
        } else {
          auto rows = MakeCudaUnaryLayout(
              dims, grad_output->Strides(),
              [&](size_t d) { return d + 1 < dims.size(); });
          launch(StridedRows{rows, grad_output->Strides().back()});
        }
      },
      "CUDA LinearBackwardBias");
  return grad_bias;
}

constexpr auto kLinearDtypes =
    AllowedDtypes<DataType::kFLOAT32, DataType::kBFLOAT16,
                  DataType::kFLOAT16>();
constexpr auto kLinearCapabilities = DtypeCapabilities(true, kLinearDtypes);
constexpr auto kLinearOutCapabilities = DtypeCapabilities(
    true, kLinearDtypes, MutatedArgs<0>(), ContiguousArgs<0>());
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_LINEAR_KERNEL(kernel_name)            \
  REGISTER_KERNEL_WITH_CAPABILITIES(                        \
      infini_train::Device::DeviceType::kCUDA, kernel_name, \
      infini_train::kernels::cuda::kernel_name,             \
      infini_train::kernels::cuda::kLinearCapabilities)

REGISTER_CUDA_LINEAR_KERNEL(LinearForward)
REGISTER_KERNEL_WITH_CAPABILITIES(
    infini_train::Device::DeviceType::kCUDA, LinearForwardOut,
    infini_train::kernels::cuda::LinearForwardOut,
    infini_train::kernels::cuda::kLinearOutCapabilities)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardInput)
REGISTER_KERNEL_WITH_CAPABILITIES(
    infini_train::Device::DeviceType::kCUDA, LinearBackwardInputOut,
    infini_train::kernels::cuda::LinearBackwardInputOut,
    infini_train::kernels::cuda::kLinearOutCapabilities)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardWeight)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackwardBias)

#undef REGISTER_CUDA_LINEAR_KERNEL
