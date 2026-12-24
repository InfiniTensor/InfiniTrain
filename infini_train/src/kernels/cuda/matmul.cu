#include <algorithm>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <string_view>
#include <utility>
#include <vector>

#include <cublas_v2.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {
namespace {

Tensor TransposeMatrixView(const Tensor &tensor) {
  auto dims = tensor.Dims();
  auto strides = tensor.Strides();
  CHECK_GE(dims.size(), 2);
  std::iter_swap(dims.end() - 2, dims.end() - 1);
  std::iter_swap(strides.end() - 2, strides.end() - 1);
  return Tensor(tensor, 0, dims, strides);
}

// Return -1 when a flattened batch needs explicit matrix pointers.
int64_t GetBatchStride(const Tensor &tensor, int count) {
  if (count <= 1) return 0;
  const auto stride = FlatStride(tensor, tensor.Dims().size() - 2);
  return stride > 0 ? stride : -1;
}

MatrixBatchStrides ByteBatchStrides(const Tensor &tensor) {
  const auto rank = tensor.Dims().size() - 2;
  CHECK_LE(rank, GemmBatchShape::kMaxRank);
  const auto width = static_cast<int64_t>(kDataTypeToSize.at(tensor.Dtype()));
  MatrixBatchStrides result;
  for (size_t i = 0; i < rank; ++i)
    result.bytes[i] = tensor.Dims()[i] > 1 ? tensor.Strides()[i] * width : 0;
  return result;
}

enum class BatchMethod { kPointers, kPerBatch, kPacked };

BatchMethod IrregularBatchMethod() {
  static const auto method = [] {
    const auto *value = std::getenv("INFINITRAIN_CUDA_BATCHED_GEMM");
    if (!value) return BatchMethod::kPointers;
    const std::string_view name(value);
    if (name == "per-batch") return BatchMethod::kPerBatch;
    if (name == "packed") return BatchMethod::kPacked;
    CHECK_EQ(name, "pointers") << "Invalid CUDA batched GEMM method";
    return BatchMethod::kPointers;
  }();
  return method;
}

void RunGemm(Device device, const Tensor &a, const Tensor &b, Tensor &c,
             GemmParams params) {
  if (!c.NumElements()) return;
  if (!params.k) {
    CHECK_EQ(params.beta, 0.f);
    c.Fill(0.f);
    return;
  }
  params.A = a.DataPtr();
  params.B = b.DataPtr();
  params.C = c.DataPtr();
  params.stride_a = GetBatchStride(a, params.batch_count);
  params.stride_b = GetBatchStride(b, params.batch_count);
  params.stride_c = GetBatchStride(c, params.batch_count);
  const bool irregular =
      params.stride_a < 0 || params.stride_b < 0 || params.stride_c < 0;
  if (irregular && IrregularBatchMethod() == BatchMethod::kPacked) {
    auto pack = [&](const Tensor &tensor, bool copy) {
      auto dense =
          std::make_shared<Tensor>(tensor.Dims(), tensor.Dtype(), device);
      if (copy) dense->CopyFrom(tensor);
      return dense;
    };
    auto a_dense = params.stride_a < 0 ? pack(a, true) : nullptr;
    auto b_dense = params.stride_b < 0 ? pack(b, true) : nullptr;
    auto c_dense = params.stride_c < 0 ? pack(c, false) : nullptr;
    RunGemm(device, a_dense ? *a_dense : a, b_dense ? *b_dense : b,
            c_dense ? *c_dense : c, params);
    if (c_dense) c.CopyFrom(*c_dense);
    return;
  }
  const auto a_layout = GetMatrixLayout(a);
  const auto b_layout = GetMatrixLayout(b);
  const auto c_layout = GetMatrixLayout(c);
  CHECK_GT(a_layout.leading_dim, 0);
  CHECK_GT(b_layout.leading_dim, 0);
  CHECK_GT(c_layout.leading_dim, 0);
  CHECK(!c_layout.column_major);
  params.trans_a = ResolveTranspose(a_layout, params.trans_a);
  params.trans_b = ResolveTranspose(b_layout, params.trans_b);
  params.lda = a_layout.leading_dim;
  params.ldb = b_layout.leading_dim;
  params.ldc = c_layout.leading_dim;

  if (!irregular) {
    Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, params);
    return;
  }
  const auto &dims = c.Dims();
  if (dims.size() == 4 && IrregularBatchMethod() == BatchMethod::kPerBatch) {
    params.batch_count = static_cast<int>(dims[1]);
    params.stride_a = dims[1] > 1 ? a.Strides()[1] : 0;
    params.stride_b = dims[1] > 1 ? b.Strides()[1] : 0;
    params.stride_c = dims[1] > 1 ? c.Strides()[1] : 0;
    const auto as = ByteBatchStrides(a);
    const auto bs = ByteBatchStrides(b);
    const auto cs = ByteBatchStrides(c);
    for (int64_t i = 0; i < dims[0]; ++i) {
      params.A = static_cast<const char *>(a.DataPtr()) + i * as.bytes[0];
      params.B = static_cast<const char *>(b.DataPtr()) + i * bs.bytes[0];
      params.C = static_cast<char *>(c.DataPtr()) + i * cs.bytes[0];
      Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device,
                                        params);
    }
    return;
  }
  GemmBatchShape batch;
  batch.rank = dims.size() - 2;
  CHECK_LE(batch.rank, GemmBatchShape::kMaxRank);
  for (int i = 0; i < batch.rank; ++i) batch.sizes[i] = dims[i];
  GemmPointerBatch(device, params, batch, ByteBatchStrides(a),
                   ByteBatchStrides(b), ByteBatchStrides(c));
}

std::shared_ptr<Tensor> MatmulForwardImpl(const Tensor &input,
                                          const Tensor &other,
                                          bool interleave_heads = false) {
  /*
   output[*, m, n] = input[*, m, k] * other[*, k, n]
   */
  const auto &input_dims = input.Dims();
  const auto &other_dims = other.Dims();

  CHECK_GE(input_dims.size(), 2);
  CHECK_GE(other_dims.size(), 2);
  CHECK_EQ(input_dims.size(), other_dims.size());

  const int64_t m = input_dims[input_dims.size() - 2];
  const int64_t k = input_dims[input_dims.size() - 1];
  CHECK_EQ(k, other_dims[other_dims.size() - 2]);
  const int64_t n = other_dims[other_dims.size() - 1];
  CHECK_LE(n, std::numeric_limits<int>::max());

  const int64_t bs = MatrixBatchCount(input_dims, 2);
  for (int64_t i = 0; i < static_cast<int64_t>(input_dims.size()) - 2; ++i) {
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto dtype = input.Dtype();
  std::vector<int64_t> output_dims = input_dims;
  output_dims[output_dims.size() - 1] = n;
  std::shared_ptr<Tensor> output;
  if (interleave_heads) {
    CHECK(output_dims.size() == 4 || output_dims.size() == 5);
    const auto batches = output_dims[0];
    const auto groups = output_dims[1];
    const auto repeats = output_dims.size() == 5 ? output_dims[2] : 1;
    CHECK(n == 0 ||
          groups * repeats <= std::numeric_limits<int64_t>::max() / n);
    const auto token_stride = groups * repeats * n;
    CHECK(m == 0 || token_stride <= std::numeric_limits<int64_t>::max() / m);
    auto physical =
        std::make_shared<Tensor>(std::vector<int64_t>{batches, m, token_stride},
                                 dtype, input.GetDevice());
    std::vector<int64_t> strides{m * token_stride, repeats * n};
    if (output_dims.size() == 5) strides.push_back(n);
    strides.push_back(token_stride);
    strides.push_back(1);
    output = std::make_shared<Tensor>(*physical, 0, output_dims, strides);
  } else {
    output = std::make_shared<Tensor>(output_dims, dtype, input.GetDevice());
  }

  auto device = input.GetDevice();

  // cuBLAS is colmun-major
  // output = input * other --> output.T = other.T * input.T
  // C = A * B ==> output.T[*, n, m] = other.T[*, n, k] * input.T[*, k, m]
  // C = output.T[*, n, m]
  // A = other.T[*, n, k]
  // B = input.T[*, k, m]
  // NOTE(zbl): the last cublasGemmAlgo_t param has no effect on GPU arch >=
  // sm_80(Ampere)
  RunGemm(device, other, input, *output,
          GemmParams{
              .trans_a = GemmTranspose::kNoTranspose,
              .trans_b = GemmTranspose::kNoTranspose,
              .m = static_cast<int>(n),
              .n = static_cast<int>(m),
              .k = static_cast<int>(k),
              .A = other.DataPtr(),
              .B = input.DataPtr(),
              .C = output->DataPtr(),
              .alpha = 1.0f,
              .beta = 0.0f,
              .batch_count = static_cast<int>(bs),
              .input_dtype = dtype,
              .output_dtype = dtype,
          });

  return output;
}

std::shared_ptr<Tensor> MatmulBackwardInputImpl(
    const Tensor &other, const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  /*
     grad_input[*, m, k] = grad_output[*, m, n] * other[*, k, n]^T
  */

  const auto &other_dims = other.Dims();
  const auto &grad_output_dims = grad_output->Dims();

  CHECK_GE(other_dims.size(), 2);
  CHECK_EQ(other_dims.size(), grad_output_dims.size());

  const int64_t m = grad_output_dims[grad_output_dims.size() - 2];
  const int64_t k = other_dims[other_dims.size() - 2];
  const int64_t n = other_dims[other_dims.size() - 1];
  CHECK_LE(n, std::numeric_limits<int>::max());
  CHECK_EQ(k, other_dims[other_dims.size() - 2]);
  CHECK_EQ(m, grad_output_dims[grad_output_dims.size() - 2]);
  CHECK_EQ(n, grad_output_dims[grad_output_dims.size() - 1]);

  const int64_t bs = MatrixBatchCount(grad_output_dims, 2);
  for (int64_t i = 0; i < static_cast<int64_t>(grad_output_dims.size()) - 2;
       ++i) {
    CHECK_EQ(grad_output_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto compute_dtype = other.Dtype();
  auto grad_output_dtype = grad_output->Dtype();
  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  // For bf16 compute, output in fp32 to preserve accumulation precision.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype,
                                             grad_output->GetDevice());

  // No Fill(0) needed: cuBLAS beta=0.0f means C is fully overwritten, never
  // read.

  auto device = grad_output->GetDevice();

  // cuBLAS is colmun-major
  // grad_input = grad_output * other.T --> grad_input.T = other * grad_output.T
  // C = A.T * B ==> grad_input.T[*, k, m] = other[*, k, n] * grad_output.T[*,
  // n, m] C = grad_input.T[*, k, m] A = other.T[*, n, k] B = grad_output.T[*,
  // n, m]
  RunGemm(device, other, *grad_output_promoted, *grad_input,
          GemmParams{
              .trans_a = GemmTranspose::kTranspose,
              .trans_b = GemmTranspose::kNoTranspose,
              .m = static_cast<int>(k),
              .n = static_cast<int>(m),
              .k = static_cast<int>(n),
              .A = other.DataPtr(),
              .B = grad_output_promoted->DataPtr(),
              .C = grad_input->DataPtr(),
              .alpha = 1.0f,
              .beta = 0.0f,
              .batch_count = static_cast<int>(bs),
              .input_dtype = compute_dtype,
              .output_dtype = output_dtype,
          });

  return grad_input;
}

std::shared_ptr<Tensor> MatmulBackwardOtherImpl(
    const std::shared_ptr<Tensor> &input1,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &other_dims, bool transpose_other) {
  /*
     grad_other[*, k, n] = input[*, m, k]^T * grad_output[*, m, n]
  */

  const auto &input_dims = input1->Dims();
  const auto &grad_output_dims = grad_output->Dims();
  CHECK_GE(input_dims.size(), 2);
  CHECK_EQ(input_dims.size(), grad_output_dims.size());

  const int64_t m = input_dims[input_dims.size() - 2];
  const int64_t k = input_dims[input_dims.size() - 1];
  const int64_t n = grad_output_dims[grad_output_dims.size() - 1];
  CHECK_EQ(m, grad_output_dims[grad_output_dims.size() - 2]);
  CHECK_EQ(n, grad_output_dims[grad_output_dims.size() - 1]);
  CHECK_EQ(input_dims[input_dims.size() - 1],
           other_dims[other_dims.size() - (transpose_other ? 1 : 2)]);

  const int64_t bs = MatrixBatchCount(input_dims, 2);
  for (int64_t i = 0; i < static_cast<int64_t>(input_dims.size()) - 2; ++i) {
    CHECK_EQ(input_dims[i], grad_output_dims[i]) << "Batch dims must match";
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto compute_dtype = input1->Dtype();
  auto grad_output_dtype = grad_output->Dtype();
  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  // For bf16 compute, output in fp32 to preserve accumulation precision.
  auto output_dtype = (compute_dtype == DataType::kBFLOAT16)
                          ? DataType::kFLOAT32
                          : compute_dtype;
  auto grad_other = std::make_shared<Tensor>(other_dims, output_dtype,
                                             grad_output->GetDevice());

  // No Fill(0) needed: cuBLAS beta=0.0f means C is fully overwritten, never
  // read.

  auto device = grad_output->GetDevice();

  // cuBLAS is colmun-major
  // grad_other = input.T * grad_output --> grad_other.T = grad_output.T * input
  // C = A * B.T ==> grad_other.T[*, n, k] = grad_output.T[*, n, m] * input[*,
  // m, k] C = grad_other.T[*, n, k] A = grad_output.T[*, n, m] B = input.T[*,
  // k, m]
  GemmParams params{
      .trans_a = GemmTranspose::kNoTranspose,
      .trans_b = GemmTranspose::kTranspose,
      .m = static_cast<int>(n),
      .n = static_cast<int>(k),
      .k = static_cast<int>(m),
      .A = grad_output_promoted->DataPtr(),
      .B = input1->DataPtr(),
      .C = grad_other->DataPtr(),
      .alpha = 1.0f,
      .beta = 0.0f,
      .batch_count = static_cast<int>(bs),
      .input_dtype = compute_dtype,
      .output_dtype = output_dtype,
  };
  if (transpose_other) {
    // Compute grad_output.T @ input directly in the original RHS layout.
    // The autograd engine would materialize a transposed gradient view.
    std::swap(params.A, params.B);
    std::swap(params.m, params.n);
    RunGemm(device, *input1, *grad_output_promoted, *grad_other, params);
  } else {
    RunGemm(device, *grad_output_promoted, *input1, *grad_other, params);
  }

  return grad_other;
}

}  // namespace

bool MatmulSupportsLayout(const Tensor *input) {
  const auto rank = input->Dims().size();
  return rank >= 2 && rank <= GemmBatchShape::kMaxRank + 2 &&
         GetMatrixLayout(*input).leading_dim > 0;
}

std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &other) {
  return MatmulForwardImpl(*input, *other);
}

std::shared_ptr<Tensor> MatmulForwardInterleavedHeads(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &other) {
  return MatmulForwardImpl(*input, *other, true);
}

std::shared_ptr<Tensor> MatmulForwardTransposedOther(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &other) {
  return MatmulForwardImpl(*input, TransposeMatrixView(*other));
}

std::shared_ptr<Tensor> MatmulBackwardInput(
    const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  return MatmulBackwardInputImpl(*other, grad_output, input_dims);
}

std::shared_ptr<Tensor> MatmulBackwardInputTransposedOther(
    const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  return MatmulBackwardInputImpl(TransposeMatrixView(*other), grad_output,
                                 input_dims);
}

std::shared_ptr<Tensor> MatmulBackwardOther(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &other_dims) {
  return MatmulBackwardOtherImpl(input, grad_output, other_dims, false);
}

std::shared_ptr<Tensor> MatmulBackwardOtherTransposedOther(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &other_dims) {
  return MatmulBackwardOtherImpl(input, grad_output, other_dims, true);
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_MATMUL_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_MATMUL_KERNEL(MatmulSupportsLayout)
REGISTER_CUDA_MATMUL_KERNEL(MatmulForward)
REGISTER_CUDA_MATMUL_KERNEL(MatmulForwardInterleavedHeads)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardInput)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardOther)
REGISTER_CUDA_MATMUL_KERNEL(MatmulForwardTransposedOther)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardInputTransposedOther)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardOtherTransposedOther)

#undef REGISTER_CUDA_MATMUL_KERNEL
