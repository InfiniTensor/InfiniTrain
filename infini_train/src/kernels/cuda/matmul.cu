#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::kernels::cuda {
namespace {

struct MatrixOperand {
  std::shared_ptr<Tensor> tensor;
  GemmTranspose operation;
  int leading_dimension;
};

// A strided-batched GEMM advances by one whole matrix. A swap confined to
// the two matrix axes leaves that spacing intact, including at a storage
// offset.
bool IsPackedMatrixTranspose(const Tensor &tensor) {
  const auto &dims = tensor.Dims();
  const auto &strides = tensor.Strides();
  const size_t rows = dims.size() - 2;
  if (strides[rows] != 1 || strides.back() != dims[rows]) {
    return false;
  }
  int64_t expected = dims[rows] * dims.back();
  for (size_t i = rows; i > 0; --i) {
    if (dims[i - 1] != 1 && strides[i - 1] != expected) {
      return false;
    }
    expected *= dims[i - 1];
  }
  return true;
}

MatrixOperand PrepareOperand(std::shared_ptr<Tensor> tensor, bool transpose) {
  const auto &dims = tensor->Dims();
  const bool stored_transposed =
      !tensor->IsContiguous() && IsPackedMatrixTranspose(*tensor);
  const auto ld = stored_transposed ? dims[dims.size() - 2] : dims.back();
  if (stored_transposed) {
    StrideFeedback::Record("CUDA.Matmul", StrideFeedback::Support::kNative,
                           "packed matrix transpose");
  } else if (!tensor->IsContiguous()) {
    StrideFeedback::Record("CUDA.Matmul", StrideFeedback::Support::kFallback,
                           "unsupported batch or matrix strides");
    tensor = tensor->Contiguous();
  }
  return {tensor,
          stored_transposed != transpose ? GemmTranspose::kTranspose
                                         : GemmTranspose::kNoTranspose,
          static_cast<int>(ld)};
}

// Compute C = op(left) @ op(right). cuBLAS uses column-major matrices, so
// pass the operands in reverse order to evaluate C^T = op(right)^T @
// op(left)^T.
std::shared_ptr<Tensor> MatrixProduct(const std::shared_ptr<Tensor> &left,
                                      const std::shared_ptr<Tensor> &right,
                                      bool transpose_left, bool transpose_right,
                                      const std::vector<int64_t> &output_dims,
                                      DataType output_dtype) {
  const auto &ldims = left->Dims();
  const auto &rdims = right->Dims();
  const size_t rank = ldims.size();
  CHECK_GE(rank, 2);
  CHECK_EQ(rank, rdims.size());
  CHECK_EQ(rank, output_dims.size());
  CHECK(left->Dtype() == right->Dtype());
  CHECK(left->GetDevice() == right->GetDevice());
  const int64_t m = ldims[transpose_left ? rank - 1 : rank - 2];
  const int64_t k = ldims[transpose_left ? rank - 2 : rank - 1];
  const int64_t n = rdims[transpose_right ? rank - 2 : rank - 1];
  CHECK_EQ(k, rdims[transpose_right ? rank - 1 : rank - 2]);
  CHECK_EQ(m, output_dims[rank - 2]);
  CHECK_EQ(n, output_dims.back());
  for (size_t i = 0; i < rank - 2; ++i) {
    CHECK_EQ(ldims[i], rdims[i]) << "Batch dims must match";
    CHECK_EQ(ldims[i], output_dims[i]);
  }

  const auto device = left->GetDevice();
  auto output = std::make_shared<Tensor>(output_dims, output_dtype, device);
  if (output->NumElements() == 0) {
    return output;
  }
  if (k == 0) {
    output->Fill(0.0f);
    return output;
  }

  const int64_t batch = std::accumulate(ldims.begin(), ldims.end() - 2,
                                        int64_t{1}, std::multiplies<int64_t>{});
  for (auto size : {m, n, k, batch}) {
    CHECK_LE(size, std::numeric_limits<int>::max());
  }
  const auto a = PrepareOperand(right, transpose_right);
  const auto b = PrepareOperand(left, transpose_left);
  Dispatcher::Instance().Call<void>(
      {device.type(), "Gemm"}, device,
      GemmParams{.trans_a = a.operation,
                 .trans_b = b.operation,
                 .m = static_cast<int>(n),
                 .n = static_cast<int>(m),
                 .k = static_cast<int>(k),
                 .A = a.tensor->RawDataPtr(),
                 .lda = a.leading_dimension,
                 .B = b.tensor->RawDataPtr(),
                 .ldb = b.leading_dimension,
                 .C = output->DataPtr(),
                 .ldc = static_cast<int>(n),
                 .alpha = 1.0f,
                 .beta = 0.0f,
                 .batch_count = static_cast<int>(batch),
                 .stride_a = batch > 1 ? k * n : 0,
                 .stride_b = batch > 1 ? m * k : 0,
                 .stride_c = batch > 1 ? m * n : 0,
                 .input_dtype = left->Dtype(),
                 .output_dtype = output_dtype});
  return output;
}

DataType GradientType(DataType compute_type) {
  return compute_type == DataType::kBFLOAT16 ? DataType::kFLOAT32
                                             : compute_type;
}
}  // namespace

std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &other) {
  CHECK_GE(input->Dims().size(), 2);
  CHECK_EQ(input->Dims().size(), other->Dims().size());
  auto output_dims = input->Dims();
  output_dims.back() = other->Dims().back();
  return MatrixProduct(input, other, false, false, output_dims, input->Dtype());
}

std::shared_ptr<Tensor> MatmulBackwardInput(
    const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  const auto dtype = other->Dtype();
  auto grad = grad_output->Dtype() == dtype
                  ? grad_output
                  : std::make_shared<Tensor>(grad_output->To(dtype));
  return MatrixProduct(grad, other, false, true, input_dims,
                       GradientType(dtype));
}

std::shared_ptr<Tensor> MatmulBackwardOther(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &other_dims) {
  const auto dtype = input->Dtype();
  auto grad = grad_output->Dtype() == dtype
                  ? grad_output
                  : std::make_shared<Tensor>(grad_output->To(dtype));
  return MatrixProduct(input, grad, true, false, other_dims,
                       GradientType(dtype));
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_MATMUL_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_MATMUL_KERNEL(MatmulForward)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardInput)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardOther)

#undef REGISTER_CUDA_MATMUL_KERNEL
