#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <vector>

#include <cublas_v2.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/stride_feedback.h"

#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {

namespace {
struct GemmInput {
  std::shared_ptr<Tensor> tensor;
  GemmTranspose transpose;
  int leading_dim;
  int64_t batch_stride;
};

GemmTranspose Invert(GemmTranspose transpose) {
  return transpose == GemmTranspose::kTranspose ? GemmTranspose::kNoTranspose
                                                : GemmTranspose::kTranspose;
}

std::optional<GemmInput> DescribeInput(const std::shared_ptr<Tensor> &tensor) {
  const auto &sizes = tensor->Dims();
  const auto &strides = tensor->Strides();
  const size_t row = sizes.size() - 2;
  const size_t col = sizes.size() - 1;

  auto transpose = GemmTranspose::kNoTranspose;
  int64_t leading_dim = sizes[row] == 1 ? sizes[col] : strides[row];
  if ((strides[col] != 1 && sizes[col] > 1) || leading_dim < sizes[col]) {
    transpose = GemmTranspose::kTranspose;
    leading_dim = sizes[col] == 1 ? sizes[row] : strides[col];
    if ((strides[row] != 1 && sizes[row] > 1) || leading_dim < sizes[row]) {
      return std::nullopt;
    }
  }
  if (leading_dim <= 0 || leading_dim > std::numeric_limits<int>::max()) {
    return std::nullopt;
  }

  int64_t batch_stride = 0;
  int64_t batch_extent = 1;
  for (size_t i = row; i > 0; --i) {
    if (sizes[i - 1] == 1) {
      continue;
    }
    if (batch_extent == 1) {
      batch_stride = strides[i - 1];
    } else if (strides[i - 1] % batch_extent != 0 ||
               strides[i - 1] / batch_extent != batch_stride) {
      return std::nullopt;
    }
    batch_extent *= sizes[i - 1];
  }

  return GemmInput{tensor, transpose, static_cast<int>(leading_dim),
                   batch_stride};
}

GemmInput PrepareInput(const std::shared_ptr<Tensor> &tensor,
                       const char *phase) {
  if (auto layout = DescribeInput(tensor)) {
    return *layout;
  }
  utils::StrideFeedback::Instance().Record(
      "MatmulFunction", phase, Device::DeviceType::kCUDA,
      utils::StrideSupportStatus::kMaterializedFallback,
      "unsupported_gemm_layout", tensor->Dims(), tensor->Strides(),
      tensor->StorageOffset());
  auto layout = DescribeInput(tensor->Detach()->Contiguous());
  CHECK(layout.has_value()) << "Unsupported CUDA GEMM dimensions";
  return *layout;
}
}  // namespace

std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &other) {
  /*
   output[*, m, n] = input[*, m, k] * other[*, k, n]
   */
  const auto &input_dims = input->Dims();
  const auto &other_dims = other->Dims();

  CHECK_GE(input_dims.size(), 2);
  CHECK_GE(other_dims.size(), 2);
  CHECK_EQ(input_dims.size(), other_dims.size());

  const int64_t m = input_dims[input_dims.size() - 2];
  const int64_t k = input_dims[input_dims.size() - 1];
  CHECK_EQ(k, other_dims[other_dims.size() - 2]);
  const int64_t n = other_dims[other_dims.size() - 1];

  const int64_t bs = std::accumulate(input_dims.rbegin() + 2, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
  for (int64_t i = 0; i < static_cast<int64_t>(input_dims.size()) - 2; ++i) {
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto dtype = input->Dtype();
  std::vector<int64_t> output_dims = input_dims;
  output_dims[output_dims.size() - 1] = n;
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

  auto device = input->GetDevice();

  // cuBLAS is colmun-major
  // output = input * other --> output.T = other.T * input.T
  // C = A * B ==> output.T[*, n, m] = other.T[*, n, k] * input.T[*, k, m]
  // C = output.T[*, n, m]
  // A = other.T[*, n, k]
  // B = input.T[*, k, m]
  // NOTE(zbl): the last cublasGemmAlgo_t param has no effect on GPU arch >=
  // sm_80(Ampere)
  if (output->NumElements() == 0) {
    return output;
  }
  if (k == 0) {
    output->Fill(0.0f);
    return output;
  }
  const auto a = PrepareInput(other, "forward");
  const auto b = PrepareInput(input, "forward");
  Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device,
                                    GemmParams{
                                        .trans_a = a.transpose,
                                        .trans_b = b.transpose,
                                        .m = static_cast<int>(n),
                                        .n = static_cast<int>(m),
                                        .k = static_cast<int>(k),
                                        .A = a.tensor->DataPtr(),
                                        .lda = a.leading_dim,
                                        .B = b.tensor->DataPtr(),
                                        .ldb = b.leading_dim,
                                        .C = output->DataPtr(),
                                        .ldc = static_cast<int>(n),
                                        .alpha = 1.0f,
                                        .beta = 0.0f,
                                        .batch_count = static_cast<int>(bs),
                                        .stride_a = a.batch_stride,
                                        .stride_b = b.batch_stride,
                                        .stride_c = bs > 1 ? m * n : 0,
                                        .input_dtype = dtype,
                                        .output_dtype = dtype,
                                    });

  return output;
}

std::shared_ptr<Tensor> MatmulBackwardInput(
    const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  /*
     grad_input[*, m, k] = grad_output[*, m, n] * other[*, k, n]^T
  */

  const auto &other_dims = other->Dims();
  const auto &grad_output_dims = grad_output->Dims();

  CHECK_GE(other_dims.size(), 2);
  CHECK_EQ(other_dims.size(), grad_output_dims.size());

  const int64_t m = grad_output_dims[grad_output_dims.size() - 2];
  const int64_t k = other_dims[other_dims.size() - 2];
  const int64_t n = other_dims[other_dims.size() - 1];
  CHECK_EQ(k, other_dims[other_dims.size() - 2]);
  CHECK_EQ(m, grad_output_dims[grad_output_dims.size() - 2]);
  CHECK_EQ(n, grad_output_dims[grad_output_dims.size() - 1]);

  const int64_t bs =
      std::accumulate(grad_output_dims.rbegin() + 2, grad_output_dims.rend(),
                      int64_t{1}, std::multiplies<int64_t>{});
  for (int64_t i = 0; i < static_cast<int64_t>(grad_output_dims.size()) - 2;
       ++i) {
    CHECK_EQ(grad_output_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto compute_dtype = other->Dtype();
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
  if (grad_input->NumElements() == 0) {
    return grad_input;
  }
  if (n == 0) {
    grad_input->Fill(0.0f);
    return grad_input;
  }
  const auto a = PrepareInput(other, "backward_input");
  const auto b = PrepareInput(grad_output_promoted, "backward_input");
  Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device,
                                    GemmParams{
                                        .trans_a = Invert(a.transpose),
                                        .trans_b = b.transpose,
                                        .m = static_cast<int>(k),
                                        .n = static_cast<int>(m),
                                        .k = static_cast<int>(n),
                                        .A = a.tensor->DataPtr(),
                                        .lda = a.leading_dim,
                                        .B = b.tensor->DataPtr(),
                                        .ldb = b.leading_dim,
                                        .C = grad_input->DataPtr(),
                                        .ldc = static_cast<int>(k),
                                        .alpha = 1.0f,
                                        .beta = 0.0f,
                                        .batch_count = static_cast<int>(bs),
                                        .stride_a = a.batch_stride,
                                        .stride_b = b.batch_stride,
                                        .stride_c = bs > 1 ? m * k : 0,
                                        .input_dtype = compute_dtype,
                                        .output_dtype = output_dtype,
                                    });

  return grad_input;
}

std::shared_ptr<Tensor> MatmulBackwardOther(
    const std::shared_ptr<Tensor> &input1,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &other_dims) {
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
           other_dims[other_dims.size() - 2]);

  const int64_t bs = std::accumulate(input_dims.rbegin() + 2, input_dims.rend(),
                                     int64_t{1}, std::multiplies<int64_t>{});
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
  if (grad_other->NumElements() == 0) {
    return grad_other;
  }
  if (m == 0) {
    grad_other->Fill(0.0f);
    return grad_other;
  }
  const auto a = PrepareInput(grad_output_promoted, "backward_other");
  const auto b = PrepareInput(input1, "backward_other");
  Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device,
                                    GemmParams{
                                        .trans_a = a.transpose,
                                        .trans_b = Invert(b.transpose),
                                        .m = static_cast<int>(n),
                                        .n = static_cast<int>(k),
                                        .k = static_cast<int>(m),
                                        .A = a.tensor->DataPtr(),
                                        .lda = a.leading_dim,
                                        .B = b.tensor->DataPtr(),
                                        .ldb = b.leading_dim,
                                        .C = grad_other->DataPtr(),
                                        .ldc = static_cast<int>(n),
                                        .alpha = 1.0f,
                                        .beta = 0.0f,
                                        .batch_count = static_cast<int>(bs),
                                        .stride_a = a.batch_stride,
                                        .stride_b = b.batch_stride,
                                        .stride_c = bs > 1 ? n * k : 0,
                                        .input_dtype = compute_dtype,
                                        .output_dtype = output_dtype,
                                    });

  return grad_other;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_MATMUL_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_MATMUL_KERNEL(MatmulForward)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardInput)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardOther)

#undef REGISTER_CUDA_MATMUL_KERNEL
