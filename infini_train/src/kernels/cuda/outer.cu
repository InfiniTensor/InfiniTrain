#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

#include <cublas_v2.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {

std::shared_ptr<Tensor> OuterForward(const std::shared_ptr<Tensor> &input,
                                     const std::shared_ptr<Tensor> &other) {
  /*
  Computes outer product for 1D [M] x [N] -> [M, N] or batched
  [B, M] x [B, N] -> [B, M, N].
  */
  CHECK(input->IsContiguous()) << "CUDA OuterForward requires contiguous input";
  CHECK(other->IsContiguous()) << "CUDA OuterForward requires contiguous other";

  const auto &in_dims = input->Dims();
  const auto &ot_dims = other->Dims();
  CHECK_EQ(in_dims.size(), ot_dims.size())
      << "CUDA OuterForward: input and other must have the same rank";
  CHECK(in_dims.size() == 1u || in_dims.size() == 2u)
      << "CUDA OuterForward: only 1D and 2D (batched) tensors are supported";

  const bool batched = (in_dims.size() == 2u);
  const int64_t B = batched ? in_dims[0] : 1;
  if (batched) {
    CHECK_EQ(ot_dims[0], B) << "CUDA OuterForward: batch dimensions must match";
  }
  const int64_t M = batched ? in_dims[1] : in_dims[0];
  const int64_t N = batched ? ot_dims[1] : ot_dims[0];

  const auto dtype = PromoteDataTypes(input->Dtype(), other->Dtype());
  CHECK(dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16)
      << "CUDA OuterForward: unsupported dtype";

  auto input_promoted = input->Dtype() == dtype
                            ? input
                            : std::make_shared<Tensor>(input->To(dtype));
  auto other_promoted = other->Dtype() == dtype
                            ? other
                            : std::make_shared<Tensor>(other->To(dtype));

  const std::vector<int64_t> out_dims =
      batched ? std::vector<int64_t>{B, M, N} : std::vector<int64_t>{M, N};
  auto output = std::make_shared<Tensor>(out_dims, dtype, input->GetDevice());
  if (B == 0 || M == 0 || N == 0) {
    return output;
  }

  auto device = input->GetDevice();
  // Column-major cuBLAS: C[N, M] = A[N, 1] * B[1, M] for each batch item.
  Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device,
                                    GemmParams{
                                        .trans_a = GemmTranspose::kNoTranspose,
                                        .trans_b = GemmTranspose::kNoTranspose,
                                        .m = static_cast<int>(N),
                                        .n = static_cast<int>(M),
                                        .k = 1,
                                        .A = other_promoted->DataPtr(),
                                        .lda = static_cast<int>(N),
                                        .B = input_promoted->DataPtr(),
                                        .ldb = 1,
                                        .C = output->DataPtr(),
                                        .ldc = static_cast<int>(N),
                                        .alpha = 1.0f,
                                        .beta = 0.0f,
                                        .batch_count = static_cast<int>(B),
                                        .stride_a = B > 1 ? N : 0,
                                        .stride_b = B > 1 ? M : 0,
                                        .stride_c = B > 1 ? M * N : 0,
                                        .input_dtype = dtype,
                                        .output_dtype = dtype,
                                    });

  return output;
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> OuterBackward(
    const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output) {
  /*
  For each batch element:
    grad_input[M] = grad_output[M, N] x other[N]
    grad_other[N] = grad_output.T[N, M] x input[M]
  */
  CHECK(input->IsContiguous())
      << "CUDA OuterBackward requires contiguous input";
  CHECK(other->IsContiguous())
      << "CUDA OuterBackward requires contiguous other";
  CHECK(grad_output->IsContiguous())
      << "CUDA OuterBackward requires contiguous grad_output";

  const auto &in_dims = input->Dims();
  const auto &ot_dims = other->Dims();
  const auto &go_dims = grad_output->Dims();
  CHECK_EQ(in_dims.size(), ot_dims.size())
      << "CUDA OuterBackward: input and other must have the same rank";
  CHECK(in_dims.size() == 1u || in_dims.size() == 2u)
      << "CUDA OuterBackward: only 1D and 2D (batched) tensors are supported";

  const bool batched = (in_dims.size() == 2u);
  const int64_t B = batched ? in_dims[0] : 1;
  const int64_t M = batched ? in_dims[1] : in_dims[0];
  const int64_t N = batched ? ot_dims[1] : ot_dims[0];
  if (batched) {
    CHECK_EQ(ot_dims[0], B)
        << "CUDA OuterBackward: batch dimensions must match";
    CHECK_EQ(go_dims.size(), 3u);
    CHECK_EQ(go_dims[0], B);
    CHECK_EQ(go_dims[1], M);
    CHECK_EQ(go_dims[2], N);
  } else {
    CHECK_EQ(go_dims.size(), 2u);
    CHECK_EQ(go_dims[0], M);
    CHECK_EQ(go_dims[1], N);
  }

  const auto input_dtype = input->Dtype();
  const auto other_dtype = other->Dtype();
  const auto grad_output_dtype = grad_output->Dtype();
  // Compute dtype determined by saved tensors (forward compute dtype).
  const DataType promoted_type = PromoteDataTypes(input_dtype, other_dtype);
  CHECK(promoted_type == DataType::kFLOAT32 ||
        promoted_type == DataType::kBFLOAT16)
      << "CUDA OuterBackward: unsupported dtype";

  auto input_promoted =
      input_dtype == promoted_type
          ? input
          : std::make_shared<Tensor>(input->To(promoted_type));
  auto other_promoted =
      other_dtype == promoted_type
          ? other
          : std::make_shared<Tensor>(other->To(promoted_type));
  auto grad_output_promoted =
      grad_output_dtype == promoted_type
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(promoted_type));

  // For bf16 compute, output in fp32 to preserve accumulation precision.
  const auto output_dtype = (promoted_type == DataType::kBFLOAT16)
                                ? DataType::kFLOAT32
                                : promoted_type;
  auto grad_input =
      std::make_shared<Tensor>(in_dims, output_dtype, grad_output->GetDevice());
  auto grad_other =
      std::make_shared<Tensor>(ot_dims, output_dtype, grad_output->GetDevice());

  if (B == 0 || M == 0 || N == 0) {
    if (grad_input->NumElements() > 0) {
      grad_input->Fill(0.0f);
    }
    if (grad_other->NumElements() > 0) {
      grad_other->Fill(0.0f);
    }
    return {grad_input, grad_other};
  }

  auto device = input->GetDevice();
  // Unified strided-batched Gemm path for FP32 and BF16:
  // grad_input.T[1, M] = other.T[1, N] * grad_output.T[N, M]
  Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device,
                                    GemmParams{
                                        .trans_a = GemmTranspose::kNoTranspose,
                                        .trans_b = GemmTranspose::kNoTranspose,
                                        .m = 1,
                                        .n = static_cast<int>(M),
                                        .k = static_cast<int>(N),
                                        .A = other_promoted->DataPtr(),
                                        .lda = 1,
                                        .B = grad_output_promoted->DataPtr(),
                                        .ldb = static_cast<int>(N),
                                        .C = grad_input->DataPtr(),
                                        .ldc = 1,
                                        .alpha = 1.0f,
                                        .beta = 0.0f,
                                        .batch_count = static_cast<int>(B),
                                        .stride_a = B > 1 ? N : 0,
                                        .stride_b = B > 1 ? M * N : 0,
                                        .stride_c = B > 1 ? M : 0,
                                        .input_dtype = promoted_type,
                                        .output_dtype = output_dtype,
                                    });

  // grad_other.T[1, N] = input.T[1, M] * grad_output[M, N]
  // (B stored as grad_output.T[N, M], so ldb = N, trans_b = T)
  Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device,
                                    GemmParams{
                                        .trans_a = GemmTranspose::kNoTranspose,
                                        .trans_b = GemmTranspose::kTranspose,
                                        .m = 1,
                                        .n = static_cast<int>(N),
                                        .k = static_cast<int>(M),
                                        .A = input_promoted->DataPtr(),
                                        .lda = 1,
                                        .B = grad_output_promoted->DataPtr(),
                                        .ldb = static_cast<int>(N),
                                        .C = grad_other->DataPtr(),
                                        .ldc = 1,
                                        .alpha = 1.0f,
                                        .beta = 0.0f,
                                        .batch_count = static_cast<int>(B),
                                        .stride_a = B > 1 ? M : 0,
                                        .stride_b = B > 1 ? M * N : 0,
                                        .stride_c = B > 1 ? N : 0,
                                        .input_dtype = promoted_type,
                                        .output_dtype = output_dtype,
                                    });

  return {grad_input, grad_other};
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_OUTER_KERNEL(kernel_name)                         \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_OUTER_KERNEL(OuterForward)
REGISTER_CUDA_OUTER_KERNEL(OuterBackward)

#undef REGISTER_CUDA_OUTER_KERNEL
