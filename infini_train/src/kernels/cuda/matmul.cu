#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include <cublas_v2.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {

namespace {
// Convert each logical matrix to the column-major cuBLAS operand. Flip the
// transpose flag also for dA and dB, which already have algebraic transposes.
void RunMatmul(Device device, std::shared_ptr<Tensor> a,
               std::shared_ptr<Tensor> b, GemmParams p) {
  auto adapt = [&](std::shared_ptr<Tensor> &x, GemmTranspose &op, int &ld,
                   long long &step, size_t index) {
    if (x->IsContiguous()) return;
    const auto &s = x->Strides();
    const auto &d = x->Dims();
    size_t rank = d.size();
    bool normal = s.back() == 1 && s[rank - 2] >= d.back();
    bool trans = s[rank - 2] == 1 && s.back() >= d[rank - 2];
    auto pitch = normal ? s[rank - 2] : s.back();
    if (rank > 4 || (!normal && !trans) || pitch > INT32_MAX ||
        (p.batch_count > 1 && !s[rank - 3])) {
      VLOG(1) << "Stride fallback: Matmul unsupported matrix or batch stride";
      StrideFeedback::Record("MatmulFunction", index, *x,
                             StridePath::kMaterialized,
                             "unsupported pitch or batch stride");
      x = x->Contiguous();
      return;
    }
    StrideFeedback::Record("MatmulFunction", index, *x, StridePath::kStrided);
    if (!normal)
      op = op == GemmTranspose::kTranspose ? GemmTranspose::kNoTranspose
                                           : GemmTranspose::kTranspose;
    ld = static_cast<int>(pitch);
    if (p.batch_count > 1) step = s[rank - 3];
  };
  adapt(a, p.trans_a, p.lda, p.stride_a, 1);
  adapt(b, p.trans_b, p.ldb, p.stride_b, 0);
  p.A = a->DataPtr();
  p.B = b->DataPtr();
  if (a->Dims().size() == 4 && a->Dims()[0] > 1 && a->Dims()[1] > 1) {
    int heads = a->Dims()[1];
    if (p.ldc != p.m || a->Strides()[0] != heads * p.stride_a ||
        b->Strides()[0] != heads * p.stride_b) {
      IndexedGemm(device, p, heads, a->Strides()[0], b->Strides()[0]);
      return;
    }
  } else if (a->Dims().size() == 4 && a->Dims()[1] == 1 && p.batch_count > 1) {
    p.stride_a = a->Strides()[0];
    p.stride_b = b->Strides()[0];
  }
  Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device, p);
}
}  // namespace

static std::shared_ptr<Tensor> MatmulImpl(
    bool interleave, const std::shared_ptr<Tensor> &input,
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
                                     1, std::multiplies<int64_t>{});
  for (int64_t i = 0; i < static_cast<int64_t>(input_dims.size()) - 2; ++i) {
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto dtype = input->Dtype();
  std::vector<int64_t> output_dims = input_dims;
  output_dims[output_dims.size() - 1] = n;
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

  auto device = input->GetDevice();
  const bool indexed =
      interleave && input_dims.size() == 4 && input_dims[1] > 1;
  const auto heads = indexed ? input_dims[1] : 1;
  CHECK_LE(n * heads, INT32_MAX);

  // cuBLAS is colmun-major
  // output = input * other --> output.T = other.T * input.T
  // C = A * B ==> output.T[*, n, m] = other.T[*, n, k] * input.T[*, k, m]
  // C = output.T[*, n, m]
  // A = other.T[*, n, k]
  // B = input.T[*, k, m]
  // NOTE(zbl): the last cublasGemmAlgo_t param has no effect on GPU arch >=
  // sm_80(Ampere)
  RunMatmul(device, other, input,
            GemmParams{
                .trans_a = GemmTranspose::kNoTranspose,
                .trans_b = GemmTranspose::kNoTranspose,
                .m = static_cast<int>(n),
                .n = static_cast<int>(m),
                .k = static_cast<int>(k),
                .A = other->DataPtr(),
                .lda = static_cast<int>(n),
                .B = input->DataPtr(),
                .ldb = static_cast<int>(k),
                .C = output->DataPtr(),
                .ldc = static_cast<int>(n * heads),
                .alpha = 1.0f,
                .beta = 0.0f,
                .batch_count = static_cast<int>(bs),
                .stride_a = bs > 1 ? n * k : 0,
                .stride_b = bs > 1 ? k * m : 0,
                .stride_c = indexed ? n : (bs > 1 ? m * n : 0),
                .input_dtype = dtype,
                .output_dtype = dtype,
            });

  if (indexed)
    return std::make_shared<Tensor>(
        *output, output_dims,
        std::vector<int64_t>{m * n * heads, n, n * heads, 1});
  return output;
}

std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &a,
                                      const std::shared_ptr<Tensor> &b) {
  return MatmulImpl(false, a, b);
}
std::shared_ptr<Tensor> AttentionMatmulForward(
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
  return MatmulImpl(true, a, b);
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
      std::accumulate(grad_output_dims.rbegin() + 2, grad_output_dims.rend(), 1,
                      std::multiplies<int64_t>{});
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
  RunMatmul(device, other, grad_output_promoted,
            GemmParams{
                .trans_a = GemmTranspose::kTranspose,
                .trans_b = GemmTranspose::kNoTranspose,
                .m = static_cast<int>(k),
                .n = static_cast<int>(m),
                .k = static_cast<int>(n),
                .A = other->DataPtr(),
                .lda = static_cast<int>(n),
                .B = grad_output_promoted->DataPtr(),
                .ldb = static_cast<int>(n),
                .C = grad_input->DataPtr(),
                .ldc = static_cast<int>(k),
                .alpha = 1.0f,
                .beta = 0.0f,
                .batch_count = static_cast<int>(bs),
                .stride_a = bs > 1 ? k * n : 0,
                .stride_b = bs > 1 ? n * m : 0,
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
                                     1, std::multiplies<int64_t>{});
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
  RunMatmul(device, grad_output_promoted, input1,
            GemmParams{
                .trans_a = GemmTranspose::kNoTranspose,
                .trans_b = GemmTranspose::kTranspose,
                .m = static_cast<int>(n),
                .n = static_cast<int>(k),
                .k = static_cast<int>(m),
                .A = grad_output_promoted->DataPtr(),
                .lda = static_cast<int>(n),
                .B = input1->DataPtr(),
                .ldb = static_cast<int>(k),
                .C = grad_other->DataPtr(),
                .ldc = static_cast<int>(n),
                .alpha = 1.0f,
                .beta = 0.0f,
                .batch_count = static_cast<int>(bs),
                .stride_a = bs > 1 ? n * m : 0,
                .stride_b = bs > 1 ? k * m : 0,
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
REGISTER_CUDA_MATMUL_KERNEL(AttentionMatmulForward)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardInput)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardOther)

#undef REGISTER_CUDA_MATMUL_KERNEL
