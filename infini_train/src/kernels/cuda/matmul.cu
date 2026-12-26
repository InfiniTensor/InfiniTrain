#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include <cublas_v2.h>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {

namespace {

// 连续布局（含物化副本）对应的 cuBLAS 列主序映射：
// 逻辑行主序 [rows, cols] 即列主序 (cols x rows)，leading dimension = cols。
// want_transpose 只是决定 cuBLAS 看到的是逻辑矩阵还是它的转置。
GemmMatrixView ContiguousGemmView(const Tensor &t, bool want_transpose,
                                  int64_t batch_count) {
  const auto &dims = t.Dims();
  const int64_t rows = dims[dims.size() - 2];
  const int64_t cols = dims[dims.size() - 1];
  return GemmMatrixView{
      .trans = want_transpose ? GemmTranspose::kNoTranspose
                              : GemmTranspose::kTranspose,
      .ld = static_cast<int>(cols),
      .inner_count = batch_count,
      .outer_count = 1,
      .batch_stride = batch_count > 1 ? rows * cols : 0,
      .outer_stride = 0,
  };
}

// 外层 batch 循环：按字节偏移推进 A/B/C 三个指针（其余参数不变）。
GemmParams ShiftGemmPointers(const GemmParams &p, int64_t a_shift,
                             int64_t b_shift, int64_t c_shift) {
  GemmParams shifted = p;
  shifted.A = static_cast<const uint8_t *>(p.A) + a_shift;
  shifted.B = static_cast<const uint8_t *>(p.B) + b_shift;
  shifted.C = static_cast<uint8_t *>(p.C) + c_shift;
  return shifted;
}

// Both batch ranges have constant strides. Batch the larger one in cuBLAS
// and iterate over the smaller one, preserving C[outer, inner, :, :].
void RunBatchedGemm(Device device, GemmParams p, const GemmMatrixView &a,
                    const GemmMatrixView &b) {
  const bool batch_outer = a.outer_count > a.inner_count &&
                           a.outer_count <= std::numeric_limits<int>::max();
  const int64_t matrix = static_cast<int64_t>(p.ldc) * p.n;
  const int64_t outer_c = a.inner_count * matrix;
  p.batch_count = static_cast<int>(batch_outer ? a.outer_count : a.inner_count);
  if (p.batch_count > 1) {
    p.stride_a = batch_outer ? a.outer_stride : a.batch_stride;
    p.stride_b = batch_outer ? b.outer_stride : b.batch_stride;
    p.stride_c = batch_outer ? outer_c : matrix;
  }

  const int64_t calls = batch_outer ? a.inner_count : a.outer_count;
  const int64_t input_bytes = kDataTypeToSize.at(p.input_dtype);
  const int64_t output_bytes = kDataTypeToSize.at(p.output_dtype);
  const int64_t step_a =
      (batch_outer ? a.batch_stride : a.outer_stride) * input_bytes;
  const int64_t step_b =
      (batch_outer ? b.batch_stride : b.outer_stride) * input_bytes;
  // A BF16 backward GEMM writes FP32 gradients.
  const int64_t step_c = (batch_outer ? matrix : outer_c) * output_bytes;
  for (int64_t i = 0; i < calls; ++i) {
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        ShiftGemmPointers(p, i * step_a, i * step_b, i * step_c));
  }
}

// 只要 PlanGemmBatchSplit + TryGetGemmMatrixView 能映射成 ld/OP_T/batch
// stride，就直接走零拷贝 GEMM，不再要求单片工作量超过门槛：
// 4090 上 GPT-2 124M FP32（batch=1, seq=64）交替 A/B 实测，把原 4M 门槛降到
// 0（attention 的 64x64x64 单片 GEMM 也走原生路径）后稳态步耗时
// 10.235ms -> 10.016ms（-2.1%），相对 baseline -3.6%，loss 与峰值显存不变；
// Llama-3.2-1B BF16 上原生与物化持平（差异在测量噪声内）。
// 仍保留 INFINI_TRAIN_GEMM_NATIVE_MIN 环境变量，便于在其它后端/形状上回到
// 物化路径做对照。
constexpr int64_t kDefaultNativeGemmMinWork = 0;

int64_t NativeGemmMinWork() {
  static const int64_t min_work = [] {
    const char *env = std::getenv("INFINI_TRAIN_GEMM_NATIVE_MIN");
    return env == nullptr ? kDefaultNativeGemmMinWork
                          : std::strtoll(env, nullptr, 10);
  }();
  return min_work;
}

}  // namespace

std::shared_ptr<Tensor> MatmulForward(
    const std::shared_ptr<Tensor> &input_raw,
    const std::shared_ptr<Tensor> &other_raw) {
  /*
   output[*, m, n] = input[*, m, k] * other[*, k, n]
   */
  const auto &input_dims = input_raw->Dims();
  const auto &other_dims = other_raw->Dims();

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

  // cuBLAS 按列主序 + Leading Dimension 解释矩阵：只要最后两维中有一维连续，
  // 转置视图（如 attention 的 k^T）就能零拷贝直接交给 cuBLAS（CUBLAS_OP_T）；
  // 前置 batch 维若按 head 交错在存储里（[B,S,H,D] 存储 / [B,H,S,D] 视图），
  // 再把外层 batch 交给调用方循环，同样无需物化。
  std::shared_ptr<Tensor> input = input_raw;
  std::shared_ptr<Tensor> other = other_raw;
  std::optional<GemmMatrixView> input_view;
  std::optional<GemmMatrixView> other_view;
  const auto plan = PlanGemmBatchSplit(*input_raw, *other_raw);
  if (plan && m * n * k >= NativeGemmMinWork()) {
    input_view =
        TryGetGemmMatrixView(*input_raw, /*want_transpose=*/true, *plan);
    other_view =
        TryGetGemmMatrixView(*other_raw, /*want_transpose=*/true, *plan);
  }
  if (input_view && other_view) {
    feedback::StrideFeedback::Instance().Record(
        "MatmulForward", feedback::StrideSupport::kNative);
  } else {
    input = input_raw->ContiguousForOp("MatmulForward");
    other = other_raw->ContiguousForOp("MatmulForward");
    input_view = ContiguousGemmView(*input, /*want_transpose=*/true, bs);
    other_view = ContiguousGemmView(*other, /*want_transpose=*/true, bs);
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
  const GemmParams params{
      .trans_a = other_view->trans,
      .trans_b = input_view->trans,
      .m = static_cast<int>(n),
      .n = static_cast<int>(m),
      .k = static_cast<int>(k),
      .A = other->DataPtr(),
      .lda = other_view->ld,
      .B = input->DataPtr(),
      .ldb = input_view->ld,
      .C = output->DataPtr(),
      .ldc = static_cast<int>(n),
      .alpha = 1.0f,
      .beta = 0.0f,
      .input_dtype = dtype,
      .output_dtype = dtype,
  };
  RunBatchedGemm(device, params, *other_view, *input_view);

  return output;
}

std::shared_ptr<Tensor> MatmulBackwardInput(
    const std::shared_ptr<Tensor> &other_raw,
    const std::shared_ptr<Tensor> &grad_output_raw,
    const std::vector<int64_t> &input_dims) {
  /*
     grad_input[*, m, k] = grad_output[*, m, n] * other[*, k, n]^T
  */
  const auto compute_dtype = other_raw->Dtype();
  const auto grad_output_dtype = grad_output_raw->Dtype();
  const auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output_raw
          : std::make_shared<Tensor>(grad_output_raw->To(compute_dtype));

  // other 以"逻辑矩阵本身"进入 cuBLAS（want_transpose = false），grad_output
  // 以"转置"进入（want_transpose = true），两者均可零拷贝映射时无需物化。
  const int64_t bs = std::accumulate(grad_output_raw->Dims().rbegin() + 2,
                                     grad_output_raw->Dims().rend(), 1,
                                     std::multiplies<int64_t>{});
  std::shared_ptr<Tensor> other = other_raw;
  std::shared_ptr<Tensor> grad_output = grad_output_promoted;
  std::optional<GemmMatrixView> other_view;
  std::optional<GemmMatrixView> grad_output_view;
  const auto plan = PlanGemmBatchSplit(*other_raw, *grad_output_promoted);
  const auto &go_dims = grad_output_promoted->Dims();
  const auto &other_raw_dims = other_raw->Dims();
  const int64_t gemm_work = go_dims[go_dims.size() - 2] *
                            other_raw_dims[other_raw_dims.size() - 2] *
                            other_raw_dims[other_raw_dims.size() - 1];
  if (plan && gemm_work >= NativeGemmMinWork()) {
    other_view =
        TryGetGemmMatrixView(*other_raw, /*want_transpose=*/false, *plan);
    grad_output_view = TryGetGemmMatrixView(*grad_output_promoted,
                                            /*want_transpose=*/true, *plan);
  }
  if (other_view && grad_output_view) {
    feedback::StrideFeedback::Instance().Record(
        "MatmulBackwardInput", feedback::StrideSupport::kNative);
  } else {
    other = other_raw->ContiguousForOp("MatmulBackwardInput");
    grad_output = grad_output_promoted->ContiguousForOp("MatmulBackwardInput");
    other_view = ContiguousGemmView(*other, /*want_transpose=*/false, bs);
    grad_output_view =
        ContiguousGemmView(*grad_output, /*want_transpose=*/true, bs);
  }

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

  for (int64_t i = 0; i < static_cast<int64_t>(grad_output_dims.size()) - 2;
       ++i) {
    CHECK_EQ(grad_output_dims[i], other_dims[i]) << "Batch dims must match";
  }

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
  const GemmParams params{
      .trans_a = other_view->trans,
      .trans_b = grad_output_view->trans,
      .m = static_cast<int>(k),
      .n = static_cast<int>(m),
      .k = static_cast<int>(n),
      .A = other->DataPtr(),
      .lda = other_view->ld,
      .B = grad_output->DataPtr(),
      .ldb = grad_output_view->ld,
      .C = grad_input->DataPtr(),
      .ldc = static_cast<int>(k),
      .alpha = 1.0f,
      .beta = 0.0f,
      .input_dtype = compute_dtype,
      .output_dtype = output_dtype,
  };
  RunBatchedGemm(device, params, *other_view, *grad_output_view);

  return grad_input;
}

std::shared_ptr<Tensor> MatmulBackwardOther(
    const std::shared_ptr<Tensor> &input1_raw,
    const std::shared_ptr<Tensor> &grad_output_raw,
    const std::vector<int64_t> &other_dims) {
  /*
     grad_other[*, k, n] = input[*, m, k]^T * grad_output[*, m, n]
  */
  const auto compute_dtype = input1_raw->Dtype();
  const auto grad_output_dtype = grad_output_raw->Dtype();
  const auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output_raw
          : std::make_shared<Tensor>(grad_output_raw->To(compute_dtype));

  // grad_output 以"转置"进入 cuBLAS（want_transpose = true），input 以"逻辑
  // 矩阵本身"进入（want_transpose = false），两者均可零拷贝映射时无需物化。
  const int64_t bs =
      std::accumulate(input1_raw->Dims().rbegin() + 2,
                      input1_raw->Dims().rend(), 1, std::multiplies<int64_t>{});
  std::shared_ptr<Tensor> grad_output = grad_output_promoted;
  std::shared_ptr<Tensor> input1 = input1_raw;
  std::optional<GemmMatrixView> grad_output_view;
  std::optional<GemmMatrixView> input_view;
  const auto plan = PlanGemmBatchSplit(*grad_output_promoted, *input1_raw);
  const auto &go_dims = grad_output_promoted->Dims();
  const auto &input1_raw_dims = input1_raw->Dims();
  const int64_t gemm_work = input1_raw_dims[input1_raw_dims.size() - 2] *
                            input1_raw_dims[input1_raw_dims.size() - 1] *
                            go_dims[go_dims.size() - 1];
  if (plan && gemm_work >= NativeGemmMinWork()) {
    grad_output_view = TryGetGemmMatrixView(*grad_output_promoted,
                                            /*want_transpose=*/true, *plan);
    input_view =
        TryGetGemmMatrixView(*input1_raw, /*want_transpose=*/false, *plan);
  }
  if (input_view && grad_output_view) {
    feedback::StrideFeedback::Instance().Record(
        "MatmulBackwardOther", feedback::StrideSupport::kNative);
  } else {
    grad_output = grad_output_promoted->ContiguousForOp("MatmulBackwardOther");
    input1 = input1_raw->ContiguousForOp("MatmulBackwardOther");
    grad_output_view =
        ContiguousGemmView(*grad_output, /*want_transpose=*/true, bs);
    input_view = ContiguousGemmView(*input1, /*want_transpose=*/false, bs);
  }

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

  for (int64_t i = 0; i < static_cast<int64_t>(input_dims.size()) - 2; ++i) {
    CHECK_EQ(input_dims[i], grad_output_dims[i]) << "Batch dims must match";
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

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
  const GemmParams params{
      .trans_a = grad_output_view->trans,
      .trans_b = input_view->trans,
      .m = static_cast<int>(n),
      .n = static_cast<int>(k),
      .k = static_cast<int>(m),
      .A = grad_output->DataPtr(),
      .lda = grad_output_view->ld,
      .B = input1->DataPtr(),
      .ldb = input_view->ld,
      .C = grad_other->DataPtr(),
      .ldc = static_cast<int>(n),
      .alpha = 1.0f,
      .beta = 0.0f,
      .input_dtype = compute_dtype,
      .output_dtype = output_dtype,
  };
  RunBatchedGemm(device, params, *grad_output_view, *input_view);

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
