#include "infini_train/src/kernels/common/matmul.h"

#include <stdint.h>

#include <cstdlib>
#include <functional>
#include <limits>
#include <numeric>
#include <ostream>
#include <unordered_map>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels {

namespace {

// 校验 [lo, hi] 上的维可拍平成单一 stride（由内向外满足
// strides[i] == strides[inner] * prod(dims[inner..i+1])），并返回该 stride。
// size == 1 的维不贡献偏移，直接跳过；区间内全为 size == 1 时返回 0。
bool FlatBatchStride(const std::vector<int64_t> &dims,
                     const std::vector<int64_t> &strides, int64_t lo,
                     int64_t hi, int64_t *out_stride) {
  int64_t covered = 1;
  int64_t base = 0;
  bool has_base = false;
  for (int64_t i = hi; i >= lo; --i) {
    if (dims[i] == 1) {
      continue;
    }
    if (!has_base) {
      has_base = true;
      base = strides[i];
    } else if (strides[i] != base * covered) {
      return false;
    }
    covered *= dims[i];
  }
  *out_stride = has_base ? base : 0;
  return true;
}

}  // namespace

std::optional<int64_t> PlanGemmBatchSplit(const Tensor &a, const Tensor &b) {
  const auto &dims = a.Dims();
  if (dims.size() < 2 || b.Dims().size() != dims.size()) {
    return std::nullopt;
  }
  const int64_t last_batch = static_cast<int64_t>(dims.size()) - 3;
  if (last_batch < 0) {
    return 0;
  }
  // 取最小的 k：两个操作数都在 [k, last_batch]（内层）和 [0, k-1]（外层）上
  // 可拍平。k 越小，单次 BLAS 调用覆盖的 batch 越多。
  for (int64_t k = 0; k <= last_batch; ++k) {
    int64_t unused = 0;
    const bool outer_ok =
        (k == 0) || (FlatBatchStride(dims, a.Strides(), 0, k - 1, &unused) &&
                     FlatBatchStride(b.Dims(), b.Strides(), 0, k - 1, &unused));
    if (!outer_ok) {
      continue;
    }
    if (FlatBatchStride(dims, a.Strides(), k, last_batch, &unused) &&
        FlatBatchStride(b.Dims(), b.Strides(), k, last_batch, &unused)) {
      return k;
    }
  }
  return std::nullopt;
}

std::optional<int64_t> PlanGemmBatchSplit(const Tensor &tensor) {
  const auto &dims = tensor.Dims();
  if (dims.size() < 2) {
    return std::nullopt;
  }
  const int64_t last_batch = static_cast<int64_t>(dims.size()) - 3;
  if (last_batch < 0) {
    return 0;
  }
  // 为单个操作数选择最小的 batch 切分点：外层 [0, k-1] 由调用方循环，
  // 内层 [k, last_batch] 交给 BLAS strided-batched。
  for (int64_t k = 0; k <= last_batch; ++k) {
    int64_t unused = 0;
    const bool outer_ok =
        (k == 0) || FlatBatchStride(dims, tensor.Strides(), 0, k - 1, &unused);
    if (!outer_ok) {
      continue;
    }
    if (FlatBatchStride(dims, tensor.Strides(), k, last_batch, &unused)) {
      return k;
    }
  }
  return std::nullopt;
}

std::optional<GemmMatrixView> TryGetGemmMatrixView(const Tensor &tensor,
                                                   bool want_transpose,
                                                   int64_t batch_split) {
  const auto &dims = tensor.Dims();
  const auto &strides = tensor.Strides();
  if (dims.size() < 2) {
    return std::nullopt;
  }

  const int64_t rows = dims[dims.size() - 2];
  const int64_t cols = dims[dims.size() - 1];
  // 退化维（size <= 1）在 BLAS 里没有可依赖的步长语义，交给回退路径。
  if (rows <= 1 || cols <= 1) {
    return std::nullopt;
  }
  const int64_t stride_rows = strides[strides.size() - 2];
  const int64_t stride_cols = strides[strides.size() - 1];

  GemmMatrixView view;
  if (stride_cols == 1 && stride_rows >= cols &&
      stride_rows <= std::numeric_limits<int>::max()) {
    // 内存里就是列主序的 (cols x rows) 矩阵，即逻辑矩阵的转置。
    view.trans = want_transpose ? GemmTranspose::kNoTranspose
                                : GemmTranspose::kTranspose;
    view.ld = static_cast<int>(stride_rows);
  } else if (stride_rows == 1 && stride_cols >= rows &&
             stride_cols <= std::numeric_limits<int>::max()) {
    // 内存里就是列主序的 (rows x cols) 矩阵，即逻辑矩阵本身。
    view.trans = want_transpose ? GemmTranspose::kTranspose
                                : GemmTranspose::kNoTranspose;
    view.ld = static_cast<int>(stride_cols);
  } else {
    return std::nullopt;
  }

  // 内层 batch [batch_split, ndim-3] 交给 BLAS strided-batched，
  // 外层 batch [0, batch_split-1] 由调用方循环。
  const int64_t last_batch = static_cast<int64_t>(dims.size()) - 3;
  view.inner_count = 1;
  view.batch_stride = 0;
  view.outer_count = 1;
  view.outer_stride = 0;
  if (last_batch >= batch_split) {
    if (!FlatBatchStride(dims, strides, batch_split, last_batch,
                         &view.batch_stride)) {
      return std::nullopt;
    }
    for (int64_t i = batch_split; i <= last_batch; ++i) {
      view.inner_count *= dims[i];
    }
    if (view.inner_count == 1) {
      view.batch_stride = 0;
    }
  }
  if (batch_split > 0) {
    int64_t outer_stride = 0;
    if (!FlatBatchStride(dims, strides, 0, batch_split - 1, &outer_stride)) {
      return std::nullopt;
    }
    for (int64_t i = 0; i < batch_split; ++i) {
      view.outer_count *= dims[i];
    }
    view.outer_stride = view.outer_count > 1 ? outer_stride : 0;
  }
  if (view.inner_count > std::numeric_limits<int>::max() ||
      view.inner_count < 1 || view.outer_count < 1) {
    return std::nullopt;
  }
  return view;
}

namespace {

// 连续布局（含物化副本）对应的 BLAS 列主序映射：
// 逻辑行主序 [rows, cols] 即列主序 (cols x rows)，leading dimension = cols。
// want_transpose 只是决定 BLAS 看到的是逻辑矩阵还是它的转置。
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

// Both batch ranges have constant strides. Batch the larger one in BLAS
// and iterate over the smaller one. For interleaved heads each head starts
// D elements after its neighbor, and the next token starts H*D later.
void RunBatchedGemm(Device device, GemmParams p, const GemmMatrixView &a,
                    const GemmMatrixView &b, bool interleaved_heads = false) {
  const bool batch_outer = a.outer_count > a.inner_count &&
                           a.outer_count <= std::numeric_limits<int>::max();
  const int64_t matrix = static_cast<int64_t>(p.ldc) * p.n;
  const int64_t inner_c = interleaved_heads ? p.m : matrix;
  const int64_t outer_c = interleaved_heads ? matrix : a.inner_count * matrix;
  p.batch_count = static_cast<int>(batch_outer ? a.outer_count : a.inner_count);
  if (p.batch_count > 1) {
    p.stride_a = batch_outer ? a.outer_stride : a.batch_stride;
    p.stride_b = batch_outer ? b.outer_stride : b.batch_stride;
    p.stride_c = batch_outer ? outer_c : inner_c;
  }

  const int64_t calls = batch_outer ? a.inner_count : a.outer_count;
  const int64_t input_bytes = kDataTypeToSize.at(p.input_dtype);
  const int64_t output_bytes = kDataTypeToSize.at(p.output_dtype);
  const int64_t step_a =
      (batch_outer ? a.batch_stride : a.outer_stride) * input_bytes;
  const int64_t step_b =
      (batch_outer ? b.batch_stride : b.outer_stride) * input_bytes;
  // A BF16 backward GEMM writes FP32 gradients.
  const int64_t step_c = (batch_outer ? inner_c : outer_c) * output_bytes;
  for (int64_t i = 0; i < calls; ++i) {
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        ShiftGemmPointers(p, i * step_a, i * step_b, i * step_c));
  }
}

// The same matrix and batch mapping works for column-major GEMM backends.
// Keep the threshold override for controlled native vs packed comparisons.
constexpr int64_t kDefaultNativeGemmMinWork = 0;

int64_t NativeGemmMinWork() {
  static const int64_t min_work = [] {
    const char *env = std::getenv("INFINI_TRAIN_GEMM_NATIVE_MIN");
    return env == nullptr ? kDefaultNativeGemmMinWork
                          : std::strtoll(env, nullptr, 10);
  }();
  return min_work;
}

bool RequiresPackedBf16Gemm(const Tensor &tensor) {
  // Different leading dimensions can select a different BF16 reduction
  // order on legacy external BLAS. Keep forward and backward consistent.
  return tensor.GetDevice().IsPrivateUse1() &&
         tensor.Dtype() == DataType::kBFLOAT16;
}

std::shared_ptr<Tensor> MatmulForwardImpl(
    const std::shared_ptr<Tensor> &input_raw,
    const std::shared_ptr<Tensor> &other_raw, bool interleaved_heads) {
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
                                     int64_t{1}, std::multiplies<int64_t>{});
  for (int64_t i = 0; i < static_cast<int64_t>(input_dims.size()) - 2; ++i) {
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  // BLAS 按列主序 + Leading Dimension 解释矩阵：只要最后两维中有一维连续，
  // 转置视图（如 attention 的 k^T）就能零拷贝直接交给 BLAS（CUBLAS_OP_T）；
  // 前置 batch 维若按 head 交错在存储里（[B,S,H,D] 存储 / [B,H,S,D] 视图），
  // 再把外层 batch 交给调用方循环，同样无需物化。
  std::shared_ptr<Tensor> input = input_raw;
  std::shared_ptr<Tensor> other = other_raw;
  std::optional<GemmMatrixView> input_view;
  std::optional<GemmMatrixView> other_view;
  auto plan = PlanGemmBatchSplit(*input_raw, *other_raw);
  // Projection order needs separate batch and head strides. Keep a single
  // flat GEMM when both inputs support it; splitting that GEMM just to save
  // a transpose can cost more launches than the copy it replaces.
  const bool requested = interleaved_heads;
  const bool preserve_bf16 = RequiresPackedBf16Gemm(*input_raw);
  interleaved_heads = requested && input_dims.size() == 4 &&
                      input_dims[0] > 0 && input_dims[1] > 1 && n > 0 &&
                      input_dims[1] <= std::numeric_limits<int>::max() / n &&
                      (input_dims[0] == 1 || plan == 1);
  if (interleaved_heads) {
    plan = 1;
  }
  const bool eligible =
      !preserve_bf16 && plan && m * n * k >= NativeGemmMinWork();
  if (eligible) {
    input_view =
        TryGetGemmMatrixView(*input_raw, /*want_transpose=*/true, *plan);
    other_view =
        TryGetGemmMatrixView(*other_raw, /*want_transpose=*/true, *plan);
  }
  if (requested && feedback::StrideFeedback::Instance().enabled()) {
    const char *reason = "interleaved heads";
    if (preserve_bf16) {
      reason = "preserve external BF16 forward rounding";
    } else if (!plan) {
      reason = "unmappable batch strides";
    } else if (!eligible) {
      reason = "below native work threshold";
    } else if (!input_view || !other_view) {
      reason = "unmappable matrix strides";
    } else if (!interleaved_heads) {
      reason = plan == 0 && input_dims[0] > 1 && input_dims[1] > 1
                   ? "preserve flat batch"
                   : "unsupported projection shape";
    }
    feedback::StrideFeedback::Instance().RecordDecision(
        "AttentionMatmulForward", reason);
  }
  if (input_view && other_view) {
    feedback::StrideFeedback::Instance().Record(
        interleaved_heads ? "AttentionMatmulForward" : "MatmulForward",
        feedback::StrideSupport::kNative);
  } else {
    interleaved_heads = false;
    input = input_raw->ContiguousForOp("MatmulForward");
    other = other_raw->ContiguousForOp("MatmulForward");
    input_view = ContiguousGemmView(*input, /*want_transpose=*/true, bs);
    other_view = ContiguousGemmView(*other, /*want_transpose=*/true, bs);
  }

  auto dtype = input->Dtype();
  std::vector<int64_t> output_dims = input_dims;
  output_dims[output_dims.size() - 1] = n;
  const int64_t ldc = interleaved_heads ? input_dims[1] * n : n;
  if (interleaved_heads) {
    std::swap(output_dims[1], output_dims[2]);
  }
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

  auto device = input->GetDevice();

  // BLAS is column-major
  // output = input * other --> output.T = other.T * input.T
  // C = A * B ==> output.T[*, n, m] = other.T[*, n, k] * input.T[*, k, m]
  // C = output.T[*, n, m]
  // A = other.T[*, n, k]
  // B = input.T[*, k, m]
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
      .ldc = static_cast<int>(ldc),
      .alpha = 1.0f,
      .beta = 0.0f,
      .input_dtype = dtype,
      .output_dtype = dtype,
  };
  RunBatchedGemm(device, params, *other_view, *input_view, interleaved_heads);

  return interleaved_heads ? output->Transpose(1, 2) : output;
}
}  // namespace

std::shared_ptr<Tensor> MatmulForward(std::shared_ptr<Tensor> input,
                                      std::shared_ptr<Tensor> other) {
  return MatmulForwardImpl(input, other, false);
}

std::shared_ptr<Tensor> AttentionMatmulForward(std::shared_ptr<Tensor> input,
                                               std::shared_ptr<Tensor> other) {
  return MatmulForwardImpl(input, other, true);
}

std::shared_ptr<Tensor> MatmulBackwardInput(
    std::shared_ptr<Tensor> other_raw, std::shared_ptr<Tensor> grad_output_raw,
    std::vector<int64_t> input_dims) {
  /*
     grad_input[*, m, k] = grad_output[*, m, n] * other[*, k, n]^T
  */
  const auto compute_dtype = other_raw->Dtype();
  const auto grad_output_dtype = grad_output_raw->Dtype();
  const auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output_raw
          : std::make_shared<Tensor>(grad_output_raw->To(compute_dtype));

  // other 以"逻辑矩阵本身"进入 BLAS（want_transpose = false），grad_output
  // 以"转置"进入（want_transpose = true），两者均可零拷贝映射时无需物化。
  const int64_t bs = std::accumulate(grad_output_raw->Dims().rbegin() + 2,
                                     grad_output_raw->Dims().rend(), int64_t{1},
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
  if (!RequiresPackedBf16Gemm(*other_raw) && plan &&
      gemm_work >= NativeGemmMinWork()) {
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

  // No Fill(0) needed: BLAS beta=0.0f means C is fully overwritten, never
  // read.

  auto device = grad_output->GetDevice();

  // BLAS is column-major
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
    std::shared_ptr<Tensor> input1_raw, std::shared_ptr<Tensor> grad_output_raw,
    std::vector<int64_t> other_dims) {
  /*
     grad_other[*, k, n] = input[*, m, k]^T * grad_output[*, m, n]
  */
  const auto compute_dtype = input1_raw->Dtype();
  const auto grad_output_dtype = grad_output_raw->Dtype();
  const auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output_raw
          : std::make_shared<Tensor>(grad_output_raw->To(compute_dtype));

  // grad_output 以"转置"进入 BLAS（want_transpose = true），input 以"逻辑
  // 矩阵本身"进入（want_transpose = false），两者均可零拷贝映射时无需物化。
  const int64_t bs = std::accumulate(input1_raw->Dims().rbegin() + 2,
                                     input1_raw->Dims().rend(), int64_t{1},
                                     std::multiplies<int64_t>{});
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
  if (!RequiresPackedBf16Gemm(*input1_raw) && plan &&
      gemm_work >= NativeGemmMinWork()) {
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

  // No Fill(0) needed: BLAS beta=0.0f means C is fully overwritten, never
  // read.

  auto device = grad_output->GetDevice();

  // BLAS is column-major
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

}  // namespace infini_train::kernels
