#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/strided_feedback.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {
namespace {

struct BlasMatrixView {
  std::shared_ptr<Tensor> owner;
  const void *ptr = nullptr;
  GemmTranspose trans = GemmTranspose::kNoTranspose;
  int ld = 1;
  int64_t batch_stride = 0;
  int64_t inner_batch_stride = 0;
  bool uses_outer_loop = false;
};

bool DisableZeroCopyMatmul() {
  static const bool kDisabled = []() {
    const char *env = std::getenv("INFINI_TRAIN_DISABLE_ZERO_COPY_MATMUL");
    return env != nullptr && env[0] == '1';
  }();
  // Unified Feedback: global one-click fallback supersedes the operator-local
  // switch so reviewers can force the original contiguous path at runtime.
  return kDisabled ||
         infini_train::utils::StridedFeedback::Instance().ShouldForceFallback();
}

std::shared_ptr<Tensor> EnsureContiguous(const std::shared_ptr<Tensor> &t) {
  if (t == nullptr || t->IsContiguous()) {
    return t;
  }
  return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {t->GetDevice().type(), "ContiguousForward"}, t);
}

#if !defined(USE_COREX) && !defined(__ILUVATAR__)
constexpr int kMaxOuterBatchDims = 8;

struct OuterBatchGemmDesc {
  int num_outer_dims;
  int64_t outer_dims[kMaxOuterBatchDims];
  int64_t a_outer_strides[kMaxOuterBatchDims];
  int64_t b_outer_strides[kMaxOuterBatchDims];
  const uint8_t *base_a;
  const uint8_t *base_b;
  uint8_t *base_c;
  int64_t bs;
  int64_t inner_bs;
  int64_t a_inner_stride_bytes;
  int64_t b_inner_stride_bytes;
  int64_t c_mat_bytes;
  int64_t elem_sz_a;
  int64_t elem_sz_b;
};

__device__ int64_t CalcOuterOffsetDevice(int num_outer_dims,
                                         const int64_t *dims,
                                         const int64_t *strides,
                                         int64_t outer_idx) {
  int64_t offset = 0;
  int64_t rem = outer_idx;
  for (int d = num_outer_dims - 1; d >= 0; --d) {
    if (dims[d] <= 1) {
      continue;
    }
    const int64_t coord = rem % dims[d];
    rem /= dims[d];
    offset += coord * strides[d];
  }
  return offset;
}

__global__ void FillBatchedGemmPtrsKernel(OuterBatchGemmDesc desc,
                                          const void **ptrs_a,
                                          const void **ptrs_b, void **ptrs_c) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= desc.bs) {
    return;
  }
  const int64_t o = idx / desc.inner_bs;
  const int64_t h = idx % desc.inner_bs;
  const int64_t off_a = CalcOuterOffsetDevice(
      desc.num_outer_dims, desc.outer_dims, desc.a_outer_strides, o);
  const int64_t off_b = CalcOuterOffsetDevice(
      desc.num_outer_dims, desc.outer_dims, desc.b_outer_strides, o);
  ptrs_a[idx] =
      desc.base_a + off_a * desc.elem_sz_a + h * desc.a_inner_stride_bytes;
  ptrs_b[idx] =
      desc.base_b + off_b * desc.elem_sz_b + h * desc.b_inner_stride_bytes;
  ptrs_c[idx] = desc.base_c + idx * desc.c_mat_bytes;
}

bool DisablePointerBatchedGemm() {
  static const bool kDisabled = []() {
    const char *env = std::getenv("INFINI_TRAIN_DISABLE_BATCHED_PTR_GEMM");
    return env != nullptr && env[0] == '1';
  }();
  return kDisabled;
}

cublasOperation_t ToCublasOperationLocal(GemmTranspose op) {
  switch (op) {
    case GemmTranspose::kNoTranspose:
      return CUBLAS_OP_N;
    case GemmTranspose::kTranspose:
      return CUBLAS_OP_T;
  }
  LOG(FATAL) << "Matmul: unsupported transpose flag";
  return CUBLAS_OP_N;
}

cudaDataType_t ToCudaDataTypeLocal(DataType dt) {
  switch (dt) {
    case DataType::kFLOAT32:
      return CUDA_R_32F;
    case DataType::kBFLOAT16:
      return CUDA_R_16BF;
    case DataType::kFLOAT16:
      return CUDA_R_16F;
    default:
      LOG(FATAL) << "Matmul: unsupported DataType " << static_cast<int>(dt);
      return CUDA_R_32F;
  }
}
#endif

int64_t OuterBatchElemOffset(const std::vector<int64_t> &dims,
                             const std::vector<int64_t> &strides,
                             int64_t outer_idx) {
  int64_t offset = 0;
  int64_t rem = outer_idx;
  for (int64_t d = static_cast<int64_t>(dims.size()) - 4; d >= 0; --d) {
    if (dims[d] <= 1) {
      continue;
    }
    const int64_t coord = rem % dims[d];
    rem /= dims[d];
    offset += coord * strides[d];
  }
  return offset;
}

// Prepares a row-major tensor X[*, rows, cols] for column-major cuBLAS.
// Supports 2D/3D/4D+ merged batch strides directly, and also supports 4D+
// non-merged outer batch strides (e.g. packed-QKV [B, H, T, D] where H is
// uniform and only B has a larger stride) without copying via Contiguous().
BlasMatrixView PrepareBlasMatrix(const std::shared_ptr<Tensor> &t, int64_t bs,
                                 bool want_transpose_of_X) {
  const auto &dims = t->Dims();
  const auto &strides = t->Strides();
  const size_t rank = dims.size();
  const int64_t rows = dims[rank - 2];
  const int64_t cols = dims[rank - 1];
  const int64_t s_row = strides[rank - 2];
  const int64_t s_col = strides[rank - 1];

  bool can_direct_2d = !DisableZeroCopyMatmul();
  bool is_row_major = false;
  int64_t ld = 1;

  if (can_direct_2d) {
    if (s_col == 1 && (rows <= 1 || s_row >= cols)) {
      // M_col == X^T (cols x rows), leading dim = s_row
      is_row_major = true;
      ld = (rows > 1) ? s_row : std::max<int64_t>(cols, 1);
    } else if (s_row == 1 && (cols <= 1 || s_col >= rows)) {
      // M_col == X (rows x cols), leading dim = s_col
      is_row_major = false;
      ld = (cols > 1) ? s_col : std::max<int64_t>(rows, 1);
    } else {
      can_direct_2d = false;
    }
  }

  bool merged_batch_ok = can_direct_2d;
  bool outer_loop_ok = false;
  int64_t batch_stride = 0;
  int64_t inner_batch_stride =
      (rank >= 3 && dims[rank - 3] > 1) ? strides[rank - 3] : 0;

  if (can_direct_2d && bs > 1) {
    bool found_batch_dim = false;
    int64_t expected_stride = 0;
    for (int64_t d = static_cast<int64_t>(rank) - 3; d >= 0; --d) {
      if (dims[d] == 1) {
        continue;
      }
      if (!found_batch_dim) {
        if (strides[d] < 0) {
          merged_batch_ok = false;
          break;
        }
        batch_stride = strides[d];
        expected_stride = batch_stride * dims[d];
        found_batch_dim = true;
      } else {
        if (strides[d] != expected_stride) {
          merged_batch_ok = false;
          break;
        }
        expected_stride *= dims[d];
      }
    }

    if (!merged_batch_ok && rank >= 4) {
      // Allow arbitrary non-negative outer batch strides [0 .. rank-4] when
      // the innermost batch dimension (rank - 3) has a valid non-negative
      // stride (so each outer step can launch BatchedGemm over inner_bs).
      const int64_t inner_dim = dims[rank - 3];
      if (inner_dim == 1 || strides[rank - 3] >= 0) {
        outer_loop_ok = true;
        for (int64_t d = 0; d <= static_cast<int64_t>(rank) - 4; ++d) {
          if (dims[d] > 1 && strides[d] < 0) {
            outer_loop_ok = false;
            break;
          }
        }
      }
    }
  }

  if (merged_batch_ok || outer_loop_ok) {
    infini_train::utils::StridedFeedback::Instance().RecordHit("Matmul", dims,
                                                               strides);
    const bool need_op_t = (is_row_major != want_transpose_of_X);
    return BlasMatrixView{
        .owner = t,
        .ptr = t->DataPtr(),
        .trans =
            need_op_t ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose,
        .ld = static_cast<int>(ld),
        .batch_stride = merged_batch_ok ? (bs > 1 ? batch_stride : 0) : 0,
        .inner_batch_stride = inner_batch_stride,
        .uses_outer_loop = !merged_batch_ok && outer_loop_ok,
    };
  }

  // Fallback: materialize contiguous row-major copy (M_col == X^T, ld = cols).
  const char *reason =
      (std::getenv("INFINI_TRAIN_DISABLE_ZERO_COPY_MATMUL") != nullptr ||
       infini_train::utils::StridedFeedback::Instance().ShouldForceFallback())
          ? "forced_contiguous_fallback"
          : "non_blas_batch_stride";
  infini_train::utils::StridedFeedback::Instance().RecordFallback(
      "Matmul", reason, dims, strides);
  auto c = EnsureContiguous(t);
  return BlasMatrixView{
      .owner = c,
      .ptr = c->DataPtr(),
      .trans = want_transpose_of_X ? GemmTranspose::kNoTranspose
                                   : GemmTranspose::kTranspose,
      .ld = static_cast<int>(std::max<int64_t>(cols, 1)),
      .batch_stride = bs > 1 ? rows * cols : 0,
      .inner_batch_stride = (rank >= 3 && dims[rank - 3] > 1) ? rows * cols : 0,
      .uses_outer_loop = false,
  };
}

void DispatchBatchedGemm(const Device &device, const BlasMatrixView &view_a,
                         const BlasMatrixView &view_b,
                         const std::shared_ptr<Tensor> &output, int m_gemm,
                         int n_gemm, int k_gemm, int64_t bs,
                         DataType input_dtype, DataType output_dtype) {
  const auto &out_dims = output->Dims();
  const size_t rank = out_dims.size();

  if (!view_a.uses_outer_loop && !view_b.uses_outer_loop) {
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = view_a.trans,
            .trans_b = view_b.trans,
            .m = m_gemm,
            .n = n_gemm,
            .k = k_gemm,
            .A = view_a.ptr,
            .lda = view_a.ld,
            .B = view_b.ptr,
            .ldb = view_b.ld,
            .C = output->DataPtr(),
            .ldc = m_gemm,
            .alpha = 1.0f,
            .beta = 0.0f,
            .batch_count = static_cast<int>(bs),
            .stride_a = view_a.batch_stride,
            .stride_b = view_b.batch_stride,
            .stride_c = bs > 1 ? static_cast<int64_t>(m_gemm) * n_gemm : 0,
            .input_dtype = input_dtype,
            .output_dtype = output_dtype,
        });
    return;
  }

  // Outer-batch zero-copy path for rank >= 4 tensors whose inner batch dim
  // (rank - 3) and 2D matrix dims are BLAS-compatible while outer dims [0..R-4]
  // have non-merged strides (e.g. sliced Q/K/V [B, H, T, D]).
  const int64_t inner_bs = (rank >= 3) ? out_dims[rank - 3] : 1;
  const int64_t outer_bs = bs / std::max<int64_t>(inner_bs, 1);
  const int64_t c_mat_elems = static_cast<int64_t>(m_gemm) * n_gemm;
  const int64_t elem_sz_a =
      static_cast<int64_t>(kDataTypeToSize.at(input_dtype));
  const int64_t elem_sz_b =
      static_cast<int64_t>(kDataTypeToSize.at(input_dtype));
  const int64_t elem_sz_c =
      static_cast<int64_t>(kDataTypeToSize.at(output_dtype));

  const auto *base_a = static_cast<const uint8_t *>(view_a.ptr);
  const auto *base_b = static_cast<const uint8_t *>(view_b.ptr);
  auto *base_c = static_cast<uint8_t *>(output->DataPtr());

  const auto &a_dims = view_a.owner->Dims();
  const auto &a_strides = view_a.owner->Strides();
  const auto &b_dims = view_b.owner->Dims();
  const auto &b_strides = view_b.owner->Strides();

  const int64_t stride_a = inner_bs > 1 ? view_a.inner_batch_stride : 0;
  const int64_t stride_b = inner_bs > 1 ? view_b.inner_batch_stride : 0;
  const int64_t stride_c = inner_bs > 1 ? c_mat_elems : 0;

#if !defined(USE_COREX) && !defined(__ILUVATAR__)
  const int num_outer_dims = static_cast<int>(rank) - 3;
  if (!DisablePointerBatchedGemm() && outer_bs > 1 && bs > 0 && m_gemm > 0 &&
      n_gemm > 0 && num_outer_dims > 0 &&
      num_outer_dims <= kMaxOuterBatchDims &&
      bs <= std::numeric_limits<int>::max()) {
    OuterBatchGemmDesc desc{};
    desc.num_outer_dims = num_outer_dims;
    for (int d = 0; d < num_outer_dims; ++d) {
      desc.outer_dims[d] = a_dims[d];
      desc.a_outer_strides[d] = a_strides[d];
      desc.b_outer_strides[d] = b_strides[d];
    }
    desc.base_a = base_a;
    desc.base_b = base_b;
    desc.base_c = base_c;
    desc.bs = bs;
    desc.inner_bs = std::max<int64_t>(inner_bs, 1);
    desc.a_inner_stride_bytes = stride_a * elem_sz_a;
    desc.b_inner_stride_bytes = stride_b * elem_sz_b;
    desc.c_mat_bytes = c_mat_elems * elem_sz_c;
    desc.elem_sz_a = elem_sz_a;
    desc.elem_sz_b = elem_sz_b;

    auto *guard_impl = core::GetDeviceGuardImpl(device.type());
    const cudaStream_t stream =
        dynamic_cast<core::cuda::CudaStream *>(guard_impl->GetStream(device))
            ->cuda_stream();
    const cublasHandle_t blas_handle =
        dynamic_cast<core::cuda::CudaBlasHandle *>(
            guard_impl->GetBlasHandle(device))
            ->cublas_handle();

    void **d_ptrs = nullptr;
    CUDA_CHECK(cudaMallocAsync(
        &d_ptrs, static_cast<size_t>(3 * bs) * sizeof(void *), stream));
    const void **d_a = const_cast<const void **>(d_ptrs);
    const void **d_b = d_a + bs;
    void **d_c = d_ptrs + 2 * bs;

    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((bs + kThreads - 1) / kThreads);
    FillBatchedGemmPtrsKernel<<<blocks, kThreads, 0, stream>>>(desc, d_a, d_b,
                                                               d_c);
    CUDA_CHECK(cudaGetLastError());

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cudaDataType_t type_a = ToCudaDataTypeLocal(input_dtype);
    const cudaDataType_t type_b = ToCudaDataTypeLocal(input_dtype);
    const cudaDataType_t type_c = ToCudaDataTypeLocal(output_dtype);
    CUBLAS_CHECK(cublasGemmBatchedEx(
        blas_handle, ToCublasOperationLocal(view_a.trans),
        ToCublasOperationLocal(view_b.trans), m_gemm, n_gemm, k_gemm, &alpha,
        d_a, type_a, view_a.ld, d_b, type_b, view_b.ld, &beta, d_c, type_c,
        m_gemm, static_cast<int>(bs), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    CUDA_CHECK(cudaFreeAsync(d_ptrs, stream));
    return;
  }
#endif

  for (int64_t o = 0; o < outer_bs; ++o) {
    const int64_t off_a = OuterBatchElemOffset(a_dims, a_strides, o);
    const int64_t off_b = OuterBatchElemOffset(b_dims, b_strides, o);
    const int64_t off_c = o * inner_bs * c_mat_elems;
    Dispatcher::Instance().Call<void>(
        {device.type(), "Gemm"}, device,
        GemmParams{
            .trans_a = view_a.trans,
            .trans_b = view_b.trans,
            .m = m_gemm,
            .n = n_gemm,
            .k = k_gemm,
            .A = base_a + off_a * elem_sz_a,
            .lda = view_a.ld,
            .B = base_b + off_b * elem_sz_b,
            .ldb = view_b.ld,
            .C = base_c + off_c * elem_sz_c,
            .ldc = m_gemm,
            .alpha = 1.0f,
            .beta = 0.0f,
            .batch_count = static_cast<int>(inner_bs),
            .stride_a = stride_a,
            .stride_b = stride_b,
            .stride_c = stride_c,
            .input_dtype = input_dtype,
            .output_dtype = output_dtype,
        });
  }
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

  // cuBLAS is column-major:
  // output^T[*, n, m] = other^T[*, n, k] * input^T[*, k, m]
  auto view_a = PrepareBlasMatrix(other, bs, /*want_transpose_of_X=*/true);
  auto view_b = PrepareBlasMatrix(input, bs, /*want_transpose_of_X=*/true);

  DispatchBatchedGemm(device, view_a, view_b, output, static_cast<int>(n),
                      static_cast<int>(m), static_cast<int>(k), bs, dtype,
                      dtype);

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

  auto device = grad_output->GetDevice();

  // cuBLAS is column-major:
  // grad_input^T[*, k, m] = other[*, k, n] * grad_output^T[*, n, m]
  auto view_a = PrepareBlasMatrix(other, bs, /*want_transpose_of_X=*/false);
  auto view_b =
      PrepareBlasMatrix(grad_output_promoted, bs, /*want_transpose_of_X=*/true);

  DispatchBatchedGemm(device, view_a, view_b, grad_input, static_cast<int>(k),
                      static_cast<int>(m), static_cast<int>(n), bs,
                      compute_dtype, output_dtype);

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

  auto device = grad_output->GetDevice();

  // cuBLAS is column-major:
  // grad_other^T[*, n, k] = grad_output^T[*, n, m] * input1[*, m, k]
  auto view_a =
      PrepareBlasMatrix(grad_output_promoted, bs, /*want_transpose_of_X=*/true);
  auto view_b = PrepareBlasMatrix(input1, bs, /*want_transpose_of_X=*/false);

  DispatchBatchedGemm(device, view_a, view_b, grad_other, static_cast<int>(n),
                      static_cast<int>(k), static_cast<int>(m), bs,
                      compute_dtype, output_dtype);

  return grad_other;
}

// Fused BHND attention output written directly into contiguous [B, T, H, D].
// Eliminates the trailing Transpose(1, 2)->Contiguous() copy in attention.
std::shared_ptr<Tensor> MatmulForwardBTHD(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &other) {
  const auto &a_dims = input->Dims();
  const auto &b_dims = other->Dims();
  CHECK_EQ(a_dims.size(), 4u);
  CHECK_EQ(b_dims.size(), 4u);
  const int64_t B = a_dims[0];
  const int64_t H = a_dims[1];
  const int64_t T = a_dims[2];
  const int64_t K = a_dims[3];
  const int64_t D = b_dims[3];
  CHECK_EQ(b_dims[0], B);
  CHECK_EQ(b_dims[1], H);
  CHECK_EQ(b_dims[2], K);

  auto dtype = input->Dtype();
  auto device = input->GetDevice();
  auto output =
      std::make_shared<Tensor>(std::vector<int64_t>{B, T, H, D}, dtype, device);
  const int64_t bs = B * H;
  // cuBLAS col-major: out^T[D, T] = other^T[D, K] * input^T[K, T], ldc = H * D
  auto view_a = PrepareBlasMatrix(other, bs, /*want_transpose_of_X=*/true);
  auto view_b = PrepareBlasMatrix(input, bs, /*want_transpose_of_X=*/true);
  const int64_t elem_sz = static_cast<int64_t>(kDataTypeToSize.at(dtype));
  const auto *base_a = static_cast<const uint8_t *>(view_a.ptr);
  const auto *base_b = static_cast<const uint8_t *>(view_b.ptr);
  auto *base_c = static_cast<uint8_t *>(output->DataPtr());
  const auto &va_dims = view_a.owner->Dims();
  const auto &va_str = view_a.owner->Strides();
  const auto &vb_dims = view_b.owner->Dims();
  const auto &vb_str = view_b.owner->Strides();
  const int64_t stride_a =
      view_a.uses_outer_loop ? view_a.inner_batch_stride : view_a.batch_stride;
  const int64_t stride_b =
      view_b.uses_outer_loop ? view_b.inner_batch_stride : view_b.batch_stride;
  for (int64_t b = 0; b < B; ++b) {
    const int64_t off_a = view_a.uses_outer_loop
                              ? OuterBatchElemOffset(va_dims, va_str, b)
                              : b * H * stride_a;
    const int64_t off_b = view_b.uses_outer_loop
                              ? OuterBatchElemOffset(vb_dims, vb_str, b)
                              : b * H * stride_b;
    const int64_t off_c = b * T * H * D;
    Dispatcher::Instance().Call<void>({device.type(), "Gemm"}, device,
                                      GemmParams{
                                          .trans_a = view_a.trans,
                                          .trans_b = view_b.trans,
                                          .m = static_cast<int>(D),
                                          .n = static_cast<int>(T),
                                          .k = static_cast<int>(K),
                                          .A = base_a + off_a * elem_sz,
                                          .lda = view_a.ld,
                                          .B = base_b + off_b * elem_sz,
                                          .ldb = view_b.ld,
                                          .C = base_c + off_c * elem_sz,
                                          .ldc = static_cast<int>(H * D),
                                          .alpha = 1.0f,
                                          .beta = 0.0f,
                                          .batch_count = static_cast<int>(H),
                                          .stride_a = H > 1 ? stride_a : 0,
                                          .stride_b = H > 1 ? stride_b : 0,
                                          .stride_c = H > 1 ? D : 0,
                                          .input_dtype = dtype,
                                          .output_dtype = dtype,
                                      });
  }
  return output;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_MATMUL_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_MATMUL_KERNEL(MatmulForward)
REGISTER_CUDA_MATMUL_KERNEL(MatmulForwardBTHD)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardInput)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardOther)

#undef REGISTER_CUDA_MATMUL_KERNEL
