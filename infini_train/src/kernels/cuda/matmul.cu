#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/stride_utils.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {
namespace {

struct PreparedMatrixOperand {
  std::shared_ptr<Tensor> tensor;
  BlasMatrixLayout layout;
};

PreparedMatrixOperand PrepareMatmulOperand(
    const std::shared_ptr<Tensor> &tensor, const char *op_name) {
  const auto &dims = tensor->Dims();
  const auto &strides = tensor->Strides();
  const size_t ndim = dims.size();
  auto layout = InspectBlasMatrixLayout(dims[ndim - 2], dims[ndim - 1],
                                        strides[ndim - 2], strides[ndim - 1]);
  if (layout.supported) {
    return {tensor, layout};
  }
  auto contig =
      tensor->EnsureContiguous(op_name, FallbackReason::kInnerDimNonContiguous);
  const auto &c_dims = contig->Dims();
  const auto &c_strides = contig->Strides();
  auto c_layout =
      InspectBlasMatrixLayout(c_dims[ndim - 2], c_dims[ndim - 1],
                              c_strides[ndim - 2], c_strides[ndim - 1]);
  return {contig, c_layout};
}

// In column-major BLAS:
// - a row-major tensor X's raw memory represents X^T,
// - a col-major tensor X's raw memory represents X directly.
// Folds trailing batch dims into the row dimension M of a row-major LHS when
// RHS is broadcast (stride 0) along those dims and both LHS and output stack
// those slices contiguously in rows (or with a uniform leading dimension when
// m == 1).
void FoldBroadcastBatchIntoM(std::vector<int64_t> &batch_dims, int64_t &bs,
                             int64_t &m, int64_t inner_k, int64_t out_cols,
                             PreparedMatrixOperand &lhs,
                             const PreparedMatrixOperand &rhs,
                             const std::vector<int64_t> &out_strides) {
  const auto &lhs_strides = lhs.tensor->Strides();
  const auto &rhs_strides = rhs.tensor->Strides();
  while (!batch_dims.empty()) {
    const size_t d = batch_dims.size() - 1;
    const int64_t g = batch_dims[d];
    if (g == 1) {
      batch_dims.pop_back();
      continue;
    }
    if (rhs_strides[d] != 0 || !lhs.layout.is_row_major) {
      break;
    }
    if (out_cols > 0 && out_strides[d] != m * out_cols) {
      break;
    }
    const int64_t s_l = lhs_strides[d];
    const int64_t new_ld = (m == 1) ? s_l : lhs.layout.ld;
    if (m == 1) {
      if (s_l < std::max<int64_t>(inner_k, 1) ||
          s_l > std::numeric_limits<int>::max()) {
        break;
      }
    } else if (s_l != m * lhs.layout.ld) {
      break;
    }
    if (m > std::numeric_limits<int>::max() / g) {
      break;
    }
    lhs.layout.ld = new_ld;
    m *= g;
    bs /= g;
    batch_dims.pop_back();
  }
}

GemmTranspose SelectBlasTranspose(const BlasMatrixLayout &layout,
                                  bool want_transposed_in_col_major) {
  if (want_transposed_in_col_major) {
    return layout.is_row_major ? GemmTranspose::kNoTranspose
                               : GemmTranspose::kTranspose;
  }
  return layout.is_row_major ? GemmTranspose::kTranspose
                             : GemmTranspose::kNoTranspose;
}

void DispatchBatchedGemm(const Device &device,
                         const std::vector<int64_t> &batch_dims, int64_t bs,
                         int m, int n, int k, std::shared_ptr<Tensor> op_a,
                         BlasMatrixLayout layout_a, bool want_a_t,
                         std::shared_ptr<Tensor> op_b,
                         BlasMatrixLayout layout_b, bool want_b_t,
                         const std::shared_ptr<Tensor> &op_c, int ldc,
                         DataType input_dtype, DataType output_dtype,
                         const char *op_name) {
  const size_t batch_ndim = batch_dims.size();

  std::optional<int64_t> stride_a_opt = int64_t{0};
  std::optional<int64_t> stride_b_opt = int64_t{0};
  if (bs > 1) {
    std::vector<int64_t> a_bstrides(op_a->Strides().begin(),
                                    op_a->Strides().begin() + batch_ndim);
    std::vector<int64_t> b_bstrides(op_b->Strides().begin(),
                                    op_b->Strides().begin() + batch_ndim);
    stride_a_opt = InspectUniformBatchStride(batch_dims, a_bstrides);
    stride_b_opt = InspectUniformBatchStride(batch_dims, b_bstrides);

    if (!stride_a_opt.has_value() || !stride_b_opt.has_value()) {
      std::vector<int64_t> c_bstrides(op_c->Strides().begin(),
                                      op_c->Strides().begin() + batch_ndim);
      auto coalesced =
          CoalesceDimensions(batch_dims, {a_bstrides, b_bstrides, c_bstrides});
      if (coalesced.dims.size() <= static_cast<size_t>(kMaxGemmBatchDims)) {
        GemmBatchedParams bp;
        bp.trans_a = SelectBlasTranspose(layout_a, want_a_t);
        bp.trans_b = SelectBlasTranspose(layout_b, want_b_t);
        bp.m = m;
        bp.n = n;
        bp.k = k;
        bp.A = op_a->DataPtr();
        bp.lda = static_cast<int>(layout_a.ld);
        bp.B = op_b->DataPtr();
        bp.ldb = static_cast<int>(layout_b.ld);
        bp.C = op_c->DataPtr();
        bp.ldc = ldc;
        bp.alpha = 1.0f;
        bp.beta = 0.0f;
        bp.batch_count = static_cast<int>(bs);
        bp.batch_ndim = static_cast<int>(coalesced.dims.size());
        for (int i = 0; i < bp.batch_ndim; ++i) {
          bp.batch_dims[i] = coalesced.dims[i];
          bp.batch_strides_a[i] = coalesced.strides_list[0][i];
          bp.batch_strides_b[i] = coalesced.strides_list[1][i];
          bp.batch_strides_c[i] = coalesced.strides_list[2][i];
        }
        bp.input_dtype = input_dtype;
        bp.output_dtype = output_dtype;
        GemmBatchedCuda(device, bp);
        return;
      }

      // Rare fallback for > kMaxGemmBatchDims non-coalesceable batch dims.
      if (!stride_a_opt.has_value()) {
        op_a =
            op_a->EnsureContiguous(op_name, FallbackReason::kUnsupportedRank);
        const auto &dims = op_a->Dims();
        const auto &strides = op_a->Strides();
        layout_a = InspectBlasMatrixLayout(
            dims[dims.size() - 2], dims[dims.size() - 1],
            strides[strides.size() - 2], strides[strides.size() - 1]);
        stride_a_opt = static_cast<int64_t>(m) * k;
      }
      if (!stride_b_opt.has_value()) {
        op_b =
            op_b->EnsureContiguous(op_name, FallbackReason::kUnsupportedRank);
        const auto &dims = op_b->Dims();
        const auto &strides = op_b->Strides();
        layout_b = InspectBlasMatrixLayout(
            dims[dims.size() - 2], dims[dims.size() - 1],
            strides[strides.size() - 2], strides[strides.size() - 1]);
        stride_b_opt = static_cast<int64_t>(k) * n;
      }
    }
  }

  Dispatcher::Instance().Call<void>(
      {device.type(), "Gemm"}, device,
      GemmParams{
          .trans_a = SelectBlasTranspose(layout_a, want_a_t),
          .trans_b = SelectBlasTranspose(layout_b, want_b_t),
          .m = m,
          .n = n,
          .k = k,
          .A = op_a->DataPtr(),
          .lda = static_cast<int>(layout_a.ld),
          .B = op_b->DataPtr(),
          .ldb = static_cast<int>(layout_b.ld),
          .C = op_c->DataPtr(),
          .ldc = ldc,
          .alpha = 1.0f,
          .beta = 0.0f,
          .batch_count = static_cast<int>(bs),
          .stride_a = bs > 1 ? *stride_a_opt : 0,
          .stride_b = bs > 1 ? *stride_b_opt : 0,
          .stride_c = bs > 1 ? static_cast<int64_t>(m) * n : 0,
          .input_dtype = input_dtype,
          .output_dtype = output_dtype,
      });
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

  const size_t ndim = input_dims.size();
  int64_t m = input_dims[ndim - 2];
  const int64_t k = input_dims[ndim - 1];
  CHECK_EQ(k, other_dims[ndim - 2]);
  const int64_t n = other_dims[ndim - 1];

  int64_t bs = std::accumulate(input_dims.rbegin() + 2, input_dims.rend(),
                               int64_t{1}, std::multiplies<int64_t>{});
  std::vector<int64_t> batch_dims(input_dims.begin(),
                                  input_dims.begin() + (ndim - 2));
  for (size_t i = 0; i < batch_dims.size(); ++i) {
    CHECK_EQ(input_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto dtype = input->Dtype();
  std::vector<int64_t> output_dims = input_dims;
  output_dims[ndim - 1] = n;
  auto output =
      std::make_shared<Tensor>(output_dims, dtype, input->GetDevice());

  if (bs == 0 || m == 0 || n == 0) {
    return output;
  }
  if (k == 0) {
    output->Fill(0.0f);
    return output;
  }

  auto prep_in = PrepareMatmulOperand(input, "MatmulForward");
  auto prep_ot = PrepareMatmulOperand(other, "MatmulForward");
  FoldBroadcastBatchIntoM(batch_dims, bs, m, k, n, prep_in, prep_ot,
                          output->Strides());

  // cuBLAS is column-major:
  // output = input * other --> output.T = other.T * input.T
  // C = output.T[*, n, m], A = other.T[*, n, k], B = input.T[*, k, m]
  DispatchBatchedGemm(input->GetDevice(), batch_dims, bs, static_cast<int>(n),
                      static_cast<int>(m), static_cast<int>(k), prep_ot.tensor,
                      prep_ot.layout, /*want_a_t=*/true, prep_in.tensor,
                      prep_in.layout, /*want_b_t=*/true, output,
                      static_cast<int>(n), dtype, dtype, "MatmulForward");

  return output;
}

namespace {
std::shared_ptr<Tensor> MatmulBackwardInputImpl(
    const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims,
    std::optional<DataType> requested_output_dtype) {
  /*
     grad_input[*, m, k] = grad_output[*, m, n] * other[*, k, n]^T
  */
  const auto &other_dims = other->Dims();
  const auto &grad_output_dims = grad_output->Dims();

  CHECK_GE(other_dims.size(), 2);
  CHECK_EQ(other_dims.size(), grad_output_dims.size());

  const size_t ndim = grad_output_dims.size();
  int64_t m = grad_output_dims[ndim - 2];
  const int64_t k = other_dims[ndim - 2];
  const int64_t n = other_dims[ndim - 1];
  CHECK_EQ(n, grad_output_dims[ndim - 1]);

  int64_t bs =
      std::accumulate(grad_output_dims.rbegin() + 2, grad_output_dims.rend(),
                      int64_t{1}, std::multiplies<int64_t>{});
  std::vector<int64_t> batch_dims(grad_output_dims.begin(),
                                  grad_output_dims.begin() + (ndim - 2));
  for (size_t i = 0; i < batch_dims.size(); ++i) {
    CHECK_EQ(grad_output_dims[i], other_dims[i]) << "Batch dims must match";
  }

  auto compute_dtype = other->Dtype();
  auto grad_output_dtype = grad_output->Dtype();
  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  const auto default_output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                        ? DataType::kFLOAT32
                                        : compute_dtype;
  const auto output_dtype =
      requested_output_dtype.value_or(default_output_dtype);
  auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype,
                                             grad_output->GetDevice());

  if (bs == 0 || m == 0 || k == 0) {
    return grad_input;
  }
  if (n == 0) {
    grad_input->Fill(0.0f);
    return grad_input;
  }

  auto prep_ot = PrepareMatmulOperand(other, "MatmulBackwardInput");
  auto prep_go =
      PrepareMatmulOperand(grad_output_promoted, "MatmulBackwardInput");
  FoldBroadcastBatchIntoM(batch_dims, bs, m, n, k, prep_go, prep_ot,
                          grad_input->Strides());

  // grad_input.T[*, k, m] = other[*, k, n] * grad_output.T[*, n, m]
  DispatchBatchedGemm(grad_output->GetDevice(), batch_dims, bs,
                      static_cast<int>(k), static_cast<int>(m),
                      static_cast<int>(n), prep_ot.tensor, prep_ot.layout,
                      /*want_a_t=*/false, prep_go.tensor, prep_go.layout,
                      /*want_b_t=*/true, grad_input, static_cast<int>(k),
                      compute_dtype, output_dtype, "MatmulBackwardInput");

  return grad_input;
}

std::shared_ptr<Tensor> MatmulBackwardOtherImpl(
    const std::shared_ptr<Tensor> &input1,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &target_other_dims, bool allow_reduce,
    std::optional<DataType> requested_output_dtype) {
  /*
     grad_other[*, k, n] = input[*, m, k]^T * grad_output[*, m, n]
     When allow_reduce is true, trailing batch dims with target_other_dims[d]==1
     may be folded into the contraction dimension m when both operands stack
     contiguously as row-major slices.
  */
  const auto &input_dims = input1->Dims();
  const auto &grad_output_dims = grad_output->Dims();
  CHECK_GE(input_dims.size(), 2);
  CHECK_EQ(input_dims.size(), grad_output_dims.size());
  CHECK_EQ(input_dims.size(), target_other_dims.size());

  const size_t ndim = input_dims.size();
  int64_t m = input_dims[ndim - 2];
  const int64_t k = input_dims[ndim - 1];
  const int64_t n = grad_output_dims[ndim - 1];
  CHECK_EQ(m, grad_output_dims[ndim - 2]);
  CHECK_EQ(k, target_other_dims[ndim - 2]);
  CHECK_EQ(n, target_other_dims[ndim - 1]);

  int64_t bs = std::accumulate(input_dims.rbegin() + 2, input_dims.rend(),
                               int64_t{1}, std::multiplies<int64_t>{});
  std::vector<int64_t> batch_dims(input_dims.begin(),
                                  input_dims.begin() + (ndim - 2));
  for (size_t i = 0; i < batch_dims.size(); ++i) {
    CHECK_EQ(input_dims[i], grad_output_dims[i]) << "Batch dims must match";
    if (allow_reduce) {
      CHECK(target_other_dims[i] == input_dims[i] || target_other_dims[i] == 1)
          << "Reduced target batch dim must be 1 or match input";
    } else {
      CHECK_EQ(input_dims[i], target_other_dims[i]) << "Batch dims must match";
    }
  }

  auto compute_dtype = input1->Dtype();
  auto grad_output_dtype = grad_output->Dtype();
  auto grad_output_promoted =
      grad_output_dtype == compute_dtype
          ? grad_output
          : std::make_shared<Tensor>(grad_output->To(compute_dtype));

  const auto default_output_dtype = (compute_dtype == DataType::kBFLOAT16)
                                        ? DataType::kFLOAT32
                                        : compute_dtype;
  const auto output_dtype =
      requested_output_dtype.value_or(default_output_dtype);

  if (bs == 0 || m == 0 || k == 0 || n == 0) {
    auto grad_other = std::make_shared<Tensor>(target_other_dims, output_dtype,
                                               grad_output->GetDevice());
    if (grad_other->NumElements() > 0) {
      grad_other->Fill(0.0f);
    }
    return grad_other;
  }

  auto prep_go =
      PrepareMatmulOperand(grad_output_promoted, "MatmulBackwardOther");
  auto prep_in = PrepareMatmulOperand(input1, "MatmulBackwardOther");

  std::vector<int64_t> actual_out_dims = input_dims;
  actual_out_dims[ndim - 2] = k;
  actual_out_dims[ndim - 1] = n;
  if (allow_reduce) {
    const auto &in_strides = prep_in.tensor->Strides();
    const auto &go_strides = prep_go.tensor->Strides();
    while (!batch_dims.empty()) {
      const size_t d = batch_dims.size() - 1;
      const int64_t g = batch_dims[d];
      if (g == 1) {
        batch_dims.pop_back();
        continue;
      }
      if (target_other_dims[d] != 1 || !prep_in.layout.is_row_major ||
          !prep_go.layout.is_row_major) {
        break;
      }
      const int64_t s_in = in_strides[d];
      const int64_t s_go = go_strides[d];
      int64_t new_ld_in = prep_in.layout.ld;
      int64_t new_ld_go = prep_go.layout.ld;
      if (m == 1) {
        if (s_in < std::max<int64_t>(k, 1) ||
            s_in > std::numeric_limits<int>::max() ||
            s_go < std::max<int64_t>(n, 1) ||
            s_go > std::numeric_limits<int>::max()) {
          break;
        }
        new_ld_in = s_in;
        new_ld_go = s_go;
      } else if (s_in != m * prep_in.layout.ld ||
                 s_go != m * prep_go.layout.ld) {
        break;
      }
      if (m > std::numeric_limits<int>::max() / g) {
        break;
      }
      prep_in.layout.ld = new_ld_in;
      prep_go.layout.ld = new_ld_go;
      m *= g;
      bs /= g;
      actual_out_dims[d] = 1;
      batch_dims.pop_back();
    }
  }

  auto grad_other = std::make_shared<Tensor>(actual_out_dims, output_dtype,
                                             grad_output->GetDevice());

  // grad_other.T[*, n, k] = grad_output.T[*, n, m] * input[*, m, k]
  DispatchBatchedGemm(grad_output->GetDevice(), batch_dims, bs,
                      static_cast<int>(n), static_cast<int>(k),
                      static_cast<int>(m), prep_go.tensor, prep_go.layout,
                      /*want_a_t=*/true, prep_in.tensor, prep_in.layout,
                      /*want_b_t=*/false, grad_other, static_cast<int>(n),
                      compute_dtype, output_dtype, "MatmulBackwardOther");

  return grad_other;
}

}  // namespace

std::shared_ptr<Tensor> MatmulBackwardInput(
    const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  return MatmulBackwardInputImpl(other, grad_output, input_dims, std::nullopt);
}

std::shared_ptr<Tensor> MatmulBackwardInputWithDtype(
    const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims, DataType output_dtype) {
  const auto compute_dtype = other->Dtype();
  CHECK(output_dtype == compute_dtype || output_dtype == DataType::kFLOAT32)
      << "MatmulBackwardInputWithDtype expects output_dtype matching "
         "compute_dtype or FP32";
  return MatmulBackwardInputImpl(other, grad_output, input_dims, output_dtype);
}

std::shared_ptr<Tensor> MatmulBackwardOther(
    const std::shared_ptr<Tensor> &input1,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &other_dims) {
  return MatmulBackwardOtherImpl(input1, grad_output, other_dims,
                                 /*allow_reduce=*/false, std::nullopt);
}

std::shared_ptr<Tensor> MatmulBackwardOtherWithDtype(
    const std::shared_ptr<Tensor> &input1,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &other_dims, DataType output_dtype) {
  const auto compute_dtype = input1->Dtype();
  CHECK(output_dtype == compute_dtype || output_dtype == DataType::kFLOAT32)
      << "MatmulBackwardOtherWithDtype expects output_dtype matching "
         "compute_dtype or FP32";
  return MatmulBackwardOtherImpl(input1, grad_output, other_dims,
                                 /*allow_reduce=*/false, output_dtype);
}

std::shared_ptr<Tensor> MatmulBackwardOtherReduced(
    const std::shared_ptr<Tensor> &input1,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &target_other_dims) {
  return MatmulBackwardOtherImpl(input1, grad_output, target_other_dims,
                                 /*allow_reduce=*/true, std::nullopt);
}

std::shared_ptr<Tensor> MatmulBackwardOtherReducedWithDtype(
    const std::shared_ptr<Tensor> &input1,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &target_other_dims, DataType output_dtype) {
  const auto compute_dtype = input1->Dtype();
  CHECK(output_dtype == compute_dtype || output_dtype == DataType::kFLOAT32)
      << "MatmulBackwardOtherReducedWithDtype expects output_dtype matching "
         "compute_dtype or FP32";
  return MatmulBackwardOtherImpl(input1, grad_output, target_other_dims,
                                 /*allow_reduce=*/true, output_dtype);
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_MATMUL_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_MATMUL_KERNEL(MatmulForward)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardInput)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardInputWithDtype)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardOther)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardOtherWithDtype)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardOtherReduced)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardOtherReducedWithDtype)

#undef REGISTER_CUDA_MATMUL_KERNEL
