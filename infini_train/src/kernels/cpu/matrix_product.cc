#include "infini_train/src/kernels/cpu/matrix_product.h"

#include <algorithm>
#include <cstddef>
#include <memory>

#include "Eigen/Dense"

#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/stride_feedback_internal.h"

namespace infini_train::kernels::cpu::matrix {
namespace {

bool NeedsPacking(const Input &m) {
  return m.innerStride() != 1 && m.outerStride() != 1;
}

// Eigen's product evaluator can eagerly copy a Map with a dynamic inner
// stride, even when the actual stride is one. Express the unit stride in
// the type for both memory orders, keeping padding in the leading dimension.
template <typename F>
void WithOperand(const Input &m, F apply) {
  using Leading = Eigen::OuterStride<>;
  if (m.innerStride() == 1) {
    apply(Eigen::Map<const RowMatrix, 0, Leading>(m.data(), m.rows(), m.cols(),
                                                  Leading(m.outerStride())));
  } else {
    using ColumnMatrix =
        Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
    apply(Eigen::Map<const ColumnMatrix, 0, Leading>(
        m.data(), m.rows(), m.cols(), Leading(m.innerStride())));
  }
}

void Product(Output out, const Input &left, const Input &right, bool add) {
  WithOperand(left, [&](const auto &lhs) {
    WithOperand(right, [&](const auto &rhs) {
      if (add)
        out.noalias() += lhs * rhs;
      else
        out.noalias() = lhs * rhs;
    });
  });
}

void RecordPacking(const char *op, const Operand &operand) {
  detail::RecordKernelStrideFallback(
      op, operand.source, StrideFallbackReason::kMatrixPanelPacking,
      operand.source.SizeInBytes(), operand.index);
}

// Reuse the same workspaces across K panels. Only operands without a
// unit-stride axis need packing. No full copy of the other operand is made.
void PanelProduct(Output out, const Input &left, const Input &right) {
  constexpr Eigen::Index kPanel = 64;
  const auto width = std::min(kPanel, left.cols());
  RowMatrix a(left.rows(), NeedsPacking(left) ? width : 0);
  RowMatrix b(NeedsPacking(right) ? width : 0, right.cols());
  for (Eigen::Index k = 0; k < left.cols(); k += width) {
    const auto n = std::min(width, left.cols() - k);
    Input lhs(left.data() + k * left.innerStride(), left.rows(), n,
              Stride(left.outerStride(), left.innerStride()));
    Input rhs(right.data() + k * right.outerStride(), n, right.cols(),
              Stride(right.outerStride(), right.innerStride()));
    // A short final panel uses the same buffers with a smaller leading
    // dimension.
    if (a.size()) Output(a.data(), a.rows(), n) = lhs;
    if (b.size()) Output(b.data(), n, b.cols()) = rhs;
    Product(out, a.size() ? Input(a.data(), a.rows(), n, Stride(n, 1)) : lhs,
            b.size() ? Input(b.data(), n, b.cols(), Stride(b.cols(), 1)) : rhs,
            k != 0);
  }
}

}  // namespace

Input Transposed(const Input &matrix) {
  return Input(matrix.data(), matrix.cols(), matrix.rows(),
               Stride(matrix.innerStride(), matrix.outerStride()));
}

void Multiply(Output output, const char *op, const Operand &a, const Operand &b,
              std::size_t batch) {
  const auto &left = a.view;
  const auto &right = b.view;
  if (!left.cols()) {
    output.setZero();
    return;
  }
  if (!NeedsPacking(left) && !NeedsPacking(right)) {
    Product(output, left, right, false);
    return;
  }
  // For small matrices, compute directly from strides without a workspace.
  if (std::max({left.rows(), left.cols(), right.cols()}) <= 16) {
    output.noalias() = left.lazyProduct(right);
    return;
  }
  // Across all batches and panels every packed element is gathered once.
  if (batch == 0 && StrideFeedback::Enabled()) {
    if (NeedsPacking(left)) RecordPacking(op, a);
    if (NeedsPacking(right)) RecordPacking(op, b);
  }
  PanelProduct(output, left, right);
}

}  // namespace infini_train::kernels::cpu::matrix
