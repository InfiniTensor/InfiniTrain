#include "infini_train/src/matrix_layout.h"

#include <stddef.h>

#include <algorithm>
#include <initializer_list>
#include <stdexcept>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout_dispatch.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {
using Ptr = std::shared_ptr<Tensor>;

constexpr const char *kKernels[] = {
    "LinearForward",      "LinearBackwardInput", "LinearBackwardWeight",
    "LinearBackwardBias", "MatmulForward",       "MatmulBackwardInput",
    "MatmulBackwardOther"};

// Tensor construction has checked the full product, including empty axes.
int64_t Prefix(const std::vector<int64_t> &dims, size_t end) {
  int64_t rows = 1;
  for (size_t i = 0; i < end; ++i) rows *= dims[i];
  return rows;
}

void Dense(MatrixInput &m) {
  m.transposed = false;
  m.ld = std::max(1, m.cols);
  m.row_stride = m.ld;
  m.col_stride = 1;
}

// BLAS can address a row-major matrix or the transpose of one. Ignore
// singleton axes, whose strides are unobservable. A Linear prefix can be
// flattened only if all successive logical rows are equally spaced.
const char *Describe(const Tensor &t, bool linear, bool reduction,
                     MatrixInput &m) {
  const auto &dims = t.Dims();
  const auto &strides = t.Strides();
  Dense(m);
  if (t.IsContiguous()) return nullptr;
  if (!linear && dims.size() > 2) return "batch_layout_unsupported";
  int64_t rows = 1;
  for (size_t i = dims.size() - 1; i-- > 0;) {
    if (dims[i] == 1) continue;
    if (rows == 1) {
      m.row_stride = strides[i];
    } else if (strides[i] % rows || strides[i] / rows != m.row_stride) {
      return "nonuniform_row_stride";
    }
    rows *= dims[i];
  }
  if (m.cols > 1) m.col_stride = strides.back();
  if (m.rows == 1) m.row_stride = 1;
  // A reduction addresses the two strides independently of BLAS.
  if (reduction) return nullptr;
  if (m.col_stride == 1 && m.row_stride >= m.cols) {
    if (m.row_stride > INT32_MAX) return "leading_dimension_limit";
    m.ld = static_cast<int>(m.row_stride);
  } else if (m.row_stride == 1 && m.col_stride >= m.rows) {
    if (m.col_stride > INT32_MAX) return "leading_dimension_limit";
    m.transposed = true;
    m.ld = static_cast<int>(m.col_stride);
  } else {
    return "unsupported_matrix_strides";
  }
  return nullptr;
}
}  // namespace

MatrixPlan::MatrixPlan(MatrixOp op, const Ptr &first, const Ptr &second,
                       const Ptr &bias_tensor) {
  const bool linear = op <= MatrixOp::kLinearBackwardBias;
  const bool backward =
      op != MatrixOp::kLinearForward && op != MatrixOp::kMatmulForward;
  const auto &options = CurrentLayoutOptions();
  if (options.shared_views)
    plan_.emplace(linear ? "Linear" : "Matmul", backward);
  const auto reject = [&](const char *reason) {
    if (plan_) plan_->Reject(reason);
    throw std::invalid_argument(reason);
  };
  const auto device = first->GetDevice();
  const auto dtype = first->Dtype();
  auto dimension = [&](int64_t n) {
    if (n > INT32_MAX) reject("matrix_size_limit");
    return static_cast<int>(n);
  };
  const Ptr *inputs[] = {&first, &second, &bias_tensor};
  MatrixInput *layouts[] = {&a, &b, &bias};
  const char *pack[3] = {};
  const size_t count = bias_tensor ? 3 : second ? 2 : 1;
  for (size_t i = 0; i < count; ++i) {
    const auto &t = **inputs[i];
    layouts[i]->dtype = dtype;
    if (t.GetDevice() != device) reject("device_mismatch");
    if (t.Dtype() != DataType::kFLOAT32 &&
        !(device.IsCUDA() && (t.Dtype() == DataType::kBFLOAT16 ||
                              t.Dtype() == DataType::kFLOAT16)))
      reject("unsupported_dtype");
    if (!backward && t.Dtype() != dtype) reject("dtype_mismatch");
    const auto &dims = t.Dims();
    if (i == 2) {
      Require(dims.size() == 1);
      bias.cols = dimension(dims[0]);
      bias.col_stride = t.Strides()[0];
      continue;
    }
    Require(dims.size() >= 2);
    auto &m = *layouts[i];
    m.cols = dimension(dims.back());
    m.rows = dimension(linear ? Prefix(dims, dims.size() - 1)
                              : dims[dims.size() - 2]);
    if (!linear) {
      const auto &other = first->Dims();
      Require(dims.size() == other.size() &&
              std::equal(dims.begin(), dims.end() - 2, other.begin()));
      batches = dimension(Prefix(dims, dims.size() - 2));
    }
    if (t.Dtype() == dtype)
      pack[i] = Describe(t, linear, op == MatrixOp::kLinearBackwardBias, m);
  }

  if (plan_) {
    const auto key = kKernels[static_cast<size_t>(op)];
    const bool cast_seed = second && second->Dtype() != dtype;
    const auto reason = pack[0] ? pack[0] : pack[1];
    const auto select = [&](std::initializer_list<LayoutOperand> args) {
      plan_->PlanLayout(args, key, reason ? nullptr : key, true,
                        cast_seed ? "gradient_cast" : nullptr, reason);
    };
    if (bias_tensor)
      select({{*first, LayoutRole::kRead},
              {*second, LayoutRole::kRead},
              {*bias_tensor, LayoutRole::kRead}});
    else if (second)
      select({{*first, LayoutRole::kRead}, {*second, LayoutRole::kRead}});
    else
      select({{*first, LayoutRole::kRead}});
  }

  // Prepare all copies before borrowing even the first input. Both sides
  // may alias the same storage. A required gradient cast already packs dy.
  for (size_t i = 0; i < count; ++i) {
    const auto &src = *inputs[i];
    if (backward && src->Dtype() != dtype) {
      packed_[i] = std::make_shared<Tensor>(src->To(dtype));
    } else if (plan_ && !src->IsContiguous() &&
               (pack[i] || options.force_legacy)) {
      packed_[i] = plan_->PrepareRead(src, i);
    }
    if (packed_[i]) Dense(*layouts[i]);
  }
  for (size_t i = 0; i < count; ++i) {
    const auto &src = packed_[i] ? packed_[i] : *inputs[i];
    if (plan_) {
      reads_[i].emplace(*src);
      layouts[i]->data = reads_[i]->Data();
    } else {
      layouts[i]->data = static_cast<const Tensor &>(*src).DataPtr();
    }
  }
}

void MatrixPlan::Require(bool valid) {
  if (valid) return;
  if (plan_) plan_->Reject("incompatible_shape");
  throw std::invalid_argument("incompatible matrix shape");
}

Ptr MatrixPlan::Finish(const Ptr &output) {
  if (plan_) plan_->Output(*output);
  return output;
}
}  // namespace infini_train
