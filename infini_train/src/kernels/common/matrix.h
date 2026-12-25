#pragma once

#include <stdint.h>

#include <algorithm>
#include <memory>
#include <vector>

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/matrix_layout.h"

namespace infini_train::kernels::matrix {
using Ptr = std::shared_ptr<Tensor>;
using Shape = std::vector<int64_t>;

// Logical product L @ R. The backend combines each operation's transpose
// with the physical layout of its operand.
struct Product {
  const MatrixInput &left;
  const MatrixInput &right;
  bool transpose_left = false;
  bool transpose_right = false;
  const MatrixInput *bias = nullptr;
  int batches = 1;
  bool allow_gemv = false;
};

inline DataType GradientType(DataType dtype) {
  return dtype == DataType::kBFLOAT16 ? DataType::kFLOAT32 : dtype;
}

inline bool SamePrefix(const Shape &lhs, const Shape &rhs) {
  return lhs.size() == rhs.size() &&
         std::equal(lhs.begin(), lhs.end() - 1, rhs.begin());
}

// Keep the public kernel signatures and argument order. Only the numeric
// product and the reduction differ between the CPU and CUDA registrations.
template <auto Multiply>
Ptr LinearForward(const Ptr &input, const Ptr &weight, bool transpose,
                  const Ptr &bias) {
  MatrixPlan plan(MatrixOp::kLinearForward, input, weight, bias);
  const auto &x = plan.a;
  const auto &w = plan.b;
  const auto out = transpose ? w.rows : w.cols;
  plan.Require(weight->Dims().size() == 2 &&
               x.cols == (transpose ? w.cols : w.rows) &&
               (!bias || plan.bias.cols == out));
  auto dims = input->Dims();
  dims.back() = out;
  auto result =
      std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());
  Multiply(Product{.left = x,
                   .right = w,
                   .transpose_right = transpose,
                   .bias = bias ? &plan.bias : nullptr,
                   .allow_gemv = true},
           *result);
  return plan.Finish(result);
}

template <auto Multiply>
Ptr LinearBackwardInput(const Ptr &weight, const Ptr &grad_output,
                        bool transpose, int64_t in_features,
                        int64_t out_features, const Shape &input_dims) {
  MatrixPlan plan(MatrixOp::kLinearBackwardInput, weight, grad_output);
  const auto &w = plan.a;
  const auto &g = plan.b;
  plan.Require(weight->Dims().size() == 2 &&
               SamePrefix(grad_output->Dims(), input_dims) &&
               input_dims.back() == in_features && g.cols == out_features &&
               (transpose ? w.cols : w.rows) == in_features &&
               (transpose ? w.rows : w.cols) == out_features);
  auto result = std::make_shared<Tensor>(
      input_dims, GradientType(weight->Dtype()), weight->GetDevice());
  Multiply(Product{.left = g,
                   .right = w,
                   .transpose_right = !transpose,
                   .allow_gemv = true},
           *result);
  return plan.Finish(result);
}

template <auto Multiply>
Ptr LinearBackwardWeight(const Ptr &input, const Ptr &grad_output,
                         bool transpose, int64_t in_features,
                         int64_t out_features) {
  MatrixPlan plan(MatrixOp::kLinearBackwardWeight, input, grad_output);
  const auto &x = plan.a;
  const auto &g = plan.b;
  plan.Require(SamePrefix(input->Dims(), grad_output->Dims()) &&
               x.cols == in_features && g.cols == out_features);
  const auto dims = transpose ? Shape{out_features, in_features}
                              : Shape{in_features, out_features};
  auto result = std::make_shared<Tensor>(dims, GradientType(input->Dtype()),
                                         input->GetDevice());
  Multiply(Product{.left = transpose ? g : x,
                   .right = transpose ? x : g,
                   .transpose_left = true},
           *result);
  return plan.Finish(result);
}

template <auto Reduce>
Ptr LinearBackwardBias(const Ptr &grad_output, int64_t out_features) {
  MatrixPlan plan(MatrixOp::kLinearBackwardBias, grad_output);
  plan.Require(plan.a.cols == out_features);
  auto result = std::make_shared<Tensor>(Shape{out_features},
                                         GradientType(grad_output->Dtype()),
                                         grad_output->GetDevice());
  Reduce(plan.a, *result);
  return plan.Finish(result);
}

template <auto Multiply>
Ptr MatmulForward(const Ptr &input, const Ptr &other) {
  MatrixPlan plan(MatrixOp::kMatmulForward, input, other);
  plan.Require(plan.a.cols == plan.b.rows);
  auto dims = input->Dims();
  dims.back() = plan.b.cols;
  auto result =
      std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());
  Multiply(Product{.left = plan.a, .right = plan.b, .batches = plan.batches},
           *result);
  return plan.Finish(result);
}

template <auto Multiply>
Ptr MatmulBackwardInput(const Ptr &other, const Ptr &grad_output,
                        const Shape &input_dims) {
  MatrixPlan plan(MatrixOp::kMatmulBackwardInput, other, grad_output);
  plan.Require(SamePrefix(grad_output->Dims(), input_dims) &&
               input_dims.back() == plan.a.rows && plan.b.cols == plan.a.cols);
  auto result = std::make_shared<Tensor>(
      input_dims, GradientType(other->Dtype()), other->GetDevice());
  Multiply(Product{.left = plan.b,
                   .right = plan.a,
                   .transpose_right = true,
                   .batches = plan.batches},
           *result);
  return plan.Finish(result);
}

template <auto Multiply>
Ptr MatmulBackwardOther(const Ptr &input, const Ptr &grad_output,
                        const Shape &other_dims) {
  MatrixPlan plan(MatrixOp::kMatmulBackwardOther, input, grad_output);
  auto expected = input->Dims();
  expected[expected.size() - 2] = plan.a.cols;
  expected.back() = plan.b.cols;
  plan.Require(expected == other_dims && plan.a.rows == plan.b.rows);
  auto result = std::make_shared<Tensor>(
      other_dims, GradientType(input->Dtype()), input->GetDevice());
  Multiply(Product{.left = plan.a,
                   .right = plan.b,
                   .transpose_left = true,
                   .batches = plan.batches},
           *result);
  return plan.Finish(result);
}
}  // namespace infini_train::kernels::matrix
