#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/broadcast_match.h"
#include "tests/common/layout_test_support.h"
#include "tests/common/test_utils.h"
#include "tests/tensor/strided_ops_test_common.h"
#include "tests/tensor/tensor_test_utils.h"

using namespace infini_train;
using namespace infini_train::test;

TEST_P(StridedOpsTest, Bf16SquareRoundsMidpointsToEven) {
  const auto device = GetDevice();
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT({"Cast", "Fill", "PowForward", "PowBackward",
                          "SumForward", "SumBackward"},
                         DataType::kBFLOAT16);
  // These BF16 inputs have exact squares halfway between adjacent BF16
  // values. An approximate log/exp power can land on the wrong side.
  const auto input =
      BinaryOperand({2, 2}, {0.65625f, -1.0625f, 0.1640625f, -0.59375f}, device,
                    DataType::kBFLOAT16)
          ->Transpose(0, 1);
  ASSERT_FALSE(input->IsContiguous());
  for (bool force : {false, true}) {
    StrideFeedback::ForceContiguous(force);
    const auto x = input->Detach()->RequiresGrad();
    const auto y = x->Pow(2.f);
    ExpectExactValues(y, {0.4296875f, 0.02685546875f, 1.125f, 0.3515625f});
    y->Sum(1)->Sum(0)->Backward();
    ExpectExactValues(x->grad(), {1.3125f, 0.328125f, -2.125f, -1.1875f});
  }
}

TEST_P(StridedOpsTest, Bf16ScalarMulKeepsFp32ScaleUntilWriteback) {
  const auto device = GetDevice();
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT({"Cast", "MulScalarForward", "MulScalarBackward"},
                         DataType::kBFLOAT16);
  auto data = BinaryOperand({2, 2}, {-8.375f, -2.171875f, 10.8125f, 1.f},
                            device, DataType::kBFLOAT16)
                  ->Transpose(0, 1);
  const std::vector<float> expected{-1.671875f, 2.15625f, -0.43359375f,
                                    0.2001953125f};
  for (bool force : {false, true}) {
    StrideFeedback::ForceContiguous(force);
    auto x = data->Detach()->RequiresGrad();
    auto y = x->Mul(0.2f);
    ExpectExactValues(y, expected);
    y->Backward(data);
    ExpectExactValues(x->grad(), expected);
  }
}

TEST_P(StridedOpsTest,
       Fp16UnaryForwardAndBackwardSupportContiguousAndStridedViews) {
  const auto device = GetDevice();
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT({"Cast",
                          "NegForward",
                          "NegBackward",
                          "ReciprocalForward",
                          "ReciprocalBackward",
                          "SinForward",
                          "SinBackward",
                          "CosForward",
                          "CosBackward",
                          "TanhForward",
                          "TanhBackward",
                          "PowForward",
                          "PowBackward",
                          "RsqrtForward",
                          "RsqrtBackward",
                          "ExpForward",
                          "ExpBackward",
                          "LogForward",
                          "LogBackward",
                          "SigmoidForward",
                          "SigmoidBackward",
                          "AddScalarForward",
                          "AddScalarBackward",
                          "MulScalarForward",
                          "MulScalarBackward",
                          "EqualsScalarForward",
                          "LtScalarForward",
                          "LeScalarForward",
                          "GtScalarForward",
                          "GeScalarForward"},
                         DataType::kFLOAT16);
  // Exactly representable, positive inputs cover both sides of the comparison
  // threshold and keep reciprocal, fractional power and log in their domains.
  const std::vector<float> values{0.25f, 0.5f, 0.75f,  1.f,    1.25f,  1.5f,
                                  1.75f, 2.f,  0.375f, 1.125f, 0.625f, 1.875f};
  const std::vector<float> grads{1.f, -0.5f,  0.75f, -1.f, 0.25f,  -1.5f,
                                 2.f, -0.75f, 0.5f,  1.5f, -0.25f, 1.25f};
  const auto view = [&](const std::vector<float>& data, DataType dtype) {
    return BinaryOperand({3, 4}, data, device, dtype)->Transpose(0, 1);
  };
  const auto ref_input = view(values, DataType::kFLOAT32)->Contiguous();
  const auto ref_grad = view(grads, DataType::kFLOAT32)->Contiguous();
  const auto input = view(values, DataType::kFLOAT16);
  const auto grad = view(grads, DataType::kFLOAT16);
  for (bool strided : {false, true}) {
    SCOPED_TRACE(strided);
    const auto data = strided ? input : input->Contiguous();
    const auto dy = strided ? grad : grad->Contiguous();
    ASSERT_EQ(data->IsContiguous(), !strided);
    ASSERT_EQ(dy->IsContiguous(), !strided);
    const auto check = [&](const char* name, const auto& op) {
      SCOPED_TRACE(name);
      auto x = data->Detach()->RequiresGrad();
      auto ref_x = ref_input->Detach()->RequiresGrad();
      auto y = op(x);
      auto ref_y = op(ref_x);
      ASSERT_EQ(y->Dtype(), DataType::kFLOAT16);
      CompareWithTolerance(y, ref_y, 1e-3f, 2e-3f, "forward");
      y->Backward(dy);
      ref_y->Backward(ref_grad);
      ASSERT_TRUE(x->grad());
      ASSERT_TRUE(ref_x->grad());
      ASSERT_EQ(x->grad()->Dtype(), DataType::kFLOAT16);
      CompareWithTolerance(x->grad(), ref_x->grad(), 2e-3f, 3e-3f, "backward");
    };
    check("Neg", [](const TensorPtr& x) { return x->Neg(); });
    check("Reciprocal", [](const TensorPtr& x) { return x->Reciprocal(); });
    check("Sin", [](const TensorPtr& x) { return x->Sin(); });
    check("Cos", [](const TensorPtr& x) { return x->Cos(); });
    check("Tanh", [](const TensorPtr& x) { return x->Tanh(); });
    check("Pow(2)", [](const TensorPtr& x) { return x->Pow(2.0f); });
    check("Pow(1.5)", [](const TensorPtr& x) { return x->Pow(1.5f); });
    check("Rsqrt", [](const TensorPtr& x) { return x->Rsqrt(); });
    check("Exp", [](const TensorPtr& x) { return x->Exp(); });
    check("Log", [](const TensorPtr& x) { return x->Log(); });
    check("Sigmoid", nn::function::Sigmoid);
    check("Add", [](const TensorPtr& x) { return x->Add(-0.75f); });
    check("Mul", [](const TensorPtr& x) { return x->Mul(-1.25f); });

    // The final values fit in FP16 even when an intermediate does not.
    const auto filled = [&](float value) {
      auto t =
          view(std::vector<float>(values.size(), value), DataType::kFLOAT16);
      return strided ? t : t->Contiguous();
    };
    const auto check_gradient = [&](float value, float upstream, float expected,
                                    const auto& op) {
      SCOPED_TRACE(value);
      auto x = filled(value)->Detach()->RequiresGrad();
      op(x)->Backward(filled(upstream));
      ASSERT_TRUE(x->grad());
      ASSERT_EQ(x->grad()->Dtype(), DataType::kFLOAT16);
      ExpectExactValues(x->grad(), std::vector<float>(values.size(), expected));
    };
    check_gradient(256.0f, 1.0f, -1.0f / 65536.0f,
                   [](const TensorPtr& x) { return x->Reciprocal(); });
    // -0.5 * 2048 * sqrt(2048) rounds to -46336 in FP16.
    check_gradient(1.0f / 2048.0f, 1.0f, -46336.0f,
                   [](const TensorPtr& x) { return x->Rsqrt(); });
    check_gradient(1.0f / 65536.0f, 1.0f / 65536.0f, 1.0f,
                   [](const TensorPtr& x) { return x->Log(); });
    check_gradient(0.0f, 1.0f, 0.0f,
                   [](const TensorPtr& x) { return x->Pow(0.0f); });
    // Sigmoid(-12) rounds to 103 units of the smallest FP16 subnormal.
    ExpectExactValues(nn::function::Sigmoid(filled(-12.0f)),
                      std::vector<float>(values.size(), 103.0f * 0x1p-24f));
    ExpectExactValues(filled(-65504.0f)->Add(65536.0f),
                      std::vector<float>(values.size(), 32.0f));

    // Comparisons produce exact masks and have no backward operation.
    const auto check_mask = [&](const char* name, const auto& op) {
      auto mask = op(data);
      ASSERT_EQ(mask->Dtype(), DataType::kFLOAT16);
      CompareWithTolerance(mask, op(ref_input), 0.f, 0.f, name);
    };
    check_mask("Equals", [](const TensorPtr& x) { return x->Equals(1.f); });
    check_mask("Lt", [](const TensorPtr& x) { return x->Lt(1.f); });
    check_mask("Le", [](const TensorPtr& x) { return x->Le(1.f); });
    check_mask("Gt", [](const TensorPtr& x) { return x->Gt(1.f); });
    check_mask("Ge", [](const TensorPtr& x) { return x->Ge(1.f); });
  }
}

TEST_P(StridedOpsTest, MaskReadsLeadingTrailingAndExpandedSingletons) {
  REQUIRE_LAYOUT_SUPPORT(
      {"Cast", StridedRead("MaskForward", 0), StridedRead("MaskForward", 1),
       StridedRead("MaskBackward", 0), StridedRead("MaskBackward", 1)});
  REQUIRE_LAYOUT_SUPPORT({"Cast", "MaskForward", "MaskBackward"},
                         DataType::kINT32);
  StrideFeedback::Enable(true);
  const auto device = GetDevice();
  std::vector<float> values(24);
  std::iota(values.begin(), values.end(), 2.f);
  auto x = BinaryOperand({3, 2, 4}, values, device, DataType::kFLOAT32)
               ->Transpose(0, 1);
  auto lead = BinaryOperand({2, 2}, {3, 0, 3, 1}, device, DataType::kFLOAT32)
                  ->Narrow(1, 1, 1);
  auto tail = BinaryOperand({1, 4}, {1, 0, 1, 0}, device, DataType::kINT32);
  const auto& dispatch = Dispatcher::Instance();
  const auto run = [&](const TensorPtr& input, const TensorPtr& mask) {
    return TensorList{
        dispatch.Call<TensorPtr>({device.type(), "MaskForward"}, input, mask,
                                 -9.f),
        dispatch.Call<TensorPtr>({device.type(), "MaskBackward"}, input, mask)};
  };
  for (bool leading : {false, true}) {
    auto singleton = leading ? lead : tail;
    for (bool expanded : {false, true}) {
      auto mask = singleton;
      if (expanded) {
        if (!leading) mask = std::make_shared<Tensor>(tail->To(x->Dtype()));
        mask = mask->Expand(leading ? std::vector<int64_t>{2, 3}
                                    : std::vector<int64_t>{3, 4});
      }
      auto ref = run(x->Contiguous(), mask->Contiguous());
      StrideFeedback::Reset();
      auto results = run(x, mask);
      ExpectDirectStrideEvents();
      std::vector<float> expected, grad;
      for (int n = 0; n < 2; ++n) {
        for (int s = 0; s < 3; ++s) {
          for (int c = 0; c < 4; ++c) {
            const bool masked = leading ? n == 1 : c % 2 == 0;
            const float v = values[(s * 2 + n) * 4 + c];
            expected.push_back(masked ? -9.f : v);
            grad.push_back(masked ? 0.f : v);
          }
        }
      }
      ExpectExactValues(results[0], expected);
      ExpectExactValues(results[1], grad);
      ExpectSameBits(results[0], ref[0]);
      ExpectSameBits(results[1], ref[1]);
    }
  }
  auto empty = std::make_shared<Tensor>(std::vector<int64_t>{2, 0, 4},
                                        DataType::kFLOAT32, device);
  for (bool legacy : {false, true}) {
    StrideFeedback::SetLegacyViews(legacy);
    for (const auto& mask : {lead, tail}) {
      StrideFeedback::Reset();
      for (const auto& t : run(empty, mask))
        EXPECT_EQ(t->Dims(), empty->Dims());
      for (const auto& event : StrideFeedback::Events())
        EXPECT_NE(event.op, "Cast");
    }
  }
}

TEST_P(StridedOpsTest,
       BroadcastMatchClassifiesRowColumnPairAndGeneralFallbacks) {
  using namespace infini_train::kernels;
  using Dims = std::vector<int64_t>;
  const Dims matrix{3, 5}, dense{5, 1}, row{1, 0}, column{0, 1};
  EXPECT_TRUE(BroadcastMatches(Dims{3, 1}, Dims{5}, matrix));
  EXPECT_TRUE(BroadcastMatches({}, matrix, matrix));
  EXPECT_FALSE(BroadcastMatches(matrix, Dims{4}, matrix));
  EXPECT_FALSE(BroadcastMatches(matrix, Dims{5}, Dims{3, 1}));
  EXPECT_FALSE(BroadcastMatches(matrix, Dims{5}, Dims{5}));
  EXPECT_EQ(ClassifyBroadcast(matrix, dense, row), BroadcastKind::kOuter);
  EXPECT_EQ(ClassifyBroadcast(matrix, dense, column), BroadcastKind::kInner);
  EXPECT_EQ(ClassifyBroadcast(matrix, Dims{6, 1}, row),
            BroadcastKind::kGeneral);

  BroadcastKind kind;
  size_t rows, cols;
  const auto check_2d = [&](const Dims& out, size_t small_numel,
                            const Dims& shape, const Dims& full,
                            const Dims& small, BroadcastKind expected) {
    ASSERT_TRUE(MatchBackwardBroadcast2D(out, out[0] * out[1], small_numel,
                                         shape, full, small, kind, rows, cols));
    EXPECT_EQ(kind, expected);
    EXPECT_EQ(rows, static_cast<size_t>(out[0]));
    EXPECT_EQ(cols, static_cast<size_t>(out[1]));
  };
  check_2d(matrix, 3, matrix, dense, row, BroadcastKind::kOuter);
  check_2d(matrix, 5, matrix, dense, column, BroadcastKind::kInner);
  check_2d({1, 5}, 1, {5}, {1}, {0}, BroadcastKind::kOuter);
  check_2d({3, 1}, 1, {3}, {1}, {0}, BroadcastKind::kInner);

  // The table varies along time, pair index and lane. The other operand
  // supplies one value per pair, either flat or with padding between rows.
  const Dims dims{2, 3, 4, 5, 2}, table{0, 10, 0, 2, 1};
  PairBroadcastLayout pairs;
  for (bool broadcast_b : {true, false}) {
    SCOPED_TRACE(broadcast_b);
    const auto match = [&](const Dims& pair) {
      return MatchPairBroadcast(dims, broadcast_b ? table : pair,
                                broadcast_b ? pair : table, broadcast_b, pairs);
    };
    ASSERT_TRUE(match({120, 40, 10, 2, 0}));
    EXPECT_EQ(pairs.affine_step, 2);
    EXPECT_EQ(pairs.b_outer, 2u);
    EXPECT_EQ(pairs.t_mid, 3u);
    EXPECT_EQ(pairs.h_bcast, 4u);
    EXPECT_EQ(pairs.k_pairs, 5u);
    ASSERT_TRUE(match({144, 48, 12, 2, 0}));
    EXPECT_EQ(pairs.affine_step, 0);
    EXPECT_EQ(pairs.pair_b_stride, 144);
    EXPECT_EQ(pairs.pair_t_stride, 48);
    EXPECT_EQ(pairs.pair_h_stride, 12);
    EXPECT_EQ(pairs.pair_k_stride, 2);
    EXPECT_FALSE(match({120, 40, -10, 2, 0}));
    EXPECT_FALSE(match({120, 40, 10, 2, 1}));
  }

  const auto check_general = [&](const Dims& out, size_t count,
                                 size_t small_numel, const Dims& full,
                                 const Dims& small) {
    EXPECT_EQ(ClassifyBroadcast(out, full, small), BroadcastKind::kGeneral);
    EXPECT_FALSE(MatchBackwardBroadcast2D(out, count, small_numel, out, full,
                                          small, kind, rows, cols));
    EXPECT_FALSE(MatchPairBroadcast(out, full, small, true, pairs));
  };
  check_general({2, 3, 4}, 24, 8, {12, 4, 1}, {4, 0, 1});
  check_general({2, 3, 4, 5}, 120, 15, {60, 20, 5, 1}, {0, 5, 0, 1});
}

TEST_P(StridedOpsTest,
       IntermediateAndMultiAxisBroadcastBackwardMatchesReference) {
  const auto device = GetDevice();
  const std::initializer_list<LayoutKernel> kernels = {
      "Cast", "AddForward", "AddBackward", "MulForward", "MulBackward"};
  REQUIRE_LAYOUT_SUPPORT(kernels);
  using Dims = std::vector<int64_t>;
  enum class Op { kAdd, kMul };
  const auto numel = [](const Dims& dims) {
    return std::accumulate(dims.begin(), dims.end(), size_t{1},
                           std::multiplies<size_t>());
  };
  const auto check = [&](Op op, const Dims& a_dims, const Dims& b_dims) {
    SCOPED_TRACE(::testing::PrintToString(a_dims));
    SCOPED_TRACE(::testing::PrintToString(b_dims));
    SCOPED_TRACE(op == Op::kAdd ? "add" : "mul");
    ASSERT_EQ(a_dims.size(), b_dims.size());
    Dims out_dims(a_dims.size());
    for (size_t d = 0; d < out_dims.size(); ++d)
      out_dims[d] = std::max(a_dims[d], b_dims[d]);

    // Small signed integers keep products and partial sums exact in BF16.
    std::vector<float> a(numel(a_dims)), b(numel(b_dims)), g(numel(out_dims));
    for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<float>(i % 7) - 3;
    for (size_t i = 0; i < b.size(); ++i) b[i] = static_cast<float>(i % 11) - 5;
    std::vector<float> output(g.size()), da(a.size()), db(b.size());
    for (size_t i = 0; i < g.size(); ++i) {
      // Fold output coordinates into each dense input index, fixing every
      // broadcast coordinate at zero.
      size_t ai = 0, bi = 0, inner = g.size();
      for (size_t d = 0; d < out_dims.size(); ++d) {
        inner /= out_dims[d];
        const size_t coord = (i / inner) % out_dims[d];
        ai = ai * a_dims[d] + (a_dims[d] == 1 ? 0 : coord);
        bi = bi * b_dims[d] + (b_dims[d] == 1 ? 0 : coord);
      }
      g[i] = static_cast<float>(i % 13) - 6;
      output[i] = op == Op::kAdd ? a[ai] + b[bi] : a[ai] * b[bi];
      da[ai] += op == Op::kAdd ? g[i] : g[i] * b[bi];
      db[bi] += op == Op::kAdd ? g[i] : g[i] * a[ai];
    }

    for (auto dtype :
         {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16}) {
      if (!MissingLayoutSupport(GetDevice(), kernels, dtype).empty()) {
        continue;
      }
      SCOPED_TRACE(static_cast<int>(dtype));
      auto lhs = BinaryOperand(a_dims, a, device, dtype)->RequiresGrad();
      auto rhs = BinaryOperand(b_dims, b, device, dtype)->RequiresGrad();
      auto result = op == Op::kAdd ? lhs->Add(rhs) : lhs->Mul(rhs);
      ASSERT_EQ(result->Dims(), out_dims);
      ASSERT_EQ(result->Dtype(), dtype);
      ExpectExactValues(result, output);
      result->Backward(BinaryOperand(out_dims, g, device, dtype));
      ASSERT_TRUE(lhs->grad());
      ASSERT_TRUE(rhs->grad());
      EXPECT_EQ(lhs->grad()->Dims(), a_dims);
      EXPECT_EQ(rhs->grad()->Dims(), b_dims);
      EXPECT_EQ(lhs->grad()->Dtype(), dtype);
      EXPECT_EQ(rhs->grad()->Dtype(), dtype);
      ExpectExactValues(lhs->grad(), da);
      ExpectExactValues(rhs->grad(), db);
    }
  };
  check(Op::kAdd, {2, 3, 4}, {2, 1, 4});
  check(Op::kMul, {2, 3, 4}, {2, 1, 4});
  check(Op::kMul, {2, 1, 4}, {2, 3, 4});
  check(Op::kMul, {2, 3, 4, 5}, {1, 3, 1, 5});
  check(Op::kMul, {2, 1, 4}, {1, 3, 4});
  check(Op::kAdd, {2, 1, 2, 1, 2, 1, 2, 1, 2}, {1, 2, 1, 2, 1, 2, 1, 2, 2});
}

TEST_P(StridedOpsTest, BroadcastSubAndDivPreserveOperandOrder) {
  const std::initializer_list<LayoutKernel> kernels = {"Cast", "SubForward",
                                                       "DivForward"};
  REQUIRE_LAYOUT_SUPPORT(kernels);
  constexpr int rows = 7;
  for (auto dtype :
       {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16}) {
    if (!MissingLayoutSupport(GetDevice(), kernels, dtype).empty()) {
      continue;
    }
    for (int cols : {32, 35}) {
      std::vector<float> a(rows * cols);
      for (size_t i = 0; i < a.size(); ++i) a[i] = 1 << (i % 4);
      auto matrix = BinaryOperand({rows, cols}, a, GetDevice(), dtype);
      for (const auto& shape : {std::vector<int64_t>{}, {rows, 1}, {cols}}) {
        const size_t count = shape.empty() ? 1 : shape.front();
        std::vector<float> b(count);
        for (size_t i = 0; i < count; ++i) b[i] = 1 << ((i + 1) % 3);
        auto broadcast = BinaryOperand(shape, b, GetDevice(), dtype);
        for (bool reverse : {false, true}) {
          const auto& lhs = reverse ? broadcast : matrix;
          const auto& rhs = reverse ? matrix : broadcast;
          std::vector<float> sub(a.size()), div(a.size());
          for (size_t i = 0; i < a.size(); ++i) {
            const float v =
                b[shape.empty() ? 0
                                : (shape.size() == 2 ? i / cols : i % cols)];
            sub[i] = reverse ? v - a[i] : a[i] - v;
            div[i] = reverse ? v / a[i] : a[i] / v;
          }
          ExpectExactValues(lhs->Sub(rhs), sub);
          ExpectExactValues(lhs->Div(rhs), div);
        }
      }
    }
  }
}

TEST_P(StridedOpsTest, TwoLanePairBroadcastMatchesDenseOperands) {
  const auto device = GetDevice();
  const std::initializer_list<LayoutKernel> kernels = {
      "Cast", StridedRead("MulForward", 0), StridedRead("MulForward", 1),
      StridedRead("SubForward", 0), StridedRead("SubForward", 1)};
  REQUIRE_LAYOUT_SUPPORT(kernels);
  StrideFeedback::Enable(true);

  struct Case {
    int64_t batch, time, heads, pairs, row, offset;
  };
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    if (!MissingLayoutSupport(GetDevice(), kernels, dtype).empty()) {
      continue;
    }
    auto buffer = [&](int64_t size) {
      std::vector<float> values(size);
      for (int64_t i = 0; i < size; ++i)
        values[i] = static_cast<float>((37 * i) % 127 - 63) / 11.f;
      return BinaryOperand({size}, values, device, dtype);
    };
    for (auto [b, t, h, k, row, offset] :
         {Case{2, 3, 4, 32, 0, 0}, Case{1, 3, 2, 4, 1, 0},
          Case{2, 1, 3, 3, 2, 0}, Case{2, 3, 1, 5, 3, 0},
          Case{2, 3, 4, 1, 1, 0}, Case{2, 3, 4, 4, 2, 1},
          Case{2, 3, 4, 4, 3, 2}}) {
      const std::vector<int64_t> shape{b, t, h, k, 2};
      SCOPED_TRACE(k);
      SCOPED_TRACE(offset);
      const auto table_size = 4 * (t + 2) * k * 2;
      auto table = buffer(table_size + offset)
                       ->Narrow(0, offset, table_size)
                       ->View({4, t + 2, k, 2})
                       ->Narrow(0, row, 1)
                       ->Narrow(1, 1, t)
                       ->View({1, t, 1, k, 2});
      ASSERT_EQ(table->StorageOffset() % 2, offset % 2);
      auto dense_table = table->Expand(shape)->Contiguous();
      const auto check = [&](const TensorPtr& pair) {
        SCOPED_TRACE(pair->Strides()[2]);
        SCOPED_TRACE(pair->StorageOffset());
        auto dense_pair = pair->Expand(shape)->Contiguous();
        const auto run = [](const TensorPtr& p, const TensorPtr& v) {
          return TensorList{p * v, v * p, p - v, v - p};
        };
        auto expected = run(dense_pair, dense_table);
        StrideFeedback::Reset();
        auto actual = run(pair, table);
        ExpectDirectStrideEvents();
        for (size_t i = 0; i < actual.size(); ++i)
          ExpectSameBits(actual[i], expected[i]);
      };
      check(buffer(b * t * h * k)->View({b, t, h, k, 1}));
      auto lanes = buffer(b * t * h * k * 2);
      auto padded = buffer(b * t * (h + 1) * k * 2);
      for (const auto& view :
           {lanes->View(shape), lanes->View({b, h, t, k, 2})->Transpose(1, 2),
            padded->View({b, t, h + 1, k, 2})->Narrow(2, 1, h)}) {
        for (int lane : {0, 1}) check(view->Narrow(-1, lane, 1));
      }
    }
  }
}

TEST_P(StridedOpsTest, BinaryBackwardReadsRowStridesAndReducesBroadcastAxes) {
  const std::initializer_list<LayoutKernel> kernels = {"Cast", "MulForward",
                                                       "MulBackward"};
  REQUIRE_LAYOUT_SUPPORT(kernels);
  constexpr int rows = 128, cols = 64;
  for (auto dtype :
       {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16}) {
    if (!MissingLayoutSupport(GetDevice(), kernels, dtype).empty()) {
      continue;
    }
    for (int padding : {0, 4}) {
      const int pitch = cols + padding;
      std::vector<float> a(rows * pitch), g(rows * pitch);
      for (int i = 0; i < rows * pitch; ++i) {
        a[i] = static_cast<float>(1 + i % 3);
        g[i] = i % 5 < 2 ? 1.f : -1.f;
      }
      auto input = BinaryOperand({rows, pitch}, a, GetDevice(), dtype)
                       ->Narrow(1, 0, cols);
      auto upstream = BinaryOperand({rows, pitch}, g, GetDevice(), dtype)
                          ->Narrow(1, 0, cols);
      for (bool per_row : {false, true}) {
        const auto shape = per_row ? std::vector<int64_t>{rows, 1}
                                   : std::vector<int64_t>{cols};
        std::vector<float> b(per_row ? rows : cols);
        for (size_t i = 0; i < b.size(); ++i) b[i] = static_cast<float>(i % 7);
        auto weight = BinaryOperand(shape, b, GetDevice(), dtype);
        auto product = input->RequiresGrad()->Mul(weight->RequiresGrad());
        auto grads = product->grad_fn()->Backward({upstream});
        std::vector<float> da(rows * cols), db(b.size(), 0.f);
        for (int row = 0; row < rows; ++row) {
          for (int col = 0; col < cols; ++col) {
            const auto index = row * pitch + col;
            const auto k = per_row ? row : col;
            da[row * cols + col] = g[index] * b[k];
            db[k] += g[index] * a[index];
          }
        }
        ASSERT_EQ(grads.size(), 2u);
        ExpectExactValues(grads[0], da);
        ExpectExactValues(grads[1], db);
      }
    }
  }
}

TEST_P(StridedOpsTest,
       BroadcastBackwardUsesIndependentBatchAndSequenceStrides) {
  const auto device = GetDevice();
  const std::initializer_list<LayoutKernel> kernels = {"Cast", "MulForward",
                                                       "MulBackward"};
  REQUIRE_LAYOUT_SUPPORT(kernels);
  constexpr int batch = 4, width = 64;
  std::vector<float> b(width);
  for (size_t i = 0; i < b.size(); ++i) b[i] = static_cast<float>(i % 7);
  for (int seq : {4, 32}) {
    SCOPED_TRACE(seq);
    const std::vector<int64_t> shape{batch, seq, width};
    std::vector<float> a(batch * seq * width), g(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
      a[i] = static_cast<float>(i % 3);
      g[i] = static_cast<float>(i % 5) - 2.f;
    }
    std::vector<float> da(a.size()), db(width, 0.f);
    for (int n = 0; n < batch; ++n) {
      for (int t = 0; t < seq; ++t) {
        for (int h = 0; h < width; ++h) {
          const int i = (n * seq + t) * width + h;
          const float dy = g[(t * batch + n) * width + h];
          da[i] = dy * b[h];
          db[h] += dy * a[i];
        }
      }
    }
    for (auto dtype :
         {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16}) {
      if (!MissingLayoutSupport(GetDevice(), kernels, dtype).empty()) {
        continue;
      }
      SCOPED_TRACE(static_cast<int>(dtype));
      auto input = BinaryOperand(shape, a, device, dtype)->RequiresGrad();
      auto upstream =
          BinaryOperand({seq, batch, width}, g, device, dtype)->Transpose(0, 1);
      ASSERT_FALSE(upstream->IsContiguous());
      auto weight = BinaryOperand({width}, b, device, dtype)->RequiresGrad();
      auto product = input->Mul(weight);
      const auto allocations = TensorBuffer::AllocationCount();
      auto grads = product->grad_fn()->Backward({upstream});
      if (device.IsCUDA()) {
        // A single tile needs only the two gradients. At 128 rows the 16
        // tiles share one partial reduction workspace. No view is packed.
        EXPECT_EQ(TensorBuffer::AllocationCount(),
                  allocations + (batch * seq <= 16 ? 2 : 3));
      }
      ExpectExactValues(grads.at(0), da);
      ExpectExactValues(grads.at(1), db);
    }
  }
}

TEST_P(StridedOpsTest, ColumnPartialsPreserveDoublePrecision) {
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT({"AddForward", "AddBackward"}, DataType::kFLOAT64);
  constexpr int64_t rows = 128, cols = 4;
  constexpr double value = 1.0 + 0x1p-30;
  Tensor host({rows, cols}, DataType::kFLOAT64);
  std::fill_n(static_cast<double*>(host.DataPtr()), host.NumElements(), value);
  auto input = std::make_shared<Tensor>(host.To(GetDevice()));
  auto bias = input->Narrow(0, 0, 1)->Detach();
  auto sum = input->RequiresGrad()->Add(bias->RequiresGrad());
  auto grads = sum->grad_fn()->Backward({input});
  auto result = grads.at(1)->To(Device());
  ASSERT_EQ(result.Dtype(), DataType::kFLOAT64);
  for (int64_t i = 0; i < cols; ++i) {
    EXPECT_EQ(static_cast<const double*>(result.DataPtr())[i], rows * value);
  }
}

TEST_P(StridedOpsTest, ColumnBroadcastBackwardMatchesExactGradients) {
  const std::initializer_list<LayoutKernel> kernels = {"Cast", "MulForward",
                                                       "MulBackward"};
  REQUIRE_LAYOUT_SUPPORT(kernels);
  constexpr int batch = 10, seq = 32;
  // 1024 columns span 256 FP32 vectors. BF16 and FP16 need 2048.
  for (int cols : {256, 1024, 2048}) {
    const int rows = cols == 256 ? 256 : batch * seq;
    std::vector<float> a(rows * cols), g(a.size()), b(cols);
    for (size_t i = 0; i < a.size(); ++i) {
      a[i] = static_cast<float>(i % 7) - 3.f;
      g[i] = static_cast<float>(i % 5) - 2.f;
    }
    for (int col = 0; col < cols; ++col) b[col] = 1.f + col % 5;
    for (bool transposed : {false, true}) {
      if (transposed && rows != batch * seq) continue;
      const std::vector<int64_t> storage_shape =
          transposed ? std::vector<int64_t>{batch, seq, cols}
                     : std::vector<int64_t>{rows, cols};
      std::vector<float> da(a.size()), db(cols, 0.f);
      for (int row = 0; row < rows; ++row) {
        const int source = transposed ? (row % batch) * seq + row / batch : row;
        for (int col = 0; col < cols; ++col) {
          const int i = row * cols + col;
          const float dy = g[source * cols + col];
          da[i] = dy * b[col];
          db[col] += dy * a[i];
        }
      }
      for (auto dtype :
           {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16}) {
        if (!MissingLayoutSupport(GetDevice(), kernels, dtype).empty()) {
          continue;
        }
        SCOPED_TRACE(::testing::Message()
                     << "cols=" << cols << " transposed=" << transposed
                     << " dtype=" << static_cast<int>(dtype));
        auto upstream = BinaryOperand(storage_shape, g, GetDevice(), dtype);
        if (transposed) upstream = upstream->Transpose(0, 1);
        auto input = BinaryOperand(upstream->Dims(), a, GetDevice(), dtype);
        auto weight = BinaryOperand({cols}, b, GetDevice(), dtype);
        auto product = input->RequiresGrad()->Mul(weight->RequiresGrad());
        auto grads = product->grad_fn()->Backward({upstream});
        ExpectExactValues(grads.at(0), da);
        ExpectExactValues(grads.at(1), db);
      }
    }
  }
}

TEST_P(StridedOpsTest, BinaryBackwardReadsOneSharedThreeDimensionalLayout) {
  REQUIRE_LAYOUT_SUPPORT({"Cast", "MulForward", "MulBackward"});
  const std::vector<int64_t> dims{2, 5, 3};
  std::vector<float> values(30);
  std::iota(values.begin(), values.end(), -10.f);
  auto view = BinaryOperand(dims, values, GetDevice(), DataType::kFLOAT32)
                  ->Permute({1, 2, 0});
  auto square = view->RequiresGrad()->Mul(view);
  auto grads = square->grad_fn()->Backward({view});
  std::vector<float> expected;
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 2; ++k) {
        const float value = values[(k * 5 + i) * 3 + j];
        expected.push_back(value * value);
      }
    }
  }
  ExpectExactValues(grads.at(0), expected);
  ExpectExactValues(grads.at(1), expected);
}

TEST_P(StridedOpsTest, BinaryBackwardTransposesBothGradientsAcrossTileEdges) {
  const std::initializer_list<LayoutKernel> kernels = {
      "Cast", "SubForward", "SubBackward", "MulForward", "MulBackward"};
  REQUIRE_LAYOUT_SUPPORT(kernels);
  for (auto dtype :
       {DataType::kFLOAT32, DataType::kBFLOAT16, DataType::kFLOAT16}) {
    if (!MissingLayoutSupport(GetDevice(), kernels, dtype).empty()) {
      continue;
    }
    constexpr int rows = 37, cols = 65;
    std::vector<float> a(rows * cols), b(a.size()), g(a.size());
    for (size_t i = 0; i < g.size(); ++i) {
      a[i] = static_cast<float>(i % 3);
      b[i] = static_cast<float>(i % 7);
      g[i] = static_cast<float>(i % 5) - 2.f;
    }
    auto transposed = [&](const auto& data) {
      return BinaryOperand({cols, rows}, data, GetDevice(), dtype)
          ->Transpose(0, 1);
    };
    auto lhs = transposed(a)->RequiresGrad(),
         rhs = transposed(b)->RequiresGrad();
    auto upstream = transposed(g);
    for (bool subtract : {false, true}) {
      auto result = subtract ? lhs->Sub(rhs) : lhs->Mul(rhs);
      auto grads = result->grad_fn()->Backward({upstream});
      std::vector<float> da(g.size()), db(g.size());
      for (int i = 0; i < rows * cols; ++i) {
        const auto source = (i % cols) * rows + i / cols;
        da[i] = subtract ? g[source] : g[source] * b[source];
        db[i] = subtract ? -g[source] : g[source] * a[source];
      }
      ASSERT_EQ(grads.size(), 2u);
      ExpectExactValues(grads[0], da);
      ExpectExactValues(grads[1], db);
    }
  }
}

TEST_P(StridedOpsTest, AccumulateGradSnapshotsOnlyDifferentSharedMappings) {
  const std::initializer_list<LayoutKernel> kernels = {
      "Cast", StridedRead("AccumulateGrad", 0),
      StridedWrite("AccumulateGrad", 2)};
  REQUIRE_LAYOUT_SUPPORT(kernels);
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16,
                     DataType::kFLOAT16, DataType::kFLOAT64}) {
    if (!MissingLayoutSupport(GetDevice(), kernels, dtype).empty()) {
      continue;
    }
    auto param =
        BinaryOperand({3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9}, GetDevice(), dtype);
    const auto& kernel = Dispatcher::Instance().GetKernel(
        {GetDevice().type(), "AccumulateGrad"});
    const auto before = TensorBuffer::AllocationCount();
    kernel.Call<void>(param, 0.5f, param);
    EXPECT_EQ(TensorBuffer::AllocationCount(), before);
    ExpectExactValues(param, {1.5f, 3, 4.5f, 6, 7.5f, 9, 10.5f, 12, 13.5f});
    auto transpose = param->Transpose(0, 1);
    const auto before_alias = TensorBuffer::AllocationCount();
    kernel.Call<void>(transpose, 1.f, param);
    EXPECT_EQ(TensorBuffer::AllocationCount(), before_alias + 1);
    ExpectExactValues(param, {3, 9, 15, 9, 15, 21, 15, 21, 27});
  }
}

TEST_P(StridedOpsTest, SharedViewAccumulatesMixedPrecisionBranches) {
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT(
      {"Cast", "Fill", Writes("AccumulateGrad", 2), "AddForward", "AddBackward",
       "MulForward", "MulBackward"},
      DataType::kBFLOAT16);
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kBFLOAT16, GetDevice());
  x->Fill(1.f);
  x->set_requires_grad(true);
  auto norm_input = x->Unsqueeze(0);
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{3},
                                         DataType::kFLOAT32, GetDevice());
  auto linear_weight = std::make_shared<Tensor>(
      std::vector<int64_t>{2, 3}, DataType::kFLOAT32, GetDevice());
  EXPECT_THROW(std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
                   {norm_input, weight, weight}),
               std::invalid_argument);
  EXPECT_THROW(std::make_shared<autograd::Linear>()->Apply({x, linear_weight}),
               std::invalid_argument);
  auto view = x->Transpose(0, 1);
  auto low = std::make_shared<Tensor>(view->Dims(), x->Dtype(), GetDevice());
  auto fp32 =
      std::make_shared<Tensor>(view->Dims(), DataType::kFLOAT32, GetDevice());
  low->Fill(1.f);
  fp32->Fill(1.f);
  ((view * low) + (view * fp32))->Backward(fp32);
  ASSERT_TRUE(x->grad());
  EXPECT_EQ(x->grad()->Dtype(), x->Dtype());
  ExpectExactValues(x->grad(), std::vector<float>(x->NumElements(), 2.f));
}

TEST_P(StridedOpsTest, DenseBinarySupportsUnalignedViewsAndVectorTails) {
  REQUIRE_LAYOUT_SUPPORT(
      {"Fill", Writes("AccumulateGrad", 2), "MulForward", "MulBackward"});
  constexpr int64_t count = 4096;
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{count + 2},
                                       DataType::kFLOAT32, GetDevice(), true);
  base->Fill(3.f);
  for (const auto& [offset, n] :
       {std::pair{int64_t{1}, count}, std::pair{int64_t{1}, count + 1},
        std::pair{int64_t{0}, count + 1}}) {
    base->ZeroGrad();
    auto view = base->Narrow(0, offset, n);
    auto product = view->Mul(view);
    auto upstream =
        std::make_shared<Tensor>(view->Dims(), view->Dtype(), GetDevice());
    upstream->Fill(2.f);
    product->Backward(upstream);
    const auto out = ToHostFloats(product);
    const auto dx = ToHostFloats(base->grad());
    if (offset > 0) EXPECT_EQ(dx[0], 0.f);
    for (int64_t i = 0; i < n; ++i) {
      EXPECT_EQ(out[i], 9.f);
      EXPECT_EQ(dx[i + offset], 12.f);
    }
    if (n + offset < count + 2) EXPECT_EQ(dx[n + offset], 0.f);
  }
}

TEST_P(StridedOpsTest, CastPreservesRoundedBitsAcrossTailsAndStrides) {
  REQUIRE_LAYOUT_SUPPORT({"Cast"}, DataType::kBFLOAT16);
  REQUIRE_LAYOUT_SUPPORT({"Cast"}, DataType::kFLOAT16);
  constexpr int64_t count = 3 * 2 * 512;
  std::vector<float> values(count);
  for (int64_t i = 0; i < count; ++i)
    values[i] = (static_cast<float>(i % 383) - 191.5f) / 37.f;
  values[0] = -0.f;
  values[1] = 1.f + 1.f / 256.f;   // BF16 halfway case
  values[2] = 1.f + 1.f / 2048.f;  // FP16 halfway case
  auto base =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{count},
                               DataType::kFLOAT32, GetDevice());
  auto views = [](const std::shared_ptr<Tensor>& storage) {
    return std::vector<std::shared_ptr<Tensor>>{
        storage->Narrow(0, 0, 259),
        storage->Narrow(0, 1, 259),
        storage->Narrow(0, 4, 259),
        storage->View({3, 2, 512})->Transpose(0, 1),
        storage->View({3, 2, 8, 64})->Transpose(1, 2),
        storage->View({3, 2, 512})->Slice(2, 0, 512, 3)};
  };
  for (DataType dtype : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    auto reduced = std::make_shared<Tensor>(base->To(dtype));
    const auto wide_views = views(base);
    const auto narrow_views = views(reduced);
    for (size_t v = 0; v < wide_views.size(); ++v) {
      auto low = wide_views[v]->To(dtype).To(Device());
      auto high = narrow_views[v]->To(DataType::kFLOAT32).To(Device());
      core::GetDeviceGuardImpl(GetDevice().type())
          ->SynchronizeDevice(GetDevice());
      const size_t start = wide_views[v]->StorageOffset();
      const auto* bits = static_cast<const uint16_t*>(low.DataPtr());
      const auto* floats = static_cast<const float*>(high.DataPtr());
      for (size_t i = 0; i < low.NumElements(); ++i) {
        const float src = values[start + wide_views[v]->ElementOffset(i)];
        const uint16_t expected =
            dtype == DataType::kBFLOAT16 ? BF16(src).x : FP16(src).x;
        const float rounded = dtype == DataType::kBFLOAT16
                                  ? static_cast<float>(BF16(src))
                                  : static_cast<float>(FP16(src));
        ASSERT_EQ(bits[i], expected) << "view " << v << ", index " << i;
        ASSERT_EQ(std::memcmp(floats + i, &rounded, sizeof(float)), 0)
            << "view " << v << ", index " << i;
      }
    }
  }
}

TEST_P(StridedOpsTest, Bf16ToFp32CoversVec4TailAndOddOffset) {
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT({"Cast"}, DataType::kBFLOAT16);
  const auto device = GetDevice();
  // One full block of 256 packs leaves three elements for the next block.
  constexpr int64_t count = 1027;
  std::vector<float> values(count);
  for (int64_t i = 0; i < count; ++i)
    values[i] = static_cast<float>(i % 251) - 125.f;
  auto input = BinaryOperand({count}, values, device, DataType::kBFLOAT16);
  auto slice = input->Narrow(0, 1, 1025);
  ASSERT_TRUE(input->IsContiguous());
  ASSERT_TRUE(slice->IsContiguous());
  ASSERT_EQ(slice->StorageOffset(), 1u);
  auto wide = std::make_shared<Tensor>(input->To(DataType::kFLOAT32));
  if (device.IsCUDA()) {
    ASSERT_EQ(reinterpret_cast<uintptr_t>(input->DataPtr()) % 8, 0u);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(wide->DataPtr()) % 16, 0u);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(slice->DataPtr()) % 8, 2u);
  }
  ExpectExactValues(wide, values);
  ExpectExactValues(std::make_shared<Tensor>(slice->To(DataType::kFLOAT32)),
                    std::vector<float>(values.begin() + 1, values.end() - 1));
}

TEST_P(StridedOpsTest, ContiguousCastCoversLargeGridsAndLastPartialBlock) {
  REQUIRE_LAYOUT_SUPPORT({"Cast"}, DataType::kBFLOAT16);
  REQUIRE_LAYOUT_SUPPORT({"Cast"}, DataType::kFLOAT16);
  // The last element needs a block beyond the old 65535-block limit.
  constexpr int64_t n = 65535 * 256 + 1;
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{n},
                                        DataType::kFLOAT32, GetDevice());
  input->Fill(1.5f);
  input->Narrow(0, n - 1, 1)->Fill(-2.25f);
  auto narrow = input->To(DataType::kBFLOAT16);
  for (auto dtype : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    auto wide =
        std::make_shared<Tensor>(narrow.To(dtype).To(DataType::kFLOAT32));
    ExpectExactValues(wide->Narrow(0, 0, 1), {1.5f});
    ExpectExactValues(wide->Narrow(0, n - 2, 2), {1.5f, -2.25f});
  }
}

TEST_P(StridedOpsTest, PackedCastSpecialValuesMatchScalarDeviceConversion) {
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT({"Cast"}, DataType::kBFLOAT16);
  REQUIRE_LAYOUT_SUPPORT({"Cast"}, DataType::kFLOAT16);
  auto compare = [&](Tensor& host, DataType dst_dtype) {
    const auto count = static_cast<int64_t>(host.NumElements());
    auto packed = std::make_shared<Tensor>(host.To(GetDevice()));
    auto storage = std::make_shared<Tensor>(std::vector<int64_t>{count + 1},
                                            host.Dtype(), GetDevice());
    auto scalar = storage->Narrow(0, 1, count);
    scalar->CopyFrom(*packed);
    auto fast = packed->To(dst_dtype).To(Device());
    auto reference = scalar->To(dst_dtype).To(Device());
    core::GetDeviceGuardImpl(GetDevice().type())
        ->SynchronizeDevice(GetDevice());
    EXPECT_EQ(
        std::memcmp(fast.DataPtr(), reference.DataPtr(), fast.SizeInBytes()),
        0);
  };
  // Include signed zeros, infinities, subnormals and NaNs with distinct
  // payloads.
  const std::vector<uint32_t> wide_bits{
      0,          0x80000000, 0x7f800000, 0xff800000, 1,
      0x007fffff, 0xff813579, 0x7fc12345, 0xffc12345, 0x7f812345};
  Tensor wide({static_cast<int64_t>(wide_bits.size())}, DataType::kFLOAT32,
              Device());
  std::memcpy(wide.DataPtr(), wide_bits.data(), wide.SizeInBytes());
  for (auto low_dtype : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    compare(wide, low_dtype);
    const std::vector<uint16_t> narrow_bits{
        0,      0x8000, 1,      0x03ff, 0x7c00, 0x7e14, 0x7c12, 0xfc12,
        0xff80, 0x7f80, 0x7fc3, 0xffc2, 0x7f81, 0xff81, 0x7fff, 0xffff};
    Tensor narrow({static_cast<int64_t>(narrow_bits.size())}, low_dtype,
                  Device());
    std::memcpy(narrow.DataPtr(), narrow_bits.data(), narrow.SizeInBytes());
    compare(narrow, DataType::kFLOAT32);
  }
}

TEST_P(StridedOpsTest, FillPreservesSignedZeroAndOddVectorTail) {
  REQUIRE_LAYOUT_SUPPORT({Writes("Fill", 0)});
  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{259},
                                         DataType::kFLOAT32, GetDevice());
  for (const float value : {2.75f, 0.f, -0.f}) {
    tensor->Fill(value);
    const auto values = ToHostFloats(tensor);
    for (size_t i = 0; i < values.size(); ++i) {
      ASSERT_EQ(std::memcmp(&values[i], &value, sizeof(float)), 0) << i;
    }
  }
}

TEST_P(StridedOpsTest, SwiGLUStridesAndMixedGradientMatchScalarDenseKernel) {
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT({"Cast", "SwiGLUForward", "SwiGLUBackward"},
                         DataType::kBFLOAT16);
  auto make = [&](int64_t width, DataType dtype, int layout) {
    const int64_t physical = layout == 2 ? width * 2 : width;
    const std::vector<int64_t> dims{3, 2, physical};
    std::vector<float> values(3 * 2 * physical);
    for (size_t i = 0; i < values.size(); ++i)
      values[i] = (static_cast<float>(i % 53) - 26.f) / 11.f;
    Tensor base(values.data(), dims, DataType::kFLOAT32, GetDevice());
    auto x = std::make_shared<Tensor>(base.To(dtype));
    if (layout == 2) x = x->Slice(2, 0, physical, 2);
    if (layout != 0) x = x->Transpose(0, 1);
    return x;
  };
  auto scalar_dense = [&](const std::shared_ptr<Tensor>& x) {
    const int64_t n = static_cast<int64_t>(x->NumElements());
    auto storage = std::make_shared<Tensor>(std::vector<int64_t>{n + 1},
                                            x->Dtype(), GetDevice());
    auto unaligned = storage->Narrow(0, 1, n)->View(x->Dims());
    unaligned->CopyFrom(*x);
    return unaligned;
  };
  for (auto in_dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    for (auto grad_dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
      for (int layout : {0, 1, 2}) {
        auto input = make(64, in_dtype, layout);
        auto grad = make(32, grad_dtype, layout);
        auto ref_fn = std::make_shared<autograd::SwiGLU>();
        auto ref_out = ref_fn->Apply({scalar_dense(input)})[0]->To(Device());
        auto ref_dx = ref_fn->Backward({scalar_dense(grad)})[0]->To(Device());
        auto fn = std::make_shared<autograd::SwiGLU>();
        const auto allocations = TensorBuffer::AllocationCount();
        auto out = fn->Apply({input})[0];
        auto dx = fn->Backward({grad})[0];
        EXPECT_EQ(TensorBuffer::AllocationCount(), allocations + 2);
        auto actual_out = out->To(Device());
        auto actual_dx = dx->To(Device());
        core::GetDeviceGuardImpl(GetDevice().type())
            ->SynchronizeDevice(GetDevice());
        ASSERT_EQ(actual_out.SizeInBytes(), ref_out.SizeInBytes());
        ASSERT_EQ(actual_dx.SizeInBytes(), ref_dx.SizeInBytes());
        EXPECT_EQ(std::memcmp(actual_out.DataPtr(), ref_out.DataPtr(),
                              ref_out.SizeInBytes()),
                  0);
        EXPECT_EQ(std::memcmp(actual_dx.DataPtr(), ref_dx.DataPtr(),
                              ref_dx.SizeInBytes()),
                  0);
      }
    }
  }
}

TEST_P(StridedOpsTest, SwiGLUBackwardInPlaceRejectsInvalidDestinations) {
  const auto device = GetDevice();
  SKIP_CPU();
  REQUIRE_LAYOUT_SUPPORT({"Cast", Writes("SwiGLUBackwardInPlace", 0)});
  REQUIRE_LAYOUT_SUPPORT({"Cast"}, DataType::kBFLOAT16);
  REQUIRE_LAYOUT_SUPPORT({"Cast"}, DataType::kFLOAT16);
  constexpr auto dtype = DataType::kFLOAT32;
  const auto backward = [&](const TensorPtr& input, const TensorPtr& grad) {
    return Dispatcher::Instance().Call<TensorPtr>(
        {device.type(), "SwiGLUBackwardInPlace"}, input, grad);
  };
  const auto expect_rejected = [&](const TensorPtr& input,
                                   const TensorPtr& grad) {
    const auto version = input->Version();
    const auto values = ToHostFloats(input);
    EXPECT_THROW(backward(input, grad), std::invalid_argument);
    EXPECT_EQ(input->Version(), version);
    ExpectExactValues(input, values);
  };
  auto input = LinearOperand({2, 3, 8}, device, dtype, false);
  auto grad = LinearOperand({2, 3, 4}, device, dtype, false);
  auto strided =
      LinearOperand({3, 2, 8}, device, dtype, false)->Transpose(0, 1);
  ASSERT_FALSE(strided->IsContiguous());
  expect_rejected(strided, grad);
  {
    auto overlap = std::make_shared<Tensor>(*input, 0, grad->Dims());
    expect_rejected(input, overlap);
  }
  auto tracked = LinearOperand(input->Dims(), device, dtype, false);
  expect_rejected(tracked->RequiresGrad(), grad);
  expect_rejected(input->Detach(), grad);
  auto wrong_shape = LinearOperand({3, 2, 4}, device, dtype, false);
  expect_rejected(input, wrong_shape);
  auto wrong_dtype =
      LinearOperand(grad->Dims(), device, DataType::kBFLOAT16, false);
  expect_rejected(input, wrong_dtype);
  auto fp16_input =
      LinearOperand(input->Dims(), device, DataType::kFLOAT16, false);
  auto fp16_grad =
      LinearOperand(grad->Dims(), device, DataType::kFLOAT16, false);
  expect_rejected(fp16_input, fp16_grad);
  EXPECT_EQ(backward(input, grad), input);
}

TEST_P(StridedOpsTest, CpuActivationsAndConcatReadStridedViews) {
  ONLY_CPU();
  auto x = LinearOperand({2, 3, 4}, GetDevice(), DataType::kFLOAT32, true)
               ->Transpose(0, 1);
  auto grad = x->Slice(-1, 0, 4, 2);
  auto empty = x->Narrow(1, 0, 0);
  const auto& dispatch = Dispatcher::Instance();
  auto run = [&](const TensorPtr& a, const TensorPtr& g, const TensorPtr& b) {
    const auto cpu = GetDevice().type();
    return TensorList{
        dispatch.Call<TensorPtr>({cpu, "SigmoidForward"}, a),
        dispatch.Call<TensorPtr>({cpu, "SigmoidBackward"}, a, a),
        dispatch.Call<TensorPtr>({cpu, "SwiGLUForward"}, a),
        dispatch.Call<TensorPtr>({cpu, "SwiGLUBackward"}, a, g),
        dispatch.Call<TensorPtr>({cpu, "ConcatForward"}, TensorList{a, b, a},
                                 int64_t{1})};
  };
  auto refs = run(x->Contiguous(), grad->Contiguous(), empty);
  StrideFeedback::Reset();
  StrideFeedback::Enable(true);
  auto actual = run(x, grad, empty);
  for (const auto& event : StrideFeedback::Events())
    EXPECT_EQ(event.materialized_bytes, 0u) << event.op;
  for (size_t i = 0; i < refs.size(); ++i) ExpectSameBits(actual[i], refs[i]);
  auto results = run(empty, empty->Slice(-1, 0, 4, 2), empty);
  for (const auto& tensor : results) EXPECT_EQ(tensor->NumElements(), 0u);
}
