#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "tests/common/layout_test_support.h"
#include "tests/tensor/strided_ops_test_common.h"

using namespace infini_train;
using namespace infini_train::test;

namespace {
void ExpectLayerNormMatch(const TensorPtr& direct, const TensorPtr& other,
                          const std::string& label, float atol) {
  SCOPED_TRACE(label);
  ASSERT_NE(direct, nullptr);
  ASSERT_NE(other, nullptr);
  ASSERT_EQ(direct->Dims(), other->Dims());
  ASSERT_EQ(direct->Dtype(), other->Dtype());
  auto lhs = HostFloatGradient(direct);
  auto rhs = HostFloatGradient(other);
  const auto* a = static_cast<const float*>(lhs.DataPtr());
  const auto* b = static_cast<const float*>(rhs.DataPtr());
  float max_abs_err = 0.f;
  for (size_t i = 0; i < lhs.NumElements(); ++i) {
    const float err =
        std::fabs(a[lhs.ElementOffset(i)] - b[rhs.ElementOffset(i)]);
    ASSERT_TRUE(std::isfinite(err)) << "index=" << i;
    max_abs_err = std::max(max_abs_err, err);
  }
  ::testing::Test::RecordProperty("max_abs_err_" + label, max_abs_err);
  if (atol == 0.f) {
    ExpectSameBits(direct, other);
  } else {
    EXPECT_LE(max_abs_err, atol);
  }
}

struct LayerNormResult {
  TensorPtr y, dx, dw, db;
};

LayerNormResult RunLayerNorm(const TensorPtr& input, const TensorPtr& weight,
                             const TensorPtr& bias, const TensorPtr& dy,
                             bool force = false) {
  StrideFeedback::ForceContiguous(force);
  auto x = input->Detach()->RequiresGrad();
  auto w = weight->Detach()->RequiresGrad();
  auto b = bias->Detach()->RequiresGrad();
  StrideFeedback::Reset();
  auto y = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply({x, w, b})[0];
  y->Backward(dy);

  const auto events = StrideFeedback::Events();
  const auto check = [&](const char* op, unsigned index, const TensorPtr& arg) {
    SCOPED_TRACE(::testing::Message() << op << " arg=" << index);
    for (const auto& event : events) {
      if (event.op != op || event.arg_index != index) {
        continue;
      }
      EXPECT_EQ(event.strides, arg->Strides());
      const bool pack = force && !arg->IsContiguous();
      EXPECT_EQ(event.reason, pack ? "forced_contiguous" : "direct");
      EXPECT_EQ(event.materialized_bytes, pack ? arg->SizeInBytes() : 0u);
      return;
    }
    ADD_FAILURE() << "Missing LayerNorm stride event";
  };
  for (const char* op : {"LayerNormForward", "LayerNormBackward"}) {
    check(op, 0, input);
    check(op, 1, weight);
    check(op, 2, bias);
  }
  check("LayerNormBackward", 5, dy);
  return {y, x->grad(), w->grad(), b->grad()};
}
}  // namespace

TEST_P(StridedOpsTest,
       LayerNormStridedInputPreservesVarianceWithLargeCommonOffset) {
  REQUIRE_LAYOUT_SUPPORT({"Fill", StridedRead("LayerNormForward", 0),
                          StridedRead("LayerNormBackward", 0)});
  // Interleave padding so the logical row {8191..8194} is a stride-2 view.
  const std::vector<float> data{8191.f, 0.f, 8192.f, 0.f,
                                8193.f, 0.f, 8194.f, 0.f};
  auto host = std::make_shared<Tensor>(
      data.data(), std::vector<int64_t>{1, 1, 8}, DataType::kFLOAT32);
  auto dense = std::make_shared<Tensor>(host->To(GetDevice()));
  auto x = dense->Slice(2, 0, 8, 2);
  ASSERT_FALSE(x->IsContiguous());
  auto w = std::make_shared<Tensor>(std::vector<int64_t>{4}, DataType::kFLOAT32,
                                    GetDevice());
  auto b = std::make_shared<Tensor>(w->Dims(), w->Dtype(), GetDevice());
  w->Fill(1.f);
  b->Fill(0.f);
  const auto forward = [&](const TensorPtr& input) {
    return std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
        {input, w, b})[0];
  };
  auto direct = forward(x);
  auto contiguous = forward(x->Contiguous());
  StrideFeedback::ForceContiguous(true);
  auto forced = forward(x);
  ExpectLayerNormMatch(direct, contiguous, "contiguous_y", 0.f);
  ExpectLayerNormMatch(direct, forced, "forced_y", 0.f);
  auto y = HostFloatGradient(direct);
  const auto* actual = static_cast<const float*>(y.DataPtr());
  const float inverse_std = 1.f / std::sqrt(1.25f + 1e-5f);
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(actual[i], (data[2 * i] - 8192.5f) * inverse_std, 2e-5f);
  }
}

TEST_P(StridedOpsTest,
       LayerNormStridedMatchesContiguousAndForcedMaterialization) {
  const std::initializer_list<LayoutKernel> kernels = {
      "Cast",
      StridedRead("LayerNormForward", 0),
      StridedRead("LayerNormBackward", 0),
      StridedRead("LayerNormForward", 1),
      StridedRead("LayerNormForward", 2),
      StridedRead("LayerNormBackward", 1),
      StridedRead("LayerNormBackward", 2),
      StridedRead("LayerNormBackward", 5)};
  REQUIRE_LAYOUT_SUPPORT(kernels);
  StrideFeedback::Enable(true);
  const auto device = GetDevice();
  const auto check = [&](const std::string& scenario, const TensorPtr& x,
                         const TensorPtr& w, const TensorPtr& b,
                         const TensorPtr& dy_strided) {
    ASSERT_FALSE(x->IsContiguous());
    ASSERT_FALSE(dy_strided->IsContiguous());
    ASSERT_EQ(dy_strided->Dims(), x->Dims());
    auto dy_contig = dy_strided->Contiguous();
    ASSERT_TRUE(dy_contig->IsContiguous());
    const float atol = x->Dtype() == DataType::kFLOAT32 ? 1e-5f : 1e-2f;
    for (const auto& dy : {dy_contig, dy_strided}) {
      const auto label =
          scenario + (dy->IsContiguous() ? "_dy_contig" : "_dy_strided");
      SCOPED_TRACE(label);
      auto direct = RunLayerNorm(x, w, b, dy);
      auto contiguous = RunLayerNorm(x->Contiguous(), w->Contiguous(),
                                     b->Contiguous(), dy->Contiguous());
      auto forced = RunLayerNorm(x, w, b, dy, /*force=*/true);
      StrideFeedback::ForceContiguous(false);

      const auto compare = [&](const LayerNormResult& other,
                               const std::string& path) {
        const auto prefix = label + path;
        ExpectLayerNormMatch(direct.y, other.y, prefix + "_y", atol);
        ExpectLayerNormMatch(direct.dx, other.dx, prefix + "_dx", atol);
        ExpectLayerNormMatch(direct.dw, other.dw, prefix + "_dw", atol);
        ExpectLayerNormMatch(direct.db, other.db, prefix + "_db", atol);
      };
      compare(contiguous, "_contiguous");
      compare(forced, "_forced");
    }
  };

  // The centered variance is 1, but the FP32 one-pass formula gives 0.
  constexpr auto fp32 = DataType::kFLOAT32;
  auto base =
      BinaryOperand({1, 1, 4}, {16383.f, 0.f, 16385.f, 0.f}, device, fp32);
  auto x = base->Slice(2, 0, 4, 2);
  auto w = BinaryOperand({2}, {1.f, 1.f}, device, fp32);
  auto b = BinaryOperand({2}, {0.f, 0.f}, device, fp32);
  auto dy = BinaryOperand({1, 1, 4}, {0.7f, 99.f, -1.3f, -99.f}, device, fp32)
                ->Slice(2, 0, 4, 2);
  check("offset_fp32", x, w, b, dy);

  // With centered inputs {-1, 1} and unit weights, the input derivative
  // is {eps, -eps} * (1 + eps)^(-3/2). Check against that independent result.
  auto actual = RunLayerNorm(x, w, b, dy);
  const float r = 1.f / std::sqrt(1.f + 1e-5f);
  const float dx = 1e-5f * r * r * r;
  ExpectLayerNormMatch(actual.y,
                       BinaryOperand(x->Dims(), {-r, r}, device, fp32),
                       "reference_y", 1e-6f);
  ExpectLayerNormMatch(actual.dx,
                       BinaryOperand(x->Dims(), {dx, -dx}, device, fp32),
                       "reference_dx", 1e-6f);
  ExpectLayerNormMatch(actual.dw,
                       BinaryOperand({2}, {-0.7f * r, -1.3f * r}, device, fp32),
                       "reference_dw", 1e-6f);
  ExpectLayerNormMatch(actual.db,
                       BinaryOperand({2}, {0.7f, -1.3f}, device, fp32),
                       "reference_db", 1e-6f);

  // Convert the backing tensors before taking views so all paths see the
  // same rounded elements. Use different token strides for x and dy.
  std::vector<float> values(160), gradients(160), weights(16), biases(16);
  for (int i = 0; i < 160; ++i) {
    values[i] = (i * 17 % 49 - 24) / 8.f;
    gradients[i] = (i * 13 % 37 - 15) / 10.f;
  }
  for (int i = 0; i < 16; ++i) {
    weights[i] = 0.5f + i / 16.f;
    biases[i] = (i - 7) / 8.f;
  }
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    if (!MissingLayoutSupport(GetDevice(), kernels, dtype).empty()) {
      continue;
    }
    auto x_strided = BinaryOperand({2, 16, 5}, values, device, dtype)
                         ->Transpose(1, 2)
                         ->Slice(2, 0, 16, 2);
    auto dy_strided = BinaryOperand({2, 8, 10}, gradients, device, dtype)
                          ->Transpose(1, 2)
                          ->Slice(1, 0, 10, 2);
    auto w_strided =
        BinaryOperand({16}, weights, device, dtype)->Slice(0, 0, 16, 2);
    auto b_strided =
        BinaryOperand({16}, biases, device, dtype)->Slice(0, 0, 16, 2);
    ASSERT_EQ(x_strided->Dims(), (std::vector<int64_t>{2, 5, 8}));
    ASSERT_FALSE(w_strided->IsContiguous());
    ASSERT_FALSE(b_strided->IsContiguous());
    check("multirow_" + kDataTypeToDesc.at(dtype), x_strided, w_strided,
          b_strided, dy_strided);
  }
}
