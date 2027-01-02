#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/autograd/sparse.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/feedback.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {

std::shared_ptr<Tensor> MakeArange(const std::vector<int64_t> &dims,
                                   const Device &device) {
  std::vector<float> data(std::accumulate(dims.begin(), dims.end(), 1LL,
                                          std::multiplies<int64_t>()));
  std::iota(data.begin(), data.end(), 0.0f);
  return std::make_shared<Tensor>(data.data(), dims, DataType::kFLOAT32,
                                  device);
}

std::vector<float> Flatten(const std::shared_ptr<Tensor> &tensor) {
  auto host = test::ToFlatHostTensor(tensor);
  const auto *ptr = static_cast<const float *>(host->DataPtr());
  return std::vector<float>(ptr, ptr + host->NumElements());
}

// ---------------------------------------------------------------------------
// Feedback：记录算子对输入布局的支持情况，并提供回退计数与原因
// ---------------------------------------------------------------------------
TEST(StrideFeedbackTest, RecordsNativeAndFallbackPerOp) {
  auto &feedback = feedback::StrideFeedback::Instance();
  const bool old_enabled = feedback.enabled();
  feedback.SetEnabled(true);
  feedback.Reset();

  auto tensor = MakeArange({3, 4}, Device());
  // Cast 在 CPU/CUDA 两个后端都会走算子入口的布局协商
  auto contiguous_result =
      std::make_shared<Tensor>(tensor->To(DataType::kBFLOAT16));
  auto transposed = tensor->Transpose(0, 1);
  auto view_result =
      std::make_shared<Tensor>(transposed->To(DataType::kBFLOAT16));
  static_cast<void>(contiguous_result);
  static_cast<void>(view_result);

  const auto snapshot = feedback.Snapshot();
  ASSERT_FALSE(snapshot.empty());
  bool found = false;
  for (const auto &record : snapshot) {
    EXPECT_EQ(record.calls, record.native + record.fallback + record.violation);
    if (record.op == "Cast") {
      found = true;
      EXPECT_GE(record.fallback, 1u) << feedback.Report();
    }
  }
  EXPECT_TRUE(found) << feedback.Report();

  const auto report = feedback.Report();
  EXPECT_NE(report.find("[StrideFeedback]"), std::string::npos);

  feedback.Reset();
  EXPECT_TRUE(feedback.Snapshot().empty());
  feedback.SetEnabled(old_enabled);
}

TEST(StrideFeedbackTest, DecisionsDoNotCountAsCallsOrCopies) {
  auto &stats = feedback::StrideFeedback::Instance();
  const bool enabled = stats.enabled();
  stats.Reset();
  stats.SetEnabled(false);
  stats.RecordDecision("Example", "ignored");
  EXPECT_TRUE(stats.Decisions().empty());
  stats.SetEnabled(true);
  stats.RecordDecision("Example", "keep layout");
  stats.RecordDecision("Example", "keep layout");
  EXPECT_TRUE(stats.Snapshot().empty());
  EXPECT_EQ(stats.Decisions()["Example: keep layout"], 2u);
  EXPECT_NE(
      stats.Report().find("[StrideDecision] Example: keep layout count=2"),
      std::string::npos);
  EXPECT_NE(stats.Report().find("copies=0 copy_bytes=0"), std::string::npos);
  stats.Reset();
  EXPECT_TRUE(stats.Decisions().empty());
  stats.SetEnabled(enabled);
}

// ---------------------------------------------------------------------------
// 核心算子在非连续输入下与连续输入结果一致
// ---------------------------------------------------------------------------
class StrideCoreOpTest : public test::InfiniTrainTest {};

bool NeedsDenseInputs(const Device &device) {
  return device.IsPrivateUse1() &&
         !Dispatcher::Instance().HasKernel({device.type(), "StridedCopy"});
}

bool HasAttentionGemm(const Device &device) {
  const auto &dispatcher = Dispatcher::Instance();
  return dispatcher.HasKernel({device.type(), "AttentionMatmulForward"}) ||
         (NeedsDenseInputs(device) &&
          dispatcher.HasKernel({device.type(), "Gemm"}));
}

void ExpectStridePath(const Device &device,
                      const feedback::OpStrideRecord &record) {
  if (NeedsDenseInputs(device)) {
    EXPECT_GT(record.fallback, 0u) << record.op;
    EXPECT_GE(record.copies, record.fallback) << record.op;
    EXPECT_GT(record.copy_bytes, 0u) << record.op;
    EXPECT_FALSE(record.last_reason.empty()) << record.op;
  } else {
    EXPECT_GT(record.native, 0u) << record.op;
    EXPECT_EQ(record.fallback, 0u) << record.op;
  }
  EXPECT_EQ(record.violation, 0u) << record.op;
}

TEST_P(StrideCoreOpTest, ElementwiseBinaryAcceptsNonContiguousInput) {
  auto device = GetDevice();
  auto base = MakeArange({4, 6}, device);
  auto view = base->Transpose(0, 1);    // [6, 4]，strides=[1, 6]
  auto reference = view->Contiguous();  // 同值、连续
  ASSERT_FALSE(view->IsContiguous());
  ASSERT_TRUE(reference->IsContiguous());

  auto other = MakeArange({6, 4}, device);
  auto from_view = view->Add(other);
  auto from_reference = reference->Add(other);
  EXPECT_EQ(Flatten(from_view), Flatten(from_reference));
}

TEST_P(StrideCoreOpTest, ElementwiseUnaryAcceptsNonContiguousInput) {
  auto device = GetDevice();
  auto base = MakeArange({2, 3, 5}, device);
  auto view = base->Slice(2, 1, 4);  // [2, 3, 3]，strides=[15, 5, 1]
  auto reference = view->Contiguous();
  ASSERT_FALSE(view->IsContiguous());

  EXPECT_EQ(Flatten(view->Mul(2.0f)), Flatten(reference->Mul(2.0f)));
  EXPECT_EQ(Flatten(view->Exp()), Flatten(reference->Exp()));
}

TEST_P(StrideCoreOpTest, MatmulAcceptsNonContiguousInput) {
  auto device = GetDevice();
  auto a_base = MakeArange({3, 2, 4}, device);
  auto a_view = a_base->Transpose(0, 1);  // [2, 3, 4]，strides=[4, 12, 1]
  auto a_reference = a_view->Contiguous();
  ASSERT_FALSE(a_view->IsContiguous());

  auto b = MakeArange({2, 4, 5}, device);
  EXPECT_EQ(Flatten(a_view->Matmul(b)), Flatten(a_reference->Matmul(b)));
}

TEST_P(StrideCoreOpTest, MatmulFallsBackWhenLayoutUnmappable) {
  auto device = GetDevice();
  auto &feedback = feedback::StrideFeedback::Instance();
  const bool old_enabled = feedback.enabled();
  feedback.SetEnabled(true);
  feedback.Reset();

  // 最后两维都按 step=2 切片，strides 均不为 1，cuBLAS 的 ld/OP_T 无法零
  // 拷贝映射，应回退为物化连续副本后再计算。
  auto a_base = MakeArange({2, 8, 8}, device);
  auto a_view = a_base->Slice(1, 0, 8, 2)->Slice(2, 0, 8, 2);  // [2, 4, 4]
  ASSERT_FALSE(a_view->IsContiguous());
  auto b = MakeArange({2, 4, 5}, device);
  auto got = a_view->Matmul(b);
  auto expected = a_view->Contiguous()->Matmul(b);
  const auto got_values = Flatten(got);
  const auto expected_values = Flatten(expected);
  ASSERT_EQ(got_values.size(), expected_values.size());
  for (size_t i = 0; i < got_values.size(); ++i) {
    const float tol = std::max(1e-3f, 1e-4f * std::fabs(expected_values[i]));
    EXPECT_NEAR(got_values[i], expected_values[i], tol) << "i=" << i;
  }

  bool found = false;
  for (const auto &record : feedback.Snapshot()) {
    if (record.op == "MatmulForward") {
      found = true;
      EXPECT_GE(record.fallback, 1u) << feedback.Report();
    }
  }
  EXPECT_TRUE(found) << feedback.Report();

  feedback.Reset();
  feedback.SetEnabled(old_enabled);
}

TEST_P(StrideCoreOpTest, MatmulUsesNativeZeroCopyPath) {
  SKIP_CPU();
  auto device = GetDevice();
  auto &feedback = feedback::StrideFeedback::Instance();
  const bool old_enabled = feedback.enabled();
  feedback.SetEnabled(true);
  feedback.Reset();

  // 转置视图：最后两维有一维 stride==1，应走 ld/OP_T 零拷贝路径。
  auto a_base = MakeArange({2, 128, 512}, device);
  auto a_view = a_base->Transpose(1, 2);  // [2, 512, 128]
  ASSERT_FALSE(a_view->IsContiguous());
  auto b = MakeArange({2, 128, 256}, device);
  auto got = a_view->Matmul(b);
  auto expected = a_view->Contiguous()->Matmul(b);
  const auto got_values = Flatten(got);
  const auto expected_values = Flatten(expected);
  ASSERT_EQ(got_values.size(), expected_values.size());
  for (size_t i = 0; i < got_values.size(); ++i) {
    const float tol = std::max(1e-3f, 1e-4f * std::fabs(expected_values[i]));
    EXPECT_NEAR(got_values[i], expected_values[i], tol) << "i=" << i;
  }

  bool found = false;
  for (const auto &record : feedback.Snapshot()) {
    if (record.op == "MatmulForward") {
      found = true;
      if (HasAttentionGemm(device)) {
        EXPECT_GT(record.native, 0u);
        EXPECT_EQ(record.fallback, 0u);
        EXPECT_EQ(record.copies, 0u);
        EXPECT_EQ(record.violation, 0u);
      } else {
        ExpectStridePath(device, record);
      }
    }
  }
  EXPECT_TRUE(found) << feedback.Report();

  feedback.Reset();
  feedback.SetEnabled(old_enabled);
}

TEST_P(StrideCoreOpTest, LinearAcceptsNonContiguousInput) {
  auto device = GetDevice();
  // [2, 8, 3] -> transpose(1, 2) -> [2, 3, 8]，非连续
  auto input_base = MakeArange({2, 8, 3}, device);
  auto input_view = input_base->Transpose(1, 2);
  auto input_reference = input_view->Contiguous();
  ASSERT_FALSE(input_view->IsContiguous());

  auto weight = MakeArange({5, 8}, device);
  auto bias = MakeArange({5}, device);

  auto out_view = std::make_shared<autograd::Linear>()->Apply(
      {input_view, weight, bias})[0];
  auto out_reference = std::make_shared<autograd::Linear>()->Apply(
      {input_reference, weight, bias})[0];
  auto lhs = Flatten(out_view);
  auto rhs = Flatten(out_reference);
  ASSERT_EQ(lhs.size(), rhs.size());
  for (size_t i = 0; i < lhs.size(); ++i) {
    EXPECT_NEAR(lhs[i], rhs[i], 1e-4f) << "Mismatch at flat index " << i;
  }
}

TEST_P(StrideCoreOpTest, LinearUsesNativeStridedForwardPath) {
  SKIP_CPU();
  auto device = GetDevice();
  auto input_base = MakeArange({2, 8, 3}, device);
  auto input = input_base->Transpose(1, 2);  // [2, 3, 8]
  auto weight_base = MakeArange({8, 5}, device);
  auto weight = weight_base->Transpose(0, 1);  // [5, 8], transpose=true layout
  auto bias = MakeArange({5}, device);
  ASSERT_FALSE(input->IsContiguous());
  ASSERT_FALSE(weight->IsContiguous());

  auto &feedback = feedback::StrideFeedback::Instance();
  const bool old_enabled = feedback.enabled();
  feedback.SetEnabled(true);
  feedback.Reset();
  auto got =
      std::make_shared<autograd::Linear>()->Apply({input, weight, bias})[0];
  auto expected = std::make_shared<autograd::Linear>()->Apply(
      {input->Contiguous(), weight->Contiguous(), bias})[0];

  const auto got_values = Flatten(got);
  const auto expected_values = Flatten(expected);
  ASSERT_EQ(got_values.size(), expected_values.size());
  for (size_t i = 0; i < got_values.size(); ++i) {
    EXPECT_NEAR(got_values[i], expected_values[i], 2e-4f) << "i=" << i;
  }

  bool found = false;
  for (const auto &record : feedback.Snapshot()) {
    if (record.op == "LinearForward") {
      found = true;
      ExpectStridePath(device, record);
    }
  }
  EXPECT_TRUE(found) << feedback.Report();

  feedback.Reset();
  feedback.SetEnabled(old_enabled);
}

TEST_P(StrideCoreOpTest, LinearBackwardUsesNativeStridedPaths) {
  SKIP_CPU();
  auto device = GetDevice();
  auto input_base = MakeArange({2, 8, 3}, device);
  auto input = input_base->Transpose(1, 2);  // [2, 3, 8]
  auto weight_base = MakeArange({8, 5}, device);
  auto weight = weight_base->Transpose(0, 1);  // [5, 8]
  auto grad_base = MakeArange({2, 5, 3}, device);
  auto grad_output = grad_base->Transpose(1, 2);  // [2, 3, 5]
  ASSERT_FALSE(input->IsContiguous());
  ASSERT_FALSE(weight->IsContiguous());
  ASSERT_FALSE(grad_output->IsContiguous());

  auto input_dims = input->Dims();
  auto input_contig = input->Contiguous();
  auto weight_contig = weight->Contiguous();
  auto grad_contig = grad_output->Contiguous();

  auto &feedback = feedback::StrideFeedback::Instance();
  const bool old_enabled = feedback.enabled();
  feedback.SetEnabled(true);
  feedback.Reset();

  auto grad_input = autograd::linear::BackwardInput(
      weight, grad_output, /*transpose=*/true, 8, 5, input_dims);
  auto grad_weight = autograd::linear::BackwardWeight(input, grad_output,
                                                      /*transpose=*/true, 8, 5);
  auto grad_bias = autograd::linear::BackwardBias(grad_output, 5);

  auto ref_grad_input = autograd::linear::BackwardInput(
      weight_contig, grad_contig, /*transpose=*/true, 8, 5, input_dims);
  auto ref_grad_weight = autograd::linear::BackwardWeight(
      input_contig, grad_contig, /*transpose=*/true, 8, 5);
  auto ref_grad_bias = autograd::linear::BackwardBias(grad_contig, 5);

  auto expect_near = [](const std::shared_ptr<Tensor> &got,
                        const std::shared_ptr<Tensor> &expected) {
    const auto got_values = Flatten(got);
    const auto expected_values = Flatten(expected);
    ASSERT_EQ(got_values.size(), expected_values.size());
    for (size_t i = 0; i < got_values.size(); ++i) {
      EXPECT_NEAR(got_values[i], expected_values[i], 2e-4f) << "i=" << i;
    }
  };
  expect_near(grad_input, ref_grad_input);
  expect_near(grad_weight, ref_grad_weight);
  expect_near(grad_bias, ref_grad_bias);

  for (const auto *op :
       {"LinearBackwardInput", "LinearBackwardWeight", "LinearBackwardBias"}) {
    bool found = false;
    for (const auto &record : feedback.Snapshot()) {
      if (record.op == op) {
        found = true;
        ExpectStridePath(device, record);
      }
    }
    EXPECT_TRUE(found) << "missing feedback for " << op << "\n"
                       << feedback.Report();
  }

  feedback.Reset();
  feedback.SetEnabled(old_enabled);
}

TEST_P(StrideCoreOpTest, CastAcceptsNonContiguousInput) {
  auto device = GetDevice();
  auto base = MakeArange({3, 4}, device);
  auto view = base->Transpose(0, 1);
  auto reference = view->Contiguous();
  ASSERT_FALSE(view->IsContiguous());

  auto bf16_view = std::make_shared<Tensor>(view->To(DataType::kBFLOAT16));
  auto cast_view = std::make_shared<Tensor>(bf16_view->To(DataType::kFLOAT32));
  auto bf16_reference =
      std::make_shared<Tensor>(reference->To(DataType::kBFLOAT16));
  auto cast_reference =
      std::make_shared<Tensor>(bf16_reference->To(DataType::kFLOAT32));
  EXPECT_EQ(Flatten(cast_view), Flatten(cast_reference));
}

TEST_P(StrideCoreOpTest, FillCoversLargeContiguousTensors) {
  SKIP_CPU();
  // Seed the tail separately so a partial fill cannot pass on fresh memory.
  // Large embedding gradients span more than one capped CUDA grid.
  constexpr int64_t kElements = 2 * 65535 * 256 + 3;
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{kElements},
                                       DataType::kFLOAT32, GetDevice());
  auto tail = base->Slice(0, kElements - 3, kElements);
  tail->Fill(7.0f);
  base->Fill(0.0f);
  test::ExpectTensorFloatEqual(tail, {0, 0, 0});
  base->Fill(-2.0f);
  test::ExpectTensorFloatEqual(tail, {-2, -2, -2});
}

TEST_P(StrideCoreOpTest, IrregularViewCopiesOnlySelectedElements) {
  auto base = MakeArange({20}, GetDevice());
  auto view = base->AsStrided({2, 3}, {7, 2}, 1);
  auto dense = view->CopiedContiguous();
  EXPECT_NE(dense->DataPtr(), view->DataPtr());
  EXPECT_EQ(Flatten(dense), (std::vector<float>{1, 3, 5, 8, 10, 12}));
  view->CopyFrom(*MakeArange({3, 2}, GetDevice())->Transpose(0, 1));
  EXPECT_EQ(Flatten(base),
            (std::vector<float>{0, 0,  2, 2,  4,  4,  6,  7,  1,  9,
                                3, 11, 5, 13, 14, 15, 16, 17, 18, 19}));
  EXPECT_EQ(Flatten(dense), (std::vector<float>{1, 3, 5, 8, 10, 12}));
}

TEST_P(StrideCoreOpTest, ExpandEmptyLeadingDimensionProducesZeros) {
  auto input = MakeArange({1, 3}, GetDevice())->RequiresGrad();
  auto expanded = input->Expand({0, 2, 3});
  auto empty = std::make_shared<Tensor>(expanded->Dims(), DataType::kFLOAT32,
                                        GetDevice());
  expanded->Backward(empty);
  ASSERT_NE(input->grad(), nullptr);
  EXPECT_EQ(input->grad()->Dims(), input->Dims());
  EXPECT_EQ(Flatten(input->grad()), (std::vector<float>{0, 0, 0}));
}

TEST_P(StrideCoreOpTest, FillWritesThroughStrides) {
  auto device = GetDevice();
  auto base = MakeArange({4, 4}, device);
  auto view = base->Slice(1, 1, 3);  // [4, 2]，strides=[4, 1]
  ASSERT_FALSE(view->IsContiguous());

  view->Fill(7.0f);
  auto host = test::ToFlatHostTensor(base);
  const auto *ptr = static_cast<const float *>(host->DataPtr());
  for (int row = 0; row < 4; ++row) {
    EXPECT_FLOAT_EQ(ptr[row * 4 + 0], static_cast<float>(row * 4 + 0));
    EXPECT_FLOAT_EQ(ptr[row * 4 + 1], 7.0f);
    EXPECT_FLOAT_EQ(ptr[row * 4 + 2], 7.0f);
    EXPECT_FLOAT_EQ(ptr[row * 4 + 3], static_cast<float>(row * 4 + 3));
  }
}

TEST_P(StrideCoreOpTest, TransferBetweenDevicesPreservesViewValues) {
  auto device = GetDevice();
  auto base = MakeArange({4, 4}, device);
  auto view = base->Slice(1, 1, 3);  // [4, 2]，strides=[4, 1]
  ASSERT_FALSE(view->IsContiguous());

  auto host_view = std::make_shared<Tensor>(view->To(Device()));
  EXPECT_EQ(Flatten(host_view), Flatten(view));
}

// ---------------------------------------------------------------------------
// Llama3 注意力路径上的算子：非连续视图输入与连续副本结果必须一致
// ---------------------------------------------------------------------------
TEST_P(StrideCoreOpTest, RepeatInterleaveAcceptsNonContiguousInput) {
  auto device = GetDevice();
  auto base = MakeArange({2, 3, 4}, device);
  auto view = base->Transpose(0, 1);  // [3, 2, 4]，strides 非连续
  ASSERT_FALSE(view->IsContiguous());
  auto reference = view->Contiguous();

  // RepeatKVHeads 的实现即为 View + RepeatInterleave + Contiguous
  auto got = view->RepeatInterleave(2, 0);
  auto expected = reference->RepeatInterleave(2, 0);
  EXPECT_EQ(Flatten(got), Flatten(expected));
}

TEST_P(StrideCoreOpTest, BFloat16MatmulBackwardKeepsOuterBatchesSeparate) {
  SKIP_CPU();
  // [B, T, H, D] -> [B, H, T, D] forces a separate GEMM per outer batch.
  // Inputs are BF16, but both gradients are FP32.
  auto interleaved = [&](int64_t width) {
    return std::make_shared<Tensor>(MakeArange({2, 2, 2, width}, GetDevice())
                                        ->To(DataType::kBFLOAT16))
        ->Transpose(1, 2)
        ->RequiresGrad();
  };
  auto a = interleaved(2);
  auto b = interleaved(3);
  auto matmul = std::make_shared<autograd::Matmul>();
  auto output = matmul->Apply({a, b}).front();
  auto seed =
      std::make_shared<Tensor>(output->Dims(), DataType::kFLOAT32, GetDevice());
  seed->Fill(1.0f);
  auto grads = matmul->Backward({seed});
  ASSERT_EQ(grads.size(), 2u);
  ASSERT_EQ(grads[0]->Dtype(), DataType::kFLOAT32);
  ASSERT_EQ(grads[1]->Dtype(), DataType::kFLOAT32);
  test::ExpectTensorFloatEqual(
      grads[0], {3, 21, 3, 21, 12, 30, 12, 30, 39, 57, 39, 57, 48, 66, 48, 66});
  test::ExpectTensorFloatEqual(
      grads[1], {4,  4,  4,  6,  6,  6,  8,  8,  8,  10, 10, 10,
                 20, 20, 20, 22, 22, 22, 24, 24, 24, 26, 26, 26});
}

TEST_P(StrideCoreOpTest, BFloat16MatmulBackwardAcceptsStridedSeed) {
  SKIP_CPU();
  auto make = [&](const std::vector<int64_t> &dims) {
    return std::make_shared<Tensor>(MakeArange(dims, GetDevice())
                                        ->Mul(0.001f)
                                        ->Add(-0.5f)
                                        ->To(DataType::kBFLOAT16));
  };
  auto a = make({2, 8, 3, 16})->Transpose(1, 2)->RequiresGrad();
  auto b = make({2, 16, 3, 6})->Transpose(1, 2)->RequiresGrad();
  auto seed = make({2, 8, 3, 8})->Narrow(3, 1, 6)->Transpose(1, 2);
  ASSERT_FALSE(seed->IsContiguous());
  auto packed_a = a->Contiguous();
  auto packed_b = b->Contiguous();
  for (auto dtype : {DataType::kBFLOAT16, DataType::kFLOAT32}) {
    auto upstream = std::make_shared<Tensor>(seed->To(dtype));
    auto op = std::make_shared<autograd::Matmul>();
    auto output = op->Apply({a, b}).front();
    EXPECT_EQ(output->Dims(), (std::vector<int64_t>{2, 3, 8, 6}));
    auto grads = op->Backward({upstream});
    auto packed_seed = upstream->Contiguous();
    auto expected_a = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {GetDevice().type(), "MatmulBackwardInput"}, packed_b, packed_seed,
        a->Dims());
    auto expected_b = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {GetDevice().type(), "MatmulBackwardOther"}, packed_a, packed_seed,
        b->Dims());
    const std::vector<std::shared_ptr<Tensor>> expected{expected_a, expected_b};
    ASSERT_EQ(grads.size(), expected.size());
    for (size_t i = 0; i < grads.size(); ++i) {
      EXPECT_EQ(grads[i]->Dtype(), DataType::kFLOAT32);
      const auto values = Flatten(grads[i]);
      const auto reference = Flatten(expected[i]);
      ASSERT_EQ(values.size(), reference.size());
      for (size_t j = 0; j < values.size(); ++j) {
        if (NeedsDenseInputs(GetDevice())) {
          EXPECT_EQ(values[j], reference[j]) << i << "," << j;
        } else {
          EXPECT_NEAR(values[j], reference[j], 1e-5f) << i << "," << j;
        }
      }
    }
  }
}

TEST_P(StrideCoreOpTest, MatmulBatchesSamplesAcrossInterleavedHeads) {
  SKIP_CPU();
  // Five samples, two heads: cuBLAS iterates over samples within each call.
  // Use distinct Q/K offsets, a non-square operand and a different seed for
  // every output so swapping the batch axes cannot pass accidentally.
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    auto packed = MakeArange({5, 3, 12}, GetDevice());
    if (dtype == DataType::kBFLOAT16) {
      packed = std::make_shared<Tensor>(packed->To(dtype));
    }
    auto head = [&](int64_t offset) {
      return packed->Slice(2, offset, offset + 4)
          ->View({5, 3, 2, 2})
          ->Transpose(1, 2);
    };
    auto q = head(4)->RequiresGrad();
    auto kt = head(8)->Transpose(2, 3)->RequiresGrad();
    auto op = std::make_shared<autograd::Matmul>();
    auto ref = std::make_shared<autograd::Matmul>();
    auto y = op->Apply({q, kt}).front();
    auto expected = ref->Apply({q->Contiguous()->RequiresGrad(),
                                kt->Contiguous()->RequiresGrad()})
                        .front();
    auto to_float = [](const std::shared_ptr<Tensor> &t) {
      return t->Dtype() == DataType::kFLOAT32
                 ? t
                 : std::make_shared<Tensor>(t->To(DataType::kFLOAT32));
    };
    EXPECT_EQ(Flatten(to_float(y)), Flatten(to_float(expected)));
    auto seed = MakeArange({5, 2, 3, 3}, GetDevice());
    auto grads = op->Backward({seed});
    auto reference = ref->Backward({seed});
    ASSERT_EQ(grads.size(), 2u);
    ASSERT_EQ(reference.size(), 2u);
    for (size_t i = 0; i < grads.size(); ++i) {
      ASSERT_EQ(grads[i]->Dtype(), DataType::kFLOAT32);
      EXPECT_EQ(Flatten(grads[i]), Flatten(reference[i]));
    }
  }
}

TEST_P(StrideCoreOpTest, AttentionMatmulWritesProjectionOrder) {
  SKIP_CPU();
  // Check both batch loop orders, unequal matrix dimensions, and a value
  // slice whose storage includes other heads and a nonzero offset.
  for (int64_t batch : {1, 2, 5}) {
    constexpr int64_t heads = 3;
    for (const auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
      auto make = [&](const std::vector<int64_t> &dims) {
        return std::make_shared<Tensor>(
            MakeArange(dims, GetDevice())->To(dtype));
      };
      auto a = make({batch, heads, 3, 4})->RequiresGrad();
      auto v = make({batch, 4, heads + 1, 2})
                   ->Narrow(2, 1, heads)
                   ->Transpose(1, 2)
                   ->RequiresGrad();
      auto op = std::make_shared<autograd::Matmul>(
          autograd::Matmul::OutputLayout::kInterleavedHeads);
      auto ref = std::make_shared<autograd::Matmul>();
      auto y = op->Apply({a, v})[0];
      auto expected = ref->Apply({a, v->Contiguous()->RequiresGrad()})[0];
      ASSERT_EQ(y->Dims(), expected->Dims());
      const bool interleaved =
          HasAttentionGemm(GetDevice()) &&
          !(NeedsDenseInputs(GetDevice()) && dtype == DataType::kBFLOAT16);
      auto projected = y->Transpose(1, 2);
      auto flat = interleaved ? projected->View({batch, 3, heads * 2})
                              : projected->Reshape({batch, 3, heads * 2});
      EXPECT_TRUE(flat->IsContiguous());
      EXPECT_EQ(flat->DataPtr() == y->DataPtr(), interleaved);
      EXPECT_EQ(Flatten(std::make_shared<Tensor>(flat->To(DataType::kFLOAT32))),
                Flatten(std::make_shared<Tensor>(
                    expected->Transpose(1, 2)->Contiguous()->To(
                        DataType::kFLOAT32))));
      EXPECT_EQ(
          Flatten(std::make_shared<Tensor>(y->To(DataType::kFLOAT32))),
          Flatten(std::make_shared<Tensor>(expected->To(DataType::kFLOAT32))));
      auto seed =
          MakeArange({batch, 3, heads, 2}, GetDevice())->Transpose(1, 2);
      auto grads = op->Backward({seed});
      auto reference = ref->Backward({seed->Contiguous()});
      for (size_t i = 0; i < 2; ++i) {
        ASSERT_NE(grads[i], nullptr);
        EXPECT_EQ(Flatten(grads[i]), Flatten(reference[i]));
      }
    }
  }
}

TEST_P(StrideCoreOpTest, AttentionMatmulPreservesFlatBatch) {
  auto &stats = feedback::StrideFeedback::Instance();
  const bool enabled = stats.enabled();
  stats.SetEnabled(true);
  stats.Reset();
  auto a = MakeArange({2, 3, 3, 4}, GetDevice());
  auto v = MakeArange({2, 3, 4, 2}, GetDevice());
  auto y = std::make_shared<autograd::Matmul>(
               autograd::Matmul::OutputLayout::kInterleavedHeads)
               ->Apply({a, v})[0];
  const auto reason = !HasAttentionGemm(GetDevice())
                          ? "AttentionMatmulForward: backend kernel unavailable"
                          : "AttentionMatmulForward: preserve flat batch";
  EXPECT_EQ(stats.Decisions()[reason], 1u) << stats.Report();
  stats.Reset();
  stats.SetEnabled(enabled);
  EXPECT_TRUE(y->IsContiguous());
  auto projection = y->Transpose(1, 2)->Reshape({2, 3, 6});
  auto expected = a->Matmul(v)->Transpose(1, 2)->Contiguous();
  EXPECT_EQ(Flatten(projection), Flatten(expected));
}

TEST_P(StrideCoreOpTest, BatchedMatmulAcceptsTransposedInput) {
  auto device = GetDevice();
  auto a = MakeArange({2, 3, 5}, device);       // [B, T, K]
  auto b_base = MakeArange({2, 4, 5}, device);  // [B, T2, K]
  auto b = b_base->Transpose(1, 2);             // [B, K, T2]，非连续
  ASSERT_FALSE(b->IsContiguous());

  auto got = a->Matmul(b);
  auto expected = a->Matmul(b->Contiguous());
  EXPECT_EQ(Flatten(got), Flatten(expected));
}

TEST_P(StrideCoreOpTest, LayerNormUsesNativeStridedPath) {
  auto device = GetDevice();
  auto base = MakeArange({2, 4, 5}, device);
  auto input = base->Transpose(1, 2);  // [2, 5, 4], non-contiguous
  ASSERT_FALSE(input->IsContiguous());

  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                         DataType::kFLOAT32, device);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, device);
  weight->Fill(1.0f);
  bias->Fill(0.0f);

  auto &feedback = feedback::StrideFeedback::Instance();
  const bool old_enabled = feedback.enabled();
  feedback.SetEnabled(true);
  feedback.Reset();
  auto outputs = std::make_shared<autograd::LayerNorm>(1e-5f)->Apply(
      {input, weight, bias});
  static_cast<void>(outputs);

  bool found = false;
  for (const auto &record : feedback.Snapshot()) {
    if (record.op == "LayerNormForward") {
      found = true;
      ExpectStridePath(device, record);
    }
  }
  EXPECT_TRUE(found) << feedback.Report();

  feedback.Reset();
  feedback.SetEnabled(old_enabled);
}

TEST_P(StrideCoreOpTest, SoftmaxAcceptsNonContiguousInput) {
  auto device = GetDevice();
  auto base = MakeArange({3, 4}, device);
  auto view = base->Transpose(0, 1);
  ASSERT_FALSE(view->IsContiguous());

  auto got = nn::function::Softmax(view, -1);
  auto expected = nn::function::Softmax(view->Contiguous(), -1);
  const auto got_values = Flatten(got);
  const auto expected_values = Flatten(expected);
  ASSERT_EQ(got_values.size(), expected_values.size());
  for (size_t i = 0; i < got_values.size(); ++i) {
    EXPECT_NEAR(got_values[i], expected_values[i], 1e-6);
  }
}

TEST_P(StrideCoreOpTest, SwiGLUAcceptsNonContiguousInput) {
  auto device = GetDevice();
  auto base = MakeArange({12, 6}, device);
  auto non_contiguous = base->Transpose(0, 1);  // [6, 12]，非连续
  ASSERT_FALSE(non_contiguous->IsContiguous());

  auto got = autograd::SwiGLU().Forward({non_contiguous}).front();
  auto expected =
      autograd::SwiGLU().Forward({non_contiguous->Contiguous()}).front();
  const auto got_values = Flatten(got);
  const auto expected_values = Flatten(expected);
  ASSERT_EQ(got_values.size(), expected_values.size());
  for (size_t i = 0; i < got_values.size(); ++i) {
    EXPECT_NEAR(got_values[i], expected_values[i], 1e-6);
  }
}

TEST_P(StrideCoreOpTest, StackBackwardReadsOffsetAndPairStride) {
  auto left = MakeArange({2, 3}, GetDevice())->RequiresGrad();
  auto right = MakeArange({2, 3}, GetDevice())->RequiresGrad();
  auto seed =
      MakeArange({2, 3, 4}, GetDevice())->Narrow(2, 1, 2)->Transpose(1, 2);
  ASSERT_FALSE(seed->IsContiguous());
  nn::function::Stack({left, right}, 1)->Backward(seed);
  test::ExpectTensorFloatEqual(left->grad(), {1, 5, 9, 13, 17, 21});
  test::ExpectTensorFloatEqual(right->grad(), {2, 6, 10, 14, 18, 22});
}

TEST_P(StrideCoreOpTest, RepeatInterleaveReducesTransposedGradient) {
  auto input = MakeArange({2, 3}, GetDevice())->RequiresGrad();
  auto seed = MakeArange({3, 6}, GetDevice())->Transpose(0, 1);
  ASSERT_FALSE(seed->IsContiguous());
  input->RepeatInterleave(3, 0)->Backward(seed);
  test::ExpectTensorFloatEqual(input->grad(), {3, 21, 39, 12, 30, 48});
}

TEST_P(StrideCoreOpTest, PartialSplitIgnoresUnreachableConsumers) {
  auto input = MakeArange({2, 5}, GetDevice())->RequiresGrad();
  auto parts = input->Chunk(3, -1);
  ASSERT_EQ(parts.size(), 3u);
  auto unused = parts[0] * 2.0f;
  auto loss = parts[1] + parts[1];
  auto seed = MakeArange({2, 2}, GetDevice())->Transpose(0, 1);
  loss->Backward(seed);
  test::ExpectTensorFloatEqual(input->grad(), {0, 0, 0, 4, 0, 0, 0, 2, 6, 0});
  test::ExpectTensorFloatEqual(seed, {0, 2, 1, 3});
  EXPECT_TRUE(unused->requires_grad());
}

TEST_P(StrideCoreOpTest, AddBackwardReducesWholeSuffixWithOffset) {
  SKIP_CPU();
  // Exercise [B,T,C]+[C] and [B,T,C]+[T,C], including a partial warp.
  const std::vector<int64_t> shape{3, 5, 37};
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    for (const auto &suffix :
         {std::vector<int64_t>{37}, std::vector<int64_t>{5, 37}}) {
      auto a = std::make_shared<Tensor>(shape, dtype, GetDevice(), true);
      auto b = std::make_shared<Tensor>(suffix, dtype, GetDevice(), true);
      a->Fill(0.0f);
      b->Fill(0.0f);
      std::vector<float> values(4 * 5 * 37);
      for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<int>(i % 11) - 5;
      }
      auto padded = std::make_shared<Tensor>(values.data(),
                                             std::vector<int64_t>{4, 5, 37},
                                             DataType::kFLOAT32, GetDevice());
      auto grad = std::make_shared<Tensor>(padded->To(dtype))->Narrow(0, 1, 3);
      auto add = std::make_shared<autograd::Add>();
      add->Apply({a, b});
      const auto grads = add->Backward({grad});
      ASSERT_EQ(grads.size(), 2u);
      EXPECT_NE(grads[0]->DataPtr(), grad->DataPtr());
      EXPECT_EQ(grads[1]->Dims(), suffix);
      std::vector<float> expected_a(values.begin() + 5 * 37, values.end());
      std::vector<float> expected_b(b->NumElements());
      for (size_t i = 0; i < expected_a.size(); ++i) {
        expected_b[i % expected_b.size()] += expected_a[i];
      }
      EXPECT_EQ(
          Flatten(std::make_shared<Tensor>(grads[0]->To(DataType::kFLOAT32))),
          expected_a);
      EXPECT_EQ(
          Flatten(std::make_shared<Tensor>(grads[1]->To(DataType::kFLOAT32))),
          expected_b);
    }
  }
}

TEST_P(StrideCoreOpTest, MulBackwardReducesStridedRowsInFloat) {
  SKIP_CPU();
  // The small middle term is lost if partial sums round to BF16 before
  // cancellation. Also exercise a padded input, offset scales and transposed
  // dY.
  constexpr int rows = 3;
  constexpr int width = 513;
  std::vector<float> values(rows * (width + 2));
  std::vector<float> seed(rows * width);
  std::vector<float> expected(rows * width);
  for (int r = 0; r < rows; ++r) {
    auto *row = values.data() + r * (width + 2) + 1;
    row[0] = 1024.0f;
    row[256] = 1.0f;
    row[512] = -1024.0f;
    for (int c = 0; c < width; ++c) {
      const float g = (r + 1) * (c % 2 ? -1.0f : 1.0f);
      seed[c * rows + r] = g;
      expected[r * width + c] = g * (2 * r + 1);
    }
  }
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    auto make = [&](const std::vector<int64_t> &shape, const float *data) {
      auto src = std::make_shared<Tensor>(data, shape, DataType::kFLOAT32,
                                          GetDevice());
      return std::make_shared<Tensor>(src->To(dtype));
    };
    auto a = make({rows, width + 2}, values.data())->Narrow(1, 1, width);
    auto b =
        std::make_shared<Tensor>(MakeArange({rows, 2}, GetDevice())->To(dtype))
            ->Narrow(1, 1, 1);
    for (auto grad_dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
      if (dtype == DataType::kFLOAT32 && grad_dtype == DataType::kBFLOAT16) {
        continue;
      }
      auto upstream = std::make_shared<Tensor>(
          seed.data(), std::vector<int64_t>{width, rows}, DataType::kFLOAT32,
          GetDevice());
      auto grad =
          std::make_shared<Tensor>(upstream->To(grad_dtype))->Transpose(0, 1);
      auto mul = std::make_shared<autograd::Mul>();
      mul->Apply({a->RequiresGrad(), b->RequiresGrad()});
      const auto grads = mul->Backward({grad});
      ASSERT_EQ(grads.size(), 2u);
      EXPECT_EQ(grads[0]->Dtype(), dtype);
      EXPECT_EQ(grads[1]->Dtype(), dtype);
      EXPECT_EQ(grads[0]->Dims(), a->Dims());
      EXPECT_EQ(grads[1]->Dims(), b->Dims());
      EXPECT_EQ(
          Flatten(std::make_shared<Tensor>(grads[0]->To(DataType::kFLOAT32))),
          expected);
      EXPECT_EQ(
          Flatten(std::make_shared<Tensor>(grads[1]->To(DataType::kFLOAT32))),
          (std::vector<float>{1, 2, 3}));
    }
  }
}

TEST_P(StrideCoreOpTest, MulBackwardReducesOnlyTheBroadcastAxis) {
  SKIP_CPU();
  // Ten rows exercise multiple reduction passes; 37 columns leave a partial
  // tile. All reference products and sums are exact in FP32.
  auto a = MakeArange({2, 5, 37}, GetDevice())->RequiresGrad();
  auto seed = MakeArange({2, 5, 37}, GetDevice());
  for (const auto &shape :
       {std::vector<int64_t>{2, 5, 1}, std::vector<int64_t>{37}}) {
    auto b = MakeArange(shape, GetDevice())->RequiresGrad();
    auto mul = std::make_shared<autograd::Mul>();
    mul->Apply({a, b});
    const auto grads = mul->Backward({seed});
    ASSERT_EQ(grads.size(), 2u);
    EXPECT_EQ(grads[1]->Dims(), shape);
    std::vector<float> da(a->NumElements());
    std::vector<float> db(b->NumElements());
    for (size_t i = 0; i < da.size(); ++i) {
      const size_t j = shape.size() == 1 ? i % 37 : i / 37;
      da[i] = i * j;
      db[j] += i * i;
    }
    EXPECT_EQ(Flatten(grads[0]), da);
    EXPECT_EQ(Flatten(grads[1]), db);
  }
}

TEST_P(StrideCoreOpTest, EmbeddingBackwardAccumulatesRepeatedTokenRows) {
  SKIP_CPU();
  // First and last token repeat across warps; width exceeds one block.
  constexpr int width = 259;
  for (int count : {7, 256, 257}) {
    std::vector<int64_t> ids(count);
    std::vector<float> expected(6 * width);
    std::vector<float> values(count * width);
    for (int r = 0; r < count; ++r) {
      ids[r] = r == count - 1 ? 0 : r % 5;
      for (int c = 0; c < width; ++c) {
        const float v = (r + c) % 7 - 3;
        values[r * width + c] = v;
        expected[ids[r] * width + c] += v;
      }
    }
    Tensor host_ids({1, count}, DataType::kINT64);
    std::copy(ids.begin(), ids.end(),
              static_cast<int64_t *>(host_ids.DataPtr()));
    auto indices = std::make_shared<Tensor>(host_ids.To(GetDevice()));
    auto weight = MakeArange({6, width}, GetDevice())->RequiresGrad();
    auto grad = std::make_shared<Tensor>(values.data(),
                                         std::vector<int64_t>{1, count, width},
                                         DataType::kFLOAT32, GetDevice());
    auto embedding = std::make_shared<autograd::Embedding>();
    embedding->Apply({indices, weight});
    const auto grads = embedding->Backward({grad});
    ASSERT_EQ(grads.size(), 2u);
    EXPECT_EQ(Flatten(grads[1]), expected);
  }
}

TEST_P(StrideCoreOpTest, ConcatPacksStridedHeadsWithoutCopies) {
  SKIP_CPU();
  // Unequal Q/K/V widths, a nonzero storage offset, transposed K and
  // broadcast V. The output must own its storage and preserve head order.
  for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
    auto make = [&](const std::vector<int64_t> &dims) {
      auto t = MakeArange(dims, GetDevice());
      return dtype == DataType::kFLOAT32
                 ? t
                 : std::make_shared<Tensor>(t->To(dtype));
    };
    auto a = make({2, 3, 4, 5})->Narrow(1, 1, 2)->Transpose(1, 2);
    auto b = make({2, 1, 5, 4})->Permute({0, 3, 1, 2});
    auto c = make({1, 4, 1, 5})->Expand({2, 4, 1, 5});
    auto &stats = feedback::StrideFeedback::Instance();
    const bool enabled = stats.enabled();
    stats.SetEnabled(true);
    stats.Reset();
    auto packed = nn::function::Concat({a, b, c}, -2);
    const auto records = stats.Snapshot();
    stats.Reset();
    stats.SetEnabled(enabled);
    EXPECT_TRUE(packed->IsContiguous());
    EXPECT_NE(packed->DataPtr(), a->DataPtr());
    EXPECT_EQ(packed->Dims(), (std::vector<int64_t>{2, 4, 4, 5}));
    std::vector<float> expected;
    for (int batch = 0; batch < 2; ++batch) {
      for (int time = 0; time < 4; ++time) {
        for (int head = 1; head <= 2; ++head) {
          for (int d = 0; d < 5; ++d) {
            expected.push_back(((batch * 3 + head) * 4 + time) * 5 + d);
          }
        }
        for (int d = 0; d < 5; ++d) {
          expected.push_back((batch * 5 + d) * 4 + time);
        }
        for (int d = 0; d < 5; ++d) {
          expected.push_back(time * 5 + d);
        }
      }
    }
    auto actual =
        dtype == DataType::kFLOAT32
            ? packed
            : std::make_shared<Tensor>(packed->To(DataType::kFLOAT32));
    EXPECT_EQ(Flatten(actual), expected);
    auto it = std::find_if(records.begin(), records.end(), [](const auto &r) {
      return r.op == "ConcatForward";
    });
    ASSERT_NE(it, records.end());
    if (NeedsDenseInputs(GetDevice())) {
      EXPECT_EQ(it->fallback, 3u);
      ExpectStridePath(GetDevice(), *it);
    } else {
      EXPECT_EQ(it->native, 3u);
      EXPECT_EQ(it->copies, 0u);
    }
  }
}

TEST_P(StrideCoreOpTest, UnequalSplitSharesPaddedRowsAndMergesGradients) {
  auto base = MakeArange({2, 8}, GetDevice())->RequiresGrad();
  auto packed = base->Narrow(-1, 1, 6);
  auto parts = packed->SplitWithSizes({4, 1, 1}, -1);
  ASSERT_EQ(parts.size(), 3u);
  EXPECT_EQ(parts[0]->DataPtr(), packed->DataPtr());
  EXPECT_EQ(parts[1]->StorageOffset(), 5);
  EXPECT_EQ(parts[2]->Strides(), (std::vector<int64_t>{8, 1}));
  test::ExpectTensorFloatEqual(parts[1], {5, 13});
  auto out = parts[0] + parts[1]->Expand({2, 4}) + parts[2]->Expand({2, 4});
  out->Backward(MakeArange({2, 4}, GetDevice()));
  test::ExpectTensorFloatEqual(
      base->grad(), {0, 0, 1, 2, 3, 6, 6, 0, 0, 4, 5, 6, 7, 22, 22, 0});
}

TEST_P(StrideCoreOpTest, SplitTailAsBackwardRoot) {
  auto input = MakeArange({2, 5}, GetDevice())->RequiresGrad();
  auto parts = input->Split(2, -1);
  parts.back()->Backward(MakeArange({2, 1}, GetDevice()));
  test::ExpectTensorFloatEqual(input->grad(), {0, 0, 0, 0, 0, 0, 0, 0, 0, 1});
}

TEST_P(StrideCoreOpTest, SliceBackwardUsesClippedRange) {
  auto input = MakeArange({2, 5}, GetDevice())->RequiresGrad();
  auto out = input->Slice(1, -9, 12, 2);
  test::ExpectTensorFloatEqual(out, {0, 2, 4, 5, 7, 9});
  out->Backward(MakeArange({3, 2}, GetDevice())->Transpose(0, 1));
  test::ExpectTensorFloatEqual(input->grad(), {0, 0, 2, 0, 4, 1, 0, 3, 0, 5});
}

TEST_P(StrideCoreOpTest, LeafGradientDoesNotAliasCallerStorage) {
  auto input = MakeArange({2, 3}, GetDevice())->RequiresGrad();
  auto seed = MakeArange({2, 3}, GetDevice());
  input->View({2, 3})->Backward(seed);
  ASSERT_NE(input->grad(), nullptr);
  input->grad()->Fill(9.0f);
  test::ExpectTensorFloatEqual(seed, {0, 1, 2, 3, 4, 5});
}

TEST_P(StrideCoreOpTest, StridedExpandAndExplicitCopiesAreAccountedSeparately) {
  auto input = MakeArange({1, 3}, GetDevice())->RequiresGrad();
  auto seed = MakeArange({3, 2}, GetDevice())->Transpose(0, 1);
  auto &stats = feedback::StrideFeedback::Instance();
  const bool old = stats.enabled();
  stats.SetEnabled(true);
  stats.Reset();
  input->Expand({2, 3})->Backward(seed);
  const bool reduce =
      !Dispatcher::Instance().HasKernel({GetDevice().type(), "ExpandBackward"});
  size_t copies = 0;
  for (const auto &record : stats.Snapshot()) {
    const bool pack = reduce && record.op == "ExpandBackward";
    EXPECT_EQ(record.copies, pack ? 1u : 0u) << stats.Report();
    if (pack) {
      EXPECT_EQ(record.copy_bytes, seed->SizeInBytes());
      EXPECT_EQ(record.fallback, 1u);
    }
    copies += record.copies;
  }
  EXPECT_EQ(copies, reduce ? 1u : 0u);
  auto dense = seed->Contiguous();
  dense->Contiguous();
  seed->ContiguousForOp("TestBackward");
  const auto snapshot = stats.Snapshot();
  stats.Reset();
  stats.SetEnabled(old);
  int checked = 0;
  for (const auto &record : snapshot) {
    if (record.op == "ContiguousForward" || record.op == "TestBackward") {
      ++checked;
      EXPECT_EQ(record.copies, 1u);
      EXPECT_EQ(record.copy_bytes, 6 * sizeof(float));
      EXPECT_EQ(record.fallback, record.op == "TestBackward" ? 1u : 0u);
      EXPECT_FALSE(record.last_reason.empty());
    }
  }
  EXPECT_EQ(checked, 2);
  test::ExpectTensorFloatEqual(input->grad(), {1, 5, 9});
}

TEST_P(StrideCoreOpTest, ExpandBackwardAccumulatesBroadcastGradients) {
  auto device = GetDevice();
  auto input = MakeArange({1, 3}, device);
  input->RequiresGrad();
  auto expanded = input->Expand({2, 4, 3});
  ASSERT_EQ(expanded->Dims(), (std::vector<int64_t>{2, 4, 3}));

  auto grad = MakeArange({2, 4, 3}, device);
  expanded->Backward(grad);
  ASSERT_NE(input->grad(), nullptr);
  EXPECT_EQ(Flatten(input->grad()), (std::vector<float>{84.0f, 92.0f, 100.0f}));
}

TEST_P(StrideCoreOpTest, ExpandBackwardReadsSeparatedAxesAndOffset) {
  // [2,1] -> [3,2,4]. Each gradient row starts one element into a
  // padded view and two non-adjacent axes must be reduced.
  auto input = MakeArange({2, 1}, GetDevice())->RequiresGrad();
  auto grad =
      MakeArange({2, 3, 6}, GetDevice())->Narrow(2, 1, 4)->Transpose(0, 1);
  ASSERT_FALSE(grad->IsContiguous());
  input->Expand({3, 2, 4})->Backward(grad);
  ASSERT_NE(input->grad(), nullptr);
  EXPECT_EQ(Flatten(input->grad()), (std::vector<float>{102.0f, 318.0f}));

  auto second = MakeArange({2, 1}, GetDevice())->RequiresGrad();
  auto repeated = MakeArange({2, 1}, GetDevice())->Expand({3, 2, 4});
  second->Expand({3, 2, 4})->Backward(repeated);
  ASSERT_NE(second->grad(), nullptr);
  EXPECT_EQ(Flatten(second->grad()), (std::vector<float>{0.0f, 12.0f}));
}

TEST_P(StrideCoreOpTest, PermuteBackwardRestoresInputLayout) {
  auto device = GetDevice();
  auto input = MakeArange({2, 3, 4}, device);
  input->RequiresGrad();
  auto output = input->Permute({2, 0, 1});
  ASSERT_EQ(output->Dims(), (std::vector<int64_t>{4, 2, 3}));

  auto grad = MakeArange({4, 2, 3}, device);
  output->Backward(grad);
  ASSERT_NE(input->grad(), nullptr);

  std::vector<float> expected;
  expected.reserve(24);
  for (int64_t b = 0; b < 2; ++b) {
    for (int64_t c = 0; c < 3; ++c) {
      for (int64_t d = 0; d < 4; ++d) {
        expected.push_back(static_cast<float>((d * 2 + b) * 3 + c));
      }
    }
  }
  EXPECT_EQ(Flatten(input->grad()), expected);
}

TEST_P(StrideCoreOpTest, SliceBackwardWritesSelectedRegionOnly) {
  auto device = GetDevice();
  auto input = MakeArange({3, 4}, device);
  input->RequiresGrad();
  auto sliced = input->Slice({1, 1}, {3, 3}, {1, 1});
  ASSERT_EQ(sliced->Dims(), (std::vector<int64_t>{2, 2}));

  std::vector<float> grad_values{1.0f, 2.0f, 3.0f, 4.0f};
  auto grad_tensor =
      std::make_shared<Tensor>(grad_values.data(), std::vector<int64_t>{2, 2},
                               DataType::kFLOAT32, device);
  sliced->Backward(grad_tensor);
  ASSERT_NE(input->grad(), nullptr);
  EXPECT_EQ(Flatten(input->grad()),
            (std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 0.0f,
                                0.0f, 3.0f, 4.0f, 0.0f}));
}

TEST_P(StrideCoreOpTest, NarrowBackwardWritesSelectedRegionOnly) {
  auto device = GetDevice();
  auto input = MakeArange({3, 4}, device);
  input->RequiresGrad();
  auto narrowed = input->Narrow(0, 1, 2);
  ASSERT_EQ(narrowed->Dims(), (std::vector<int64_t>{2, 4}));

  auto grad = MakeArange({2, 4}, device);
  grad = grad->Add(1.0f);
  narrowed->Backward(grad);
  ASSERT_NE(input->grad(), nullptr);
  EXPECT_EQ(Flatten(input->grad()),
            (std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 2.0f, 3.0f, 4.0f,
                                5.0f, 6.0f, 7.0f, 8.0f}));
}

// ---------------------------------------------------------------------------
// 跨步广播 Elementwise（RoPE rotate_half 的典型布局）：
// a 为最后一维 step=2 的切片，b 为 [1, 3, 1] 跨步视图；保留原 BroadcastMeta
// 内核结构，只去掉输入物化，前向/反向都不再拷贝。
// ---------------------------------------------------------------------------
TEST_P(StrideCoreOpTest, ElementwiseBroadcastStridedForwardMatchesContiguous) {
  auto device = GetDevice();
  auto a_base = MakeArange({2, 3, 8}, device);
  auto a = a_base->Slice(2, 0, 8, 2);  // [2, 3, 4], strides [24, 8, 2]
  auto b_base = MakeArange({1, 3, 2}, device);
  auto b = b_base->Slice(2, 0, 1, 1);  // [1, 3, 1]
  ASSERT_FALSE(a->IsContiguous());
  ASSERT_FALSE(b->IsContiguous());

  auto got = a->Mul(b);
  auto expected = a->Contiguous()->Mul(b->Contiguous());
  ASSERT_EQ(got->Dims(), expected->Dims());
  EXPECT_EQ(Flatten(got), Flatten(expected));
}

TEST_P(StrideCoreOpTest, ElementwiseBroadcastStridedForwardUsesNativePath) {
  SKIP_CPU();
  auto device = GetDevice();
  auto &feedback = feedback::StrideFeedback::Instance();
  const bool old_enabled = feedback.enabled();
  feedback.SetEnabled(true);
  feedback.Reset();

  auto a_base = MakeArange({2, 3, 8}, device);
  auto a = a_base->Slice(2, 0, 8, 2);  // [2, 3, 4], strides [24, 8, 2]
  auto b_base = MakeArange({1, 3, 2}, device);
  auto b = b_base->Slice(2, 0, 1, 1);  // [1, 3, 1]
  auto got = a->Mul(b);
  static_cast<void>(got);

  bool found = false;
  for (const auto &record : feedback.Snapshot()) {
    if (record.op == (NeedsDenseInputs(device) ? "MulForward"
                                               : "ElementwiseBinaryForward")) {
      found = true;
      ExpectStridePath(device, record);
    }
  }
  EXPECT_TRUE(found) << feedback.Report();

  feedback.Reset();
  feedback.SetEnabled(old_enabled);
}

TEST_P(StrideCoreOpTest, ElementwiseBroadcastStridedBackwardMatchesContiguous) {
  auto device = GetDevice();
  auto a_base = MakeArange({2, 3, 8}, device);
  auto a = a_base->Slice(2, 0, 8, 2)->RequiresGrad();  // [2, 3, 4]
  auto b_base = MakeArange({1, 3, 2}, device);
  auto b = b_base->Slice(2, 0, 1, 1)->RequiresGrad();  // [1, 3, 1]

  auto output = a->Mul(b);
  auto grad = MakeArange({2, 3, 4}, device)->Add(1.0f);
  output->Backward(grad);
  ASSERT_NE(a->grad(), nullptr);
  ASSERT_NE(b->grad(), nullptr);

  // 对照组：先物化连续副本，再走原来的连续广播反向。
  auto a_ref = a_base->Slice(2, 0, 8, 2)->Contiguous()->RequiresGrad();
  auto b_ref = b_base->Slice(2, 0, 1, 1)->Contiguous()->RequiresGrad();
  auto output_ref = a_ref->Mul(b_ref);
  output_ref->Backward(grad->Contiguous());
  ASSERT_NE(a_ref->grad(), nullptr);
  ASSERT_NE(b_ref->grad(), nullptr);

  const auto grad_a = Flatten(a->grad());
  const auto grad_a_ref = Flatten(a_ref->grad());
  ASSERT_EQ(grad_a.size(), grad_a_ref.size());
  for (size_t i = 0; i < grad_a.size(); ++i) {
    EXPECT_NEAR(grad_a[i], grad_a_ref[i], 1e-4f) << "grad_a i=" << i;
  }
  const auto grad_b = Flatten(b->grad());
  const auto grad_b_ref = Flatten(b_ref->grad());
  ASSERT_EQ(grad_b.size(), grad_b_ref.size());
  for (size_t i = 0; i < grad_b.size(); ++i) {
    EXPECT_NEAR(grad_b[i], grad_b_ref[i], 1e-4f) << "grad_b i=" << i;
  }
}

TEST_P(StrideCoreOpTest, ElementwiseBroadcastStridedBackwardUsesNativePath) {
  SKIP_CPU();
  auto device = GetDevice();
  auto &feedback = feedback::StrideFeedback::Instance();
  const bool old_enabled = feedback.enabled();
  feedback.SetEnabled(true);
  feedback.Reset();

  auto a_base = MakeArange({2, 3, 8}, device);
  auto a = a_base->Slice(2, 0, 8, 2)->RequiresGrad();  // [2, 3, 4]
  auto b_base = MakeArange({1, 3, 2}, device);
  auto b = b_base->Slice(2, 0, 1, 1)->RequiresGrad();  // [1, 3, 1]
  auto output = a->Mul(b);
  auto grad = MakeArange({2, 3, 4}, device)->Add(1.0f);
  output->Backward(grad);

  bool found = false;
  for (const auto &record : feedback.Snapshot()) {
    if (record.op == (NeedsDenseInputs(device) ? "MulForward"
                                               : "ElementwiseBinaryBackward")) {
      found = true;
      ExpectStridePath(device, record);
    }
  }
  EXPECT_TRUE(found) << feedback.Report();
  if (NeedsDenseInputs(device)) {
    EXPECT_EQ(
        feedback
            .Decisions()["MulBackward: external broadcast device reduction"],
        1);
  }

  feedback.Reset();
  feedback.SetEnabled(old_enabled);
}

TEST_P(StrideCoreOpTest, ConvertsOffsetRowsAndTransposedColumns) {
  auto base = MakeArange({2, 4, 5, 7}, GetDevice());
  const auto initial = Flatten(base);
  auto rows = base->Narrow(1, 1, 2)->Transpose(1, 2);
  for (const auto &view : {rows, rows->Transpose(2, 3)}) {
    ASSERT_GT(view->StorageOffset(), 0);
    ASSERT_FALSE(view->IsContiguous());
    auto packed = view->Contiguous();
    auto cast = std::make_shared<Tensor>(view->To(DataType::kBFLOAT16));
    auto expected = std::make_shared<Tensor>(packed->To(DataType::kBFLOAT16));
    EXPECT_EQ(cast->Dims(), view->Dims());
    EXPECT_TRUE(cast->IsContiguous());
    EXPECT_NE(cast->DataPtr(), base->DataPtr());
    EXPECT_EQ(
        Flatten(std::make_shared<Tensor>(cast->To(DataType::kFLOAT32))),
        Flatten(std::make_shared<Tensor>(expected->To(DataType::kFLOAT32))));
  }
  EXPECT_EQ(Flatten(base), initial);
}

TEST_P(StrideCoreOpTest, GroupedKeysRepeatAndReduceInLogicalOrder) {
  auto keys = MakeArange({2, 3, 4, 5}, GetDevice())->RequiresGrad();
  auto source = keys->Narrow(2, 1, 2)->Transpose(1, 2)->Unsqueeze(2);
  auto y = source->RepeatInterleave(3, 2);
  auto g = MakeArange({2, 2, 3, 5, 4}, GetDevice())
               ->Narrow(4, 1, 3)
               ->Transpose(3, 4);
  ASSERT_FALSE(g->IsContiguous());
  ASSERT_EQ(y->Dims(), g->Dims());
  auto seed = Flatten(g);
  std::vector<float> expected;
  std::vector<float> gradient(120, 0);
  for (int batch = 0; batch < 2; ++batch) {
    for (int head = 0; head < 2; ++head) {
      for (int r = 0; r < 3; ++r) {
        for (int token = 0; token < 3; ++token) {
          for (int d = 0; d < 5; ++d) {
            const int index = ((batch * 3 + token) * 4 + head + 1) * 5 + d;
            gradient[index] += seed[expected.size()];
            expected.push_back(static_cast<float>(index));
          }
        }
      }
    }
  }
  EXPECT_EQ(Flatten(y), expected);
  y->Backward(g);
  ASSERT_NE(keys->grad(), nullptr);
  EXPECT_EQ(Flatten(keys->grad()), gradient);
  EXPECT_EQ(Flatten(g), seed);
}

TEST_P(StrideCoreOpTest, SplitHeadsRestoresUnusedAndTransposedSegments) {
  auto input = MakeArange({2, 3, 7, 5}, GetDevice())->RequiresGrad();
  auto parts = input->SplitWithSizes({3, 2, 2}, -2);
  ASSERT_EQ(parts.size(), 3u);
  auto seed =
      MakeArange({2, 3, 3, 5}, GetDevice())->Narrow(1, 1, 2)->Transpose(1, 2);
  auto initial = Flatten(seed);
  parts.back()->Backward(seed);
  std::vector<float> expected;
  for (int i = 0; i < 6; ++i) {
    expected.insert(expected.end(), 25, 0.0f);
    expected.insert(expected.end(), initial.begin() + 10 * i,
                    initial.begin() + 10 * (i + 1));
  }
  ASSERT_NE(input->grad(), nullptr);
  EXPECT_EQ(Flatten(input->grad()), expected);
  EXPECT_EQ(Flatten(seed), initial);
}

TEST_P(StrideCoreOpTest, NarrowProjectionHandlesIncompleteReductionTile) {
  SKIP_CPU();
  auto x = MakeArange({67, 5}, GetDevice())->Narrow(0, 1, 65);
  auto g = MakeArange({3, 67}, GetDevice())->Narrow(1, 1, 65)->Transpose(0, 1);
  const auto seed = Flatten(g);
  auto dw = autograd::linear::BackwardWeight(x, g, true, 5, 3);
  std::vector<float> expected;
  for (int gate = 0; gate < 3; ++gate) {
    for (int feature = 0; feature < 5; ++feature) {
      float sum = 0;
      for (int i = 1; i <= 65; ++i) {
        sum += static_cast<float>((5 * i + feature) * (gate * 67 + i));
      }
      expected.push_back(sum);
    }
  }
  EXPECT_EQ(Flatten(dw), expected);
  EXPECT_EQ(Flatten(g), seed);
}

INFINI_TRAIN_REGISTER_TEST(StrideCoreOpTest);

}  // namespace
}  // namespace infini_train
