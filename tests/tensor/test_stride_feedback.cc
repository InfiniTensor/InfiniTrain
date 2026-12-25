#include <cmath>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/device.h"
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

// ---------------------------------------------------------------------------
// 核心算子在非连续输入下与连续输入结果一致
// ---------------------------------------------------------------------------
class StrideCoreOpTest : public test::InfiniTrainTest {};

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

TEST_P(StrideCoreOpTest, MatmulFallsBackWhenWorkBelowGate) {
  auto device = GetDevice();
  auto &feedback = feedback::StrideFeedback::Instance();
  const bool old_enabled = feedback.enabled();
  feedback.SetEnabled(true);
  feedback.Reset();

  // 单片 m*n*k = 3*5*4 = 60，远低于 GEMM 零拷贝门槛，应走物化
  auto a_base = MakeArange({2, 4, 3}, device);
  auto a_view = a_base->Transpose(1, 2);  // [2, 3, 4]
  auto b = MakeArange({2, 4, 5}, device);
  EXPECT_EQ(Flatten(a_view->Matmul(b)),
            Flatten(a_view->Contiguous()->Matmul(b)));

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

TEST_P(StrideCoreOpTest, MatmulUsesNativePathAboveWorkGate) {
  SKIP_CPU();
  auto device = GetDevice();
  auto &feedback = feedback::StrideFeedback::Instance();
  const bool old_enabled = feedback.enabled();
  feedback.SetEnabled(true);
  feedback.Reset();

  // 转置视图 + 单片 m*n*k = 512*256*128 = 16.7M，高于门槛，应走 ld/OP_T 零拷贝
  auto a_base = MakeArange({2, 128, 512}, device);
  auto a_view = a_base->Transpose(1, 2);  // [2, 512, 128]
  ASSERT_FALSE(a_view->IsContiguous());
  auto b = MakeArange({2, 128, 256}, device);
  EXPECT_EQ(Flatten(a_view->Matmul(b)),
            Flatten(a_view->Contiguous()->Matmul(b)));

  bool found = false;
  for (const auto &record : feedback.Snapshot()) {
    if (record.op == "MatmulForward") {
      found = true;
      EXPECT_GE(record.native, 1u) << feedback.Report();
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

INFINI_TRAIN_REGISTER_TEST(StrideCoreOpTest);

}  // namespace
}  // namespace infini_train
