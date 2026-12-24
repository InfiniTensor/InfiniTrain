#include <stdint.h>

#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradTransformForwardTest
    : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradTransformForwardTest, StrideFeedbackCountsMaterializations) {
  if (GetDevice().IsPrivateUse1()) {
    GTEST_SKIP() << "Requires transpose views";
  }
  const bool enabled = StrideFeedback::Enabled();
  StrideFeedback::Reset();
  StrideFeedback::SetEnabled(false);
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());
  input->Fill(1.0f);
  input->TransposeView(0, 1)->Contiguous();
  EXPECT_TRUE(StrideFeedback::Summary().empty());
  StrideFeedback::SetEnabled(true);
  input->Contiguous();
  EXPECT_TRUE(StrideFeedback::Summary().empty());
  auto view = input->TransposeView(0, 1);
  view->Contiguous();
  view->Contiguous();
  const auto summary = StrideFeedback::Summary();
  EXPECT_NE(summary.find("op=TransposeView support=native count=1"),
            std::string::npos);
  EXPECT_NE(
      summary.find(
          "op=Contiguous support=fallback count=2 reason=non-contiguous input"),
      std::string::npos);
  StrideFeedback::Reset();
  EXPECT_TRUE(StrideFeedback::Summary().empty());
  StrideFeedback::SetEnabled(enabled);
}

TEST_P(AutogradTransformForwardTest, TransposeForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto transpose_fn = std::make_shared<autograd::Transpose>(0, 1);
  auto result = transpose_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{3, 2}));
}

TEST_P(AutogradTransformForwardTest, TransposeViewSharesStorage) {
  if (GetDevice().IsPrivateUse1()) {
    GTEST_SKIP() << "This backend does not implement transpose views";
  }
  const float values[]{-2, -1, 0, 1, 2, 3, 4, 5};
  auto storage = std::make_shared<Tensor>(values, std::vector<int64_t>{8},
                                          DataType::kFLOAT32, GetDevice());
  auto input = std::make_shared<Tensor>(*storage, 2 * sizeof(float),
                                        std::vector<int64_t>{2, 3});
  auto view = input->TransposeView(-2, -1);
  EXPECT_EQ(view->Dims(), (std::vector<int64_t>{3, 2}));
  EXPECT_EQ(view->Strides(), (std::vector<int64_t>{1, 3}));
  EXPECT_EQ(view->RawDataPtr(), input->DataPtr());
  EXPECT_FALSE(view->IsContiguous());
  EXPECT_DEATH_IF_SUPPORTED(static_cast<void>(view->DataPtr()),
                            "DataPtr requires Contiguous");

  auto detached = view->Detach();
  EXPECT_EQ(detached->RawDataPtr(), view->RawDataPtr());
  EXPECT_EQ(detached->Strides(), view->Strides());

  auto contiguous = view->Contiguous();
  EXPECT_TRUE(contiguous->IsContiguous());
  EXPECT_NE(contiguous->DataPtr(), view->RawDataPtr());
  test::ExpectTensorFloatEqual(contiguous, {0, 3, 1, 4, 2, 5});
  test::ExpectTensorFloatEqual(contiguous->Sum(1), {3, 5, 7});

  auto restored = view->TransposeView(0, 1);
  EXPECT_TRUE(restored->IsContiguous());
  EXPECT_EQ(restored->Dims(), input->Dims());
  EXPECT_EQ(restored->Strides(), input->Strides());
  EXPECT_EQ(restored->DataPtr(), input->DataPtr());
}

TEST_P(AutogradTransformForwardTest, CopyFromAliasedTransposeView) {
  if (GetDevice().IsPrivateUse1()) {
    GTEST_SKIP() << "This backend does not implement transpose views";
  }
  const float values[]{1, 2, 3, 4};
  auto input = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 2},
                                        DataType::kFLOAT32, GetDevice());
  auto view = input->TransposeView(0, 1);

  view->CopyFrom(*input);
  test::ExpectTensorFloatEqual(input, {1, 3, 2, 4});
  test::ExpectTensorFloatEqual(view->Contiguous(), {1, 2, 3, 4});
}

TEST_P(AutogradTransformForwardTest, CopiesTransposeViewAcrossHostAndCuda) {
  if (!GetDevice().IsCUDA()) {
    GTEST_SKIP() << "Requires a CUDA device";
  }
  const float values[]{1, 2, 3, 4, 5, 6};
  auto host = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, Device());
  auto host_view = host->TransposeView(0, 1);
  auto gpu = std::make_shared<Tensor>(std::vector<int64_t>{3, 2},
                                      DataType::kFLOAT32, GetDevice());
  gpu->CopyFrom(*host_view);
  test::ExpectTensorFloatEqual(gpu, {1, 4, 2, 5, 3, 6});

  auto gpu_view = gpu->TransposeView(0, 1);
  test::ExpectTensorFloatEqual(std::make_shared<Tensor>(gpu_view->To(Device())),
                               {1, 2, 3, 4, 5, 6});
  auto dst = std::make_shared<Tensor>(std::vector<int64_t>{3, 2},
                                      DataType::kFLOAT32, Device());
  dst->TransposeView(0, 1)->CopyFrom(*gpu_view);
  test::ExpectTensorFloatEqual(dst, {1, 4, 2, 5, 3, 6});
}

TEST_P(AutogradTransformForwardTest, SliceForward) {
  std::vector<float> values(16);
  std::iota(values.begin(), values.end(), 0.0f);
  auto a = std::make_shared<Tensor>(values.data(), std::vector<int64_t>{4, 4},
                                    DataType::kFLOAT32, GetDevice());
  auto slice_fn = std::make_shared<autograd::Slice>(std::vector<int64_t>{1, 1},
                                                    std::vector<int64_t>{3, 3},
                                                    std::vector<int64_t>{1, 1});
  auto result = slice_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
  test::ExpectTensorFloatEqual(result[0], {5.0f, 6.0f, 9.0f, 10.0f});
}

TEST_P(AutogradTransformForwardTest, SplitForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{4, 4},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto split_fn = std::make_shared<autograd::Split>(2, 0);
  auto result = split_fn->Apply({a});
  EXPECT_EQ(result.size(), 2);
}

TEST_P(AutogradTransformForwardTest, ConcatForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(2.0f);
  auto concat_fn = std::make_shared<autograd::Concat>(0);
  auto result = concat_fn->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{4, 2}));
}

TEST_P(AutogradTransformForwardTest, StackForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  b->Fill(2.0f);
  auto stack_fn = std::make_shared<autograd::Stack>(0);
  auto result = stack_fn->Apply({a, b});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{2, 2, 3}));
}

TEST_P(AutogradTransformForwardTest, TrilForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{3, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto tril_fn = std::make_shared<autograd::Tril>(0);
  auto result = tril_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

TEST_P(AutogradTransformForwardTest, TriuForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{3, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto triu_fn = std::make_shared<autograd::Triu>(0);
  auto result = triu_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
}

INFINI_TRAIN_REGISTER_TEST(AutogradTransformForwardTest);
