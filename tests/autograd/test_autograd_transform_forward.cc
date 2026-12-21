#include <cstdint>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

#ifdef USE_CUDA
#include <cuda_runtime_api.h>
#endif

#include "gtest/gtest.h"

#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradTransformForwardTest
    : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradTransformForwardTest, TransposeForward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto transpose_fn = std::make_shared<autograd::Transpose>(0, 1);
  auto result = transpose_fn->Apply({a});
  EXPECT_EQ(result.size(), 1);
  EXPECT_EQ(result[0]->Dims(), (std::vector<int64_t>{3, 2}));
}

TEST_P(AutogradTransformForwardTest, LegacyTransposeHandlesEdgeCases) {
  test::StrideFeedbackGuard feedback_guard;
  StrideFeedback::SetLegacyViews(true);

  auto empty = std::make_shared<Tensor>(std::vector<int64_t>{2, 0},
                                        DataType::kFLOAT32, GetDevice());
  auto transposed_empty = empty->Transpose(0, 1);
#ifdef USE_CUDA
  if (GetDevice().IsCUDA()) ASSERT_EQ(cudaGetLastError(), cudaSuccess);
#endif
  EXPECT_EQ(transposed_empty->Dims(), (std::vector<int64_t>{0, 2}));
  EXPECT_EQ(transposed_empty->NumElements(), 0);
  EXPECT_THROW(empty->Transpose(0, 99), std::out_of_range);
  EXPECT_THROW(empty->Transpose(-3, 0), std::out_of_range);

  auto scalar = std::make_shared<Tensor>(std::vector<int64_t>{},
                                         DataType::kFLOAT32, GetDevice());
  auto transposed_scalar = scalar->Transpose(0, 0);
  EXPECT_TRUE(transposed_scalar->Dims().empty());
  EXPECT_EQ(transposed_scalar->Storage(), scalar->Storage());
  EXPECT_THROW(scalar->Transpose(0, 1), std::out_of_range);

  const std::vector<float> values{1, 0, 1, 0, 0, 1};
  auto source =
      std::make_shared<Tensor>(values.data(), std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice());
  auto input = std::make_shared<Tensor>(source->To(DataType::kBOOL));
  input->RequiresGrad();
  auto output = input->Transpose(0, -1);
  ASSERT_EQ(output->Dims(), (std::vector<int64_t>{3, 2}));
  ASSERT_EQ(output->Dtype(), DataType::kBOOL);
  test::ExpectTensorFloatEqual(
      std::make_shared<Tensor>(output->To(DataType::kFLOAT32)),
      {1, 0, 0, 0, 1, 1});
  output->Backward(input->View({3, 2}));
#ifdef USE_CUDA
  if (GetDevice().IsCUDA()) ASSERT_EQ(cudaGetLastError(), cudaSuccess);
#endif
  ASSERT_NE(input->grad(), nullptr);
  ASSERT_EQ(input->grad()->Dims(), input->Dims());
  ASSERT_EQ(input->grad()->Dtype(), DataType::kBOOL);
  test::ExpectTensorFloatEqual(
      std::make_shared<Tensor>(input->grad()->To(DataType::kFLOAT32)),
      {1, 1, 0, 0, 0, 1});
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

TEST_P(AutogradTransformForwardTest,
       LegacySliceHandlesEmptyAndLogicalGradients) {
  const std::vector<float> values{1, 0, 0, 1};
  auto source = std::make_shared<Tensor>(values.data(), std::vector<int64_t>{4},
                                         DataType::kFLOAT32, GetDevice());
  auto input = std::make_shared<Tensor>(source->To(DataType::kBOOL));
  input->RequiresGrad();
  for (int64_t end : {0, 4}) {
    auto slice = std::make_shared<autograd::Slice>(std::vector<int64_t>{0},
                                                   std::vector<int64_t>{end},
                                                   std::vector<int64_t>{2});
    auto output = slice->Apply({input})[0];
#ifdef USE_CUDA
    if (GetDevice().IsCUDA()) EXPECT_EQ(cudaGetLastError(), cudaSuccess);
#endif
    ASSERT_EQ(output->Dims(), (std::vector<int64_t>{end / 2}));
    if (end != 0)
      test::ExpectTensorFloatEqual(
          std::make_shared<Tensor>(output->To(DataType::kFLOAT32)), {1, 0});
    auto grad = slice->Backward({output})[0];
#ifdef USE_CUDA
    if (GetDevice().IsCUDA()) EXPECT_EQ(cudaGetLastError(), cudaSuccess);
#endif
    test::ExpectTensorFloatEqual(
        std::make_shared<Tensor>(grad->To(DataType::kFLOAT32)),
        {end == 0 ? 0.0f : 1.0f, 0, 0, 0});
  }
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
