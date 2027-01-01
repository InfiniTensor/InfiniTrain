#include <stddef.h>
#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradTransformBackwardTest
    : public infini_train::test::InfiniTrainTest {};

TEST_P(AutogradTransformBackwardTest, MaskedFillUsesStridedMask) {
  const float values[] = {9, 1, 9, 0};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice());
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(3.0f);
  auto output = input->MaskedFill(base->Slice(0, 1, 4, 2), -1.0f);
  test::ExpectTensorFloatEqual(output, {-1.0f, 3.0f});
  auto grad =
      std::make_shared<Tensor>(input->Dims(), input->Dtype(), GetDevice());
  grad->Fill(2.0f);
  output->Backward(grad);
  test::ExpectTensorFloatEqual(input->grad(), {0.0f, 2.0f});
}

TEST(AutogradTransformDeathTest, MaskedFillRejectsModifiedMaskStorage) {
  const float values[] = {9, 1, 9, 0};
  auto base = std::make_shared<Tensor>(values, std::vector<int64_t>{4},
                                       DataType::kFLOAT32);
  auto input =
      std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kFLOAT32);
  input->Fill(3.0f);
  input->RequiresGrad();
  auto output = input->MaskedFill(base->Slice(0, 1, 4, 2), -1.0f);
  base->Fill(0.0f);
  auto grad = std::make_shared<Tensor>(input->Dims(), input->Dtype());
  grad->Fill(1.0f);
  EXPECT_DEATH(output->Backward(grad), "saved for backward was modified");
}

TEST_P(AutogradTransformBackwardTest, TransposeBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto transpose_fn = std::make_shared<autograd::Transpose>(0, 1);
  auto result = transpose_fn->Apply({a});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{3, 2},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = transpose_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 1);
}

TEST_P(AutogradTransformBackwardTest, SplitBackwardValues) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 5},
                                        DataType::kFLOAT32, GetDevice(), true);
  auto split = std::make_shared<autograd::Split>(2, 1);
  auto outputs = split->Apply({input});
  ASSERT_EQ(outputs.size(), 3);

  std::vector<std::shared_ptr<Tensor>> grad_outputs;
  for (size_t i = 0; i < outputs.size(); ++i) {
    auto grad = std::make_shared<Tensor>(outputs[i]->Dims(), DataType::kFLOAT32,
                                         GetDevice());
    grad->Fill(static_cast<float>(i + 1));
    grad_outputs.push_back(grad);
  }

  auto grad_inputs = split->Backward(grad_outputs);
  ASSERT_EQ(grad_inputs.size(), 1);
  test::ExpectTensorFloatEqual(grad_inputs[0], {1.0f, 1.0f, 2.0f, 2.0f, 3.0f,
                                                1.0f, 1.0f, 2.0f, 2.0f, 3.0f});
}

TEST_P(AutogradTransformBackwardTest,
       SplitBackwardPromotesAcrossMissingBranches) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{1, 5},
                                        DataType::kFLOAT32, GetDevice(), true);
  auto split = std::make_shared<autograd::Split>(2, -1);
  auto outputs = split->Apply({input});
  ASSERT_EQ(outputs.size(), 3);
  const float values[] = {1.0f, 2.0f};
  auto first = std::make_shared<Tensor>(values, outputs.front()->Dims(),
                                        DataType::kFLOAT32, GetDevice());
  // The last value would round to 1 if the first gradient dictated the dtype.
  const float last[] = {1.001f};
  const std::vector<std::shared_ptr<Tensor>> gradients{
      std::make_shared<Tensor>(first->To(DataType::kBFLOAT16)), nullptr,
      std::make_shared<Tensor>(last, outputs.back()->Dims(), DataType::kFLOAT32,
                               GetDevice())};
  auto views = input->Split({2, 2, 1}, -1, /*fuse_backward=*/true);
  ASSERT_NE(views.front()->grad_fn(), nullptr);
  for (const auto &result : {split->Backward(gradients),
                             views.front()->grad_fn()->Backward(gradients)}) {
    ASSERT_EQ(result.size(), 1);
    EXPECT_EQ(result[0]->Dtype(), DataType::kFLOAT32);
    test::ExpectTensorFloatEqual(result[0], {1, 2, 0, 0, 1.001f});
  }
}

TEST_P(AutogradTransformBackwardTest, StackBackwardValues) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto stack = std::make_shared<autograd::Stack>(1);
  auto outputs = stack->Apply({a, b});
  ASSERT_EQ(outputs.size(), 1);

  std::vector<float> grad_values(12);
  std::iota(grad_values.begin(), grad_values.end(), 0.0f);
  auto grad_output = std::make_shared<Tensor>(
      grad_values.data(), outputs[0]->Dims(), DataType::kFLOAT32, GetDevice());
  auto grad_inputs = stack->Backward({grad_output});
  ASSERT_EQ(grad_inputs.size(), 2);
  test::ExpectTensorFloatEqual(grad_inputs[0],
                               {0.0f, 1.0f, 2.0f, 6.0f, 7.0f, 8.0f});
  test::ExpectTensorFloatEqual(grad_inputs[1],
                               {3.0f, 4.0f, 5.0f, 9.0f, 10.0f, 11.0f});
}

TEST_P(AutogradTransformBackwardTest, ConcatBackwardValues) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2, 1},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto concat = std::make_shared<autograd::Concat>(1);
  auto outputs = concat->Apply({a, b});
  ASSERT_EQ(outputs.size(), 1);

  std::vector<float> grad_values(6);
  std::iota(grad_values.begin(), grad_values.end(), 0.0f);
  auto grad_output = std::make_shared<Tensor>(
      grad_values.data(), outputs[0]->Dims(), DataType::kFLOAT32, GetDevice());
  auto grad_inputs = concat->Backward({grad_output});
  ASSERT_EQ(grad_inputs.size(), 2);
  test::ExpectTensorFloatEqual(grad_inputs[0], {0.0f, 1.0f, 3.0f, 4.0f});
  test::ExpectTensorFloatEqual(grad_inputs[1], {2.0f, 5.0f});
}

INFINI_TRAIN_REGISTER_TEST(AutogradTransformBackwardTest);
