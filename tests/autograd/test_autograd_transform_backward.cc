#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradTransformBackwardTest
    : public infini_train::test::InfiniTrainTest {};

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

TEST_P(AutogradTransformBackwardTest, TransposeViewMulAccumulatesGradients) {
  if (IsAccelerator()) {
    GTEST_SKIP() << "TransposeView is supported on CPU";
  }
  const float input_values[]{0, 1, 2, 3, 4, 5};
  const float weight_values[]{1, 2, 3, 4, 5, 6};
  auto input =
      std::make_shared<Tensor>(input_values, std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice())
          ->RequiresGrad();
  auto weights =
      std::make_shared<Tensor>(weight_values, std::vector<int64_t>{3, 2},
                               DataType::kFLOAT32, GetDevice())
          ->RequiresGrad();

  auto forward_backward = [&] {
    auto view = input->TransposeView(0, 1);
    EXPECT_EQ(view->RawDataPtr(), input->DataPtr());
    auto product = view->Mul(weights);
    test::ExpectTensorFloatEqual(product, {0, 6, 3, 16, 10, 30});
    auto loss = product->Sum(1)->Sum(0);
    test::ExpectTensorFloatEqual(loss, 65.0f);
    loss->Backward();
  };

  forward_backward();
  ASSERT_NE(input->grad(), nullptr);
  EXPECT_TRUE(input->grad()->IsContiguous());
  test::ExpectTensorFloatEqual(input->grad(), {1, 3, 5, 2, 4, 6});
  test::ExpectTensorFloatEqual(weights->grad(), {0, 3, 1, 4, 2, 5});

  forward_backward();
  test::ExpectTensorFloatEqual(input->grad(), {2, 6, 10, 4, 8, 12});
  test::ExpectTensorFloatEqual(weights->grad(), {0, 6, 2, 8, 4, 10});
}

TEST_P(AutogradTransformBackwardTest, MulBroadcastsTransposeView) {
  if (IsAccelerator()) {
    GTEST_SKIP() << "TransposeView is supported on CPU";
  }
  const float input_values[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  const float weight_values[]{1, 2, 3, 4, 5, 6};
  auto input =
      std::make_shared<Tensor>(input_values, std::vector<int64_t>{2, 3, 2},
                               DataType::kFLOAT32, GetDevice())
          ->RequiresGrad();
  auto weights =
      std::make_shared<Tensor>(weight_values, std::vector<int64_t>{2, 3},
                               DataType::kFLOAT32, GetDevice())
          ->RequiresGrad();

  auto product = input->Mul(weights->TransposeView(0, 1));
  test::ExpectTensorFloatEqual(product,
                               {1, 8, 6, 20, 15, 36, 7, 32, 18, 50, 33, 72});
  auto loss = product->Sum(2)->Sum(1)->Sum(0);
  test::ExpectTensorFloatEqual(loss, 298.0f);
  loss->Backward();
  test::ExpectTensorFloatEqual(input->grad(),
                               {1, 4, 2, 5, 3, 6, 1, 4, 2, 5, 3, 6});
  test::ExpectTensorFloatEqual(weights->grad(), {8, 12, 16, 10, 14, 18});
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
