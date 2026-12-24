#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/loss.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradLinearBackwardTest : public infini_train::test::InfiniTrainTest {
};

TEST_P(AutogradLinearBackwardTest, LinearBackward) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(1.0f);
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{4, 3},
                                         DataType::kFLOAT32, GetDevice(), true);
  weight->Fill(1.0f);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{4},
                                       DataType::kFLOAT32, GetDevice(), true);
  bias->Fill(0.0f);
  auto linear_fn = std::make_shared<autograd::Linear>();
  auto result = linear_fn->Apply({input, weight, bias});
  const float grad_values[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  auto grad = std::make_shared<Tensor>(grad_values, std::vector<int64_t>{2, 4},
                                       DataType::kFLOAT32, GetDevice());
  auto grad_inputs = linear_fn->Backward({grad});
  ASSERT_EQ(grad_inputs.size(), 3);
  ASSERT_NE(grad_inputs[2], nullptr);

  auto bias_grad_cpu = grad_inputs[2]->To(Device());
  core::GetDeviceGuardImpl(GetDevice().type())->SynchronizeDevice(GetDevice());
  const auto *bias_grad = static_cast<const float *>(bias_grad_cpu.DataPtr());
  const float expected_bias_grad[] = {6.0f, 8.0f, 10.0f, 12.0f};
  for (int idx = 0; idx < 4; ++idx) {
    EXPECT_FLOAT_EQ(bias_grad[idx], expected_bias_grad[idx]);
  }
}

TEST_P(AutogradLinearBackwardTest, LinearBackwardNoBias) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(1.0f);
  auto weight = std::make_shared<Tensor>(std::vector<int64_t>{4, 3},
                                         DataType::kFLOAT32, GetDevice(), true);
  weight->Fill(1.0f);
  auto linear_fn = std::make_shared<autograd::Linear>();
  auto result = linear_fn->Apply({input, weight});
  auto grad = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                       DataType::kFLOAT32, GetDevice(), true);
  grad->Fill(1.0f);
  auto grad_inputs = linear_fn->Backward({grad});
  EXPECT_EQ(grad_inputs.size(), 2);
}

TEST_P(AutogradLinearBackwardTest, RawLinearSupportsBothWeightLayouts) {
  const float x[] = {1, 2, 3, 4, 5, 6};
  const float w[] = {1, 0, -1, 2, 3, 1};
  const float wt[] = {1, 2, 0, 3, -1, 1};
  const float b[] = {1, -2};
  const float dy[] = {1, 2, -1, 3};
  auto input = std::make_shared<Tensor>(x, std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, GetDevice());
  auto bias = std::make_shared<Tensor>(b, std::vector<int64_t>{2},
                                       DataType::kFLOAT32, GetDevice());
  auto grad = std::make_shared<Tensor>(dy, std::vector<int64_t>{2, 2},
                                       DataType::kFLOAT32, GetDevice());
  for (bool transpose : {true, false}) {
    SCOPED_TRACE(transpose);
    const auto weight_dims =
        transpose ? std::vector<int64_t>{2, 3} : std::vector<int64_t>{3, 2};
    auto weight = std::make_shared<Tensor>(transpose ? w : wt, weight_dims,
                                           DataType::kFLOAT32, GetDevice());
    test::ExpectTensorFloatEqual(
        autograd::linear::Forward(input, weight, transpose, bias),
        std::vector<float>{-1, 9, -1, 27});
    test::ExpectTensorFloatEqual(
        autograd::linear::Forward(input, weight, transpose),
        std::vector<float>{-2, 11, -2, 29});
    test::ExpectTensorFloatEqual(
        autograd::linear::BackwardInput(weight, grad, transpose, 3, 2,
                                        input->Dims()),
        std::vector<float>{5, 6, 1, 5, 9, 4});
    auto grad_weight =
        autograd::linear::BackwardWeight(input, grad, transpose, 3, 2);
    EXPECT_EQ(grad_weight->Dims(), weight_dims);
    test::ExpectTensorFloatEqual(
        grad_weight, transpose ? std::vector<float>{-3, -3, -3, 14, 19, 24}
                               : std::vector<float>{-3, 14, -3, 19, -3, 24});
  }
  test::ExpectTensorFloatEqual(autograd::linear::BackwardBias(grad, 2),
                               std::vector<float>{0, 5});
}

TEST_P(AutogradLinearBackwardTest, TransposedPaddedInputWeightAndGradient) {
  const float data[]{1, 4, 0, 2, 5, 0, 3, 6, 0};
  const float weights[]{1, 2, 0, 0, 3, 0, -1, 1, 0};
  const float dy[]{1, -1, 0, 2, 3, 0};
  auto col = [&](const float *values, int64_t width) {
    return std::make_shared<Tensor>(values, std::vector<int64_t>{width, 3},
                                    DataType::kFLOAT32, GetDevice())
        ->Narrow(1, 0, 2)
        ->Transpose(0, 1)
        ->Detach()
        ->RequiresGrad();
  };
  auto x = col(data, 3), w = col(weights, 3), g = col(dy, 2);
  g->set_requires_grad(false);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kFLOAT32,
                                    GetDevice(), true);
  b->Fill(0.f);
  auto result = std::make_shared<autograd::Linear>()->Apply({x, w, b})[0];
  test::ExpectTensorFloatEqual(result, {-2, 11, -2, 29});
  result->Backward(g);
  test::ExpectTensorFloatEqual(x->grad(), {5, 6, 1, 5, 9, 4});
  test::ExpectTensorFloatEqual(w->grad(), {-3, -3, -3, 14, 19, 24});
  test::ExpectTensorFloatEqual(b->grad(), {0, 5});
  auto row = x->Narrow(0, 1, 1);
  test::ExpectTensorFloatEqual(
      std::make_shared<autograd::Linear>()->Apply({row, w})[0], {-2, 29});
}

TEST_P(AutogradLinearBackwardTest, CachedWeightVersionsAndAccumulation) {
  if (!GetDevice().IsCUDA()) GTEST_SKIP();
  autograd::LinearWeightCacheGuard cache(true);
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 8},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto w = std::make_shared<Tensor>(std::vector<int64_t>{8, 8},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto dy =
      std::make_shared<Tensor>(x->Dims(), DataType::kBFLOAT16, GetDevice());
  x->Fill(1.f);
  w->Fill(2.f);
  dy->Fill(1.f);
  auto pass = [&](float expected, float accumulated, bool hook) {
    auto fn = std::make_shared<autograd::Linear>();
    bool called = false;
    if (hook)
      fn->RegisterBackwardPostHook([&](autograd::Function *, const auto &inputs,
                                       const auto &) {
        called = true;
        ASSERT_TRUE(inputs.at(1));
        test::ExpectTensorFloatEqual(inputs[1], std::vector<float>(64, 2.f));
      });
    AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
    auto y = fn->Apply({x, w})[0];
    guard.Disable();
    test::ExpectTensorFloatEqual(
        std::make_shared<Tensor>(y->ToData(DataType::kFLOAT32)),
        std::vector<float>(16, expected));
    y->Backward(dy);
    EXPECT_EQ(hook, called);
    test::ExpectTensorFloatEqual(w->grad(),
                                 std::vector<float>(64, accumulated));
  };
  pass(16, 2, false);
  pass(16, 4, false);
  w->Detach()->Fill(1.f);
  pass(8, 6, true);
  auto alias = w->grad()->Detach();
  pass(8, 8, false);
  test::ExpectTensorFloatEqual(alias, std::vector<float>(64, 8.f));
  alias.reset();
  w->MarkGradOverwriteOnNextAccum();
  pass(8, 2, false);
  optimizers::Adam optimizer(std::vector<std::shared_ptr<Tensor>>{w}, 0.5f);
  optimizer.Step();
  optimizer.ZeroGrad();
  pass(4, 2, false);
}

TEST_P(AutogradLinearBackwardTest, ProjectionLossPreservesExternalView) {
  if (!GetDevice().IsCUDA()) GTEST_SKIP();
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 8},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto w = std::make_shared<Tensor>(std::vector<int64_t>{8, 8},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto target = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                         DataType::kINT64, GetDevice());
  x->Fill(1.f);
  w->Fill(2.f);
  target->Fill(0);
  AutocastGuard guard(GetDevice().type(), DataType::kBFLOAT16);
  auto logits = std::make_shared<autograd::Linear>()->Apply({x, w})[0];
  auto alias = logits->Transpose(0, 1)->Detach();
  auto loss = std::make_shared<autograd::BFloat16ProjectionLoss>()->Apply(
      {logits, target})[0];
  guard.Disable();
  logits.reset();
  loss->Backward();
  test::ExpectTensorFloatEqual(
      std::make_shared<Tensor>(alias->Contiguous()->ToData(DataType::kFLOAT32)),
      std::vector<float>(16, 16.f));
  ASSERT_TRUE(w->grad());
}
TEST_P(AutogradLinearBackwardTest, EmptyMatrixAndZeroReductionDimensions) {
  if (!GetDevice().IsCUDA()) GTEST_SKIP();
  auto tensor = [&](std::vector<int64_t> dims) {
    return std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice(),
                                    true);
  };
  auto x = tensor({2, 0}), w = tensor({3, 0}), b = tensor({3});
  b->Fill(5.f);
  auto y = std::make_shared<autograd::Linear>()->Apply({x, w, b})[0];
  test::ExpectTensorFloatEqual(y, 5.f);
  auto dy = tensor({2, 3});
  dy->Fill(1.f);
  y->Backward(dy);
  ASSERT_NE(x->grad(), nullptr);
  ASSERT_NE(w->grad(), nullptr);
  EXPECT_EQ(x->grad()->NumElements(), 0u);
  EXPECT_EQ(w->grad()->NumElements(), 0u);
  test::ExpectTensorFloatEqual(b->grad(), 2.f);
  auto lhs = tensor({2, 3, 0}), rhs = tensor({2, 0, 4});
  auto z = lhs->Matmul(rhs);
  test::ExpectTensorFloatEqual(z, 0.f);
  EXPECT_EQ(tensor({0, 3, 4})->Matmul(tensor({0, 4, 5}))->NumElements(), 0u);
}

INFINI_TRAIN_REGISTER_TEST(AutogradLinearBackwardTest);
