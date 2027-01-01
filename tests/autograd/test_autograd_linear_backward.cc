#include <stddef.h>
#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/tensor_view_options.h"
#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradLinearBackwardTest : public infini_train::test::InfiniTrainTest {
 protected:
  size_t CastCount() {
    size_t count = 0;
    for (const auto &entry : GetStrideFeedback()) {
      if (entry.kernel == "Cast" && entry.operand == 0 &&
          entry.device == GetDevice().type()) {
        count += entry.count;
      }
    }
    return count;
  }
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

TEST_P(AutogradLinearBackwardTest, LinearWithPaddedInputAndTransposedWeight) {
  const float x[] = {90, 1, 2, 3, 91, 4, 5, 6};
  const float w[] = {1, 2, 0, 3, -1, 1};
  const float b[] = {1, -2};
  const float dy[] = {1, 2, -1, 3};
  const auto device = GetDevice();
  auto input_base = std::make_shared<Tensor>(x, std::vector<int64_t>{2, 4},
                                             DataType::kFLOAT32, device);
  auto weight_base = std::make_shared<Tensor>(w, std::vector<int64_t>{3, 2},
                                              DataType::kFLOAT32, device);
  auto bias = std::make_shared<Tensor>(b, std::vector<int64_t>{2},
                                       DataType::kFLOAT32, device);
  input_base->set_requires_grad(true);
  weight_base->set_requires_grad(true);
  bias->set_requires_grad(true);
  auto input = input_base->Narrow(1, 1, 3);
  auto weight = weight_base->Transpose(0, 1);
  ASSERT_FALSE(input->IsContiguous());
  ASSERT_EQ(input->StorageOffset(), 1);
  ASSERT_FALSE(weight->IsContiguous());

  auto output =
      std::make_shared<autograd::Linear>()->Apply({input, weight, bias})[0];
  ASSERT_EQ(output->Dims(), (std::vector<int64_t>{2, 2}));
  test::ExpectTensorFloatEqual(output, {-1, 9, -1, 27});
  output->Backward(
      std::make_shared<Tensor>(dy, output->Dims(), DataType::kFLOAT32, device));

  test::ExpectTensorFloatEqual(input_base->grad(), {0, 5, 6, 1, 0, 5, 9, 4});
  test::ExpectTensorFloatEqual(weight_base->grad(), {-3, 14, -3, 19, -3, 24});
  test::ExpectTensorFloatEqual(bias->grad(), {0, 5});
}

TEST_P(AutogradLinearBackwardTest, AutocastPreservesAccumulatedWeightGradient) {
  const auto device = GetDevice();
  const float data[] = {0, 1, 2, 0, 3, 4};
  auto storage = std::make_shared<Tensor>(data, std::vector<int64_t>{2, 3},
                                          DataType::kFLOAT32, device);
  auto weight = storage->Narrow(1, 1, 2);
  weight->set_requires_grad(true);
  weight->set_sequence_parallel(true);
  weight->set_is_expert_parallel(true);
  auto grad =
      std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32, device);
  grad->Fill(7.f);
  weight->set_grad(grad);
  auto compute = weight;
  AutocastContext context{true, device.type(), DataType::kBFLOAT16};
  const auto before = CastCount();
  context.Autocast("Linear", compute);
  if (view_options::StrideFeedback()) {
    EXPECT_EQ(CastCount() - before, view_options::AutocastDataOnly() ? 1u : 2u);
  }
  ASSERT_EQ(compute->Dtype(), DataType::kBFLOAT16);
  EXPECT_TRUE(compute->requires_grad());
  EXPECT_TRUE(compute->sequence_parallel());
  EXPECT_TRUE(compute->is_expert_parallel());
  EXPECT_EQ(compute->grad() == nullptr, view_options::AutocastDataOnly());
  test::ExpectTensorFloatEqual(
      std::make_shared<Tensor>(compute->To(DataType::kFLOAT32)), {1, 2, 3, 4});

  // An explicit conversion must continue to convert both data and gradients.
  auto converted = weight->To(DataType::kBFLOAT16);
  ASSERT_NE(converted.grad(), nullptr);
  EXPECT_EQ(converted.grad()->Dtype(), DataType::kBFLOAT16);
  EXPECT_EQ(weight->grad().get(), grad.get());
  test::ExpectTensorFloatEqual(grad, {7, 7, 7, 7});
  if (device.IsCUDA()) {
    auto x =
        std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32, device);
    x->Fill(1.f);
    AutocastGuard guard(context);
    auto y = std::make_shared<autograd::Linear>()->Apply({x, weight})[0];
    auto dy = std::make_shared<Tensor>(y->Dims(), y->Dtype(), device);
    dy->Fill(1.f);
    y->Backward(dy);
    EXPECT_EQ(weight->grad().get(), grad.get());
    test::ExpectTensorFloatEqual(grad, {9, 9, 9, 9});
  }
}

TEST_P(AutogradLinearBackwardTest, Bf16GemmsKeepFullPrecisionBiasGradient) {
  const auto device = GetDevice();
  if (!device.IsCUDA()) {
    GTEST_SKIP() << "CUDA mixed-precision Linear backward";
  }
  const float x[] = {1, 2, 3, 4, 5, 6};
  const float w[] = {1, 0, -1, 2, 3, 1};
  auto input = std::make_shared<Tensor>(x, std::vector<int64_t>{2, 3},
                                        DataType::kFLOAT32, device);
  auto weight = std::make_shared<Tensor>(w, std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, device);
  auto bias = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                       DataType::kFLOAT32, device, true);
  input->set_requires_grad(true);
  weight->set_requires_grad(true);
  bias->Fill(0.0f);
  auto fn = std::make_shared<autograd::Linear>();
  {
    AutocastGuard guard(device.type(), DataType::kBFLOAT16);
    auto output = fn->Apply({input, weight, bias});
    ASSERT_EQ(output[0]->Dtype(), DataType::kBFLOAT16);
  }

  // 1 + delta rounds to 1 in BF16. Only the FP32 bias sum retains delta.
  constexpr float delta = 1.0f / 1024;
  const float dy[] = {90, 1 + delta, 2, 91, -1, 3};
  auto base = std::make_shared<Tensor>(dy, std::vector<int64_t>{2, 3},
                                       DataType::kFLOAT32, device);
  auto grad = base->Narrow(1, 1, 2);
  ASSERT_FALSE(grad->IsContiguous());
  const auto before = CastCount();
  auto grads = fn->Backward({grad});
  if (before > 0) {
    EXPECT_EQ(CastCount() - before,
              view_options::ReuseLinearGradCast() ? 1u : 2u);
  }
  ASSERT_EQ(grads.size(), 3);
  test::ExpectTensorFloatEqual(grads[0], {5, 6, 1, 5, 9, 4});
  test::ExpectTensorFloatEqual(grads[1], {-3, -3, -3, 14, 19, 24});
  test::ExpectTensorFloatEqual(grads[2], {delta, 5});
}

INFINI_TRAIN_REGISTER_TEST(AutogradLinearBackwardTest);
