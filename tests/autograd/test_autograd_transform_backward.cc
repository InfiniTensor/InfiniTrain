#include <stddef.h>
#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout_dispatch.h"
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

namespace {
template <typename Join>
void CheckSharedJoin(Device device, const std::vector<float> &values,
                     const std::vector<float> &dx,
                     const std::vector<float> &dy) {
  LayoutGuard guard({true, false, nullptr, true});
  const float left[] = {1, 2};
  const float right[] = {3, 4};
  const float weights[] = {1, 2, 3, 4, 5, 6};
  const std::vector<int64_t> shape{1, 2};
  auto x = std::make_shared<Tensor>(left, shape, DataType::kFLOAT32, device)
               ->RequiresGrad();
  auto y = std::make_shared<Tensor>(right, shape, DataType::kFLOAT32, device)
               ->RequiresGrad();
  {
    // An exception on the last borrow must release both preceding leases.
    auto borrowed = y->ReadLayout();
    EXPECT_THROW(std::make_shared<Join>(-1)->Apply({x, x, y}),
                 std::logic_error);
  }
  auto join = std::make_shared<Join>(-1);
  auto out = join->Apply({x, y, x}).at(0);
  test::ExpectTensorFloatEqual(out, values);
  EXPECT_FALSE(x->HasExternalWriter());
  EXPECT_FALSE(y->HasExternalWriter());
  EXPECT_FALSE(out->HasExternalWriter());
  auto seed = std::make_shared<Tensor>(weights, out->Dims(), DataType::kFLOAT32,
                                       device);
  auto grads = join->Backward({seed});
  ASSERT_EQ(grads.size(), 3);
  EXPECT_FALSE(seed->HasExternalWriter());
  for (const auto &grad : grads) EXPECT_FALSE(grad->HasExternalWriter());
  out->Mul(out)->Backward(seed);
  ASSERT_TRUE(x->grad());
  ASSERT_TRUE(y->grad());
  test::ExpectTensorFloatEqual(x->grad(), dx);
  test::ExpectTensorFloatEqual(y->grad(), dy);
  test::ExpectTensorFloatEqual(seed, {1, 2, 3, 4, 5, 6});

  for (auto dtype :
       {DataType::kFLOAT16, DataType::kBFLOAT16, DataType::kFLOAT64}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    auto a = x->Detach()->Cast(dtype)->RequiresGrad();
    auto b = y->Detach()->Cast(dtype)->RequiresGrad();
    auto result = std::make_shared<Join>(-1)->Apply({a, b, a}).at(0);
    EXPECT_EQ(result->Dtype(), dtype);
    test::ExpectTensorFloatEqual(result->Detach()->Cast(DataType::kFLOAT32),
                                 values);
    result->Mul(result)->Backward(seed->Cast(dtype));
    ASSERT_TRUE(a->grad());
    ASSERT_TRUE(b->grad());
    EXPECT_EQ(a->grad()->Dtype(), dtype);
    EXPECT_EQ(b->grad()->Dtype(), dtype);
    test::ExpectTensorFloatEqual(a->grad()->Cast(DataType::kFLOAT32), dx);
    test::ExpectTensorFloatEqual(b->grad()->Cast(DataType::kFLOAT32), dy);
  }
}
}  // namespace

TEST_P(AutogradTransformBackwardTest, ReviewStackTracksRepeatedInputs) {
  CheckSharedJoin<autograd::Stack>(GetDevice(), {1, 3, 1, 2, 4, 2}, {8, 40},
                                   {12, 40});
}

TEST_P(AutogradTransformBackwardTest, ReviewConcatTracksRepeatedInputs) {
  CheckSharedJoin<autograd::Concat>(GetDevice(), {1, 2, 3, 4, 1, 2}, {12, 32},
                                    {18, 32});
}

INFINI_TRAIN_REGISTER_TEST(AutogradTransformBackwardTest);
