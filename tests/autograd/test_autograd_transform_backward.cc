#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/layout_internal.h"
#include "tests/common/layout_test_support.h"
#include "tests/common/test_utils.h"

using namespace infini_train;

class AutogradTransformBackwardTest
    : public infini_train::test::InfiniTrainTest {};

namespace {

// Free a same-sized allocation on the current stream just before backward.
void RecycleDirtyBuffer(const std::vector<int64_t> &dims, Device device) {
  auto dirty = std::make_shared<Tensor>(dims, DataType::kFLOAT32, device);
  dirty->Fill(-99.0f);
}

}  // namespace

TEST_P(AutogradTransformBackwardTest, TransposeBackward) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice(), true);
  a->Fill(1.0f);
  auto transpose_fn = std::make_shared<autograd::Transpose>(0, 1);
  auto result = transpose_fn->Apply({a});
  const float values[]{1, 2, 3, 4, 5, 6};
  auto grad = std::make_shared<Tensor>(values, result[0]->Dims(),
                                       DataType::kFLOAT32, GetDevice());
  RecycleDirtyBuffer(a->Dims(), GetDevice());
  auto grad_inputs = transpose_fn->Backward({grad});
  ASSERT_EQ(grad_inputs.size(), 1);
  EXPECT_EQ(grad_inputs[0]->Dims(), a->Dims());
  test::ExpectTensorFloatEqual(grad_inputs[0], {1, 3, 5, 2, 4, 6});
}

TEST_P(AutogradTransformBackwardTest, TriangularGradientsOverwriteBothHalves) {
  const std::vector<int64_t> dims{2, 3};
  const float values[]{1, 2, 3, 4, 5, 6};
  auto grad =
      std::make_shared<Tensor>(values, dims, DataType::kFLOAT32, GetDevice());
  RecycleDirtyBuffer(dims, GetDevice());
  test::ExpectTensorFloatEqual(autograd::Tril(0).Backward({grad})[0],
                               {1, 0, 0, 4, 5, 0});
  RecycleDirtyBuffer(dims, GetDevice());
  test::ExpectTensorFloatEqual(autograd::Triu(1).Backward({grad})[0],
                               {0, 2, 3, 0, 0, 6});
}

TEST_P(AutogradTransformBackwardTest, EmptyTriangularForwardAndBackward) {
  auto empty = std::make_shared<Tensor>(std::vector<int64_t>{2, 0},
                                        DataType::kFLOAT32, GetDevice());
  autograd::Tril lower(0);
  autograd::Triu upper(0);
  EXPECT_EQ(lower.Forward({empty})[0]->Dims(), empty->Dims());
  EXPECT_EQ(upper.Forward({empty})[0]->Dims(), empty->Dims());
  EXPECT_EQ(lower.Backward({empty})[0]->Dims(), empty->Dims());
  EXPECT_EQ(upper.Backward({empty})[0]->Dims(), empty->Dims());
}

TEST_P(AutogradTransformBackwardTest, MaskBackwardOverwritesBroadcastGradient) {
  const std::vector<int64_t> dims{2, 3};
  const float values[]{1, 2, 3, 4, 5, 6};
  auto grad =
      std::make_shared<Tensor>(values, dims, DataType::kFLOAT32, GetDevice());
  const auto check = [&](const std::vector<float> &mask_values,
                         const std::vector<float> &expected) {
    const std::vector<int64_t> mask_dims{
        static_cast<int64_t>(mask_values.size())};
    auto mask = std::make_shared<Tensor>(mask_values.data(), mask_dims,
                                         DataType::kFLOAT32, GetDevice());
    RecycleDirtyBuffer(dims, GetDevice());
    auto result = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {GetDevice().type(), "MaskBackward"}, grad, mask);
    test::ExpectTensorFloatEqual(result, expected);
  };
  check({1, 0, 1}, {0, 2, 0, 0, 5, 0});
  // Stride-aware kernels also accept masks aligned to the leading axes.
  if (test::MissingLayoutSupport(GetDevice(),
                                 {test::StridedRead("MaskBackward", 1)})
          .empty()) {
    check({0, 1}, {1, 2, 3, 0, 0, 0});
  }
}

TEST_P(AutogradTransformBackwardTest, EmptyMaskBackward) {
  REQUIRE_LAYOUT_SUPPORT({"MaskBackward"});
  auto mask = std::make_shared<Tensor>(std::vector<int64_t>{0},
                                       DataType::kFLOAT32, GetDevice());
  const std::vector<int64_t> shapes[] = {{0, 3}, {2, 0}};
  for (const auto &dims : shapes) {
    auto grad = std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
    auto result = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {GetDevice().type(), "MaskBackward"}, grad, mask);
    EXPECT_EQ(result->Dims(), dims);
  }
}

TEST_P(AutogradTransformBackwardTest, RepeatInterleaveBackwardOverwritesInput) {
  const std::vector<int64_t> dims{2, 2};
  const float values[]{1, 2, 3, 4, 5, 6, 7, 8};
  auto grad = std::make_shared<Tensor>(values, std::vector<int64_t>{4, 2},
                                       DataType::kFLOAT32, GetDevice());
  const auto backward = [&](const std::shared_ptr<Tensor> &grad_output,
                            const std::vector<int64_t> &input_dims) {
    return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {GetDevice().type(), "RepeatInterleaveBackward"}, grad_output,
        input_dims, int64_t{0});
  };
  RecycleDirtyBuffer(dims, GetDevice());
  test::ExpectTensorFloatEqual(backward(grad, dims), {4, 6, 12, 14});

  const std::vector<int64_t> empty_dims{0, 2};
  auto empty =
      std::make_shared<Tensor>(empty_dims, DataType::kFLOAT32, GetDevice());
  RecycleDirtyBuffer(dims, GetDevice());
  test::ExpectTensorFloatEqual(backward(empty, dims), {0, 0, 0, 0});
  EXPECT_EQ(backward(empty, empty_dims)->Dims(), empty_dims);
}

TEST_P(AutogradTransformBackwardTest, SplitBackwardValues) {
  auto input = std::make_shared<Tensor>(std::vector<int64_t>{2, 5},
                                        DataType::kFLOAT32, GetDevice(), true);
  input->Fill(1.0f);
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
  a->Fill(1.0f);
  b->Fill(2.0f);
  auto stack = std::make_shared<autograd::Stack>(1);
  auto outputs = stack->Apply({a, b});
  ASSERT_EQ(outputs.size(), 1);

  std::vector<float> grad_values(12);
  std::iota(grad_values.begin(), grad_values.end(), 0.0f);
  auto grad_output = std::make_shared<Tensor>(
      grad_values.data(), outputs[0]->Dims(), DataType::kFLOAT32, GetDevice());
  const auto before = TensorBuffer::AllocationCount();
  auto grad_inputs = stack->Backward({grad_output});
  if (detail::UseLayoutViews(*grad_output)) {
    EXPECT_EQ(TensorBuffer::AllocationCount(), before);
    for (const auto &grad : grad_inputs)
      EXPECT_EQ(grad->Storage(), grad_output->Storage());
  }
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
  a->Fill(1.0f);
  b->Fill(2.0f);
  auto concat = std::make_shared<autograd::Concat>(1);
  auto outputs = concat->Apply({a, b});
  ASSERT_EQ(outputs.size(), 1);

  std::vector<float> grad_values(6);
  std::iota(grad_values.begin(), grad_values.end(), 0.0f);
  auto grad_output = std::make_shared<Tensor>(
      grad_values.data(), outputs[0]->Dims(), DataType::kFLOAT32, GetDevice());
  const auto before = TensorBuffer::AllocationCount();
  auto grad_inputs = concat->Backward({grad_output});
  if (detail::UseLayoutViews(*grad_output)) {
    EXPECT_EQ(TensorBuffer::AllocationCount(), before);
    for (const auto &grad : grad_inputs)
      EXPECT_EQ(grad->Storage(), grad_output->Storage());
  }
  ASSERT_EQ(grad_inputs.size(), 2);
  test::ExpectTensorFloatEqual(grad_inputs[0], {0.0f, 1.0f, 3.0f, 4.0f});
  test::ExpectTensorFloatEqual(grad_inputs[1], {2.0f, 5.0f});
}

TEST_P(AutogradTransformBackwardTest, MaskedFillDetectsMaskAliasMutation) {
  const std::vector<int64_t> dims{2, 2};
  auto input = std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice(),
                                        /*requires_grad=*/true);
  const std::vector<float> mask_values{1, 0, 0, 1};
  auto mask = std::make_shared<Tensor>(mask_values.data(), dims,
                                       DataType::kFLOAT32, GetDevice());
  auto grad = std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
  input->Fill(2.0f);
  grad->Fill(1.0f);
  input->MaskedFill(mask, -1.0f)->Backward(grad);
  test::ExpectTensorFloatEqual(input->grad(), {0, 1, 1, 0});

  auto output = input->MaskedFill(mask, -1.0f);
  auto alias = mask->View({4});
  ASSERT_EQ(alias->Storage(), mask->Storage());
  alias->Fill(1.0f);
  EXPECT_THROW(output->Backward(grad), std::runtime_error);
}

TEST_P(AutogradTransformBackwardTest, MaskedFillReleasesHookSavedMask) {
  const std::vector<int64_t> dims{2};
  auto input = std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice(),
                                        /*requires_grad=*/true);
  input->Fill(2.0f);
  const float mask_values[]{1, 0};
  auto mask = std::make_shared<Tensor>(mask_values, dims, DataType::kFLOAT32,
                                       GetDevice());
  std::weak_ptr<Tensor> weak_mask = mask;
  bool packed_mask = false;
  std::shared_ptr<Tensor> output;
  {
    autograd::FunctionCtx::SavedTensorHooksGuard guard({
        [&](const std::shared_ptr<Tensor> &saved) {
          packed_mask = saved.get() == mask.get();
          return saved;
        },
        [](const std::shared_ptr<void> &state) {
          return std::static_pointer_cast<Tensor>(state);
        },
    });
    output = input->MaskedFill(mask, -1.0f);
  }
  ASSERT_TRUE(packed_mask);
  mask.reset();
  EXPECT_FALSE(weak_mask.expired());
  auto grad = std::make_shared<Tensor>(dims, DataType::kFLOAT32, GetDevice());
  grad->Fill(1.0f);
  output->Backward(grad);
  EXPECT_TRUE(weak_mask.expired());
  test::ExpectTensorFloatEqual(input->grad(), {0, 1});
}

INFINI_TRAIN_REGISTER_TEST(AutogradTransformBackwardTest);
