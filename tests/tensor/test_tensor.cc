#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

// ============================================================================
// Op tests - all configured test devices
// ============================================================================

class TensorOpTest : public infini_train::test::InfiniTrainTest {
 protected:
  std::shared_ptr<Tensor> Values(const std::vector<int64_t> &dims,
                                 const std::vector<float> &data) const {
    return std::make_shared<Tensor>(data.data(), dims, DataType::kFLOAT32,
                                    GetDevice());
  }
};

TEST_P(TensorOpTest, StridedSliceAndCast) {
  if (!GetDevice().IsCUDA() && !GetDevice().IsCPU()) GTEST_SKIP();
  auto x = Values({2, 6}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  auto s = x->Slice(1, 1, 6, 2);
  EXPECT_EQ(s->StorageOffset(), 1);
  EXPECT_EQ(s->Strides(), (std::vector<int64_t>{6, 2}));
  EXPECT_TRUE(s->View({2, 3, 1})->SharesStorageWith(*x));
  auto y = s->Transpose(0, 1);
  EXPECT_TRUE(y->SharesStorageWith(*x));
  test::ExpectTensorFloatEqual(y->Neg(), {-2, -8, -4, -10, -6, -12});
  test::ExpectTensorFloatEqual(y->Add(y), {4, 16, 8, 20, 12, 24});
  auto bf = std::make_shared<Tensor>(y->To(DataType::kBFLOAT16));
  test::ExpectTensorFloatEqual(
      std::make_shared<Tensor>(bf->To(DataType::kFLOAT32)),
      {2, 8, 4, 10, 6, 12});
  y->Fill(7);
  test::ExpectTensorFloatEqual(x, {1, 7, 3, 7, 5, 7, 7, 7, 9, 7, 11, 7});
}

TEST_P(TensorOpTest, OverlappingSlicesUseSnapshot) {
  if (!GetDevice().IsCUDA() && !GetDevice().IsCPU()) GTEST_SKIP();
  auto x = Values({2, 4}, {1, 2, 3, 4, 5, 6, 7, 8});
  x->Slice(1, 1, 4, 1)->CopyFrom(x->Slice(1, 0, 3, 1));
  test::ExpectTensorFloatEqual(x, {1, 1, 2, 3, 5, 5, 6, 7});
}

TEST_P(TensorOpTest, StridedSliceGradient) {
  if (!GetDevice().IsCUDA() && !GetDevice().IsCPU()) GTEST_SKIP();
  auto x = Values({2, 6}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  x->RequiresGrad();
  x->Slice(1, 1, 6, 2)
      ->Transpose(0, 1)
      ->Backward(Values({3, 2}, {1, 2, 3, 4, 5, 6}));
  test::ExpectTensorFloatEqual(x->grad(), {0, 1, 0, 3, 0, 5, 0, 2, 0, 4, 0, 6});
}

TEST_P(TensorOpTest, InterleavedBatchMatmul) {
  if (!GetDevice().IsCUDA()) GTEST_SKIP();
  auto x = Values({2, 2, 2, 1}, {1, 2, 3, 4, 5, 6, 7, 8});
  x->RequiresGrad();
  auto a = x->Transpose(1, 2);
  auto y = a->Matmul(a->Transpose(2, 3));
  test::ExpectTensorFloatEqual(
      y, {1, 3, 3, 9, 4, 8, 8, 16, 25, 35, 35, 49, 36, 48, 48, 64});
  y->Backward(
      Values({2, 2, 2, 2}, {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}));
  test::ExpectTensorFloatEqual(x->grad(), {8, 12, 8, 12, 24, 28, 24, 28});
}

TEST_P(TensorOpTest, MiddleAxisSliceBackward) {
  if (!GetDevice().IsCUDA() && !GetDevice().IsCPU()) GTEST_SKIP();
  auto x = Values({2, 3, 2}, std::vector<float>(12, 0));
  x->RequiresGrad();
  auto grad = Values({2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8})->Transpose(0, 1);
  x->Slice(1, 0, 3, 2)->Backward(grad);
  test::ExpectTensorFloatEqual(x->grad(), {1, 2, 0, 0, 5, 6, 3, 4, 0, 0, 7, 8});
}

TEST_P(TensorOpTest, BroadcastMulBothReductions) {
  if (!GetDevice().IsCUDA()) GTEST_SKIP();
  auto x = Values({2, 3}, {1, 2, 3, 4, 5, 6})->RequiresGrad();
  auto scale = Values({2, 1}, {2, 3})->RequiresGrad();
  auto w = Values({3}, {4, 5, 6})->RequiresGrad();
  auto y = x->Mul(scale)->Mul(w);
  y->Backward(Values({2, 3}, {1, 2, 3, 1, 2, 3}));
  test::ExpectTensorFloatEqual(x->grad(), {8, 20, 36, 12, 30, 54});
  test::ExpectTensorFloatEqual(scale->grad(), {78, 174});
  test::ExpectTensorFloatEqual(w->grad(), {14, 38, 72});
}

TEST_P(TensorOpTest, PackedRotaryAndRepeatedKeyGradient) {
  if (!GetDevice().IsCUDA()) GTEST_SKIP();
  using Tensors = std::vector<std::shared_ptr<Tensor>>;
  auto x = Values({1, 2, 8},
                  {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
  auto freq = Values({2, 1, 2}, {1, 0, 0, 1});
  auto device = GetDevice().type();
  auto heads = Dispatcher::Instance().Call<Tensors>(
      {device, "RotaryPackedForward"}, x, freq, 2, 1, 2);
  test::ExpectTensorFloatEqual(heads[0], {1, 2, -10, 9, 3, 4, -12, 11});
  test::ExpectTensorFloatEqual(heads[1], {5, 6, -14, 13, 5, 6, -14, 13});
  test::ExpectTensorFloatEqual(heads[2], {7, 8, 15, 16, 7, 8, 15, 16});
  auto dy = Values({1, 2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8})->Transpose(2, 3);
  auto grad = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RotaryPackedBackward"}, Tensors{dy, dy, dy}, freq, 2, 1, 2);
  test::ExpectTensorFloatEqual(
      grad, {1, 3, 5, 7, 6, 10, 6, 10, 4, -2, 8, -6, 12, -8, 8, 12});
}

TEST_P(TensorOpTest, LinearOnPitchedInputAndTransposedWeight) {
  if (!GetDevice().IsCUDA()) GTEST_SKIP();
  auto x = Values({2, 3}, {1, 2, 9, 3, 4, 9});
  auto w = Values({2, 2}, {1, 2, 3, 4});
  x->RequiresGrad();
  w->RequiresGrad();
  auto y = std::make_shared<autograd::Linear>()->Apply(
      {x->Slice(1, 0, 2, 1), w->Transpose(0, 1)})[0];
  test::ExpectTensorFloatEqual(y, {7, 10, 15, 22});
  y->Backward(Values({2, 2}, {1, 2, 3, 4}));
  test::ExpectTensorFloatEqual(x->grad(), {5, 11, 0, 11, 25, 0});
  test::ExpectTensorFloatEqual(w->grad(), {10, 14, 14, 20});
}

TEST_P(TensorOpTest, MatmulAllocatesOutputs) {
  auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{3, 4},
                                    DataType::kFLOAT32, GetDevice());
  auto c = std::make_shared<Tensor>(std::vector<int64_t>{2, 4},
                                    DataType::kFLOAT32, GetDevice());
  EXPECT_NE(a->DataPtr(), nullptr);
  EXPECT_NE(b->DataPtr(), nullptr);
  EXPECT_NE(c->DataPtr(), nullptr);
}

TEST_P(TensorOpTest, Detach) {
  auto tensor = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                         DataType::kFLOAT32, GetDevice(), true);
  tensor->set_is_leaf(false);
  tensor->set_output_idx(3);

  auto data = tensor->Detach();

  EXPECT_NE(data.get(), tensor.get());
  EXPECT_EQ(data->DataPtr(), tensor->DataPtr());
  EXPECT_EQ(data->Dims(), tensor->Dims());
  EXPECT_EQ(data->Dtype(), tensor->Dtype());
  EXPECT_EQ(data->GetDevice(), tensor->GetDevice());
  EXPECT_FALSE(data->requires_grad());
  EXPECT_TRUE(data->is_leaf());
  EXPECT_EQ(data->grad_fn(), nullptr);
  EXPECT_EQ(data->output_idx(), 0);
}

TEST_P(TensorOpTest, NarrowPermuteAndReshape) {
  if (!GetDevice().IsCPU() && !GetDevice().IsCUDA()) GTEST_SKIP();
  auto x = Values({2, 3, 2}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  x->RequiresGrad();
  auto y = x->Narrow(-2, -2, 2)->Permute({1, -1, 0});
  EXPECT_TRUE(y->SharesStorageWith(*x));
  EXPECT_EQ(y->Strides(), (std::vector<int64_t>{2, 1, 6}));
  EXPECT_EQ(y->StorageOffset(), 2);
  auto view = y->View({-1, 2});
  EXPECT_TRUE(view->SharesStorageWith(*x));
  auto z = view->Reshape({2, -1});
  EXPECT_FALSE(z->SharesStorageWith(*x));
  test::ExpectTensorFloatEqual(z, {3, 9, 4, 10, 5, 11, 6, 12});
  z->Backward(Values({2, 4}, {1, 2, 3, 4, 5, 6, 7, 8}));
  test::ExpectTensorFloatEqual(x->grad(), {0, 0, 1, 3, 5, 7, 0, 0, 2, 4, 6, 8});
}

TEST_P(TensorOpTest, ExpandReducesMultipleBroadcastAxes) {
  if (!GetDevice().IsCPU() && !GetDevice().IsCUDA()) GTEST_SKIP();
  auto x = Values({1, 2, 1}, {2, 7});
  x->RequiresGrad();
  auto y = x->Expand({2, 3, -1, 2});
  EXPECT_TRUE(y->SharesStorageWith(*x));
  EXPECT_EQ(y->Strides(), (std::vector<int64_t>{0, 0, 1, 0}));
  test::ExpectTensorFloatEqual(y->Add(y),
                               {4, 4, 14, 14, 4, 4, 14, 14, 4, 4, 14, 14,
                                4, 4, 14, 14, 4, 4, 14, 14, 4, 4, 14, 14});
  y->Backward(
      Values({2, 3, 2, 2}, {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                            13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24}));
  test::ExpectTensorFloatEqual(x->grad(), {138, 162});
  y->Fill(5);
  test::ExpectTensorFloatEqual(x, {5, 5});
}

TEST_P(TensorOpTest, ChunkUnusedOutputsAndTail) {
  if (!GetDevice().IsCPU() && !GetDevice().IsCUDA()) GTEST_SKIP();
  auto x = Values({2, 5}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  x->RequiresGrad();
  auto parts = x->Chunk(3, -1);
  ASSERT_EQ(parts.size(), 3);
  EXPECT_TRUE(parts.back()->SharesStorageWith(*x));
  EXPECT_EQ(parts.back()->StorageOffset(), 4);
  test::ExpectTensorFloatEqual(parts.back(), {5, 10});
  parts[1]->Backward(Values({2, 2}, {1, 2, 3, 4}));
  test::ExpectTensorFloatEqual(x->grad(), {0, 0, 1, 2, 0, 0, 0, 3, 4, 0});
}

TEST_P(TensorOpTest, SplitRepeatedGradientOnOnePart) {
  if (!GetDevice().IsCPU() && !GetDevice().IsCUDA()) GTEST_SKIP();
  auto x = Values({2, 3}, {1, 2, 3, 4, 5, 6});
  x->RequiresGrad();
  auto parts = x->Transpose(0, 1)->Split(1, 0);
  ASSERT_EQ(parts.size(), 3);
  EXPECT_TRUE(parts[1]->SharesStorageWith(*x));
  parts[1]->Add(parts[1])->Backward(Values({1, 2}, {3, 7}));
  test::ExpectTensorFloatEqual(x->grad(), {0, 6, 0, 0, 14, 0});
}

TEST_P(TensorOpTest, FeedbackReportsNativeAndForcedPaths) {
  if (!GetDevice().IsCPU() && !GetDevice().IsCUDA()) GTEST_SKIP();
  auto x = Values({2, 3}, {1, 2, 3, 4, 5, 6})->Transpose(0, 1);
  StrideFeedback::Reset();
  StrideFeedback::Enable(true);
  auto y = x->Add(x);
  auto again = x->Add(x);
  auto sum = x->Sum(1, true);
  StrideFeedback::ForceContiguous(true);
  auto dense = x->Add(x);
  auto alias = x->Permute({1, 0});
  StrideFeedback::ForceContiguous(false);
  StrideFeedback::Enable(false);
  const auto records = StrideFeedback::Snapshot();
  StrideFeedback::Reset();
  EXPECT_TRUE(StrideFeedback::Snapshot().empty());
  EXPECT_TRUE(alias->SharesStorageWith(*x));
  for (const auto &v : {y, again, dense})
    test::ExpectTensorFloatEqual(v, {2, 8, 4, 10, 6, 12});
  test::ExpectTensorFloatEqual(sum, {5, 7, 9});
  bool direct = false, forced = false, reduced = false;
  for (const auto &event : records) {
    if (event.input != 0) continue;
    if (event.op == "AddFunction" && event.path == StridePath::kStrided)
      direct = event.calls == 2 && event.copied_bytes == 0 &&
               event.strides == x->Strides();
    if (event.op == "AddFunction" && event.path == StridePath::kMaterialized)
      forced = event.copied_bytes == x->SizeInBytes() && !event.reason.empty();
    if (event.op == "SumFunction")
      reduced =
          event.path == StridePath::kMaterialized && event.copied_bytes == 24;
  }
  EXPECT_TRUE(direct);
  EXPECT_TRUE(forced);
  EXPECT_TRUE(reduced);
}

TEST_P(TensorOpTest, EmptySliceAndBroadcastGradient) {
  if (!GetDevice().IsCPU() && !GetDevice().IsCUDA()) GTEST_SKIP();
  auto x = Values({1, 2}, {1, 2});
  x->RequiresGrad();
  auto y = x->Expand({0, 2});
  EXPECT_EQ(y->NumElements(), 0);
  EXPECT_TRUE(y->SharesStorageWith(*x));
  auto zero = std::make_shared<Tensor>(std::vector<int64_t>{0, 2},
                                       DataType::kFLOAT32, GetDevice());
  y->Backward(zero);
  test::ExpectTensorFloatEqual(x->grad(), {0, 0});
  auto empty = x->Narrow(1, 2, 0);
  EXPECT_EQ(empty->Chunk(3, 1).size(), 3);
}

INFINI_TRAIN_REGISTER_TEST(TensorOpTest);
