#include <stdint.h>

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"
#include "tests/tensor/data/view_reference.h"

namespace infini_train::test {
namespace {
using Shape = std::vector<int64_t>;
class TensorViewTest : public InfiniTrainTest {};

TEST_P(TensorViewTest, MetadataAndCopyBoundary) {
  if (IsAccelerator()) GTEST_FLAG_SET(death_test_style, "threadsafe");
  auto base =
      std::make_shared<Tensor>(Shape{2, 3}, DataType::kFLOAT32, GetDevice());
  if (!base->UseViewPath()) {
    auto transpose = base->Transpose(0, 1);
    EXPECT_TRUE(transpose->IsContiguous());
    EXPECT_NE(transpose->DataPtr(), base->DataPtr());
    return;
  }
  auto& feedback = StrideFeedback::Instance();
  feedback.Reset();
  auto check = [&](auto tensor, Shape shape, Shape strides, int64_t offset,
                   bool contiguous) {
    EXPECT_EQ(tensor->Dims(), shape);
    EXPECT_EQ(tensor->Strides(), strides);
    EXPECT_EQ(tensor->StorageOffset(), offset);
    EXPECT_EQ(tensor->IsContiguous(), contiguous);
    EXPECT_EQ(tensor->AsStrided({1}, {1}, 0)->DataPtr(), base->DataPtr());
  };
  auto transpose = base->Transpose(0, -1);
  check(transpose, {3, 2}, {1, 3}, 0, false);
  check(base->Permute({-1, 0}), {3, 2}, {1, 3}, 0, false);
  check(base->Slice(-1, 0, 3, 2), {2, 2}, {3, 2}, 0, false);
  check(base->Narrow(0, -1, 1), {1, 3}, {3, 1}, 3, true);
  check(base->Split(2, 1).back(), {2, 1}, {3, 1}, 2, false);
  check(base->Chunk(2, 1).front(), {2, 2}, {3, 1}, 0, false);
  check(base->View({-1}), {6}, {1}, 0, true);
  check(base->Reshape({3, 2}), {3, 2}, {2, 1}, 0, true);
  check(base->Expand({4, -1, -1}), {4, 2, 3}, {0, 3, 1}, 0, false);
  check(transpose->Unsqueeze(1), {3, 1, 2}, {1, 6, 3}, 0, false);
  check(transpose->Unsqueeze(1)->Squeeze(1), {3, 2}, {1, 3}, 0, false);
  check(base->Flatten(), {6}, {1}, 0, true);
  EXPECT_TRUE(feedback.Summary().empty());
  EXPECT_EQ(feedback.Copies(), 0);
  base->Fill(17);
  EXPECT_EQ(*static_cast<float*>(
                transpose->AsStrided({1}, {1}, 0)->To(Device()).DataPtr()),
            17);
  base->Narrow(0, 1, 1)->Fill(9);
  EXPECT_EQ(static_cast<float*>(base->To(Device()).DataPtr())[3], 9);
  EXPECT_DEATH(transpose->View({6}), "strides=");
  EXPECT_DEATH(base->Expand({2, 4}), "non-singleton");
  auto packed = transpose->Reshape({6});
  EXPECT_NE(packed->DataPtr(), base->DataPtr());
  EXPECT_EQ(feedback.Copies(), 1);
  auto empty = base->Slice({2, 2}, {2, 3}, {1, 1});
  check(empty, {0, 1}, {3, 1}, 8, true);
  EXPECT_EQ(empty->DataPtr(), base->DataPtr());
  empty->Contiguous()->CopyFrom(*empty);
  std::ostringstream text;
  empty->Print(text);
  EXPECT_FALSE(text.str().empty());
  EXPECT_DEATH(Tensor(*empty, 0, {1}), "Check failed");
  auto far = base->AsStrided({0}, {1}, std::numeric_limits<int64_t>::max());
  EXPECT_EQ(far->StorageOffset(), std::numeric_limits<int64_t>::max());
  EXPECT_EQ(static_cast<const Tensor&>(*far).DataPtr(), base->DataPtr());
  EXPECT_DEATH(Tensor(*far, 0, {1}), "Check failed");
}

TEST_P(TensorViewTest, VoidKernelReadAndWriteBoundaries) {
  auto input = std::make_shared<Tensor>(Shape{2, 3}, DataType::kFLOAT32);
  for (int index = 0; index < 6; ++index)
    static_cast<float*>(input->DataPtr())[index] = index;
  input = std::make_shared<Tensor>(input->To(GetDevice()));
  auto gradient = input->AsStrided({3, 2}, {1, 3}, 0);
  auto target = std::make_shared<Tensor>(gradient->Dims(), gradient->Dtype(),
                                         GetDevice());
  target->Fill(0);
  auto& feedback = StrideFeedback::Instance();
  feedback.Reset();
  auto& dispatcher = Dispatcher::Instance();
  auto cpu = target->GetDevice().type();
  dispatcher.Call<void>({cpu, "AccumulateGrad"}, gradient, 1.0f, target);
  EXPECT_EQ(static_cast<float*>(target->To(Device()).DataPtr())[1], 3);
  EXPECT_NE(feedback.Summary().find("AccumulateGrad: 1"), std::string::npos);
  EXPECT_DEATH(
      dispatcher.Call<void>({cpu, "AccumulateGrad"}, gradient, 1.0f, gradient),
      "cannot write");
  EXPECT_DEATH(dispatcher.Call<void>({cpu, "UnregisteredVoid"}, gradient),
               "cannot write");
}

TEST_P(TensorViewTest, TypedSplitChunkAndEmptyAxis) {
  auto base = std::make_shared<Tensor>(Shape{2, 5}, DataType::kINT64);
  for (int index = 0; index < 10; ++index)
    static_cast<int64_t*>(base->DataPtr())[index] = (1LL << 40) + index;
  base = std::make_shared<Tensor>(base->To(GetDevice()));
  auto empty =
      std::make_shared<Tensor>(Shape{2, 0}, DataType::kFLOAT32, GetDevice());
  const auto max_offset = std::numeric_limits<int64_t>::max();
  auto far = base->AsStrided({0}, {1}, max_offset)->Contiguous();
  EXPECT_EQ(far->StorageOffset(), max_offset);
  EXPECT_EQ(far->DataPtr(), base->DataPtr());
  auto scalar =
      std::make_shared<Tensor>(Shape{}, DataType::kFLOAT32, GetDevice());
  EXPECT_EQ(scalar->Squeeze(0)->Transpose(0, -1)->Dims(), Shape{});
  ASSERT_EQ(base->Split(std::numeric_limits<int64_t>::max(), 1).size(), 1);
  for (bool chunk : {false, true}) {
    const auto blocks = chunk ? base->Chunk(3, -1) : base->Split(2, -1);
    std::vector<long long> values;
    for (const auto& block : blocks) {
      ASSERT_EQ(block->Dtype(), DataType::kINT64);
      auto packed = block->Contiguous();
      auto host = packed->To(Device());
      auto* ptr = static_cast<int64_t*>(host.DataPtr());
      values.insert(values.end(), ptr, ptr + packed->NumElements());
    }
    EXPECT_EQ(values,
              chunk ? view_reference::chunk_ints : view_reference::split_ints);
    auto zero = chunk ? empty->Chunk(3, -1) : empty->Split(2, -1);
    ASSERT_EQ(zero.size(), chunk ? view_reference::chunk_empty
                                 : view_reference::split_empty);
    for (const auto& block : zero) EXPECT_EQ(block->Dims(), (Shape{2, 0}));
  }
  auto sliced = base->Transpose(0, 1)->Slice(0, 2, 4)->Contiguous();
  EXPECT_EQ(*static_cast<int64_t*>(sliced->To(Device()).DataPtr()),
            (1LL << 40) + 2);
}
INFINI_TRAIN_REGISTER_TEST(TensorViewTest);
}  // namespace
}  // namespace infini_train::test
