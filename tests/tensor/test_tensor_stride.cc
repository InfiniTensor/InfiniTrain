#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/stride_feedback.h"
#include "infini_train/include/tensor.h"
#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {
using Shape = std::vector<int64_t>;
using TensorPtr = std::shared_ptr<Tensor>;

class TensorStrideTest : public InfiniTrainTest {};

TEST_P(TensorStrideTest, ConstructorsAndSetData) {
  ONLY_CPU();
  const float values[6] = {};
  Tensor empty;
  EXPECT_TRUE(empty.IsContiguous());
  EXPECT_TRUE(empty.Strides().empty());
  EXPECT_EQ(empty.StorageOffset(), 0);
  Tensor storage(values, {2, 3}, DataType::kFLOAT32, GetDevice());
  Tensor slice(storage, sizeof(float), {2, 2});
  Tensor destination({2, 2}, DataType::kFLOAT32);
  EXPECT_TRUE(storage.IsContiguous());
  EXPECT_EQ(storage.Strides(), (Shape{3, 1}));
  EXPECT_EQ(storage.StorageOffset(), 0);
  EXPECT_TRUE(slice.IsContiguous());
  EXPECT_EQ(slice.Strides(), (Shape{2, 1}));
  EXPECT_EQ(slice.StorageOffset(), 1);
  destination.SetData(slice, sizeof(float));
  EXPECT_TRUE(destination.IsContiguous());
  EXPECT_EQ(destination.Strides(), slice.Strides());
  EXPECT_EQ(destination.StorageOffset(), 2);
  Tensor scalar({}, DataType::kINT64);
  EXPECT_TRUE(scalar.IsContiguous());
  EXPECT_TRUE(scalar.Strides().empty());
  EXPECT_EQ(scalar.StorageOffset(), 0);
  EXPECT_DEATH(Tensor(storage, 1, {1}).StorageOffset(), "offset_");
}

TEST_P(TensorStrideTest, SharedStorageAndBounds) {
  ONLY_CPU();
  Tensor storage({6}, DataType::kINT64);
  storage.set_requires_grad(true);
  auto view = storage.AsStrided({3}, {2}, 1);
  auto *data = static_cast<int64_t *>(storage.DataPtr());
  EXPECT_EQ(view->DataPtr(), data + 1);
  data[1] = 42;
  EXPECT_EQ(*static_cast<int64_t *>(view->DataPtr()), 42);
  EXPECT_EQ(view->AsStrided({1}, {1}, 0)->DataPtr(), data);
  EXPECT_FALSE(view->requires_grad());
  EXPECT_DEATH(storage.AsStrided({3}, {3}, 0), "Check failed");
  EXPECT_DEATH(storage.AsStrided({1}, {-1}, 0), "Check failed");
  EXPECT_DEATH(storage.AsStrided({2}, {}, 0), "Check failed");
  EXPECT_DEATH(storage.AsStrided({1}, {1}, -1), "Check failed");
  EXPECT_DEATH(storage.AsStrided({-1}, {1}, 0), "Check failed");
  EXPECT_DEATH(storage.AsStrided({4}, {std::numeric_limits<int64_t>::max()}, 1),
               "Check failed");
  EXPECT_DEATH(Tensor(*view, 0, {1}), "IsContiguous");
}

TEST_P(TensorStrideTest, Layouts) {
  ONLY_CPU();
  Tensor storage({2, 3}, DataType::kFLOAT32);
  EXPECT_FALSE(storage.AsStrided({3, 2}, {1, 3}, 0)->IsContiguous());
  EXPECT_FALSE(storage.AsStrided({3}, {2}, 0)->IsContiguous());
  EXPECT_TRUE(storage.AsStrided({2, 1, 3}, {3, 99, 1}, 0)->IsContiguous());
  EXPECT_FALSE(storage.AsStrided({4}, {0}, 0)->IsContiguous());
  EXPECT_TRUE(storage.AsStrided({0, 2}, {0, 8}, 6)->IsContiguous());
}

template <typename Value>
void CheckCopies(DataType dtype) {
  Tensor storage({16}, dtype);
  auto *data = static_cast<Value *>(storage.DataPtr());
  for (int index = 0; index < 16; ++index) data[index] = Value(index);
  auto check = [&](Shape sizes, Shape strides, int64_t offset, Shape expected) {
    auto view = storage.AsStrided(sizes, strides, offset);
    auto direct = Dispatcher::Instance().Call<TensorPtr>(
        {storage.GetDevice().type(), "StridedCopy"}, view);
    for (const auto &result : {direct, view->Contiguous()}) {
      EXPECT_EQ(result->Dims(), sizes);
      ASSERT_EQ(result->Dtype(), dtype);
      ASSERT_EQ(result->NumElements(), expected.size());
      ASSERT_TRUE(result->IsContiguous());
      EXPECT_NE(result->DataPtr(), view->DataPtr());
      const auto *packed = static_cast<const Value *>(result->DataPtr());
      for (size_t index = 0; index < expected.size(); ++index) {
        EXPECT_EQ(static_cast<double>(packed[index]), expected[index]);
      }
    }
  };
  check({3, 2}, {1, 3}, 0, {0, 3, 1, 4, 2, 5});
  check({2, 2}, {4, 2}, 1, {1, 3, 5, 7});
  check({2, 3}, {0, 1}, 2, {2, 3, 4, 2, 3, 4});
  check({2, 2, 2, 2}, {8, 2, 4, 1}, 0,
        {0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15});
  check({2, 1, 2, 2}, {8, 8, 4, 2}, 1, {1, 3, 5, 7, 9, 11, 13, 15});
  check({2, 2, 1, 2}, {0, 2, 0, 1}, 0, {0, 1, 2, 3, 0, 1, 2, 3});
}

TEST_P(TensorStrideTest, Materialize) {
  ONLY_CPU();
  CheckCopies<float>(DataType::kFLOAT32);
  CheckCopies<BF16>(DataType::kBFLOAT16);
  CheckCopies<int64_t>(DataType::kINT64);
}

TEST_P(TensorStrideTest, FallbackAndRawMemoryBoundaries) {
  ONLY_CPU();
  const float value = 7;
  Tensor base(&value, {1}, DataType::kFLOAT32);
  auto view = base.AsStrided({4}, {0}, 0);
  auto packed = std::make_shared<Tensor>(Shape{4}, DataType::kFLOAT32);
  packed->CopyFrom(view);
  ExpectTensorFloatEqual(packed, {7, 7, 7, 7});
  EXPECT_DEATH(view->CopyFrom(packed), "CopyFrom destination dims=.*strides=");
  EXPECT_DEATH(view->Fill(3), "Fill.*dims=.*strides=");
  std::ostringstream actual, expected;
  view->Print(actual);
  packed->Print(expected);
  EXPECT_EQ(actual.str(), expected.str());

  auto &feedback = StrideFeedback::Instance();
  feedback.Reset();
  auto &dispatcher = Dispatcher::Instance();
  auto device = GetDevice().type();
  auto sum = dispatcher.Call<TensorPtr>({device, "AddForward"}, packed, view);
  ExpectTensorFloatEqual(sum, {14, 14, 14, 14});
  EXPECT_EQ(feedback.Summary(), "AddForward: 1 (non-contiguous input)\n");
  auto stacked = dispatcher.Call<TensorPtr>({device, "StackForward"},
      std::vector<TensorPtr>{packed, view}, int64_t{0});
  ExpectTensorFloatEqual(stacked, {7, 7, 7, 7, 7, 7, 7, 7});
  EXPECT_NE(feedback.Summary().find("StackForward: 1"), std::string::npos);
  feedback.Reset();
}

TEST_P(TensorStrideTest, ContiguousBackward) {
  ONLY_CPU();
  const float values[] = {1, 2, 3, 4, 5, 6};
  Tensor storage(values, {2, 3}, DataType::kFLOAT32);
  auto input = storage.AsStrided({3, 2}, {1, 3}, 0);
  input->set_requires_grad(true);
  input->Contiguous()->Sum(1)->Sum(0)->Backward();
  ASSERT_NE(input->grad(), nullptr);
  EXPECT_EQ(input->grad()->Dims(), input->Dims());
  ExpectTensorFloatEqual(input->grad(), {1, 1, 1, 1, 1, 1});
  EXPECT_EQ(storage.grad(), nullptr);
}

TEST_P(TensorStrideTest, ForceContiguous) {
  ONLY_CPU();
  auto &feedback = StrideFeedback::Instance();
  const char *name = "INFINI_TRAIN_FORCE_CONTIGUOUS";
  const char *original = std::getenv(name);
  const bool present = original != nullptr;
  const std::string previous = present ? original : "";
  unsetenv(name);
  EXPECT_TRUE(feedback.IsStrideAware("StridedCopy"));
  setenv(name, "1", 1);
  EXPECT_FALSE(feedback.IsStrideAware("StridedCopy"));
  feedback.Reset();
  const float value = 3;
  Tensor base(&value, {1}, DataType::kFLOAT32);
  auto output = base.AsStrided({3}, {0}, 0)->Contiguous();
  ExpectTensorFloatEqual(output, {3, 3, 3});
  EXPECT_EQ(feedback.Summary(), "StridedCopy: 1 (non-contiguous input)\n");
  feedback.Reset();
  if (present) {
    setenv(name, previous.c_str(), 1);
  } else {
    unsetenv(name);
  }
}

INFINI_TRAIN_REGISTER_TEST(TensorStrideTest);
}  // namespace
}  // namespace infini_train::test
