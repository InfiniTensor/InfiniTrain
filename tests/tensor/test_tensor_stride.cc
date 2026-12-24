#include <cstdint>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train {
namespace {

class TensorStrideTest : public test::InfiniTrainTest {
 protected:
  std::shared_ptr<Tensor> MakeTensor(const std::vector<float> &values,
                                     const std::vector<int64_t> &dims) {
    auto cpu = std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32,
                                        Device());
    return std::make_shared<Tensor>(cpu->To(GetDevice()));
  }

  void ExpectValues(const std::shared_ptr<Tensor> &tensor,
                    const std::vector<float> &expected) {
    auto cpu = tensor->Contiguous()->To(Device());
    ASSERT_EQ(cpu.NumElements(), expected.size());
    const auto *data = static_cast<const float *>(cpu.DataPtr());
    for (size_t index = 0; index < expected.size(); ++index) {
      EXPECT_FLOAT_EQ(data[index], expected[index]);
    }
  }
};

TEST_P(TensorStrideTest, TransposeIsZeroCopyAndMaterializesInLogicalOrder) {
  auto tensor = MakeTensor({0, 1, 2, 3, 4, 5}, {2, 3});
  EXPECT_EQ(tensor->Strides(), (std::vector<int64_t>{3, 1}));
  EXPECT_TRUE(tensor->IsContiguous());

  auto transposed = tensor->Transpose(0, 1);
  EXPECT_EQ(transposed->Dims(), (std::vector<int64_t>{3, 2}));
  EXPECT_EQ(transposed->Strides(), (std::vector<int64_t>{1, 3}));
  EXPECT_EQ(transposed->DataPtr(), tensor->DataPtr());
  EXPECT_FALSE(transposed->IsContiguous());
  ExpectValues(transposed, {0, 3, 1, 4, 2, 5});
}

TEST_P(TensorStrideTest, NarrowSharesStorageAndFillUpdatesTheBaseTensor) {
  auto tensor = MakeTensor({0, 1, 2, 3, 4, 5}, {2, 3});
  auto narrowed = tensor->Narrow(1, 1, 2);

  EXPECT_EQ(narrowed->Dims(), (std::vector<int64_t>{2, 2}));
  EXPECT_EQ(narrowed->Strides(), (std::vector<int64_t>{3, 1}));
  EXPECT_EQ(narrowed->StorageOffset(), 1);
  ExpectValues(narrowed, {1, 2, 4, 5});

  narrowed->Fill(9.0f);
  ExpectValues(tensor, {0, 9, 9, 3, 9, 9});
}

TEST_P(TensorStrideTest, ReshapeMaterializesAnIncompatibleLayout) {
  auto tensor = MakeTensor({0, 1, 2, 3, 4, 5}, {2, 3});
  auto transposed = tensor->Transpose(0, 1);
  EXPECT_FALSE(transposed->ComputeViewStrides({6}).has_value());

  auto reshaped = transposed->Reshape({6});
  EXPECT_TRUE(reshaped->IsContiguous());
  EXPECT_NE(reshaped->DataPtr(), transposed->DataPtr());
  ExpectValues(reshaped, {0, 3, 1, 4, 2, 5});
}

TEST_P(TensorStrideTest, ExpandUsesZeroStrideAndOperatorsRemainCorrect) {
  auto tensor = MakeTensor({1, 2}, {2, 1});
  auto expanded = tensor->Expand({2, 3});

  EXPECT_EQ(expanded->Strides(), (std::vector<int64_t>{1, 0}));
  EXPECT_EQ(expanded->DataPtr(), tensor->DataPtr());
  EXPECT_FALSE(expanded->IsContiguous());
  ExpectValues(expanded, {1, 1, 1, 2, 2, 2});

  auto incremented = expanded->Add(1.0f);
  ExpectValues(incremented, {2, 2, 2, 3, 3, 3});
}

TEST_P(TensorStrideTest, SplitAndPermuteRemainViews) {
  auto tensor = MakeTensor({0, 1, 2, 3, 4, 5, 6, 7}, {2, 2, 2});
  auto permuted = tensor->Permute({2, 0, 1});
  EXPECT_EQ(permuted->Dims(), (std::vector<int64_t>{2, 2, 2}));
  EXPECT_EQ(permuted->Strides(), (std::vector<int64_t>{1, 4, 2}));
  EXPECT_EQ(permuted->DataPtr(), tensor->DataPtr());
  ExpectValues(permuted, {0, 2, 4, 6, 1, 3, 5, 7});

  auto chunks = tensor->Split(1, 1);
  ASSERT_EQ(chunks.size(), 2);
  EXPECT_EQ(chunks[0]->DataPtr(), tensor->DataPtr());
  EXPECT_EQ(chunks[1]->StorageOffset(), 2);
  ExpectValues(chunks[0], {0, 1, 4, 5});
  ExpectValues(chunks[1], {2, 3, 6, 7});
}

TEST_P(TensorStrideTest, AutocastMatmulPropagatesThroughTransposedView) {
  SKIP_CPU();
  std::vector<float> key_values(24, 0.25f);
  std::vector<float> query_values(48, 0.5f);
  auto key = MakeTensor(key_values, {1, 2, 4, 3});
  auto query = MakeTensor(query_values, {1, 4, 4, 3});
  key->set_requires_grad(true);
  query->set_requires_grad(true);

  std::shared_ptr<Tensor> scores;
  {
    AutocastGuard autocast(GetDevice().type(), DataType::kBFLOAT16);
    auto repeated_key = key->RepeatInterleave(2, 1);
    scores = query->Matmul(repeated_key->Transpose(-2, -1));
  }
  auto grad = std::make_shared<Tensor>(scores->Dims(), scores->Dtype(),
                                       scores->GetDevice());
  grad->Fill(1.0f);
  scores->Backward(grad);

  EXPECT_NE(key->grad(), nullptr);
  EXPECT_NE(query->grad(), nullptr);
}

INFINI_TRAIN_REGISTER_TEST(TensorStrideTest);

}  // namespace
}  // namespace infini_train
